"""
nanoserve / model.py
GPT-2's forward pass, written by hand. Only the weights come from Hugging Face.
"""
import math
import torch
import torch.nn.functional as F


class GPT2:
    def __init__(self, hf_model):
        cfg = hf_model.config
        self.n_layer = cfg.n_layer            # 12 transformer blocks
        self.n_head = cfg.n_head              # 12 attention heads
        self.d_model = cfg.n_embd             # 768 numbers per token
        self.head_dim = self.d_model // self.n_head   # 64
        self.eps = cfg.layer_norm_epsilon
        # Grab every weight tensor by name, e.g. "h.0.attn.c_attn.weight"
        self.w = {k.removeprefix("transformer."): v.detach()
                  for k, v in hf_model.state_dict().items()}

    def layer_norm(self, x, name):
        return F.layer_norm(x, (self.d_model,), self.w[f"{name}.weight"],
                            self.w[f"{name}.bias"], self.eps)

    def linear(self, x, name):
        # GPT-2 stores weights as (in, out), so this is x @ W + b
        return x @ self.w[f"{name}.weight"] + self.w[f"{name}.bias"]

    @torch.no_grad()
    def forward(self, ids):
        """ids: 1-D tensor of token ids for ONE request. Returns logits (T, vocab)."""
        T = ids.shape[0]
        H, hd = self.n_head, self.head_dim

        # 1. Turn token ids into vectors: token meaning + position
        x = self.w["wte.weight"][ids] + self.w["wpe.weight"][torch.arange(T)]  # (T, 768)

        for i in range(self.n_layer):
            p = f"h.{i}"

            # 2. Attention: every token makes a Query, Key and Value
            h = self.layer_norm(x, f"{p}.ln_1")
            q, k, v = self.linear(h, f"{p}.attn.c_attn").split(self.d_model, dim=-1)
            q = q.view(T, H, hd).transpose(0, 1)      # (heads, T, 64)
            k = k.view(T, H, hd).transpose(0, 1)
            v = v.view(T, H, hd).transpose(0, 1)

            scores = q @ k.transpose(-1, -2) / math.sqrt(hd)           # (heads, T, T)
            future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(future, float("-inf"))         # look backward only
            out = scores.softmax(dim=-1) @ v                            # weighted mix of Values
            out = out.transpose(0, 1).reshape(T, self.d_model)
            x = x + self.linear(out, f"{p}.attn.c_proj")                # residual connection

            # 3. MLP: each token thinks on its own
            h = self.layer_norm(x, f"{p}.ln_2")
            h = F.gelu(self.linear(h, f"{p}.mlp.c_fc"), approximate="tanh")
            x = x + self.linear(h, f"{p}.mlp.c_proj")

        # 4. Final norm, then score every word in the vocabulary
        x = self.layer_norm(x, "ln_f")
        return x @ self.w["wte.weight"].T                               # (T, 50257)


class PagedGPT2(GPT2):
    """Same model, but K and V live in our paged cache instead of being recomputed."""

    @torch.no_grad()
    def forward_paged(self, seq, cache):
        """
        Process only the tokens of `seq` that aren't cached yet.
        Prefill: all prompt tokens at once.  Decode: just the 1 newest token.
        Returns logits for those new tokens: (n_new, vocab).
        """
        start = seq.num_cached
        new_ids = torch.tensor(seq.token_ids[start:])
        n = len(new_ids)
        end = start + n
        H, hd = self.n_head, self.head_dim

        cache.ensure_capacity(seq, end)          # grab new blocks only if needed
        positions = list(range(start, end))

        x = self.w["wte.weight"][new_ids] + self.w["wpe.weight"][start:end]   # (n, 768)

        # New token at position p may look at positions 0..p (never the future)
        future = torch.arange(end)[None, :] > torch.arange(start, end)[:, None]   # (n, end)

        for i in range(self.n_layer):
            p = f"h.{i}"
            h = self.layer_norm(x, f"{p}.ln_1")
            q, k, v = self.linear(h, f"{p}.attn.c_attn").split(self.d_model, dim=-1)
            q, k, v = (t.view(n, H, hd) for t in (q, k, v))

            cache.write(i, seq, positions, k, v)       # save the NEW tokens' K and V
            K, V = cache.read(i, seq, end)             # all K and V so far, via block table

            scores = q.transpose(0, 1) @ K.permute(1, 2, 0) / math.sqrt(hd)   # (heads, n, end)
            scores = scores.masked_fill(future, float("-inf"))
            out = scores.softmax(dim=-1) @ V.transpose(0, 1)                   # (heads, n, 64)
            out = out.transpose(0, 1).reshape(n, self.d_model)
            x = x + self.linear(out, f"{p}.attn.c_proj")

            h = self.layer_norm(x, f"{p}.ln_2")
            h = F.gelu(self.linear(h, f"{p}.mlp.c_fc"), approximate="tanh")
            x = x + self.linear(h, f"{p}.mlp.c_proj")

        seq.num_cached = end
        x = self.layer_norm(x, "ln_f")
        return x @ self.w["wte.weight"].T


class BatchedGPT2(PagedGPT2):
    """Continuous batching: one forward pass for MANY requests at once."""

    @torch.no_grad()
    def forward_batch(self, seqs, cache):
        """
        Each request contributes its uncached tokens: the whole prompt if it is new
        (prefill), or just its newest token (decode). Heavy matrix multiplications run
        ONCE for all tokens of all requests; attention runs per request, each reading
        only its own blocks. Returns the greedy next token for each request.
        """
        H, hd = self.n_head, self.head_dim
        spans, ids, pos = [], [], []
        for s in seqs:
            start, end = s.num_cached, len(s.token_ids)
            cache.ensure_capacity(s, end)
            spans.append((start, end))
            ids += s.token_ids[start:end]
            pos += range(start, end)
        ids, pos = torch.tensor(ids), torch.tensor(pos)
        x = self.w["wte.weight"][ids] + self.w["wpe.weight"][pos]      # (all new tokens, 768)

        for i in range(self.n_layer):
            p = f"h.{i}"
            h = self.layer_norm(x, f"{p}.ln_1")
            q, k, v = self.linear(h, f"{p}.attn.c_attn").split(self.d_model, dim=-1)  # one matmul for everyone

            outs, offset = [], 0
            for s, (start, end) in zip(seqs, spans):                    # attention: per request
                n = end - start
                qs, ks, vs = (t[offset:offset + n].view(n, H, hd) for t in (q, k, v))
                cache.write(i, s, range(start, end), ks, vs)
                K, V = cache.read(i, s, end)
                scores = qs.transpose(0, 1) @ K.permute(1, 2, 0) / math.sqrt(hd)
                future = torch.arange(end)[None, :] > torch.arange(start, end)[:, None]
                scores = scores.masked_fill(future, float("-inf"))
                out = scores.softmax(dim=-1) @ V.transpose(0, 1)
                outs.append(out.transpose(0, 1).reshape(n, self.d_model))
                offset += n

            x = x + self.linear(torch.cat(outs), f"{p}.attn.c_proj")    # one matmul for everyone
            h = self.layer_norm(x, f"{p}.ln_2")
            h = F.gelu(self.linear(h, f"{p}.mlp.c_fc"), approximate="tanh")  # MLP: one matmul for everyone
            x = x + self.linear(h, f"{p}.mlp.c_proj")

        # Only each request's newest token is needed to pick its next token
        ends, total = [], 0
        for start, end in spans:
            total += end - start
            ends.append(total - 1)
        x = self.layer_norm(x[torch.tensor(ends)], "ln_f")
        for s, (start, end) in zip(seqs, spans):
            s.num_cached = end
        return (x @ self.w["wte.weight"].T).argmax(dim=-1).tolist()
