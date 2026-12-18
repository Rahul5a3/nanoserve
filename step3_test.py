"""
Step 3 check: does continuous batching give exactly the same text as running
each request alone, even when the KV pool is tiny and requests get preempted?
"""
import time
from transformers import AutoTokenizer, AutoModelForCausalLM
from model import BatchedGPT2
from kv_cache import PagedKVCache, Sequence
from engine import Engine, Request

tok = AutoTokenizer.from_pretrained("gpt2")
model = BatchedGPT2(AutoModelForCausalLM.from_pretrained("gpt2").eval())

prompts = ["The history of computing is", "Atlanta is a city", "The best food in India is",
           "Inference engineering is", "My favorite programming language is", "Once upon a time"]
lengths = [40, 12, 30, 25, 8, 35]                   # different output lengths on purpose


def reference(prompt, n):
    """Ground truth: one request alone, through the paged cache from Step 2."""
    cache = PagedKVCache(model.n_layer, model.n_head, model.head_dim, num_blocks=16)
    seq = Sequence(0, tok(prompt).input_ids)
    for _ in range(n):
        seq.token_ids.append(model.forward_paged(seq, cache)[-1].argmax().item())
    return seq.token_ids[len(tok(prompt).input_ids):]


expected = [reference(p, n) for p, n in zip(prompts, lengths)]

for label, num_blocks, mode in [("continuous, roomy pool", 64, "continuous"),
                                ("continuous, tiny pool", 5, "continuous"),
                                ("static, roomy pool", 64, "static")]:
    cache = PagedKVCache(model.n_layer, model.n_head, model.head_dim, num_blocks=num_blocks)
    engine = Engine(model, cache, max_batch=4, mode=mode)
    reqs = [Request(i, tok(p).input_ids, n) for i, (p, n) in enumerate(zip(prompts, lengths))]
    for r in reqs:
        engine.add_request(r)
    t0 = time.perf_counter()
    engine.run_until_done()
    ok = all(r.output_ids == e for r, e in zip(reqs, expected))
    print(f"{label:24s} | outputs match: {ok} | steps: {len(engine.batch_sizes):3d} | "
          f"avg batch: {sum(engine.batch_sizes) / len(engine.batch_sizes):.1f} | "
          f"preemptions: {sum(r.num_preemptions for r in reqs)} | "
          f"blocks free at end: {cache.allocator.num_free()}/{num_blocks} | {time.perf_counter() - t0:.1f}s")

print("\nSample output:", repr(tok.decode(tok(prompts[3]).input_ids + reqs[3].output_ids)))
