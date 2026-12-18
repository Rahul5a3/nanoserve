"""
Lesson 6 experiment: quantize GPT-2's weights and measure what we lose.
Uses the hand-written GPT2 class from model.py (Step 1 of nanoserve).
"""
import math, torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from model import GPT2


def quantize(w, bits, group_size=None):
    """Symmetric quantization: round to whole numbers with a scale, then convert back."""
    levels = 2 ** (bits - 1) - 1                    # INT8 -> 127 levels each side, INT4 -> 7
    flat = w.reshape(-1, group_size) if group_size else w.reshape(1, -1)
    scale = flat.abs().amax(dim=1, keepdim=True) / levels   # one scale per group
    q = torch.round(flat / scale).clamp(-levels, levels)    # the small integers we'd store
    return (q * scale).reshape(w.shape)                      # multiply back to use them


def error(w, wq):
    """How big the rounding error is, compared to the weights themselves."""
    return ((w - wq).norm() / w.norm()).item()


SETTINGS = [("INT8, one scale", 8, None),
            ("INT4, one scale", 4, None),
            ("INT4, groups of 128", 4, 128)]

tok = AutoTokenizer.from_pretrained("gpt2")
hf = AutoModelForCausalLM.from_pretrained("gpt2").eval()

# ---------- Part 1: one weight matrix ----------
w = hf.state_dict()["transformer.h.0.mlp.c_fc.weight"].clone()
print(f"Part 1: one MLP weight matrix {tuple(w.shape)}")
for name, bits, g in SETTINGS:
    print(f"  {name:22s} rounding error {error(w, quantize(w, bits, g)):6.1%}")

w_bad = w.clone()
w_bad[0, 0] = w.abs().max() * 50                    # plant ONE outlier weight
print("  ...after planting ONE outlier weight:")
for name, bits, g in SETTINGS:
    print(f"  {name:22s} rounding error {error(w_bad, quantize(w_bad, bits, g)):6.1%}")

# ---------- Part 2: the whole model ----------
text = ("The history of computing is long and complex. Early machines were mechanical, "
        "and later electronic computers filled entire rooms. Today, a phone in your pocket "
        "is millions of times more powerful than the computers that sent people to the moon.")
ids = tok(text, return_tensors="pt").input_ids[0]
LINEAR = ("c_attn.weight", "c_proj.weight", "c_fc.weight")


def evaluate(model):
    logits = model.forward(ids)
    loss = F.cross_entropy(logits[:-1], ids[1:])     # how well it predicts each next token
    return math.exp(loss.item()), logits[:-1].argmax(-1)


base = GPT2(hf)
n_params = sum(base.w[k].numel() for k in base.w if k.endswith(LINEAR))
base_ppl, base_guess = evaluate(base)
print(f"\nPart 2: whole model on a {len(ids)}-token paragraph "
      f"({n_params / 1e6:.0f}M weights in linear layers)")
print(f"  {'FP32 (original)':22s} size {n_params * 4 / 1e6:5.0f} MB | perplexity {base_ppl:6.2f}")

for name, bits, g in SETTINGS:
    m = GPT2(hf)                                      # fresh copy of the weights
    for k in m.w:
        if k.endswith(LINEAR):
            m.w[k] = quantize(m.w[k], bits, g)
    ppl, guess = evaluate(m)
    same = (guess == base_guess).float().mean().item()
    print(f"  {name:22s} size {n_params * bits / 8 / 1e6:5.0f} MB | perplexity {ppl:6.2f} "
          f"| same next-token guess as original: {same:.0%}")
