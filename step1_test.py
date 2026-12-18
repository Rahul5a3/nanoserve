"""
Step 1 check: does our hand-written GPT-2 match Hugging Face exactly?
"""
import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from model import GPT2

tok = AutoTokenizer.from_pretrained("gpt2")
hf = AutoModelForCausalLM.from_pretrained("gpt2").eval()
ours = GPT2(hf)

# Test 1: same input -> same output scores?
ids = tok("The history of computing is", return_tensors="pt").input_ids[0]
with torch.no_grad():
    hf_logits = hf(ids[None]).logits[0]
our_logits = ours.forward(ids)
print(f"Max difference vs Hugging Face: {(hf_logits - our_logits).abs().max().item():.2e}")

# Test 2: generate text with OUR model (no KV cache yet: recompute everything each step)
t0 = time.perf_counter()
for _ in range(30):
    next_id = ours.forward(ids)[-1].argmax()      # pick the most likely next token
    ids = torch.cat([ids, next_id[None]])
print(f"30 tokens in {time.perf_counter() - t0:.2f}s (no cache)")
print(repr(tok.decode(ids)))