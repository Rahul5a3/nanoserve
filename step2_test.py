"""
Step 2 check: generation through OUR paged KV cache.
"""
import time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from model import PagedGPT2
from kv_cache import PagedKVCache, Sequence

tok = AutoTokenizer.from_pretrained("gpt2")
model = PagedGPT2(AutoModelForCausalLM.from_pretrained("gpt2").eval())
cache = PagedKVCache(model.n_layer, model.n_head, model.head_dim, num_blocks=128, block_size=16)
print(f"KV pool: 128 blocks x 16 tokens = {128 * 16} tokens of room")

def generate_no_cache(prompt, n):
    ids = tok(prompt, return_tensors="pt").input_ids[0]
    for _ in range(n):
        ids = torch.cat([ids, model.forward(ids)[-1].argmax()[None]])
    return ids.tolist()

def generate_paged(seq, n):
    for _ in range(n):
        logits = model.forward_paged(seq, cache)   # 1st call = prefill, then 1 token each
        seq.token_ids.append(logits[-1].argmax().item())
    return seq.token_ids

# Test 1: same tokens as recomputing everything?
prompt = "The history of computing is"
seq = Sequence(0, tok(prompt).input_ids)
paged_ids = generate_paged(seq, 40)
print("\nTest 1 - paged output identical to no-cache:", paged_ids == generate_no_cache(prompt, 40))
print(f"  {len(paged_ids)} tokens stored in blocks {seq.block_table}")
cache.free(seq)

# Test 2: speed
N = 200
t0 = time.perf_counter(); generate_no_cache(prompt, N); t_slow = time.perf_counter() - t0
seq = Sequence(1, tok(prompt).input_ids)
t0 = time.perf_counter(); generate_paged(seq, N); t_fast = time.perf_counter() - t0
cache.free(seq)
print(f"\nTest 2 - {N} tokens: no cache {t_slow:.2f}s | paged cache {t_fast:.2f}s | {t_slow / t_fast:.1f}x faster")

# Test 3: two requests take turns in the SAME pool
a = Sequence(2, tok("The best food in India is").input_ids)
b = Sequence(3, tok("Atlanta is a city").input_ids)
for _ in range(25):
    for s in (a, b):
        s.token_ids.append(model.forward_paged(s, cache)[-1].argmax().item())
print("\nTest 3 - two requests sharing one pool")
print(f"  A blocks {a.block_table}: {tok.decode(a.token_ids)!r}")
print(f"  B blocks {b.block_table}: {tok.decode(b.token_ids)!r}")
print(f"  A correct: {a.token_ids == generate_no_cache('The best food in India is', 25)}")
print(f"  B correct: {b.token_ids == generate_no_cache('Atlanta is a city', 25)}")

print(f"\nFree blocks before finishing: {cache.allocator.num_free()}")
cache.free(a); cache.free(b)
print(f"Free blocks after A and B finish: {cache.allocator.num_free()}")