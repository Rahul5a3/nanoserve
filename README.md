# nanoserve

A minimal LLM inference engine built from scratch in under 500 lines of Python, inspired by [vLLM](https://github.com/vllm-project/vllm). It serves GPT-2 with the two ideas at the heart of modern inference engines:

- **A paged KV cache** (PagedAttention): K and V are stored in fixed-size blocks handed out on demand, with a block table per request, instead of one big reservation per request.
- **Continuous batching**: the scheduler adds and removes requests at every decode step, so the batch never sits half-empty and new requests start almost immediately.

Everything except the GPT-2 weights is written by hand: the transformer forward pass, the block allocator, the paged attention read/write path, the scheduler with preemption, and the benchmark.

## Results

Measured on a MacBook Air (CPU only, GPT-2 124M in FP32). The same traffic was served three ways: 48 requests arriving randomly at about 4 per second (Poisson arrivals), prompts of 16 to 128 tokens, outputs of 16 to 160 tokens, max batch 16.

| Mode | Throughput | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Avg batch |
| --- | --- | --- | --- | --- | --- | --- |
| One at a time | 105 tok/s | 15.50 s | 28.44 s | 9.2 ms | 9.4 ms | 1.0 |
| Static batching | 276 tok/s | 2.00 s | 5.21 s | 28.2 ms | 34.4 ms | 5.9 |
| **Continuous batching** | **319 tok/s** | **0.07 s** | **1.23 s** | 34.8 ms | 40.0 ms | 8.7 |

- **Throughput:** continuous batching served 3.0x more tokens per second than one request at a time, and 16% more than static batching, by keeping the batch fuller (8.7 vs 5.9 requests per step on average).
- **Time to first token:** the median user waited 0.07 s with continuous batching, versus 2.00 s with static batching (28x longer) and 15.5 s one at a time. At p99, 1.23 s versus 5.21 s. New requests join at the next step instead of waiting for a whole batch to finish.
- **The tradeoff:** time per output token rose from 9.2 ms to 34.8 ms, because each step now serves about 9 requests instead of 1. That is still about 29 tokens per second per user, faster than people read.
- **Correctness:** all three modes, including a deliberately tiny KV pool that forces preemption, produce exactly the same text as running each request alone (`step3_test.py`).

![Benchmark results](benchmark_results.png)

## How it works

```
requests ──> Engine (engine.py) ──> BatchedGPT2.forward_batch (model.py) ──> next tokens
             admit / preempt /            │  QKV and MLP: one matmul for all tokens
             finish every step            │  attention: per request, via its block table
                                          ▼
                                 PagedKVCache (kv_cache.py)
                                 one preallocated pool of 16-token blocks
```

### 1. Model (`model.py`)

- `GPT2`: GPT-2's forward pass written by hand; only the weights come from Hugging Face. Verified against Hugging Face's output (max difference about 1e-4).
- `PagedGPT2.forward_paged`: processes only a request's uncached tokens. The first call is prefill (the whole prompt), every later call is decode (one token). New K and V are written to the paged cache, and all earlier K and V are read back through the block table.
- `BatchedGPT2.forward_batch`: one forward pass for many requests. The new tokens of every running request are stacked into one tensor, so the QKV projection, output projection and MLP each run as a single matrix multiplication for everyone. Attention runs per request, each reading only its own blocks. Prefill and decode requests can share the same step.

### 2. Paged KV cache (`kv_cache.py`)

- `PagedKVCache` allocates one pool of K and V tensors at startup, shaped `(layers, blocks, block_size, heads, head_dim)`. Requests never allocate memory; they get block numbers.
- `BlockAllocator` hands out free block ids and takes them back.
- Token position `p` lives in block `block_table[p // block_size]`, slot `p % block_size`.
- `ensure_capacity` adds a block only when a request's current blocks are full, so waste is limited to part of each request's last block.
- `read` gathers a request's blocks in table order, flattens them and cuts at the true length, so stale data in reused blocks is never read. Finished requests return their blocks without erasing them.

### 3. Scheduler (`engine.py`)

Every `step()`:

1. **Admit** waiting requests while there is a batch slot and enough free blocks, keeping one spare block per running request for growth. In static mode, a new batch is admitted only after the previous one has completely finished.
2. **Make room**: every running request gets a slot for its next token. If the pool runs out, the newest request is **preempted**: its blocks are freed, and it goes back to the front of the queue to be recomputed later (vLLM's "recompute" policy).
3. **Run** one `forward_batch` for all running requests.
4. **Finish** requests that hit their length limit and free their blocks.

### 4. Benchmark (`benchmark.py`)

Generates one random workload and serves it in three modes, reporting throughput, time to first token (TTFT), time per output token (TPOT) and end-to-end latency at p50 and p99. A warm-up run is done first and thrown away. Results go to `benchmark_results.json` and `benchmark_results.png`.

## Correctness tests

| Script | What it checks |
| --- | --- |
| `step1_test.py` | The hand-written GPT-2 matches Hugging Face's logits |
| `step2_test.py` | Generation through the paged cache produces exactly the same tokens as full recomputation; two requests sharing one pool don't interfere; every block is returned |
| `step3_test.py` | Continuous batching, static batching, and a tiny pool that forces preemption all produce exactly the same text as running each request alone |

## Run it

```bash
pip install -r requirements.txt
python step1_test.py
python step2_test.py
python step3_test.py
python benchmark.py                    # or: python benchmark.py --requests 32 --rate 3 --max-batch 8
```

## Limitations and next steps

- Runs on CPU with GPT-2 (124M parameters); a real engine runs on GPUs with custom attention kernels instead of a Python loop over requests.
- Greedy decoding only; no sampling.
- Next: prefix caching (sharing blocks between requests with the same prompt), chunked prefill, FP8/INT8 KV cache quantization, and a GPU run compared against vLLM.
