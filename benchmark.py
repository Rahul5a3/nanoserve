"""
nanoserve / benchmark.py  (Step 4)

Simulated traffic: requests arrive at random times (a Poisson process) with random
prompt and output lengths. The SAME traffic is served three ways:

  one-at-a-time   no batching (batch size 1)
  static          static batching: a new batch starts only when the last one is done
  continuous      continuous batching: requests join and leave at every step

and we compare TTFT, TPOT, end-to-end latency and throughput.

Usage:  python benchmark.py                 (defaults below)
        python benchmark.py --requests 32 --rate 3
"""
import argparse, json, random, time
from transformers import AutoModelForCausalLM
from model import BatchedGPT2
from kv_cache import PagedKVCache
from engine import Engine, Request

parser = argparse.ArgumentParser()
parser.add_argument("--requests", type=int, default=48, help="number of requests")
parser.add_argument("--rate", type=float, default=4.0, help="average arrivals per second")
parser.add_argument("--max-batch", type=int, default=16, help="max requests in a batch")
parser.add_argument("--blocks", type=int, default=256, help="KV cache blocks (16 tokens each)")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()


def make_workload(seed):
    """Same random traffic for every mode: arrival offset, prompt tokens, output length."""
    rng = random.Random(seed)
    t, work = 0.0, []
    for _ in range(args.requests):
        t += rng.expovariate(args.rate)                         # random gap between arrivals
        prompt = [rng.randrange(50257) for _ in range(rng.randint(16, 128))]
        work.append((t, prompt, rng.randint(16, 160)))          # very mixed output lengths
    return work


def pct(values, p):
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def run(label, mode, max_batch, model, work):
    cache = PagedKVCache(model.n_layer, model.n_head, model.head_dim, num_blocks=args.blocks)
    engine = Engine(model, cache, max_batch=max_batch, mode=mode)
    t0 = time.perf_counter()
    reqs = [Request(i, prompt, n, arrival_time=t0 + offset) for i, (offset, prompt, n) in enumerate(work)]

    nxt = 0
    while nxt < len(reqs) or engine.has_work():
        now = time.perf_counter()
        while nxt < len(reqs) and reqs[nxt].arrival_time <= now:   # deliver arrived requests
            engine.add_request(reqs[nxt])
            nxt += 1
        if engine.has_work():
            engine.step()
        else:
            time.sleep(reqs[nxt].arrival_time - now)              # idle until the next arrival
    elapsed = time.perf_counter() - t0

    ttft = [r.first_token_time - r.arrival_time for r in reqs]
    tpot = [(r.finish_time - r.first_token_time) / (r.num_generated - 1) for r in reqs]
    e2e = [r.finish_time - r.arrival_time for r in reqs]
    tokens = sum(r.num_generated for r in reqs)
    result = {
        "mode": label,
        "throughput_tok_s": tokens / elapsed,
        "ttft_p50_s": pct(ttft, 50), "ttft_p99_s": pct(ttft, 99),
        "tpot_p50_ms": pct(tpot, 50) * 1000, "tpot_p99_ms": pct(tpot, 99) * 1000,
        "e2e_p50_s": pct(e2e, 50), "e2e_p99_s": pct(e2e, 99),
        "avg_batch": sum(engine.batch_sizes) / len(engine.batch_sizes),
        "preemptions": sum(r.num_preemptions for r in reqs),
        "total_time_s": elapsed, "tokens": tokens,
    }
    print(f"{label:14s} | {result['throughput_tok_s']:6.0f} tok/s | "
          f"TTFT p50 {result['ttft_p50_s']:5.2f}s p99 {result['ttft_p99_s']:5.2f}s | "
          f"TPOT p50 {result['tpot_p50_ms']:5.1f}ms p99 {result['tpot_p99_ms']:5.1f}ms | "
          f"avg batch {result['avg_batch']:4.1f} | preemptions {result['preemptions']}")
    return result


def make_chart(results):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: skipping chart. pip install matplotlib)")
        return
    names = [r["mode"] for r in results]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    panels = [("Throughput (tokens/s), higher is better", [r["throughput_tok_s"] for r in results], None),
              ("Time to first token (s), lower is better",
               [r["ttft_p50_s"] for r in results], [r["ttft_p99_s"] for r in results]),
              ("Time per output token (ms), lower is better",
               [r["tpot_p50_ms"] for r in results], [r["tpot_p99_ms"] for r in results])]
    for ax, (title, p50, p99) in zip(axes, panels):
        x = range(len(names))
        if p99 is None:
            ax.bar(x, p50, color="#3B6FB6")
        else:
            ax.bar([i - 0.2 for i in x], p50, width=0.4, label="p50", color="#3B6FB6")
            ax.bar([i + 0.2 for i in x], p99, width=0.4, label="p99", color="#E07B39")
            ax.legend(frameon=False)
        ax.set_xticks(list(x))
        ax.set_xticklabels(names)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"nanoserve: GPT-2, {args.requests} requests at ~{args.rate}/s, max batch {args.max_batch}")
    fig.tight_layout()
    fig.savefig("benchmark_results.png", dpi=150)
    print("Chart saved to benchmark_results.png")


if __name__ == "__main__":
    model = BatchedGPT2(AutoModelForCausalLM.from_pretrained("gpt2").eval())
    work = make_workload(args.seed)
    print(f"{args.requests} requests, ~{args.rate}/s, prompts 16-128 tokens, outputs 16-160 tokens\n")
    warm = Engine(model, PagedKVCache(model.n_layer, model.n_head, model.head_dim, num_blocks=16))
    warm.add_request(Request(0, [464, 2068], 4))
    warm.run_until_done()                                          # warm-up run, thrown away

    results = [run("one-at-a-time", "continuous", 1, model, work),
               run("static", "static", args.max_batch, model, work),
               run("continuous", "continuous", args.max_batch, model, work)]
    with open("benchmark_results.json", "w") as f:
        json.dump({"settings": vars(args), "results": results}, f, indent=2)
    print("\nNumbers saved to benchmark_results.json")
    make_chart(results)
