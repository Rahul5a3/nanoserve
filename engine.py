"""
nanoserve / engine.py  (Step 3)
The scheduler: continuous batching (or static batching, for comparison)
on top of the paged KV cache, with preemption when memory runs out.
"""
import time
from collections import deque
from kv_cache import Sequence


class Request:
    def __init__(self, req_id, prompt_ids, max_new_tokens, arrival_time=0.0):
        self.req_id = req_id
        self.seq = Sequence(req_id, prompt_ids)
        self.prompt_len = len(prompt_ids)
        self.max_new_tokens = max_new_tokens
        self.arrival_time = arrival_time
        self.first_token_time = None
        self.finish_time = None
        self.num_preemptions = 0

    @property
    def num_generated(self):
        return len(self.seq.token_ids) - self.prompt_len

    @property
    def done(self):
        return self.num_generated >= self.max_new_tokens

    @property
    def output_ids(self):
        return self.seq.token_ids[self.prompt_len:]


class Engine:
    """
    Every call to step():
      1. ADMIT  waiting requests while there is a free batch slot and enough free blocks
                (static mode: only when the previous batch has completely finished)
      2. ROOM   make sure every running request has a slot for its next token;
                if the pool is full, PREEMPT the newest request (free its blocks,
                put it back at the front of the queue, recompute it later)
      3. RUN    one forward pass for all running requests: prefill for new ones,
                decode for the rest
      4. FINISH requests that reached their length limit and free their blocks
    """

    def __init__(self, model, cache, max_batch=16, mode="continuous"):
        assert mode in ("continuous", "static")
        self.model, self.cache = model, cache
        self.max_batch, self.mode = max_batch, mode
        self.waiting = deque()
        self.running = []
        self.finished = []
        self.batch_sizes = []           # one entry per step, for stats

    def add_request(self, req):
        worst_case = self._blocks_for(req.prompt_len + req.max_new_tokens)
        assert worst_case <= self.cache.num_blocks, "Request can never fit in the KV cache pool"
        self.waiting.append(req)

    def has_work(self):
        return bool(self.waiting or self.running)

    def _blocks_for(self, n_tokens):
        return -(-n_tokens // self.cache.block_size)        # ceiling division

    def _admit(self):
        if self.mode == "static" and self.running:
            return
        while self.waiting and len(self.running) < self.max_batch:
            req = self.waiting[0]
            need = self._blocks_for(len(req.seq.token_ids) + 1)
            spare = len(self.running)                       # keep 1 block per running request for growth
            if need + spare > self.cache.allocator.num_free():
                break
            self.running.append(self.waiting.popleft())

    def _make_room(self):
        i = 0
        while i < len(self.running):
            req = self.running[i]
            try:
                self.cache.ensure_capacity(req.seq, len(req.seq.token_ids))
                i += 1
            except RuntimeError:                            # out of blocks
                victim = self.running.pop()                 # newest request
                self.cache.free(victim.seq)
                victim.seq.num_cached = 0                   # its K and V are gone: recompute later
                victim.num_preemptions += 1
                self.waiting.appendleft(victim)

    def step(self):
        self._admit()
        self._make_room()
        if not self.running:
            return
        next_tokens = self.model.forward_batch([r.seq for r in self.running], self.cache)
        now = time.perf_counter()
        self.batch_sizes.append(len(self.running))
        still_running = []
        for req, tok in zip(self.running, next_tokens):
            req.seq.token_ids.append(tok)
            if req.first_token_time is None:
                req.first_token_time = now
            if req.done:
                req.finish_time = now
                self.cache.free(req.seq)
                self.finished.append(req)
            else:
                still_running.append(req)
        self.running = still_running

    def run_until_done(self):
        while self.has_work():
            self.step()
