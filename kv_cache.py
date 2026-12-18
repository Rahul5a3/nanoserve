"""
nanoserve / kv_cache.py
A paged KV cache: one big pool of fixed-size blocks shared by every request.
"""
import torch


class BlockAllocator:
    """Hands out block ids from a shared free pool (same idea as Lesson 5)."""
    def __init__(self, num_blocks):
        self.free = list(range(num_blocks))

    def num_free(self):
        return len(self.free)

    def alloc(self):
        if not self.free:
            raise RuntimeError("Out of KV cache blocks")
        return self.free.pop()

    def release(self, blocks):
        self.free.extend(blocks)


class Sequence:
    """One request: its tokens, how many are already cached, and its block table."""
    def __init__(self, seq_id, prompt_ids):
        self.seq_id = seq_id
        self.token_ids = list(prompt_ids)   # prompt + everything generated so far
        self.num_cached = 0                 # tokens whose K and V are already in the cache
        self.block_table = []               # physical block ids, in order


class PagedKVCache:
    def __init__(self, n_layer, n_head, head_dim, num_blocks, block_size=16):
        self.block_size = block_size
        self.num_blocks = num_blocks
        # The whole pool, allocated once up front, like vLLM does on startup.
        # Shape: (layers, blocks, tokens per block, heads, head_dim)
        shape = (n_layer, num_blocks, block_size, n_head, head_dim)
        self.k = torch.zeros(shape)
        self.v = torch.zeros(shape)
        self.allocator = BlockAllocator(num_blocks)

    def ensure_capacity(self, seq, total_len):
        """Give the sequence a new block only when its current blocks are full."""
        while len(seq.block_table) * self.block_size < total_len:
            seq.block_table.append(self.allocator.alloc())

    def free(self, seq):
        """Request finished: its blocks go straight back to the pool."""
        self.allocator.release(seq.block_table)
        seq.block_table = []

    def write(self, layer, seq, positions, k, v):
        """Store K and V for these token positions. k, v: (n_tokens, heads, head_dim)"""
        blocks = torch.tensor([seq.block_table[p // self.block_size] for p in positions])
        slots = torch.tensor([p % self.block_size for p in positions])
        self.k[layer, blocks, slots] = k
        self.v[layer, blocks, slots] = v

    def read(self, layer, seq, length):
        """Gather this sequence's K and V by following its block table."""
        table = torch.tensor(seq.block_table)
        k = self.k[layer, table].flatten(0, 1)[:length]   # (length, heads, head_dim)
        v = self.v[layer, table].flatten(0, 1)[:length]
        return k, v
