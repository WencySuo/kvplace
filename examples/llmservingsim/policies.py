"""GPU-tier eviction policies for upstream LLMServingSim, as a runtime override.

Prepended to probe.py and fed to the upstream container on stdin:

    cat policies.py probe.py | KVPOL_POLICY=slru KVPOL_OUT=x.json python - <serving args>

Upstream evicts as a side effect of BlockPool.get_new_blocks popping the head of
the free list (least recently freed first). Here the victim among the free,
still-indexed blocks is chosen by a key function instead; empty blocks are
always taken first. Only the GPU (NPU) pool is changed. A policy can only pick
among blocks no request holds, so it cannot change who is preempted.

Each policy is a function (block, meta, ctx) -> sortable key; the lowest key is
evicted first.
"""
import bisect
import json
import os
import sys

sys.path.insert(0, os.getcwd())

from serving.core import block_pool as _bp                  # noqa: E402
from serving.core import kv_cache_manager as _kvm           # noqa: E402
from serving.core import scheduler as _sched                # noqa: E402

POLICY = os.environ.get("KVPOL_POLICY", "upstream")
POL_OUT = os.environ.get("KVPOL_OUT")
if POL_OUT:
    POL_OUT = os.path.abspath(POL_OUT)       # upstream changes directory during the run
RECALL_COST = float(os.environ.get("KVPOL_RECALL_COST", "0.05"))   # recall / recompute cost per block
BLOCK = 16


class Meta:
    __slots__ = ("depth", "root", "coarse_key", "hits", "last", "h", "parent")

    def __init__(self, depth, root, coarse_key, now):
        self.depth, self.root, self.coarse_key = depth, root, coarse_key
        self.hits = 0          # later requests that reused this block
        self.last = now        # last time a request took or released it
        self.h = 0.0           # GreedyDual priority
        self.parent = None     # hash of the previous block in the chain


class Doc:
    __slots__ = ("freq", "last", "gap", "shared_depth", "dfreq", "dn")

    def __init__(self):
        self.freq = 0
        self.last = None
        self.gap = None        # EWMA of inter-arrival time, ns
        self.dfreq = 0.0       # request count decayed with a half-life of HALF_LIFE requests
        self.dn = 0
        self.shared_depth = -1  # deepest block index reused by a second request


class Ctx:
    now = 0
    meta = {}                  # block_hash -> Meta
    docs = {}                  # root hash -> Doc
    clock = 0.0                # GreedyDual inflation value
    manager = None
    mean_gap = None
    future = None              # block_hash -> sorted arrival times (oracle only)
    stats = dict(evicted_cached=0, evicted_reused=0, orphaned=0, allocations=0,
                 requests=0, prompt_tokens=0, gpu_hit_tokens=0, host_hit_tokens=0,
                 readmissions=0, readmit_recomputed_tokens=0)
    seen = set()


ctx = Ctx()


def host_backed(m):
    mgr = ctx.manager
    if mgr is None or not mgr.lower_pools or m.coarse_key is None:
        return False
    return mgr.lower_pools[0].get_cached_block(m.coarse_key) is not None


HALF_LIFE = 300.0


def decayed(d):
    return d.dfreq * 0.5 ** ((ctx.stats["requests"] - d.dn) / HALF_LIFE)


def doc_of(m):
    return ctx.docs.get(m.root) or Doc()


def gd_cost(m):
    return RECALL_COST if host_backed(m) else 1.0


def gd_touch(m):
    m.h = ctx.clock + max(doc_of(m).freq, 1) * gd_cost(m)


def is_private(m):
    """Past the deepest block a second request ever reused, in a document seen twice."""
    d = doc_of(m)
    return d.freq >= 2 and m.depth > d.shared_depth


def predicted_next(m):
    d = doc_of(m)
    gap = d.gap if d.gap is not None else (ctx.mean_gap or 0) * 4
    return (d.last or 0) + gap


def next_use(block_hash):
    times = ctx.future.get(block_hash, ())
    i = bisect.bisect_right(times, ctx.now)
    return times[i] if i < len(times) else float("inf")


# ---- policies: lowest key is evicted first; idx is the upstream free-list position ----
def k_lru(b, m, idx):
    return (idx,)


def k_mru(b, m, idx):
    return (-idx,)


def k_lfu(b, m, idx):
    return (doc_of(m).freq, -m.depth, idx)


def k_slru(b, m, idx):
    # Two segments: blocks never reused by a later request go first, in LRU order.
    return (m.hits > 0, idx)


def k_private_first(b, m, idx):
    # Evict blocks past the document's observed shared depth before anything shared.
    return (not is_private(m), idx)


def k_gdsf(b, m, idx):
    # GreedyDual-Size-Frequency over equal-size blocks: priority = clock + freq x cost.
    return (m.h, -m.depth, idx)


def k_gdsf_private(b, m, idx):
    return (not is_private(m), m.h, -m.depth, idx)


def k_next_use(b, m, idx):
    # Farthest predicted next use first (document EWMA inter-arrival), private suffix before that.
    return (not is_private(m), -predicted_next(m), -m.depth, idx)


def k_host_first(b, m, idx):
    # Blocks with a host copy are cheap to lose: evict those before blocks that would be recomputed.
    return (not is_private(m), not host_backed(m), idx)


def c_rec(m):
    # Relative cost to recompute one block at this depth: fixed part plus an attention part
    # that grows with context length (Pensieve's Cost(s, l); the slope is an assumed shape).
    return 1.0 + m.depth * BLOCK / 2048


def idle(m):
    return max(ctx.now - (doc_of(m).last or 0), 1)


def k_cost_idle(b, m, idx):
    # Pensieve / RandomCompute: retention value = recompute cost / idle time, lowest first.
    # Tail-restricted: documents are ranked by the value of their deepest block, then tail first.
    return (1.0 / idle(m), -m.depth, idx)


def k_cost_idle_hole(b, m, idx):
    # Same score per block with no tail restriction, as in gap-tolerant systems. Cheap shallow
    # blocks go first; under chained hashing everything behind them becomes unreachable.
    return (c_rec(m) / idle(m), idx)


def k_reuse_prob(b, m, idx):
    # KVCache-in-the-wild: (fitted reuse probability at the current idle time, -offset).
    d = doc_of(m)
    theta = d.gap if d.gap is not None else (ctx.mean_gap or 1) * 4
    return (round(2.718281828 ** (-idle(m) / theta), 3), -m.depth, idx)


HOLE_POLICIES = {"cost_idle_hole"}


def k_oracle(b, m, idx):
    # Belady: farthest actual next use first; never-used-again blocks sort first.
    return (-next_use(b.block_hash), -m.depth, idx)


def k_candidate(b, m, idx):
    # The policy the autoresearch loop iterates on.
    # 1: blocks no later request has reused are evicted before reused ones, each group in LRU order.
    # 2: within the reused group, evict from the least frequently requested document, tail first.
    # 3: among never-reused blocks, a known private suffix (past the document's shared depth)
    #    goes before the blocks of a document seen only once.
    # 4: "reused" is judged by document history, not only per-block hits: Meta is dropped on
    #    eviction, so recomputed blocks of a document seen before count as known unless they
    #    lie past its observed shared depth. A document with no observed shared depth yet
    #    (re-requested after full eviction) is not treated as private.
    d = doc_of(m)
    private = d.freq >= 2 and d.shared_depth >= 0 and m.depth > d.shared_depth
    known = m.hits > 0 or (d.freq >= 2 and not private)
    # 5: the known group is ordered by a request count decayed over 300 requests.
    return (known, not private, decayed(d) if known else 0, -m.depth if known else 0, idx)


POLICIES = {k[2:]: v for k, v in list(globals().items()) if k.startswith("k_")}

# ---- bookkeeping hooks ----
_Pool = _bp.BlockPool
_cache_full = _Pool.cache_full_blocks
_touch = _Pool.touch
_free = _Pool.free_blocks
_get_new = _Pool.get_new_blocks
_is_gpu = lambda pool: pool.tier == _bp.Device.NPU          # noqa: E731


def cache_full_blocks(self, block_hashes, blocks, num_cached_blocks, num_full_blocks):
    _cache_full(self, block_hashes, blocks, num_cached_blocks, num_full_blocks)
    if not (_is_gpu(self) and self.enable_caching):
        return
    factor = 256 // BLOCK
    for i in range(num_cached_blocks, num_full_blocks):
        h = blocks[i].block_hash
        if h is None or h in ctx.meta:
            continue
        ci = factor * (i // factor) + factor - 1
        m = Meta(i, block_hashes[0], block_hashes[ci] if ci < len(block_hashes) else None, ctx.now)
        m.parent = block_hashes[i - 1] if i else None
        ctx.meta[h] = m
        gd_touch(m)


def touch(self, blocks):
    _touch(self, blocks)
    if not _is_gpu(self):
        return
    for b in blocks:
        m = ctx.meta.get(b.block_hash)
        if m is None:
            continue
        m.hits += 1
        m.last = ctx.now
        d = ctx.docs.get(m.root)
        if d is not None and m.depth > d.shared_depth:
            d.shared_depth = m.depth
        gd_touch(m)


def free_blocks(self, ordered_blocks):
    blocks = list(ordered_blocks)
    _free(self, blocks)
    if _is_gpu(self):
        for b in blocks:
            m = ctx.meta.get(b.block_hash)
            if m is not None:
                m.last = ctx.now


def get_new_blocks(self, num_blocks):
    if not _is_gpu(self) or POLICY == "upstream":
        if _is_gpu(self):
            _count_default(self, num_blocks)
        return _get_new(self, num_blocks)
    if num_blocks > self.get_num_free_blocks():
        return _get_new(self, num_blocks)        # raises upstream's error
    free = self.free_block_queue.get_all_free_blocks()
    empty, cached = [], []
    for idx, b in enumerate(free):
        m = ctx.meta.get(b.block_hash) if b.block_hash is not None else None
        if m is None or self.cached_block_hash_to_block.get(b.block_hash) is not b:
            empty.append(b)
        elif (POLICY in HOLE_POLICIES and m.parent is not None
              and m.parent not in self.cached_block_hash_to_block):
            ctx.stats["orphaned"] += 1          # unreachable: its chain was cut above it
            ctx.meta.pop(b.block_hash, None)
            empty.append(b)
        else:
            cached.append((POLICIES[POLICY](b, m, idx), b, m))
    chosen = empty[:num_blocks]
    if len(chosen) < num_blocks:
        cached.sort(key=lambda t: t[0])
        for key, b, m in cached[:num_blocks - len(chosen)]:
            _record_eviction(b, m)
            if POLICY.startswith("gdsf"):
                ctx.clock = max(ctx.clock, m.h)
            chosen.append(b)
    for b in chosen:
        self.free_block_queue.remove(b)
        if self.enable_caching:
            self._maybe_evict_cached_block(b)
        if b.ref_cnt != 0:
            raise RuntimeError(f"policy chose pinned block {b.block_id}")
        b.ref_cnt += 1
    ctx.stats["allocations"] += num_blocks
    return chosen


def _record_eviction(b, m):
    ctx.stats["evicted_cached"] += 1
    ctx.stats["evicted_reused"] += m.hits > 0
    ctx.meta.pop(b.block_hash, None)


def _count_default(pool, n):
    cur = pool.free_block_queue.fake_head.next_free_block
    for _ in range(min(n, pool.get_num_free_blocks())):
        m = ctx.meta.get(cur.block_hash) if cur.block_hash is not None else None
        if m is not None and pool.cached_block_hash_to_block.get(cur.block_hash) is cur:
            _record_eviction(cur, m)
        cur = cur.next_free_block
    ctx.stats["allocations"] += n


_Pool.cache_full_blocks = cache_full_blocks
_Pool.touch = touch
_Pool.free_blocks = free_blocks
_Pool.get_new_blocks = get_new_blocks

# ---- request-level signals: document frequency, inter-arrival, hit accounting ----
_Mgr = _kvm.TieredKVCacheManager
_mgr_init = _Mgr.__init__
_mgr_alloc = _Mgr.allocate_slots


def mgr_init(self, *a, **kw):
    _mgr_init(self, *a, **kw)
    ctx.manager = self


def mgr_allocate_slots(self, req, num_new_tokens, new_computed_blocks=None,
                       num_new_computed_tokens=0, num_lower_tier_tokens=0):
    admitting = req.id not in self.num_cached_block
    first = req.id not in ctx.seen
    if admitting and first:
        hashes = _kvm.request_block_hashes(req, self.block_size)
        if hashes:
            d = ctx.docs.setdefault(hashes[0], Doc())
            if d.last is not None:
                gap = ctx.now - d.last
                d.gap = gap if d.gap is None else 0.5 * d.gap + 0.5 * gap
            if ctx.stats["requests"]:
                ctx.mean_gap = ctx.now / ctx.stats["requests"]
            d.freq += 1
            n = ctx.stats["requests"]
            d.dfreq = d.dfreq * 0.5 ** ((n - d.dn) / HALF_LIFE) + 1.0
            d.dn = n
            d.last = ctx.now
    result = _mgr_alloc(self, req, num_new_tokens, new_computed_blocks,
                        num_new_computed_tokens, num_lower_tier_tokens)
    if result is not None and admitting:
        if first:
            ctx.seen.add(req.id)
            ctx.stats["requests"] += 1
            ctx.stats["prompt_tokens"] += req.num_tokens_reached
            ctx.stats["gpu_hit_tokens"] += num_new_computed_tokens
            ctx.stats["host_hit_tokens"] += num_lower_tier_tokens
        else:
            ctx.stats["readmissions"] += 1
            ctx.stats["readmit_recomputed_tokens"] += max(
                0, req.num_tokens_reached - num_new_computed_tokens - num_lower_tier_tokens)
    return result


_Mgr.__init__ = mgr_init
_Mgr.allocate_slots = mgr_allocate_slots

_Sched = _sched.Scheduler
_sched_schedule = _Sched.schedule


def sched_schedule(self, current, *a, **kw):
    ctx.now = current
    return _sched_schedule(self, current, *a, **kw)


_Sched.schedule = sched_schedule

if POLICY == "oracle":
    path = sys.argv[sys.argv.index("--dataset") + 1]
    ctx.future = {}
    for line in open(path):
        row = json.loads(line)
        toks, parent = row["input_tok_ids"], _bp.NONE_HASH
        for s in range(0, len(toks) - BLOCK + 1, BLOCK):
            parent = hash((parent, tuple(toks[s:s + BLOCK])))
            ctx.future.setdefault(parent, []).append(row["arrival_time_ns"])
    for v in ctx.future.values():
        v.sort()

if POLICY != "upstream" and POLICY not in POLICIES:
    raise SystemExit(f"unknown KVPOL_POLICY {POLICY}; have {sorted(POLICIES)}")


def _dump():
    if POL_OUT:
        os.makedirs(os.path.dirname(POL_OUT) or ".", exist_ok=True)
        with open(POL_OUT, "w") as f:
            json.dump({"policy": POLICY, **ctx.stats}, f)


# Dump when the serving module returns (probe.py calls runpy.run_module last).
import runpy as _runpy                                       # noqa: E402

_run_module = _runpy.run_module


def run_module(*a, **kw):
    try:
        return _run_module(*a, **kw)
    finally:
        _dump()


_runpy.run_module = run_module
