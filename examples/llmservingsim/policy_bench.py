"""Eviction-policy benchmark on upstream LLMServingSim (document-QA workload, DFlash rounds).

    python3 examples/llmservingsim/policy_bench.py run --policies upstream,lru,slru \
        --seeds 1,2,3 --cap 640 --host none --out results/llmservingsim/policies/dev.jsonl

Each run feeds policies.py + probe.py to the upstream container on stdin. One JSON
row per (policy, seed, configuration) is appended to --out.

Workload: D documents with Zipf popularity, Poisson arrivals. A request is a
document prefix, a 32-token question and 48-96 output tokens, so the document
blocks are shared and the question and output blocks are private to the request.
Stand-in timing (Llama-3.1-8B on RTXPRO6000); DFlash committed lengths are sampled.
"""
import argparse
import concurrent.futures as cf
import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UP = Path(os.environ.get("LLMSERVINGSIM", Path.home() / "code" / "LLMServingSim"))
BLOCK = 16
QUESTION = 32
DRAFT_KV = 20480                                    # bytes per token, qwen3-8b-dflash-b16
BLOCK_BYTES = 2 * 32 * 8 * 128 * BLOCK * 2 + DRAFT_KV * BLOCK   # target + drafter KV per block
WEIGHT_BYTES = 16_060_522_496
DOC_TOKENS = (1024, 2048, 2048, 3072)
LINKS = {"none": None, "nvlink": 341, "pcie": 13.5}   # measured GB/s: GH200 NVLink-C2C, L40S PCIe


def workload(seed, docs=24, n=300, alpha=0.9, rate=4.0, shift=False):
    rng = random.Random(seed)
    sizes = [DOC_TOKENS[i % len(DOC_TOKENS)] for i in range(docs)]
    rng.shuffle(sizes)
    weights = [1 / (r + 1) ** alpha for r in range(docs)]
    order = list(range(docs))
    rng.shuffle(order)                               # rank -> document
    rows, accept, t = [], {}, 0.0
    for i in range(n):
        t += rng.expovariate(rate)
        ranks = order if not (shift and i >= n // 2) else order[docs // 2:] + order[:docs // 2]
        d = ranks[rng.choices(range(docs), weights)[0]]
        out = rng.choice((48, 64, 96))
        doc_ids = list(range((d + 1) * 100_000, (d + 1) * 100_000 + sizes[d]))
        base = 10_000_000 + i * 1000
        rows.append({
            "input_toks": sizes[d] + QUESTION, "output_toks": out,
            "arrival_time_ns": int(t * 1e9),
            "input_tok_ids": doc_ids + list(range(base, base + QUESTION)),
            "output_tok_ids": list(range(base + 500, base + 500 + out)),
            "doc": d,
        })
        # committed tokens per verifier round: 1 + accepted drafts, per-token acceptance 0.85
        left, rounds = out - 1, []
        while left > 0:
            c = 1
            while c < 16 and rng.random() < 0.85:
                c += 1
            c = min(c, left)
            rounds.append(c)
            left -= c
        accept[str(i)] = rounds
    return rows, accept


def write_inputs(seed, cap, link, host_gb, **kw):
    work = UP / "workloads" / "kvplace"
    work.mkdir(parents=True, exist_ok=True)
    tag = (f"s{seed}_d{kw.get('docs', 24)}_n{kw.get('n', 300)}_a{kw.get('alpha', 0.9)}"
           f"_r{kw.get('rate', 4.0)}" + ("_shift" if kw.get("shift") else ""))
    rows, accept = workload(seed, **kw)
    def put(path, text):                          # atomic: runs in parallel share these files
        if not path.exists():
            tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{id(text)}.tmp")
            tmp.write_text(text)
            os.replace(tmp, path)

    put(work / f"pol_{tag}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    put(work / f"pol_{tag}.json", json.dumps(
        {"acceptance_lengths": accept, "draft_ms": {"1": 8, "2": 10},
         "draft_kv_bytes_per_token": DRAFT_KV}))
    mem_gib = (WEIGHT_BYTES + cap * BLOCK_BYTES + BLOCK_BYTES // 2) / 2**30
    cluster = {
        "num_nodes": 1, "link_bw": 16, "link_latency": 20000,
        "nodes": [{
            "num_instances": 1,
            "cpu_mem": {"mem_size": host_gb, "mem_bw": LINKS[link] or 256, "mem_latency": 0},
            "instances": [{
                "model_name": "meta-llama/Llama-3.1-8B", "hardware": "RTXPRO6000",
                "npu_mem": {"mem_size": mem_gib, "mem_bw": 1597, "mem_latency": 0, "mem_util": 1.0},
                "num_npus": 1, "tp_size": 1, "pd_type": None,
            }],
        }],
    }
    cname = f"kvpol_{cap}_{link}_{host_gb}.json"
    put(UP / "configs" / "cluster" / cname, json.dumps(cluster))
    return tag, cname, len(rows)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(math.ceil(p / 100 * len(xs))) - 1)]


def one(policy, seed, cap, link, host_gb, kw, recall_cost=None):
    tag, cname, n = write_inputs(seed, cap, link, host_gb, **kw)
    rid = f"{policy}_{tag}_{cap}_{link}_{host_gb}" + (f"_rc{recall_cost}" if recall_cost else "")
    rid += os.environ.get("KVPOL_TAG", "")           # keeps concurrent checkouts from sharing output files
    out = f"outputs/kvplace/pol/{rid}"
    env = ["-e", f"KVPOL_POLICY={policy}", "-e", f"KVPOL_OUT={out}.stats.json",
           "-e", f"KVPROBE_OUT={out}.jsonl", "-e", f"KVPROBE_DFLASH=workloads/kvplace/pol_{tag}.json"]
    if recall_cost:
        env += ["-e", f"KVPOL_RECALL_COST={recall_cost}"]
    args = ["--cluster-config", f"configs/cluster/{cname}", "--block-size", "16",
            "--dataset", f"workloads/kvplace/pol_{tag}.jsonl", "--output", f"{out}.csv",
            "--num-reqs", str(n), "--num-speculative-tokens", "15",
            "--spec-acceptance-rate", "0.2",          # required by upstream; probe.py replaces the draw
            "--run-id", rid]
    if link != "none":
        args += ["--prefix-storage", "CPU"]
    script = (HERE / "policies.py").read_text() + "\n" + (HERE / "probe.py").read_text()
    p = subprocess.run(["docker", "--context", "orbstack", "exec", "-i", *env, "servingsim_docker",
                        "timeout", "1500", "python", "-", *args],
                       input=script, capture_output=True, text=True, cwd=UP)
    base = UP / out
    row = dict(policy=policy, seed=seed, cap=cap, link=link, host_gb=host_gb, **kw,
               recall_cost=recall_cost, exit=p.returncode)
    if p.returncode != 0:
        row["error"] = (p.stderr or p.stdout)[-400:]
        return row
    reqs = list(csv.DictReader(open(f"{base}.csv")))
    ttft = [int(r["TTFT"]) / 1e6 for r in reqs]
    lat = [int(r["latency"]) / 1e6 for r in reqs]
    queue = [int(r["queuing_delay"]) / 1e6 for r in reqs]
    stats = json.load(open(f"{base}.stats.json"))
    events = [json.loads(line) for line in open(f"{base}.jsonl")]
    row.update(
        finished=len(reqs), ttft_mean=statistics.fmean(ttft), ttft_p50=pct(ttft, 50),
        ttft_p95=pct(ttft, 95), latency_mean=statistics.fmean(lat), latency_p95=pct(lat, 95),
        queue_mean=statistics.fmean(queue),
        makespan_ms=max(int(r["end_time"]) for r in reqs) / 1e6,
        preemptions=sum(e["event"] == "preempt" for e in events),
        deferrals=sum(e["event"] == "admission_deferred" for e in events),
        kv_load_bytes=sum(e.get("kv_load_bytes") or 0 for e in events if e["event"] == "batch"),
        pool_blocks=next(e["pool_blocks"] for e in events if e["event"] == "allocate"),
        **{k: v for k, v in stats.items() if k != "policy"})
    row["gpu_hit"] = row["gpu_hit_tokens"] / row["prompt_tokens"]
    row["host_hit"] = row["host_hit_tokens"] / row["prompt_tokens"]
    os.remove(f"{base}.jsonl")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "metric"])
    ap.add_argument("--policies", required=True)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--cap", default="640")
    ap.add_argument("--host", default="none", help="comma list of none,nvlink,pcie")
    ap.add_argument("--host-gb", default="512")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--docs", type=int, default=24)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--rate", type=float, default=4.0)
    ap.add_argument("--shift", action="store_true")
    ap.add_argument("--recall-cost", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "metric":
        a.out = a.out or os.devnull
    kw = dict(docs=a.docs, n=a.n, alpha=a.alpha, rate=a.rate, shift=a.shift)
    jobs = [(p, int(s), int(c), link, float(h), kw, a.recall_cost)
            for c in a.cap.split(",") for link in a.host.split(",") for h in a.host_gb.split(",")
            for s in a.seeds.split(",") for p in a.policies.split(",")]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    bad, rows = 0, []
    with cf.ThreadPoolExecutor(a.jobs) as ex, open(a.out, "a") as f:
        for row in ex.map(lambda j: one(*j), jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            bad += row["exit"] != 0
            rows.append(row)
            if a.cmd == "metric":
                continue
            print(row["policy"], row["seed"], row["cap"], row["link"],
                  "ERR " + row.get("error", "")[-200:] if row["exit"] else
                  f"ttft {row['ttft_mean']:.1f} p95 {row['ttft_p95']:.1f} lat {row['latency_mean']:.1f} "
                  f"hit {row['gpu_hit']:.3f}+{row['host_hit']:.3f} preempt {row['preemptions']}",
                  flush=True)
    if a.cmd == "metric":
        # one number: mean TTFT (ms) over all runs; "nan" if any run failed or dropped requests
        ok = not bad and all(r["finished"] == a.n for r in rows)
        print(f"{statistics.fmean(r['ttft_mean'] for r in rows):.3f}" if ok else "nan")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
