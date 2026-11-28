"""Write the shared-prefix probe inputs into an upstream LLMServingSim checkout.

    python3 examples/llmservingsim/make_inputs.py /path/to/LLMServingSim

Two requests ask different questions about one 2048-token document, so their
token IDs agree through 128 complete 16-token blocks. A third request on a
second document is written to a separate three-request trace.

The stand-in model is upstream's bundled meta-llama/Llama-3.1-8B on RTXPRO6000:
upstream ships no Qwen3-8B catalog entry and no GH200 profile. One 16-token
block is 2 MiB for that model, so caps below are in blocks of that size.
"""
import json
import sys
from pathlib import Path

BLOCK = 16
PREFIX = 2048          # 128 full blocks shared by a1 and a2
QUESTION = 32          # 2 private blocks
OUTPUT = 64            # 4 more blocks while decoding
BLOCK_BYTES = 2 * 32 * 8 * 128 * BLOCK * 2      # Llama-3.1-8B, bf16 -> 2 MiB
# Llama-3.1-8B bf16 weight as upstream's MemoryModel.get_weight() computes it:
# 8,030,261,248 parameters x 2 bytes. The probe prints the value upstream used.
WEIGHT_BYTES = 16_060_522_496


# Committed tokens per post-prefill round (the first output token comes from prefill).
# draft_ms is an assumed batch-level block-draft time, as in examples/dflash_server.json.
DFLASH = {
    "output_limit": {"0": 24, "1": 10},
    "acceptance_lengths": {"0": [5, 1, 16, 1], "1": [3, 3, 3]},
    "draft_ms": {"1": 8, "2": 10},
    # kvdiag.shapes: qwen3-8b-dflash-b16, 5 layers x 2 x 8 heads x 128 x 2 bytes
    "draft_kv_bytes_per_token": 20480,
}


def request(doc, question, arrival_ms, OUTPUT=OUTPUT):
    doc_ids = list(range(doc * 100_000, doc * 100_000 + PREFIX))
    q_ids = list(range(question * 1_000_000, question * 1_000_000 + QUESTION))
    out_ids = list(range(question * 1_000_000 + 500_000, question * 1_000_000 + 500_000 + OUTPUT))
    return {
        "input_toks": PREFIX + QUESTION,
        "output_toks": OUTPUT,
        "arrival_time_ns": int(arrival_ms * 1e6),
        "input_tok_ids": doc_ids + q_ids,
        "output_tok_ids": out_ids,
    }


def cluster(kv_blocks):
    # mem_util 1.0 and a mem_size that leaves exactly kv_blocks blocks after weights.
    mem_gib = (WEIGHT_BYTES + kv_blocks * BLOCK_BYTES + BLOCK_BYTES // 2) / 2**30
    return {
        "num_nodes": 1, "link_bw": 16, "link_latency": 20000,
        "nodes": [{
            "num_instances": 1,
            "cpu_mem": {"mem_size": 512, "mem_bw": 256, "mem_latency": 0},
            "instances": [{
                "model_name": "meta-llama/Llama-3.1-8B", "hardware": "RTXPRO6000",
                "npu_mem": {"mem_size": mem_gib, "mem_bw": 1597, "mem_latency": 0, "mem_util": 1.0},
                "num_npus": 1, "tp_size": 1, "pd_type": None,
            }],
        }],
    }


def main():
    root = Path(sys.argv[1])
    work = root / "workloads" / "kvplace"
    work.mkdir(parents=True, exist_ok=True)
    two = [request(1, 1, 0), request(1, 2, 300)]
    three = two + [request(2, 3, 600)]
    # DFlash accounting check: a full-width round, a full rejection, full acceptance
    # and a shortened final round (a1), plus a short request (a2). See DFLASH below.
    dflash = [request(1, 1, 0, 24), request(1, 2, 1, 10)]
    with (work / "dflash_two.json").open("w") as f:
        json.dump(DFLASH, f, indent=2)
    # Document A is used, displaced by document B at a tight cap, then asked about again.
    recall = [request(1, 1, 0), request(2, 3, 1500), request(1, 2, 3000)]
    for name, rows in (("two_shared", two), ("three_docs", three), ("dflash_two", dflash),
                       ("evict_recall", recall)):
        with (work / f"{name}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
    for blocks in (512, 138, 135):
        with (root / "configs" / "cluster" / f"kvplace_{blocks}blocks.json").open("w") as f:
            json.dump(cluster(blocks), f, indent=2)
    print("wrote", work, "and configs/cluster/kvplace_{512,138,135}blocks.json")


if __name__ == "__main__":
    main()
