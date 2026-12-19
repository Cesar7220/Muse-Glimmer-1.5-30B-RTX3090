# SPDX-License-Identifier: Apache-2.0
"""Benchmark full-width Muse Glimmer decode projections on one CUDA GPU.

Run with python /tests/tp1_tiles.py, optionally adding --draft to include A16
draft projections or --rows 8 to measure a seven-proposal batch. Use
--rows 1024 for the target prefill sweep. Requires the production /overlay,
PyTorch and Triton. No checkpoint is loaded.
"""

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

import torch

overlay = Path("/overlay")
if not overlay.is_dir():
    overlay = Path(__file__).resolve().parents[1] / "overlay"
sys.path.insert(0, str(overlay))
from glimmer_q4 import kernels

# (name, output columns, input columns, calls per speculative step).
TARGET = (
    ("qkv", 4608, 6656, 52),
    ("out_gate", 4096, 6656, 52),
    ("o_proj", 6656, 4096, 52),
    ("gate_up", 39936, 6656, 52),
    ("down", 6656, 19968, 52),
    ("lm_head", 202048, 6656, 1),
)
DRAFT = (
    ("qkv", 6144, 6656, 5),
    ("o_proj", 6656, 4096, 5),
    ("gate_up", 39936, 6656, 5),
    ("down", 6656, 19968, 5),
    ("fc", 6656, 33280, 1),
)


def emit(record):
    print(json.dumps(record, allow_nan=False), flush=True)


def measure(run, replays, launches):
    # Trigger Triton compilation on a side stream before capturing.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        # Batch launches so Python replay dispatch does not dominate small tiles.
        for _ in range(launches):
            run()
    graph.replay()
    timings = []
    for _ in range(3):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) * 1e3 / (launches * replays))
    return statistics.median(timings)


def check_output(out, ref):
    finite = bool(out.isfinite().all())
    if not finite:
        return {"equivalent": False, "relative_l2": None, "max_abs_error": None}
    delta = out.float() - ref
    relative_l2 = float(delta.norm() / ref.norm().clamp_min(1e-12))
    max_abs_error = float(delta.abs().amax())
    # Tile changes can affect the last BF16 rounding bit, especially in A16.
    return {
        "equivalent": relative_l2 <= 0.001 and max_abs_error <= 0.01 * float(ref.abs().amax()),
        "relative_l2": relative_l2,
        "max_abs_error": max_abs_error,
    }


def tile_configs(mode, rows, stock):
    bm, bn, warps, stages = stock
    if rows <= 16:
        configs = {
            "stock": stock,
            "stage2": (bm, bn, warps, 2),
            "other_width": (bm, 32 if bn == 64 else 64, warps, stages),
            "wide": (bm, 128, warps, 2),
        }
        if mode == "a8":
            configs["two_warps"] = (bm, bn, 2, 2)
        return configs

    alternate_bm = bm * 2 if rows == 32 else bm // 2
    return {
        "stock": stock,
        "stage2": (bm, bn, warps, 2),
        "other_width": (bm, 32 if bn == 64 else 64, warps, 2),
        "wide": (bm, 128, warps, 2),
        "alternate_height": (alternate_bm, bn, warps, 2),
        "alternate_height_wide": (alternate_bm, 128, warps, 2),
        "two_warps" if rows <= 128 else "eight_warps": (
            bm, bn, 2 if rows <= 128 else 8, 2
        ),
    }


def bench_shape(mode, shape, rows, replays, launches, rng):
    name, n, k, calls = shape
    x = torch.randn((rows, k), generator=rng, device="cuda", dtype=torch.bfloat16)
    qw = torch.randint(0, 256, (n, k // 2), generator=rng, device="cuda", dtype=torch.uint8)
    ws = torch.rand((k // 256, n), generator=rng, device="cuda").mul_(0.01).half()
    wo = torch.rand((k // 256, n), generator=rng, device="cuda").mul_(-3).sub_(8).half()
    out = x.new_empty((rows, n))

    def run():
        if mode == "a8":
            q, sa, asum = kernels.act_quant_with_sum(x)
            kernels.gemm_a8(q, sa, qw, ws, wo, out=out, asum=asum)
        else:
            kernels.gemm_a16(x, qw, ws, wo, out=out)

    size = "LARGE" if rows > 128 else "SMALL"
    cfg_env = f"GLIMMER_Q4_{mode.upper()}_CFG_{size}"
    os.environ.pop(cfg_env, None)
    pick = kernels.pick_a8 if mode == "a8" else kernels.pick_a16
    configs = tile_configs(mode, rows, pick(rows, n, k))
    run()
    ref = out.float()
    if not bool(ref.isfinite().all()):
        raise RuntimeError(f"Stock output is nonfinite for {mode}/{name}")
    results = {}
    for label, cfg in configs.items():
        os.environ[cfg_env] = ",".join(map(str, cfg))
        try:
            us = measure(run, replays, launches)
            results[label] = {"tile": cfg, "us": round(us, 3), **check_output(out, ref)}
        except Exception as exc:
            if label == "stock":
                raise
            results[label] = {"tile": cfg, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            os.environ.pop(cfg_env, None)
    record = {"kind": "shape", "mode": mode, "name": name, "m": rows, "n": n, "k": k,
              "calls": calls, "candidates": results}
    emit(record)
    return record


def summarize(mode, records):
    baseline = 0.0
    best = 0.0
    winners = {}
    policy_us = {}
    invalid_outputs = 0
    for record in records:
        candidates = record["candidates"]
        valid = {label: result for label, result in candidates.items() if result.get("equivalent")}
        label = min(valid, key=lambda key: valid[key]["us"])
        name, calls = record["name"], record["calls"]
        winners[name] = {"label": label, "tile": valid[label]["tile"]}
        baseline += calls * candidates["stock"]["us"]
        best += calls * valid[label]["us"]
        for candidate, result in candidates.items():
            if result.get("equivalent"):
                policy_us[candidate] = policy_us.get(candidate, 0.0) + calls * result["us"]
            else:
                policy_us[candidate] = math.inf
                invalid_outputs += result.get("equivalent") is False
    emit({
        "kind": "summary",
        "mode": mode,
        "weighted_stock_ms": round(baseline / 1000, 4),
        "weighted_best_per_shape_ms": round(best / 1000, 4),
        "best_per_shape_speedup": round(baseline / best, 4),
        "weighted_policy_ms": {label: round(us / 1000, 4) if math.isfinite(us) else None
                               for label, us in policy_us.items()},
        "best_tiles": winners,
        "numerical_failures": invalid_outputs,
    })
    return invalid_outputs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(1, 8, 16, 32, 64, 80, 96, 112, 128, 256, 512, 1024, 2048), default=16)
    parser.add_argument("--replays", type=int, help="Graph replays per sample (default: 1 for prefill, 6 otherwise)")
    parser.add_argument("--draft", action="store_true", help="Also benchmark the A16 draft projections")
    args = parser.parse_args()
    prefill = args.rows > 128
    if prefill and args.draft:
        parser.error("prefill sizes benchmark target projections only")
    replays = (1 if prefill else 6) if args.replays is None else args.replays
    launches = 2 if prefill else 8
    if replays < 1:
        parser.error("--replays must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    os.environ["GLIMMER_Q4_SPLIT_K"] = "1"
    rng = torch.Generator(device="cuda").manual_seed(3090)
    emit({"kind": "run", "gpu": torch.cuda.get_device_name(), "m": args.rows,
          "seed": 3090, "draft": args.draft, "replays_per_sample": replays,
          "launches_per_replay": launches})
    failures = 0
    modes = [("a8", TARGET)]
    if args.draft:
        modes.append(("a16", DRAFT))
    for mode, shapes in modes:
        records = [bench_shape(mode, shape, args.rows, replays, launches, rng) for shape in shapes]
        failures += summarize(mode, records)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
