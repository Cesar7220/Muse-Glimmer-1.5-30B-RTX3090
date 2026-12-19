#!/usr/bin/env python3
"""Single-card Muse. Build or run a local, ephemeral TP1 server, never stop other workloads."""

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
MODEL = "muse-glimmer-1.5-30b"
P = "/usr/local/lib/python3.14/dist-packages"
V = P + "/vllm"
AUTO_PROFILE = {
    "ctx": 131072,
    "slots": 8,
    "tier": "bf16",
    "spec": 15,
    "batch": 2048,
    "tp1": True,
    "multi": True,
    "util": 0.92,
    "auto": True,
    "host_cache_gib": 32,
}
AUTO_SPEC_RANGES = ((1, 4, 15), (5, 8, 7))
BASE_SHM_GIB = 4


def check_host_cache(size_gib, meminfo=Path("/proc/meminfo")):
    """Check available host memory before taking the GPU away from another service."""
    if not size_gib:
        return
    kib = next(
        int(line.split()[1])
        for line in meminfo.read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    # The CPU cache is pinned. Reserve the original IPC allowance for other allocations.
    if kib < (size_gib + BASE_SHM_GIB) * 1024**2:
        raise RuntimeError(
            f"{kib / 1024**2:.1f} GiB available for a {size_gib} GiB cache and "
            f"{BASE_SHM_GIB} GiB of headroom. Reduce --host-cache-gib or set it to 0."
        )


def command(
    models,
    key,
    *,
    name="muse-single",
    port=18049,
    label="muse.single=1",
    ctx=32768,
    batch=1024,
    spec=15,
    slots=1,
    tier="bf16",
    act="a8",
    util=0.92,
    cold=False,
    eager=False,
    tile="",
    tp1=False,
    multi=False,
    prefill_slice=0,
    graphs=True,
    auto=False,
    host_cache_gib=0,
    extra=(),
):
    if not (
        1 <= slots <= 16
        and 0 <= spec <= 15
        and 0 < util < 1
        and slots * (spec + 1) <= batch <= ctx
        and 0 <= prefill_slice <= batch
    ):
        raise ValueError("invalid TP1 configuration")
    if type(host_cache_gib) is not int or host_cache_gib < 0:
        raise ValueError("host_cache_gib must be a nonnegative integer")
    if cold and (auto or host_cache_gib):
        raise ValueError("Auto and host KV caching require prefix caching")
    if auto:
        profile = {
            "ctx": ctx,
            "slots": slots,
            "tier": tier,
            "spec": spec,
            "batch": batch,
            "tp1": tp1,
            "multi": multi,
            "util": util,
        }
        for option, value in profile.items():
            if value != AUTO_PROFILE[option]:
                raise ValueError(f"Auto requires {option}={AUTO_PROFILE[option]}")
        if eager or not graphs or extra:
            raise ValueError(
                "Auto requires CUDA graphs and accepts no extra engine arguments"
            )
    target = models / "VLLM-glimmerq4"
    draft = models / "VLLM-glimmerq4-assistant"
    cache = ROOT / "cache/single"
    cmd = [
        "docker",
        "run",
        "--pull=never",
        "--rm",
        "--name",
        name,
        "--label",
        label,
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        # This image's native OffloadingConnector maps its CUDA host tier in /dev/shm.
        f"--shm-size={BASE_SHM_GIB + host_cache_gib}g",
        "--gpus",
        "device=0",
        "-p",
        f"127.0.0.1:{port}:8000",
        "--log-opt",
        "max-size=40m",
        "--log-opt",
        "max-file=2",
    ]
    for env in [
        "HOME=/home/ubuntu",
        "CUDA_VISIBLE_DEVICES=0",
        "HF_HUB_OFFLINE=1",
        "TRANSFORMERS_OFFLINE=1",
        "VLLM_NO_USAGE_STATS=1",
        "DO_NOT_TRACK=1",
        "GLIMMER_Q4_ACT=" + act,
        "GLIMMER_Q4_GLOBAL_AMAX=0",
        "OMP_NUM_THREADS=4",
        "TORCHINDUCTOR_COMPILE_THREADS=4",
        "PYTHONDONTWRITEBYTECODE=1",
    ]:
        cmd += ["-e", env]
    if host_cache_gib:
        cmd += ["-e", "VLLM_USE_SIMPLE_KV_OFFLOAD=0"]
    if tp1:
        cmd += ["-e", "GLIMMER_Q4_TP1_TUNED=1"]
    if multi:
        cmd += ["-e", "GLIMMER_Q4_TP1_MULTI=1"]
    if tile:
        cmd += ["-e", "GLIMMER_Q4_A8_CFG_SMALL=" + tile]
    for src, dst in [
        (target, "/models/model"),
        (draft, "/models/assistant"),
        (key, "/run/muse-key"),
        (ROOT / "overlay/glimmer_q4", P + "/glimmer_q4"),
        (ROOT / "overlay/glimmer_q4-0.1.dist-info", P + "/glimmer_q4-0.1.dist-info"),
        (
            ROOT / "overlay/muse_glimmer.py",
            V + "/model_executor/models/muse_glimmer.py",
        ),
        (
            ROOT / "overlay/streaming_parser_engine.py",
            V + "/parser/engine/streaming_parser_engine.py",
        ),
        (
            ROOT / "overlay/prompt_logprob.py",
            V + "/v1/worker/gpu/sample/prompt_logprob.py",
        ),
        (ROOT / "overlay/kv_cache_planning.py", V + "/v1/core/kv_cache_planning.py"),
    ]:
        if not src.exists():
            raise FileNotFoundError(src)
        cmd += ["-v", f"{src.resolve()}:{dst}:ro"]
    for folder in (".cache", ".triton"):
        (cache / folder).mkdir(parents=True, exist_ok=True)
        cmd += ["-v", f"{cache / folder}:/home/ubuntu/{folder}"]
    cmd += [
        "--entrypoint",
        "/bin/bash",
        IMAGE,
        "-ec",
        'export VLLM_API_KEY="$(cat /run/muse-key)"; test -n "$VLLM_API_KEY"; exec vllm serve "$@"',
        "muse",
        "/models/model",
        "--served-model-name",
        MODEL,
        "muse-glimmer-30b",
        "--tensor-parallel-size",
        "1",
        "--language-model-only",
        "--max-model-len",
        str(ctx),
        "--gpu-memory-utilization",
        str(util),
        "--max-num-seqs",
        str(slots),
        "--max-num-batched-tokens",
        str(batch),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "muse",
        "--reasoning-parser",
        "muse",
        "--disable-uvicorn-access-log",
    ]
    if tier == "bf16":
        cmd += ["--attention-backend", "FLASH_ATTN"]
    else:
        cmd += [
            "--kv-cache-dtype",
            tier + "_per_token_head",
            "--attention-backend",
            "TRITON_ATTN",
        ]
    if cold:
        cmd += ["--no-enable-prefix-caching"]
    elif auto or host_cache_gib:
        cmd += ["--enable-prefix-caching"]
    if host_cache_gib:
        cmd += [
            "--kv-offloading-size",
            str(host_cache_gib),
            "--kv-offloading-backend",
            "native",
        ]
    if prefill_slice:
        cmd += ["--long-prefill-token-threshold", str(prefill_slice)]
    if spec:
        speculative = {
            "method": "dflash",
            "model": "/models/assistant",
            "num_speculative_tokens": spec,
            "kv_cache_dtype": "bfloat16",
        }
        if auto:
            speculative["num_speculative_tokens_per_batch_size"] = AUTO_SPEC_RANGES
        cmd += [
            "--speculative-config",
            json.dumps(speculative, separators=(",", ":")),
        ]
    if eager:
        cmd += ["--enforce-eager"]
    elif graphs:
        query_lengths = (
            {limit + 1 for _, _, limit in AUTO_SPEC_RANGES} if auto else {spec + 1}
        )
        sizes = sorted(
            {1} | {n * length for n in range(1, slots + 1) for length in query_lengths}
        )
        cmd += [
            "--compilation-config",
            json.dumps(
                {
                    "prefill_cudagraph_capture_token_sizes": sizes,
                    "decode_cudagraph_capture_request_sizes": list(range(1, slots + 1)),
                }
            ),
        ]
    return cmd + list(extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--ctx", type=int, default=argparse.SUPPRESS)
    p.add_argument(
        "--tier", choices=["bf16", "int8", "int4"], default=argparse.SUPPRESS
    )
    p.add_argument("--spec", type=int, default=argparse.SUPPRESS)
    p.add_argument("--slots", type=int, default=argparse.SUPPRESS)
    p.add_argument("--batch", type=int, default=argparse.SUPPRESS)
    p.add_argument(
        "--prefill-slice",
        type=int,
        default=0,
        help="Limit each request's prefill work per step",
    )
    p.add_argument(
        "--multi",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Use measured single-GPU batch kernels",
    )
    p.add_argument("--port", type=int, default=18049)
    p.add_argument("--util", type=float, default=argparse.SUPPRESS)
    p.add_argument(
        "--cold", action="store_true", help="Disable prefix caching for the paired test"
    )
    p.add_argument(
        "--tp1",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Enable the experimental 16-row TP1 tile overrides",
    )
    p.add_argument(
        "--auto", action="store_true", help="Use the 128K, eight-request Auto profile"
    )
    p.add_argument(
        "--host-cache-gib",
        type=int,
        default=argparse.SUPPRESS,
        help="Native host KV cache size in GiB (32 with Auto, 0 otherwise)",
    )
    p.add_argument(
        "--run", action="store_true", help="Start in foreground on an already idle GPU"
    )
    cfg = vars(p.parse_args())
    run = cfg.pop("run")
    if cfg["auto"]:
        cfg = {**AUTO_PROFILE, **cfg}
    try:
        cmd = command(**cfg)
    except ValueError as exc:
        p.error(str(exc))
    if run:
        check_host_cache(cfg.get("host_cache_gib", 0))
        key = cfg["key"]
        if (
            not key.is_file()
            or key.stat().st_mode & 0o077
            or not key.read_text().strip()
        ):
            p.error("Provide a nonempty private key file with mode 600")
        used = int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ]
            )
        )
        if used > 1000:
            p.error("GPU 0 is in use")
        os.execvp(cmd[0], cmd)
    print(shlex.join(cmd))
