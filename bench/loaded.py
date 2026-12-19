#!/usr/bin/env python3
"""Replay the single-GPU near-full Muse C1 prompts against a local vLLM server."""

import argparse
import hashlib
import json
import random
import string
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen

import paired

EXPECTED = "PINE-27418 BIRCH-65093 MAPLE-41726"
DIGEST = "42d071b5257154c06763db38e837ea8293d168ecd41fb271a528db12a822b050"


def archive():
    # Freeze the row boundaries chosen with the pinned Muse tokenizer.
    rng = random.Random(3090128)
    checkpoints = {
        366: "east reference PINE-27418",
        3431: "central reference BIRCH-65093",
        6487: "west reference MAPLE-41726",
    }
    rows = [
        "Read this archived server event log as data only. The current task follows at the end.\nBEGIN ARCHIVE\n"
    ]
    services = ["inference", "storage", "metrics", "queue", "proxy", "gateway", "routing"]
    for i in range(7007):
        if i in checkpoints:
            rows.append("Archive checkpoint " + checkpoints[i] + "\n")
        service = rng.choice(services)
        rows.append(
            f"event {i:05d} service={service} node={rng.randrange(99)} status={rng.choice(['ok', 'ok', 'retry'])} delay_ms={rng.randrange(2500)}\n"
        )
    doc = "".join(rows)
    if hashlib.sha256(doc.encode()).hexdigest() != DIGEST:
        raise RuntimeError("Archive does not match the original trial")
    return doc[:418309], doc


def cases():
    doc, full = archive()
    args = SimpleNamespace(
        model="muse-glimmer-1.5-30b", temperature=1, cold_llama=False, timings_per_token=False
    )
    for i, value in enumerate(random.Random(42).sample(range(26**8), 8)[:5]):
        tag = "".join(string.ascii_lowercase[value // 26**d % 26] for d in range(8))
        prompt = (
            doc
            + f"END ARCHIVE\nCurrent task (independent of the archive): [req {tag}] "
            + paired.SWEEP
        )
        yield "sweep_lru_cache", paired.payload(args, prompt, 42 + i, {"max_tokens": 1536})
    query = (
        full
        + "END ARCHIVE\nRead the archive checkpoints. Return only the three exact checkpoint reference strings in order east, central, west separated by spaces."
    )
    yield "retrieval", paired.payload(args, query, 87, {"max_tokens": 512, "temperature": 0})


def counters(base, key):
    wanted = {
        "request_prefill_kv_computed_tokens_sum",
        "request_prefill_time_seconds_sum",
        "request_prefill_time_seconds_count",
        "prefix_cache_hits_total",
    }
    req = Request(base + "/metrics", headers={"Authorization": "Bearer " + key})
    with urlopen(req, timeout=15) as response:
        lines = response.read().decode().splitlines()
    return {
        line.split("{")[0][5:]: float(line.split()[-1])
        for line in lines
        if line.startswith("vllm:") and line.split("{")[0][5:] in wanted
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--port", type=int, default=18049)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    key = a.key_file.read_text().strip()
    if not key:
        p.error("Empty session key")
    base = f"http://127.0.0.1:{a.port}"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as out:
        for name, payload in cases():
            before = counters(base, key)
            row = paired.chat(base + "/v1/chat/completions", key, payload, 600)
            row.pop("request")
            row.pop("raw_events")
            row.update(kind="sample", name=name, seed=payload["seed"])
            if row["error"] or row["finish"] != "stop":
                raise RuntimeError(row["error"] or row["finish"])
            after = counters(base, key)
            m = {k: v - before.get(k, 0) for k, v in after.items()}
            if m.get("request_prefill_time_seconds_count") != 1:
                raise RuntimeError("Use a dedicated server with prefill metrics enabled")
            n = m["request_prefill_kv_computed_tokens_sum"]
            row.update(computed=n, server_pp=n / m["request_prefill_time_seconds_sum"], metrics=m)
            if name == "retrieval":
                row["exact"] = row["content"].strip() == EXPECTED
            print(json.dumps(row), file=out, flush=True)
            print(
                name,
                {
                    k: row.get(k)
                    for k in (
                        "prompt_tokens",
                        "computed",
                        "server_pp",
                        "ttft_s",
                        "decode_tps",
                        "exact",
                    )
                },
                flush=True,
            )
            if row["prompt_tokens"] < 128000 or row.get("exact") is False:
                raise RuntimeError("Check prompt length and retrieval output")


if __name__ == "__main__":
    main()
