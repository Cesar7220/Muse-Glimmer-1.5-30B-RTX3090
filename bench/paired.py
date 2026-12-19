#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Capture matched, sequential streaming chat requests without executing responses."""

import argparse
import json
import random
import time
from pathlib import Path
from string import ascii_lowercase
from urllib.error import HTTPError
from urllib.request import Request, urlopen

# Verbatim text and schema from suite.py. Keep the fixtures independent of its
# command-line parsing, image assets and response execution checks.
CODE = {
    "merge_intervals": (
        "Write a Python function merge_intervals(intervals) that takes a list of [start, end] pairs, merges "
        "overlapping or touching intervals, and returns the merged list sorted by start. Code only."
    ),
    "lru_cache": (
        "Write a Python class LRUCache(capacity) with get(key) (returns -1 if missing) and put(key, value), O(1) "
        "operations using OrderedDict. Code only, no tests."
    ),
    "roman_to_int": (
        "Write a Python function roman_to_int(s) that converts a Roman numeral string to an integer. Code only."
    ),
}
SWEEP = (
    "Write a Python class LRUCache(capacity) with get(key) and put(key, value), O(1) operations using "
    "OrderedDict, plus 5 pytest tests. Code only."
)
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    },
}


def cases(group, long_prompt):
    if group == "sweep":
        yield "sweep_lru_cache", SWEEP, {}
        return
    for name, prompt in CODE.items():
        yield name, prompt, {}
    if group == "full":
        yield (
            "tcp_350w",
            (
                "Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit) in about "
                "350 words for a junior engineer."
            ),
            {},
        )
        yield (
            "single get_weather",
            "What's the weather in Atlanta right now, in fahrenheit?",
            {"tools": [WEATHER]},
        )
        yield "coding4k", long_prompt.read_text(encoding="utf-8"), {}


def payload(args, prompt, seed, extra):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": args.temperature,
        "top_p": 0.95,
        "top_k": 64,
        "reasoning_effort": "low",
        "max_tokens": 2048,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        **extra,
    }
    if args.timings_per_token:
        body["timings_per_token"] = True
    if args.cold_llama:
        body["cache_prompt"] = False
    return body


def chat(url, key, body, timeout):
    request = Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    if key:
        request.add_header("Authorization", f"Bearer {key}")
    record = {
        "request": body,
        "content": "",
        "reasoning": "",
        "usage": {},
        "finish": None,
        "ttft_s": None,
        "visible_ttft_s": None,
        "last_token_s": None,
        "server_timings": {},
        "raw_events": [],
        "error": None,
    }
    tools = {}
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=timeout) as response:
            for raw_line in response:
                now = time.perf_counter() - start
                line = raw_line.decode("utf-8", "replace").rstrip("\r\n")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                record["raw_events"].append({"s": now, "data": data})
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    record["error"] = event["error"]
                    break
                if event.get("usage"):
                    record["usage"] = event["usage"]
                for field in ("timings", "metrics", "server_timings"):
                    if field in event:
                        record["server_timings"][field] = event[field]
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    content = delta.get("content") or ""
                    record["reasoning"] += reasoning
                    record["content"] += content
                    tool_calls = delta.get("tool_calls") or []
                    for call in tool_calls:
                        slot = tools.setdefault(call.get("index", 0), {"name": "", "arguments": ""})
                        function = call.get("function") or {}
                        slot["name"] += function.get("name") or ""
                        slot["arguments"] += function.get("arguments") or ""
                    if (content or tool_calls) and record["visible_ttft_s"] is None:
                        record["visible_ttft_s"] = now
                    if content or reasoning or tool_calls:
                        if record["ttft_s"] is None:
                            record["ttft_s"] = now
                        record["last_token_s"] = now
                    if choice.get("finish_reason") is not None:
                        record["finish"] = choice["finish_reason"]
        if record["error"] is None and record["finish"] is None:
            record["error"] = "Stream ended without a finish reason"
    except HTTPError as error:
        record["error"] = f"HTTP {error.code}"
        record["raw_http_body"] = error.read().decode("utf-8", "replace")
    except (OSError, ValueError) as error:
        record["error"] = str(error)
    record["wall_s"] = time.perf_counter() - start
    record["tool_calls"] = [tools[index] for index in sorted(tools)]
    usage = record["usage"]
    record["prompt_tokens"] = usage.get("prompt_tokens")
    record["completion_tokens"] = completion = usage.get("completion_tokens")
    record["total_tokens"] = usage.get("total_tokens")
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    record["reasoning_tokens"] = reasoning
    record["non_reasoning_tokens"] = (
        completion - reasoning if completion is not None and reasoning is not None else None
    )
    first = record["ttft_s"]
    decode = record["last_token_s"] - first if first is not None else None
    record["decode_s"] = decode
    record["decode_tps"] = (
        (completion - 1) / decode if decode and completion and completion > 1 else None
    )
    record["wall_tps"] = completion / record["wall_s"] if completion is not None else None
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="API base URL, optionally ending in /v1")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--cold-llama", action="store_true", help="Request cache_prompt=false on llama.cpp"
    )
    parser.add_argument("--group", choices=("code", "full", "screen", "sweep"), default="code")
    parser.add_argument(
        "--long-prompt", type=Path, default=Path(__file__).with_name("coding4k.txt")
    )
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument(
        "--timings-per-token", action="store_true", help="Request llama.cpp timing snapshots"
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("--repeats and --timeout must be positive")

    url = args.url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    url += "/chat/completions"
    key = args.key_file.read_text(encoding="utf-8").strip() if args.key_file else None
    fixtures = list(cases(args.group, args.long_prompt))
    runs = [
        (
            "warmup",
            "warmup",
            "Reply with exactly one word: ready.",
            args.seed,
            0,
            {"max_tokens": 64},
        )
    ]
    tag_rng = random.Random(args.seed)
    tags = tag_rng.sample(range(26**8), args.repeats) if args.group == "sweep" else []
    for repeat in range(1, (1 if args.group == "screen" else args.repeats) + 1):
        for index, (name, prompt, extra) in enumerate(fixtures):
            seed = args.seed + (repeat - 1) * 6 + index
            if args.group == "sweep":
                tag_id = tags[repeat - 1]
                tag = "".join(ascii_lowercase[tag_id // 26**digit % 26] for digit in range(8))
                prompt = f"[req {tag}] {prompt}"
                seed = args.seed + repeat - 1
            runs.append(("sample", name, prompt, seed, repeat, extra))

    failed = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for kind, name, prompt, seed, repeat, extra in runs:
            rec = chat(url, key, payload(args, prompt, seed, extra), args.timeout)
            rec.update(kind=kind, name=name, url=url, seed=seed, repeat=repeat)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"{kind} {name} seed={seed} ttft_s={rec['ttft_s']} decode_tps={rec['decode_tps']} "
                f"finish={rec['finish']} error={rec['error']}",
                flush=True,
            )
            failed |= rec["error"] is not None
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
