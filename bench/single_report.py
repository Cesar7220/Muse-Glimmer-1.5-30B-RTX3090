"""Check paired request identity, summarize all non-warmup responses and sandbox results."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

CODES = {"merge_intervals", "lru_cache", "roman_to_int"}


def median(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return round(statistics.median(values), 3) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checks", action="append", type=Path, default=[])
    args = parser.parse_args()
    checks = {}
    for check in args.checks:
        for r in json.loads(check.read_text())["rows"]:
            checks[(Path(r["file"]).resolve(), r["line"])] = r["outcome"]
    pairs = {}
    prompt_ids = {}
    results = []
    samples = []
    for d in args.dirs:
        label = d.parent.name + "/" + d.name
        for path in sorted(d.glob("*.jsonl")):
            by = defaultdict(list)
            keys = []
            for i, line in enumerate(path.read_text().splitlines(), 1):
                row = json.loads(line)
                if row["kind"] != "sample":
                    continue
                assert not row["error"] and row["finish"] and row["completion_tokens"], (path, i)
                body = {
                    k: v for k, v in row["request"].items() if k not in ("model", "cache_prompt")
                }
                ident = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                keys.append(ident)
                prompt = (row["name"], row["seed"], body["temperature"])
                assert prompt_ids.setdefault(prompt, ident) == ident, (path, prompt)
                if args.checks and (path.resolve(), i) not in checks:
                    raise ValueError(f"No test result for {path} line {i}")
                row["outcome"] = checks.get((path.resolve(), i), "unchecked")
                row["server_tps"] = (
                    row["server_timings"].get("timings", {}).get("predicted_per_second")
                )
                sample = {"profile": label, "test": path.stem, "request_sha256": ident}
                sample.update(
                    {
                        k: row[k]
                        for k in [
                            "name",
                            "seed",
                            "prompt_tokens",
                            "completion_tokens",
                            "reasoning_tokens",
                            "finish",
                            "ttft_s",
                            "visible_ttft_s",
                            "wall_s",
                            "decode_tps",
                            "server_tps",
                            "wall_tps",
                            "outcome",
                        ]
                    }
                )
                samples.append(sample)
                by[row["name"]].append(row)
                if row["name"] in CODES:
                    by["short_code"].append(row)
            prev = pairs.setdefault(path.name, keys)
            if not keys or keys != prev:
                raise ValueError(f"{path} has mismatched requests or repetitions")
            for name, rows in by.items():
                tokens = sum(r["completion_tokens"] for r in rows)
                wall = sum(r["wall_s"] for r in rows)
                tps = [r["decode_tps"] for r in rows if r["decode_tps"]]
                stats = {
                    "profile": label,
                    "test": path.stem,
                    "workload": name,
                    "n": len(rows),
                    "passed": sum(r["outcome"] == "pass" for r in rows),
                    "assessed": sum(r["outcome"] not in ("skipped", "unchecked") for r in rows),
                    "capped": sum(r["finish"] == "length" for r in rows),
                    "decode_median": median(rows, "decode_tps"),
                    "server_median": median(rows, "server_tps"),
                    "decode_pooled": round(
                        sum(r["completion_tokens"] - 1 for r in rows)
                        / sum(r["decode_s"] for r in rows),
                        2,
                    )
                    if all(r["decode_s"] for r in rows)
                    else None,
                    "over300": sum(t >= 300 for t in tps),
                    "wall_tps": round(tokens / wall, 2),
                    "ttft": median(rows, "ttft_s"),
                    "first_visible": median(rows, "visible_ttft_s"),
                    "seconds": median(rows, "wall_s"),
                    "tokens": tokens,
                }
                results.append(stats)
                if name not in CODES:
                    print(
                        label,
                        path.stem,
                        name,
                        "N",
                        len(rows),
                        "median",
                        stats["decode_median"],
                        "pooled",
                        stats["decode_pooled"],
                        "wall",
                        stats["wall_tps"],
                        "pass",
                        stats["passed"],
                        "/",
                        stats["assessed"],
                    )
    args.out.mkdir(exist_ok=True, parents=True)
    for stem, rows in [("samples", samples), ("summary", results)]:
        with (args.out / (stem + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
