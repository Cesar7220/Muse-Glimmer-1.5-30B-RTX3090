"""Verify headline numbers from the published tables without a GPU."""
import csv
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = root / "results/single"


def rows(filename):
    with (data / filename).open(newline="") as f:
        return list(csv.DictReader(f))


speeds = {r["case"]: r for r in rows("128k/speeds.csv") if r["profile"] == "bf16"}
for case, count, median in [("code", 9, 395.0), ("sweep", 8, 340.4), ("loaded", 5, 131.5)]:
    r = speeds[case]
    assert int(r["n"]) == count
    assert round(float(r["median_decode"]), 1) == median
assert round(float(speeds["sweep"]["wall"]), 1) == 285.8
jobs = [r for r in rows("128k/agent-jobs.csv") if r["profile"] == "bf16"]
assert len(jobs) == 5 and all(r["passed"] == "True" for r in jobs)
assert round(sum(float(r["seconds"]) for r in jobs), 2) == 34.96
waves = [r for r in rows("concurrent/summary.csv")
         if r["stage"] == "agents" and r["attempted"] == "104"]
assert len(waves) == 6
for r in waves:
    rate = int(r["generated"]) / float(r["wall_s"])
    assert abs(rate - float(r["aggregate_wall_tps"])) < .001
    if r["profile"].startswith("bench-"):
        assert r["passed"] == "104" and r["valid_calls"] == "273"
    print(r["profile"], "C" + r["c"], r["passed"], "passes,", round(rate, 1), "tok/s")
for doc in root.rglob("*.md"):
    for target in re.findall(r'\]\(([^)]+)\)', doc.read_text()):
        if "://" not in target and not target.startswith("#"):
            assert (doc.parent / target.split("#")[0]).exists(), (doc, target)
