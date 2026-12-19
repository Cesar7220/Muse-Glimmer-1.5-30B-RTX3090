#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check paired benchmark responses offline with independent functional tests."""

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

# Same locally provisioned CPU sandbox as the parent code_eval.py.
IMAGE = "sha256:ae4e8b7c575fabea88a029b6cae757f342ca2525e07f7c22272d5105c346b35e"
FENCE = re.compile(
    r"^[ \t]*```(?:py(?:thon)?)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)

# The three short checks match bench/suite.py. The CSV check matches the
# parent score_work.py. Generated pytest tests never determine the score.
LRU_CHECK = """
c = candidate(2); c.put(1, 1); c.put(2, 2); assert c.get(1) == 1
c.put(3, 3); assert c.get(2) == -1; c.put(4, 4)
assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4
"""
CHECKS = {
    "merge_intervals": (
        "merge_intervals",
        """
assert candidate([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert candidate([[1,4],[4,5]]) == [[1,5]]
assert candidate([]) == []
assert candidate([[5,7],[1,2]]) == [[1,2],[5,7]]
""",
    ),
    "lru_cache": ("LRUCache", LRU_CHECK),
    "sweep_lru_cache": (
        "LRUCache",
        LRU_CHECK
        + """
c = candidate(2); assert c.get("missing") == -1
c.put("a", 1); c.put("b", 2); c.put("a", 3); c.put("c", 4)
assert c.get("b") == -1 and c.get("a") == 3 and c.get("c") == 4
""",
    ),
    "roman_to_int": (
        "roman_to_int",
        """
assert candidate('III') == 3 and candidate('LVIII') == 58
assert candidate('MCMXCIV') == 1994 and candidate('XLIX') == 49
""",
    ),
    "coding4k": (
        "summarize",
        """
assert candidate([]) == {}
assert candidate(['a,s,ok,5','a,d,fail,9','a,s,fail,0','b,s,fail,6']) == {'s':(2,1,5.5)}
assert candidate(['x,q,xx,1','x,q,ok,-1','x,q,ok,0','a,,ok,2',',q,fail,3','b,q,ok,4.5','d,c,fail,4,5']) == {'q':(1,0,0)}
assert candidate(iter(['z,y,fail,8','b,y,ok,2','c,x,fail,1','d,y,fail,7'])) == {'y':(3,2,7),'x':(1,1,1)}
""",
    ),
}

RUNNER = """
import ast
import json
import sys
from typing import List, Optional, Dict, Any, Tuple, Set, Union

source, entry, tests = json.load(sys.stdin)
try:
    tree = ast.parse(source)
except (SyntaxError, ValueError):
    sys.exit(10)

def retained(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_'):
        return False
    if isinstance(node, ast.ImportFrom) and node.module == 'pytest':
        return False
    if isinstance(node, ast.Import):
        node.names = [alias for alias in node.names if alias.name != 'pytest']
        return bool(node.names)
    if isinstance(node, ast.If):
        return ast.unparse(node.test) not in ("__name__ == '__main__'", "'__main__' == __name__")
    return True

tree.body = [node for node in tree.body if retained(node)]
if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == entry
           for node in tree.body):
    sys.exit(11)

allowed = {
    '__future__', 'bisect', 'collections', 'collections.abc', 'copy', 'csv', 'decimal',
    'fractions', 'functools', 'heapq', 'itertools', 'math', 'operator', 're',
    'statistics', 'string', 'typing',
}
restricted = {
    'open', 'eval', 'exec', '__import__', 'compile', 'exit', 'quit', 'input',
    'breakpoint', 'getattr', 'setattr', 'delattr', 'globals', 'locals', 'vars',
}
for node in ast.walk(tree):
    if isinstance(node, ast.Name) and (node.id in restricted or node.id == '__builtins__'):
        sys.exit(12)
    if isinstance(node, ast.Attribute) and node.attr.startswith('__'):
        sys.exit(12)
    if isinstance(node, ast.ImportFrom) and (node.level or node.module not in allowed):
        sys.exit(12)
    if isinstance(node, ast.Import) and any(alias.name not in allowed for alias in node.names):
        sys.exit(12)

namespace = {key: globals()[key] for key in ('List', 'Optional', 'Dict', 'Any', 'Tuple', 'Set', 'Union')}
namespace['__name__'] = 'candidate'
try:
    exec(compile(tree, '<candidate>', 'exec'), namespace)
    exec(tests, {'candidate': namespace[entry]})
except BaseException:
    sys.exit(13)
"""


def check_code(text, entry, tests, image):
    text = text.strip()
    if not text or len(text) > 45000:
        return "empty-or-long"
    blocks = FENCE.findall(text)
    source = max(blocks, key=len).strip() if blocks else text
    if not source:
        return "empty-or-long"
    args = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--runtime=runc",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=160m",
        "--memory-swap=160m",
        "--pids-limit=16",
        "--cpus=1",
        "--ulimit",
        "cpu=4:5",
        "--ulimit",
        "nofile=48:48",
        "--ulimit",
        "fsize=0:0",
        "--ulimit",
        "core=0:0",
        "--log-driver=none",
        "--entrypoint=python",
        "-i",
        image,
        "-I",
        "-B",
        "-S",
        "-c",
        RUNNER,
    ]
    try:
        result = subprocess.run(
            args,
            input=json.dumps([source, entry, tests]),
            text=True,
            timeout=20,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "timeout"
    except FileNotFoundError:
        return "sandbox-unavailable"
    return {
        0: "pass",
        10: "syntax",
        11: "missing-entry",
        12: "restricted",
        13: "failed",
        125: "sandbox-unavailable",
        126: "sandbox-unavailable",
        127: "sandbox-unavailable",
    }.get(result.returncode, "terminated")


def check_weather(calls):
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return "failed"
    call = calls[0]
    try:
        args = json.loads(call.get("arguments") or "{}")
    except (TypeError, ValueError):
        return "failed"
    if not isinstance(args, dict):
        return "failed"
    city = args.get("city")
    return (
        "pass"
        if (
            call.get("name") == "get_weather"
            and isinstance(city, str)
            and "atlanta" in city.lower()
            and args.get("unit") == "f"
        )
        else "failed"
    )


def score(record, image):
    name = record.get("name")
    if record.get("kind") != "sample" or name not in (*CHECKS, "single get_weather"):
        return "skipped"
    if record.get("error"):
        return "request-error"
    if name == "single get_weather":
        return check_weather(record.get("tool_calls"))
    entry, tests = CHECKS[name]
    return check_code(record.get("content") or "", entry, tests, image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--image", default=IMAGE, help="Override the locally available CPU sandbox image"
    )
    args = parser.parse_args()
    rows = []
    for path in args.files:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError as error:
                    parser.error(f"{path}:{line_number} {error}")
                if not isinstance(record, dict):
                    parser.error(f"{path}:{line_number} expected a JSON object")
                rows.append(
                    {
                        "file": str(path),
                        "line": line_number,
                        "kind": record.get("kind"),
                        "name": record.get("name"),
                        "seed": record.get("seed"),
                        "repeat": record.get("repeat"),
                        "finish": record.get("finish"),
                        "outcome": score(record, args.image),
                    }
                )
    counts = Counter(row["outcome"] for row in rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"counts": counts, "rows": rows}, indent=2) + "\n", encoding="utf-8"
    )
    return int(bool(counts["sandbox-unavailable"]))


if __name__ == "__main__":
    raise SystemExit(main())
