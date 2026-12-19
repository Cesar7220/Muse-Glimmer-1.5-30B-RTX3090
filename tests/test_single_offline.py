"""Offline sanity checks for the single-GPU launcher and the paired workloads."""

import json
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "bench")]
import loaded
import paired
import single


class TestSingle(unittest.TestCase):
    def test_host_preflight(self):
        with TemporaryDirectory() as directory:
            meminfo = Path(directory) / "meminfo"
            single.check_host_cache(0, meminfo)
            meminfo.write_text(f"MemAvailable:  {35 * 1024**2} kB\n")
            with self.assertRaises(RuntimeError):
                single.check_host_cache(32, meminfo)
            single.check_host_cache(16, meminfo)

    def test_auto_profile(self):
        with TemporaryDirectory() as directory:
            models = Path(directory)
            for kind in ("VLLM-glimmerq4", "VLLM-glimmerq4-assistant"):
                (models / kind).mkdir()
            key = models / "key"
            key.touch()

            cmd = single.command(models, key, **single.AUTO_PROFILE)
            self.assertIn("--shm-size=36g", cmd)
            self.assertIn("VLLM_USE_SIMPLE_KV_OFFLOAD=0", cmd)
            self.assertIn("--enable-prefix-caching", cmd)
            self.assertIn("GLIMMER_Q4_TP1_TUNED=1", cmd)
            self.assertIn("GLIMMER_Q4_TP1_MULTI=1", cmd)
            self.assertNotIn("--kv-cache-dtype", cmd)
            self.assertNotIn("--no-enable-prefix-caching", cmd)
            for flag, expected in {
                "--max-model-len": "131072",
                "--max-num-seqs": "8",
                "--max-num-batched-tokens": "2048",
                "--gpu-memory-utilization": "0.92",
                "--attention-backend": "FLASH_ATTN",
                "--kv-offloading-size": "32",
                "--kv-offloading-backend": "native",
            }.items():
                with self.subTest(flag=flag):
                    self.assertEqual(cmd.count(flag), 1)
                    self.assertEqual(cmd[cmd.index(flag) + 1], expected)
            self.assertNotIn("--kv-transfer-config", cmd)
            spec_flag = "--speculative-config"
            spec = json.loads(cmd[cmd.index(spec_flag) + 1])
            self.assertEqual(spec["method"], "dflash")
            self.assertEqual(spec["num_speculative_tokens"], 15)
            self.assertEqual(spec["kv_cache_dtype"], "bfloat16")
            self.assertEqual(
                spec["num_speculative_tokens_per_batch_size"], [[1, 4, 15], [5, 8, 7]]
            )
            graphs = json.loads(cmd[cmd.index("--compilation-config") + 1])
            for n in range(1, 9):
                self.assertIn(
                    n * (16 if n <= 4 else 8),
                    graphs["prefill_cudagraph_capture_token_sizes"],
                )
            self.assertEqual(
                graphs["decode_cudagraph_capture_request_sizes"], list(range(1, 9))
            )

            with self.assertRaises(ValueError):
                single.command(models, key, **(single.AUTO_PROFILE | {"cold": True}))

            cli = [
                sys.executable,
                str(ROOT / "scripts/single.py"),
                "--models",
                str(models),
                "--key",
                str(key),
                "--auto",
            ]
            result = subprocess.run(cli, capture_output=True, text=True, check=True)
            self.assertEqual(shlex.split(result.stdout), cmd)
            result = subprocess.run(
                [*cli, "--host-cache-gib", "0"],
                capture_output=True,
                text=True,
                check=True,
            )
            gpu_only = shlex.split(result.stdout)
            self.assertIn("--shm-size=4g", gpu_only)
            self.assertNotIn("VLLM_USE_SIMPLE_KV_OFFLOAD=0", gpu_only)
            self.assertEqual(
                gpu_only,
                single.command(
                    models, key, **(single.AUTO_PROFILE | {"host_cache_gib": 0})
                ),
            )
            self.assertNotIn("--kv-offloading-size", gpu_only)
            self.assertNotIn("--kv-offloading-backend", gpu_only)
            self.assertEqual(json.loads(gpu_only[gpu_only.index(spec_flag) + 1]), spec)

            static = single.command(
                models, key, ctx=131072, slots=8, batch=2048, spec=7
            )
            self.assertNotIn("--kv-offloading-size", static)
            self.assertNotIn("--kv-offloading-backend", static)
            static_spec = json.loads(static[static.index(spec_flag) + 1])
            self.assertEqual(static_spec["num_speculative_tokens"], 7)
            self.assertNotIn("num_speculative_tokens_per_batch_size", static_spec)
            for variant in (
                {"spec": 7},
                {"host_cache_gib": -1},
                {"slots": 4},
                {"ctx": 32768},
            ):
                with self.subTest(variant=variant), self.assertRaises(ValueError):
                    single.command(models, key, **(single.AUTO_PROFILE | variant))

    def test_launcher(self):
        with TemporaryDirectory() as directory:
            models = Path(directory)
            for kind in ("VLLM-glimmerq4", "VLLM-glimmerq4-assistant"):
                (models / kind).mkdir()
            key = models / "key"
            key.write_text("example-local-token")
            cmd = single.command(models, key, cold=True)
            self.assertIn("--language-model-only", cmd)
            self.assertIn("device=0", cmd)
            self.assertIn("127.0.0.1:18049:8000", cmd)
            self.assertNotIn("example-local-token", " ".join(cmd))
            self.assertIn("--no-enable-prefix-caching", cmd)
            self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "1")
            config = json.loads(cmd[cmd.index("--compilation-config") + 1])
            self.assertEqual(config["decode_cudagraph_capture_request_sizes"], [1])
            self.assertEqual(config["prefill_cudagraph_capture_token_sizes"], [1, 16])
            spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
            self.assertEqual(spec["num_speculative_tokens"], 15)
            self.assertIn(
                "GLIMMER_Q4_TP1_TUNED=1", single.command(models, key, tp1=True)
            )
            self.assertIn(
                "int8_per_token_head", single.command(models, key, tier="int8")
            )
            with self.assertRaises(ValueError):
                single.command(models, key, spec=16)

    def test_long_context_profiles(self):
        with TemporaryDirectory() as directory:
            models = Path(directory)
            for kind in ("VLLM-glimmerq4", "VLLM-glimmerq4-assistant"):
                (models / kind).mkdir()
            key = models / "key"
            key.touch()
            for tier, backend in [("bf16", "FLASH_ATTN"), ("int8", "TRITON_ATTN")]:
                with self.subTest(tier=tier):
                    cmd = single.command(models, key, ctx=131072, tp1=True, tier=tier)
                    self.assertIn("GLIMMER_Q4_TP1_TUNED=1", cmd)
                    self.assertNotIn("--no-enable-prefix-caching", cmd)
                    for flag, expected in {
                        "--max-model-len": "131072",
                        "--max-num-seqs": "1",
                        "--max-num-batched-tokens": "1024",
                        "--attention-backend": backend,
                    }.items():
                        self.assertEqual(cmd[cmd.index(flag) + 1], expected)
                    spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
                    self.assertEqual(spec["num_speculative_tokens"], 15)
                    self.assertEqual(spec["kv_cache_dtype"], "bfloat16")
                    if tier == "int8":
                        self.assertEqual(
                            cmd[cmd.index("--kv-cache-dtype") + 1],
                            "int8_per_token_head",
                        )
                    else:
                        self.assertNotIn("--kv-cache-dtype", cmd)

    def test_128k_replay(self):
        cases = list(loaded.cases())
        self.assertEqual(len(cases), 6)
        short, full = loaded.archive()
        self.assertEqual((len(short), len(full)), (418309, 421964))
        for i, (name, payload) in enumerate(cases[:-1]):
            self.assertEqual(name, "sweep_lru_cache")
            self.assertEqual(payload["max_tokens"], 1536)
            self.assertEqual(payload["seed"], 42 + i)
            self.assertTrue(payload["messages"][0]["content"].startswith(short))
        name, final = cases[-1]
        self.assertEqual(name, "retrieval")
        self.assertTrue(final["messages"][0]["content"].startswith(full))
        self.assertEqual(final["temperature"], 0)
        self.assertEqual(final["max_tokens"], 512)

    def test_concurrent_profiles(self):
        with TemporaryDirectory() as directory:
            models = Path(directory)
            for kind in ("VLLM-glimmerq4", "VLLM-glimmerq4-assistant"):
                (models / kind).mkdir()
            key = models / "key"
            key.touch()
            for slots in (4, 8):
                for spec in (0, 7, 15):
                    with self.subTest(slots=slots, spec=spec):
                        cmd = single.command(
                            models,
                            key,
                            ctx=131072,
                            slots=slots,
                            batch=2048,
                            spec=spec,
                            tp1=True,
                            multi=True,
                            prefill_slice=256,
                            tier="int4",
                        )
                        self.assertIn("GLIMMER_Q4_TP1_MULTI=1", cmd)
                        self.assertEqual(
                            cmd[cmd.index("--max-num-seqs") + 1], str(slots)
                        )
                        self.assertEqual(
                            cmd[cmd.index("--max-num-batched-tokens") + 1], "2048"
                        )
                        self.assertEqual(
                            cmd[cmd.index("--long-prefill-token-threshold") + 1], "256"
                        )
                        self.assertEqual(
                            cmd[cmd.index("--kv-cache-dtype") + 1],
                            "int4_per_token_head",
                        )
                        self.assertEqual("--speculative-config" in cmd, spec > 0)
                        graphs = json.loads(cmd[cmd.index("--compilation-config") + 1])
                        self.assertEqual(
                            graphs["decode_cudagraph_capture_request_sizes"],
                            list(range(1, slots + 1)),
                        )
                        self.assertEqual(
                            max(graphs["prefill_cudagraph_capture_token_sizes"]),
                            slots * (spec + 1),
                        )
            with self.assertRaises(ValueError):
                single.command(models, key, slots=8, spec=15, batch=64)
            with self.assertRaises(ValueError):
                single.command(models, key, prefill_slice=2048)

    def test_measured_policy(self):
        shapes = set()
        path = ROOT / "overlay/glimmer_q4/tp1_multi.json"
        for mode, m, n, k, bm, bn, warps, stages in json.loads(path.read_text()):
            self.assertIn(mode, ("a8", "a16"))
            self.assertIn(m, (32, 64, 80, 96, 112, 128, 256, 512, 1024, 2048))
            self.assertTrue(n > 0 and k > 0 and k % 256 == 0)
            self.assertNotIn((mode, m, n, k), shapes)
            shapes.add((mode, m, n, k))
            self.assertIn(bm, (16, 32, 64, 128))
            self.assertIn(bn, (32, 64, 128))
            self.assertIn(warps, (2, 4, 8))
            self.assertIn(stages, (2, 3, 4))
        self.assertTrue(shapes)

    def test_inputs(self):
        cases = list(paired.cases("full", ROOT / "bench" / "coding4k.txt"))
        self.assertEqual(len(cases), 6)
        self.assertEqual([k for k, _, _ in cases[:3]], list(paired.CODE))
        for _, prompt, extra in cases:
            args = SimpleNamespace(
                model="vllm", cold_llama=False, temperature=1.0, timings_per_token=False
            )
            v = paired.payload(args, prompt, 42, extra)
            args.model = "llama"
            args.cold_llama = True
            ll = paired.payload(args, prompt, 42, extra)
            self.assertFalse(ll.pop("cache_prompt"))
            ll["model"] = v["model"]
            self.assertEqual(ll, v)
            self.assertEqual(v["top_k"], 64)
            self.assertEqual(v["reasoning_effort"], "low")


if __name__ == "__main__":
    unittest.main()
