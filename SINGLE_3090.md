# Muse Glimmer 1.5 on one RTX 3090

This branch adds a text and tool server for a single 24 GiB RTX 3090. Use `scripts/single.py` for one GPU. The tested host runs Linux with NVIDIA driver 595.112.07, Docker with the NVIDIA Container Toolkit and a 300 W GPU limit.

## Local C1 results

With one 300 W RTX 3090, the BF16 KV profile with `--tp1 --cold` delivered 368.8 tok/s median decode on nine short coding requests. On eight longer LRU requests it reached 329.5 tok/s median decode, 302.3 pooled decode and 270.6 including prompt processing. The matched llama.cpp coding profile reached 317.8, 284.0, 279.0 and 243.6 tok/s respectively. These are small, workload-specific tests. Every generated function or class passed the independent functional checks in this run.

[Aggregate timings](results/single/summary.csv) · [Sample data](results/single/samples.csv) · [Full-width kernel measurements](results/single/tiles.jsonl)

## 131,072-token context on one card

For single-request coding and agents, use `--ctx 131072 --tp1 --tier bf16` with prefix caching enabled. On an idle GPU, after the installation and key creation steps below, run

```bash
python3 scripts/single.py --models "$MODELS" --key "$key" --ctx 131072 --tp1 --tier bf16 --run
```

This profile uses DFlash-2 with 15 proposals and FlashAttention. On the benchmark host use the parent workspace's timed `muse128.py` launcher to manage Qwen restoration. The standalone launcher has no access to the host's recovery procedure.

| C1 metric on the 3090 | BF16 KV | INT8 KV |
|---|---:|---:|
| Short code, 9 runs, median decode | 395.0 | 388.6 |
| LRU cache with tests, 8 runs, median decode | 340.4 | 316.7 |
| Same kind of LRU task after 129,434 input tokens, 5 runs, median decode | 131.5 | 92.7 |
| Cold 129K prompt processing, one run | 1,372 | 856 |
| Seconds until the first streamed token on that cold prompt | 94.55 | 151.35 |
| Five agent jobs, pooled decode | 191.5 | 170.2 |
| Five agent jobs, elapsed seconds | 34.96 | 40.88 |

Token rates are tokens per second and include reasoning. Models ran one at a time. Both profiles used INT4 weights. The INT8 KV profile also changed the attention backend to Triton. One cold load and four cached follow-ups tested the same synthetic log. Each profile returned three exact checkpoint strings from a 130,524-token prompt. Independent tests passed on 25 implementations per profile. The agent trials used frozen project files and isolated code tests, with one attempt per job and profile. Their largest prompt was under 8K tokens. The 32K runs above disabled prefix caching.

[128K timing data](results/single/128k/speeds.csv) · [Loaded runs](results/single/128k/loaded.csv) · [Agent jobs](results/single/128k/agent-jobs.csv) · [Totals](results/single/128k/agent-summary.csv) · [Methods](results/single/128k/methods.md)

### Replay the near-full requests

On a dedicated 131,072-token server, run the following in a second terminal. Set `key` to the current session key file. The client requires a new output path.

```bash
mkdir -p cache/run/vllm
python3 bench/loaded.py --key-file "$key" --out cache/run/vllm/loaded.jsonl
```

The benchmark reconstructs the original input, verifies its SHA-256, and sends five coding requests followed by one retrieval request. The first request measures a cold load only if `computed` equals `prompt_tokens`. Cached rows count only freshly computed tokens toward server PP. A server with this document already cached can skip most of the first prefill. Use a fresh server for cold comparisons.

## Local installation

The standalone launcher below expects a free GPU and never manages other containers.

For a fresh installation, from the fork root, use the same filesystem for the source and converted model directories so conversion can hard-link the language and assistant shards. Allow about 21 GiB for model data plus the Docker image and compilation caches.

```bash
export MODELS="$PWD/../vllm-models"
python3 scripts/fetch_single.py "$MODELS"
bash scripts/convert.sh
python3 tests/test_single_offline.py
bash scripts/run_cpu_tests.sh test_vllm_layers_cpu.py test_model_meta_cpu.py
```

The downloader pins the Meta INT4 target at `a40eef960bfbb0afd41ced4ba1fc168f46d968bf` and the assistant at `1966a87abdb368b106ae19d1382667ecf6d0b928`. It checks the Git blob ID or LFS SHA-256 of each file. Conversion and serving use the upstream vLLM image digest. The overlay and vLLM patches depend on this image version.

## Standalone use on an idle GPU

The first invocation prints the Docker command. Add `--run` to start the temporary container in the foreground. Use a private key file and stop with Ctrl+C.

```bash
key=$(mktemp)
python3 -c 'import secrets; print(secrets.token_hex(32))' > "$key"
python3 scripts/single.py --models "$MODELS" --key "$key"
python3 scripts/single.py --models "$MODELS" --key "$key" --run
```

The API listens on `http://127.0.0.1:18049/v1` and accepts the bearer token from that file. Use model `muse-glimmer-1.5-30b` and specify `reasoning_effort` in each request. The launcher uses a non-root container with read-only model mounts, private shared memory, no additional capabilities and offline model loading. It keeps compiled kernels under `cache/single/`.

The default BF16 profile uses one sequence, 32,768 tokens of context, prefill chunks of 1,024, Meta INT4 weights with INT8 activations, FlashAttention, and DFlash-2 with 15 proposals. It uses one decode graph and prefill graph sizes 1 and 16. The assistant keeps BF16 KV. Set `--tier int8` to use per-token, per-head INT8 KV with Triton attention on the target. For the experimental single-card kernels use `--tp1`. That flag selects measured 16-row tiles for three drafter projections and the target vocabulary head. All other shapes retain their original settings.

## Reproduce C1

Start the server with `--cold` to disable prefix caching. With a matching key file in a second terminal, run the following from the fork root. Set `key` to the path used by the running server.

```bash
mkdir -p cache/run/vllm
python3 bench/paired.py --url http://127.0.0.1:18049/v1 --key-file "$key" \
  --model muse-glimmer-1.5-30b --group full --repeats 3 --out cache/run/vllm/full.jsonl
python3 bench/paired.py --url http://127.0.0.1:18049/v1 --key-file "$key" \
  --model muse-glimmer-1.5-30b --group sweep --repeats 8 --out cache/run/vllm/sweep.jsonl
python3 bench/single_report.py cache/run/vllm --out cache/report
```

For llama.cpp use the same commands against its chat API with its model alias, `--cold-llama` and a different output directory. Pass both directories to the report script to check matching requests. Each group has one excluded warmup. The matched tests use fixed seeds and tags and sequential requests. The main run uses temperature 1, top-p 0.95, top-k 64 and low reasoning effort. For the separate greedy control add `--temperature 0` and save to a distinct file.

The measured stream starts with the first reasoning, content or tool delta. Client decode counts completion tokens minus one over time to the last such delta. Speculative decoding can emit bursts, so small samples are particularly sensitive to chunk timing. The wall rate divides total completion tokens by summed request durations and includes prompt processing and response completion. Both measures count reasoning tokens.

The benchmark records generated text without executing it. Optionally use `bench/check_paired.py` with a locally provisioned Python image and a networkless, read-only Docker sandbox. Its `--image` default is the benchmark host's pinned local image. The checks assess the functions or class and mock tool arguments. They do not grade prose, time complexity, or model-written pytest cases.

## Concurrent agents on one RTX 3090

On an already idle dedicated GPU, the standalone K7 configuration is

```bash
python3 scripts/single.py --models "$MODELS" --key "$key" --ctx 131072 --slots 8 --batch 2048 --spec 7 --tp1 --multi --tier bf16 --run
```

Change `--spec 7` to `--spec 15` for short coding. The opt-in concurrent table selects 77 measured kernel settings on this card. Each matched the default output exactly on its calibration input and improved that isolated timing by at least 5%. Other shapes use the previous selection rules. The optional `--prefill-slice` caps prompt tokens per request per step. It was disabled for these two profiles.

K7 passed 104/104 replay jobs in 111.8 seconds at C4 and 68.6 at C8. K15 passed 104/104 in 111.8 and 74.2 seconds. Qwen passed 99/104 in 93.7 and 98/104 in 70.9 seconds. K15 reached 329 tok/s pooled decode on short serial code and 567 / 715 tok/s aggregate wall rate at C4 / C8. The BF16 cache held about two independent full contexts. Eight readers succeeded with one shared 128,817-token prefix. Eight independent full windows were not demonstrated.

[Method](results/single/concurrent/methods.md) · [Summary](results/single/concurrent/summary.csv) · [Matched jobs](results/single/concurrent/paired.csv) · [Capacity](results/single/concurrent/monitor.csv) · [Kernel timings](results/single/concurrent/tiles.csv)

## Muse Auto

Use `--auto` on a free, dedicated 3090 to select the dynamic profile. This standalone command prints the Docker invocation. Use `--run` only on a free card.

```bash
python3 scripts/single.py --models "$MODELS" --key "$key" --auto
```

The profile uses one text-only server, one DFlash assistant, a 131,072-token limit, eight sequences, a 2,048-token batch, BF16 KV, FlashAttention, TP1 tiles and prefix caching. The vLLM scheduler picks a verification budget of 15 for one through four scheduled requests and 7 for five through eight. Tool waits and prefill scheduling can make the batch size differ from the number of agents. No process restart is needed at the threshold. The pinned DFlash code can still compute a full draft and trim it, so results from fixed K7 cannot be assumed for Auto.

Auto uses 32 GiB for native host KV offload and sets the private shared-memory ceiling to 36 GiB. Override with `--host-cache-gib N`, or use 0 for GPU-only prefix reuse. Active independent contexts still require GPU blocks. The completed host buffer stores reusable prefixes. See the [vLLM offloading guide](https://docs.vllm.ai/en/latest/features/kv_offloading_usage/).

The desktop deployment separately mounts `overlay/muse_desktop.py` as vLLM middleware to preserve JSON health checks, authenticated metrics and compatible queue counters. The standalone entry point stays on loopback and does not manage the production port, credentials, or routing.
