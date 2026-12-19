# Muse Glimmer 1.5 30B on one RTX 3090

A single **24 GiB RTX 3090 at 300 W** running Meta INT4 weights, vLLM and DFlash-2. This repo includes the 128K Auto launcher, kernel settings, benchmark clients and measurements from December 19, 2026.

[Setup guide](SINGLE_3090.md) · [Benchmark notebook](FINDINGS.md) · [Measurements](results/single) · [Upstream project](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090/tree/8c15c4dab02d61d359b115b0883579f51a4b85d5)

## What does it feel like to use?

**If you ask for a small piece of Python**, the first output arrived in about a fifth of a second. Across nine short coding requests the median generation speed was **395 tokens per second**. A token is a small piece of text. The model also spends tokens thinking, so the first thing you see on screen can arrive later.

**If you give it a real bug**, a more useful measure is how long you wait for working code. In one test, Muse read a Python function, submitted a fix and passed 16 tests in **12.53 seconds**. It took **34.96 seconds** to finish all five tasks below, one after another.

| What we asked it to do | Muse | Qwen4 35B |
|---|---:|---:|
| Review why an answer might appear blank | 3.98 s | **3.95 s** |
| Work out if a service had recovered | 3.43 s | **3.00 s** |
| Check a benchmark for mistakes | **3.56 s** | 3.91 s |
| Trace settings through three source files | **11.47 s** | 13.25 s |
| Fix the Python code extractor and run tests | **12.53 s** | 25.27 s, output limit reached |

One attempt per task. These were [local replays](results/single/128k/agent-jobs.csv) using frozen files and isolated tests. They left the original projects untouched.

**If you paste a huge log**, waiting for the model to read it dominates the first answer. A fresh 129,434-token log took **94.55 seconds** to reach the first output. With most of that log already in memory, follow-up questions started in about **0.39 seconds**. Generation while working with that much text was around **131.5 tokens/s**.

**If eight workers share the card**, they can finish more work together. Muse handled 104 engineering jobs in **68.57 seconds**, passing all 104 checks. Qwen took 70.88 seconds and passed 98. Qwen finished 81 of the 98 mutually successful jobs faster. Muse gained time on the slower jobs that held up the group.

My takeaway is to use Muse for batches of coding and review work. For a quick individual review or a large new document, Qwen remained competitive and often responded sooner.

## Where the big speed numbers come from

| Test | Tokens/s | What the number counts |
|---|---:|---|
| Short code, one request | **395.0** | Median during generation, 9 runs |
| Implement an LRU cache and tests | **340.4** | Median during generation, 8 runs |
| Same eight LRU requests | **285.8** | Total output divided by full request time |
| Code after a 129K prompt | **131.5** | Median during generation, 5 runs |
| Eight simultaneous LRU tasks | **715** | Combined output over elapsed time, fixed batch |
| Eight workers, engineering replay | **415** | Combined output including tool waits and time for the last worker to finish |

The first four rows used a dedicated one-request K15 profile. The last two used fixed K15 and K7 respectively. **Auto passed functional checks at 1, 4, 5, 8 and 1 concurrent requests. The full speed suite was run on fixed profiles.** All rates include reasoning. The engineering replay has eight varied jobs and 96 variations on four templates. It excludes the chat UI, router and external network.

## How Auto works

DFlash-2 proposes several tokens in advance. The main model checks them together. A longer guess can help on predictable code, while checking fewer tokens worked well in our busiest engineering queue. The [launcher](scripts/single.py) chooses the verification budget on each scheduler step without reloading the model.

| Scheduled requests | Budget | Why we chose it |
|---|---|---|
| 1–4 | K15 | Strong single-stream coding and four-worker code throughput |
| 5–8 | K7 | Fastest eight-worker engineering replay and refilled coding queue |

The scheduler counts active requests, so an agent waiting on a tool may drop out of the batch. The pinned engine can compute a full draft before trimming it. The crossover at five is a deployment choice, with throughput measured at four and eight.

**128K is a per-request limit including the reply.** The deployed GPU cache reported 300,030 token positions. Eight workers successfully read one shared long document in the fixed-profile tests. Eight unrelated full 128K conversations would need over a million positions. The optional 32 GiB host cache stores reusable prefixes. We saw data move to RAM, but did not verify restoration after eviction.

## Run it on your own card

Use Linux, a free 24 GiB GPU, Docker with NVIDIA Container Toolkit, Python 3.11+, Bash and curl. The tested driver was 595.112.07. Allow about 21 GiB for checkpoints plus room for the container image and compilation caches. The default host tier needs at least 36 GiB of available system RAM. Use `--host-cache-gib 0` on a smaller host.

```bash
git clone https://github.com/Cesar7220/Muse-Glimmer-1.5-30B-RTX3090.git
cd Muse-Glimmer-1.5-30B-RTX3090
python3 tests/test_single_offline.py
export MODELS="$PWD/../vllm-models"
python3 scripts/fetch_single.py "$MODELS"
bash scripts/convert.sh
umask 077
mkdir -p cache
key="$PWD/cache/api.key"
test -s "$key" || python3 -c 'import secrets; print(secrets.token_hex(32))' > "$key"
python3 scripts/single.py --models "$MODELS" --key "$key" --auto --run
```

From another terminal in the repository, try a local request.

```bash
curl -sS http://127.0.0.1:18049/v1/chat/completions \
  -H "Authorization: Bearer $(cat cache/api.key)" -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b","reasoning_effort":"low","messages":[{"role":"user","content":"Write a Python function to merge overlapping intervals."}],"max_tokens":1024}'
```

The public launcher binds to localhost. The deployment also sets low reasoning effort by default and loads [optional health and metrics middleware](overlay/muse_desktop.py). The example requests low effort explicitly. Private routing, machine identifiers, credentials, project files, generated conversations and model weights are excluded.

See the [setup guide](SINGLE_3090.md) for fixed profiles and repeatable tests. See [the full findings](FINDINGS.md) for quality scores, cold prompt speeds, failed runs, concurrency tradeoffs and limitations.

## Credit

Based on [Tech2wild’s dual-3090 project](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-vLLM-2x-RTX3090). The single-card changes include TP1 kernel selection, 77 measured overrides, an adaptive launcher and new benchmarks. This is an independent community project. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for attribution. Obtain model weights separately under their applicable terms.
