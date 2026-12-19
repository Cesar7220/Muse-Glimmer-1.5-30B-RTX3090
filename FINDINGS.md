# Benchmark notebook

[Overview](README.md) · [Reproduction guide](SINGLE_3090.md)

Experiments are ordered by configuration. A change in workload can move the reported throughput much more than a change in hardware. C1 is one stream. C4 and C8 refer to four and eight simultaneous clients. PP measures fresh input tokens processed per second. Output rates include hidden reasoning where returned by the server.

## Early screening on llama.cpp and muse-inference

The worker rows are historical reference measurements. We repeated the original Muse baseline before trying different weights and speculative decoding. These short random-text tests have a different workload from the coding tests below.

All short rows use llama-benchy 0.4.0, 128 input and 128 requested output tokens, default warm-up, no coherence test, API latency mode, temperature 1, top-p 0.95 and top-k 20. The native engine received those sampling values explicitly. Each mean uses three runs except the two marked with four. Prompts come from random excerpts of the same corpus. Results include reasoning and may end at the cap without a visible answer. C4 means four concurrent requests sharing one GPU. The figure is the harness's generation metric. A separate wall-clock metric in the raw data includes prefill and request overhead.

| Profile or control | Runtime | Draft proposals and sampling | C1 tok/s | C4 tok/s |
|---|---|---|---:|---:|
| Original Muse, as reported | b13409 | Off | 43.1 | 151.7 |
| Original exact AtomicChat Q4_K_M, rerun | b13409 | Off | 43.8 | 151.0 |
| Same AtomicChat file with Meta draft | b13409 | 15 greedy | 73.5 | 140.4 |
| Meta INT4 Q4_K | b13409 | 15 greedy | 80.7 | 158.6 |
| Meta INT4 Q4_K | b13494 | 15 greedy | 85.5 | 158.7 |
| Meta INT4 Q4_K | b13494 | 15 probabilistic | 100.9 | 195.2 |
| Meta INT4 Q4_K, throughput | b13494 | 7 probabilistic | 102.0 | **255.2** |
| Unsloth XL, coding | b13494 | 15 probabilistic | 111.2 | 191.3 |
| Unsloth XL, fast, four runs | b13494 | 7 probabilistic | **119.0** | 252.9 |
| Meta INT4 Q4_K, agent, four runs | b13494 | 7 probabilistic | 93.7 | 199.8 |
| Meta ExecuTorch INT4 | muse-inference 0.1.0rc6 | 15 bundled | 75.3 | 169.3 |
| Original Qwen, as reported | b13409 | 2 MTP | 169.1 | 305.8 |

In a separate temperature-zero test with five runs, the low-effort agent profile averaged **118.0 tok/s C1** and **206.9 tok/s C4**. This matches the decoding temperature used for quality and the example client.

[Early throughput](results/early/speeds.csv) · [Stream timings](results/early/streaming.csv)

## Quality and output budgets on the earlier GGUF setup

The Meta Q4_K pair here ran on llama.cpp b13494 with seven proposals. We kept the historical results separate because the runner, caps and scoring rules changed. The later vLLM Auto deployment has no score on this suite.

| Test | Result |
|---|---|
| Mock function calls | 7/7 with the Meta pair, 5/7 with the native engine |
| 30 questions at low effort | 25/30 using 8,919 completion tokens |
| Same questions at xhigh | 29/30 using 38,195 completion tokens |
| Original coding tasks | 15/15 first attempt in isolated CPU containers |
| Combined 120 cases | 109/120 first attempt, 111/120 after retrying three capped responses |

The earlier worker skipped coding and hit 62 output caps on the 105 remaining questions. The new run hit three. The small suite used a 16,384-token cap and temperature zero. Some correct answers missed exact wording rules, and one low-effort response invented details. Scores retain the original grading.

| Original QA group | Original Muse | Original Qwen | Agent at original cap | Agent after retries |
|---|---:|---:|---:|---:|
| Math | 13/25 | 16/25 | 22/25 | 23/25 |
| Knowledge | 14/20 | 17/20 | 18/20 | 18/20 |
| Instruction | 8/20 | 17/20 | 17/20 | 18/20 |
| Tool-shaped JSON | 5/20 | 16/20 | 18/20 | 18/20 |
| Context retrieval | 6/10 | 10/10 | 10/10 | 10/10 |
| Domain | 9/10 | 9/10 | 9/10 | 9/10 |
| All non-code cases | 55/105 | 85/105 | 94/105 | 96/105 |

The other 105 prompts used the original item caps and temperature zero, with only returned final text scored. The old runner could fall back to reasoning text when a final answer was missing, and its request function did not set a temperature. The historical numbers come from its saved JSON. Differences in weights, sampling, effort and scoring mean the change in QA score cannot be attributed to DFlash alone.

[Per-case outcomes](results/early/qa-cases.csv)

# Matched coding experiments

## First matched run

Each row shows the median client decode rate and the total completion tokens divided by the sum of complete request durations. All rates are tokens per second. The first five rows use temperature 1.0. The tool row counts the response tokens, including reasoning, rather than tool executions.

| Workload | Requests per server | llama.cpp decode | vLLM decode | llama.cpp wall | vLLM wall |
|---|---:|---:|---:|---:|---:|
| Three short code tasks, three seeds each | 9 | 309.2 | **364.6** | 189.2 | **197.3** |
| LRU cache with five requested tests | 8 | 282.3 | **327.5** | 242.4 | **268.9** |
| CSV function, 4,097 input tokens | 3 | 185.9 | **204.0** | 107.5 | **127.4** |
| TCP prose | 3 | 89.9 | **94.9** | **122.3** | 92.3 |
| Mock weather tool | 3 | 291.5 | **341.1** | 99.0 | **123.0** |
| Short code, greedy control | 3 | 364.9 | **486.4** | 230.6 | **286.9** |

Seven of nine short sampled vLLM code requests and five of eight longer LRU requests exceeded 300 tok/s decode. The ratios of total generated tokens after the first to total decode time were 308.2 and 300.5 tok/s. The separate greedy three-task result is a small diagnostic. Speculative bursts and hidden reasoning make short requests sensitive to timing. A single prompt cannot establish a general generation rate.

On the longer CSV task, median request time fell from 7.33 to 6.64 seconds, first streamed output from 2.98 to 2.39 seconds and first visible text from 4.98 to 4.46 seconds. In the shorter LRU sweep, vLLM's median first visible text took 0.70 seconds versus 0.58 on llama.cpp. Different generated lengths affect the wall averages, especially on prose.

Both servers passed all 26 scored checks per setup. These cover 23 generated functions or classes in isolated CPU containers plus three mock weather calls. The function checks ignore generated pytest tests and the weather checks inspect arguments only. No weather service was contacted. The three prose responses per server were timed without a correctness score. No answers hit the output cap.

[Summary](results/single/summary.csv) · [Individual samples](results/single/samples.csv)

## Configuration and measurement

- **llama.cpp** used the existing coding profile on b13494 with Unsloth UD-Q4_K_XL, the matching DFlash-2 assistant, 15 proposals, probabilistic sampling, Q8_0 KV, 65,536 shared context and four slots. Only one request was active.
- **vLLM bf15** used the upstream pinned image, Meta fractional INT4 weights, A8 target, A16 assistant, 15 proposals, BF16 KV, FlashAttention, one 32,768-token slot and 1,024-token prefill chunks. The text-only server loaded 15.48 GiB of model data. Both engines fully offloaded the model. Different weight formats, caches and schedulers make this a comparison of complete setups.
- **Matched inputs** used the upstream code prompts, a fixed series of eight unique request tags for the LRU sweep, the prior CSV workload, one prose prompt and one mock tool. The client reused seeds, temperature 1.0, top-p 0.95, top-k 64, low reasoning and a 2,048-token output budget. The greedy tests only changed temperature to zero. Prompt cache reuse was disabled on both engines. Request hashes exclude the model alias and llama.cpp's cache switch. The same seeds can produce different answers in each backend.
- **C1** means one streaming chat request at a time. Each group excludes a one-word warmup. Client decode is completion tokens minus one divided by time from first to last nonempty reasoning, content or tool delta. This follows the upstream suite. It includes reasoning and may count several tokens arriving in one chunk. The wall rate includes prompt processing and all response time. It excludes server startup and the client's between-request bookkeeping. All timing spikes remain in the data. On the initial vLLM run, compiling extra kernels pushed one short request's first token to 1.09 seconds. Model startup took 74 seconds.

## Tuning and repeat run

Each entry gives **median decode / wall rate** in tok/s. The second window reused the same nine short requests and eight tagged LRU requests. It added a temperature-zero pass over those same eight LRU prompts. Each profile passed all 25 implementation checks.

| Profile | Short code | LRU with tests | LRU with tests, greedy |
|---|---:|---:|---:|
| llama.cpp coding | 317.8 / 193.2 | 284.0 / 243.6 | 296.0 / 258.5 |
| vLLM q15, INT8 KV and Triton attention | 384.2 / 196.6 | 319.8 / 269.2 | 302.0 / 272.3 |
| vLLM tuned, BF16 KV and FlashAttention | 368.8 / 225.2 | 329.5 / 270.6 | 336.0 / 288.0 |

**The tuned profile led the repeat C1 coding test.** It had the fastest wall rate across the three repeated workloads. On the sampled LRU sweep it generated 4,456 tokens in 16.47 seconds of request time. Five of eight requests exceeded 300 tok/s decode, and the pooled decode rate reached 302.3 tok/s. The fastest observed wall rate across these groups was 288.0 tok/s in the greedy LRU control. The exact tuned variant was tested on code. The broader results above used the original BF16 kernel choices.

The INT8 run used less cache memory per token and had the highest median short-code decode. Its short-code wall measurement includes a one-time 1.10-second wait to first token on a request that reused a compiled shape in the subsequent BF16 run. Both profiles were limited to 32,768 tokens. Reported GPU pool capacity isn't a tested request length.

The [TP1 tile measurements](results/single/tiles.jsonl) cover full-width target and assistant projections with 16 rows. All 50 synthetic alternatives and baselines matched their reference outputs on the measured inputs. Projected target kernel time fell from 20.53 to 20.51 ms and assistant time from 2.99 to 2.88 ms. The flag changes three assistant tiles and the target output head. The two BF16 runs generated identical text and reasoning for all 17 shared sampled code requests. The change in LRU wall rate from 268.9 to 270.6 is small enough that run variation could account for it. The compile cache was warmer in the second run. The main gain came from changing the serving setup.

Across both windows, all 127 assessed responses passed and the six prose responses finished. The 133 timed responses represent 37 distinct combinations of prompt and generation parameters, including seeds. They are repeated measurements on a small suite. All paired inputs had matching prompt token counts. The script verifies the normalized request hashes.


# One stream with a 128K limit

## Cold prompt processing

PP is the server's rate for processing fresh input tokens. Client PP divides the input count by time to the first nonempty streamed delta, including any reasoning. The times below include API and scheduling overhead. Reused tokens are excluded from these cold results.

| Model and target KV | Prompt tokens | Server PP, tok/s | Client PP, tok/s | First token |
|---|---:|---:|---:|---:|
| Qwen4-35B, CSV | 4,776 | **3,463** | 3,384 | **1.41 s** |
| Muse BF16, CSV | 4,101 | 1,763 | 1,719 | 2.39 s |
| Muse INT8, CSV | 4,101 | 1,635 | 1,595 | 2.57 s |
| Qwen4-35B, event log | 129,268 | **3,070** | 3,067 | **42.15 s** |
| Muse BF16, event log | 129,434 | 1,372 | 1,369 | 94.55 s |
| Muse INT8, event log | 129,434 | 856 | 855 | 151.35 s |

The CSV rows are medians of three requests with the same text across models. Tokenizers and chat templates produce different lengths. The event log ran cold once per profile. Both Muse profiles used the same 418,309-character archive. Qwen counted 169,956 tokens before the chat template for that prompt, so its archive was shortened at a line boundary to 318,090 characters. Its 156.7 tok/s decode is a single observation at similar depth with less text. The same coding instruction and seed were preserved.

On the [previous 32K paired run](SINGLE_3090.md), the identical 4,097-token Muse CSV prompt yielded 1,712 client PP with vLLM and 1,375 with llama.cpp. The llama.cpp server itself measured 1,413 PP.

## Single-request generation

The 24 GiB RTX 3090 stayed at its existing 300 W limit. Both text-only servers used the Meta INT4 target, INT8 activations, one sequence, single-GPU kernel settings, DFlash-2 with 15 proposals, BF16 draft KV, prefix caching, and 1,024-token prefill chunks. The target KV comparison also changes attention backends. BF16 used FlashAttention and INT8 used Triton. The API reported 131,072 tokens for both. That limit includes the response.

| Workload | Runs per profile | BF16 median decode | BF16 at least 300 | INT8 median decode | INT8 at least 300 |
|---|---:|---:|---:|---:|---:|
| Short coding prompts | 9 | **395.0** | 8/9 | 388.6 | 7/9 |
| LRU cache plus five tests | 8 | **340.4** | 7/8 | 316.7 | 5/8 |
| CSV function at 4K | 3 | **177.7** | 0/3 | 155.3 | 0/3 |
| LRU cache plus tests after the long log | 5 | **131.5** | 0/5 | 92.7 | 0/5 |

Rates are output tokens per second from the first to the last streamed delta. On BF16, the pooled rates including prompt and response time were 219.4 tok/s for short code and 285.8 for the short-input LRU requests. The first loaded BF16 request spent 99.30 seconds generating 615 tokens including the 94.55-second wait to first token. Reusing 129,280 tokens cut the median wait on the next four requests to **0.39 seconds**. Those requests still decoded at 117.8–145.0 tok/s.

The short and loaded LRU workloads let us separate draft acceptance from the cost of each step. BF16 accepted 54.5% of proposed tokens in the short group and 57.0% with the log loaded. Approximate streamed decode time per speculation round rose from 28.4 to 71.9 ms. At 9.55 generated tokens per round, 300 tok/s would require around 31.8 ms per round. INT8 took 102.8 ms. These are group-level observations from stream timing and server counters. They do not identify an individual slow GPU kernel.

Both Muse profiles recovered all three reference strings exactly from 130,524 input tokens. The references were near positions 6,800, 63,800 and 120,600 in a generated event log. Retrieval on one cached document is a limited check. The independent implementation tests passed all 25 code samples on each Muse profile and all four Qwen controls. The evaluator initially selected Qwen's longer test file. Rechecking the implementation consistently across models resolved that mismatch. The [methods](results/single/128k/methods.md) explain the cache-miss rule and separate checks.

## Representative agent work

Each model received the same prompts and local file tools. The four review tasks used frozen project records and source files. The patch job read a real extraction function from the evaluation harness, submitted code to a disposable networkless test container and reported results. These calls ran directly against the two local servers. They exclude gateway and routing time. The longest agent prompt was 7,729 tokens. The near-full window was tested separately.

| Job | Qwen standard | Qwen fast | Muse BF16 | Muse INT8 |
|---|---:|---:|---:|---:|
| Review UI rendering blank-answer handling | 3.95 s | 3.57 s | 3.98 s | 4.54 s |
| Triage Qwen recovery from saved evidence | 3.00 s | 2.97 s | 3.43 s | 3.41 s |
| Audit a single-GPU benchmark | 3.91 s | 2.95 s | 3.56 s | 3.76 s |
| Trace launcher settings across files | 13.25 s | 10.58 s, failed | 11.47 s | 13.24 s |
| Fix Python code extraction and run 16 tests | 25.27 s, capped | 22.02 s, failed | 12.53 s | 15.93 s |
| **Jobs passed** | **4/5** | **3/5** | **5/5** | **5/5** |
| **Total seconds including failed jobs** | **49.37** | **42.09** | **34.96** | **40.88** |
| Output tokens including reasoning and tools | 7,456 | 6,389 | 4,613 | 4,903 |
| Pooled decode tok/s | 168.5 | 183.7 | **191.5** | 170.2 |
| Output tok/s including prompts, tools and tests | 151.0 | 151.8 | 131.9 | 119.9 |

BF16 needed fewer tokens. It finished the four read-only jobs in **22.44 s** versus **24.10 s** for standard Qwen. Those four passed on both. The patch accounts for most of the overall difference. Each Muse profile passed all 16 regression cases on its first submission. Qwen standard used up the 4,096-token turn budget before testing a patch. A separate 12,288-token retry took 39.35 seconds and exhausted eight turns after seven failed test submissions. That retry is excluded from the totals.

Each job ran once per profile. All used greedy sampling, eight turns at most and low reasoning effort, except the Qwen fast control which disabled thinking. The review checks assess required fields and evidence. They allow incidental errors, including a factually incorrect aside in Qwen's benchmark summary. The fast control's audit passed on manual review after the original checker missed a valid explanation. See [per-job verdicts](results/single/128k/agent-jobs.csv). No proposed patches were applied.

[Speed distributions](results/single/128k/speeds.csv) · [Per-turn timing](results/single/128k/turns.csv) · [Cold and cached requests](results/single/128k/loaded.csv)

# Eight-slot profiles

## Work resembling the day-to-day agent queue

Each run uses the same local file contents, first messages, tool definitions, seeds, order and output limits. Histories diverge after the first answer. The 104 jobs consist of eight varied engineering reviews and fixes and 96 shorter variations on four tasks. C4 ran before C8. Prefix caching remained enabled across waves, so C8 benefits from more reused context. These timings describe a replay of the workload against local APIs. They exclude startup, routing and live orchestration.

| Server | Clients | Strict passes | Elapsed | Passes/min | Median / p95 job | Aggregate output tok/s | Valid calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 4 | 99/104 | 93.70 s | 63.4 | 2.28 / 4.88 s | 192 | 253/253 |
| Muse K15 | 4 | 104/104 | 111.77 s | 55.8 | 3.07 / 5.68 s | 255 | 273/273 |
| Muse K7 | 4 | 104/104 | 111.85 s | 55.8 | 3.34 / 5.79 s | 254 | 273/273 |
| Qwen | 8 | 98/104 | 70.88 s | 83.0 | 3.79 / 7.15 s | 253 | 254/254 |
| Muse K15 | 8 | 104/104 | 74.19 s | 84.1 | 4.03 / 7.42 s | 384 | 273/273 |
| Muse K7 | 8 | 104/104 | 68.57 s | 91.0 | 4.14 / 7.04 s | 415 | 273/273 |

For the 98 C8 jobs that both K7 and Qwen passed, Qwen finished 81 sooner. Muse's longer responses account for some of the gap. K7 generated 28,426 total completion tokens against 17,933 for Qwen across the 104 jobs. Even a large lead in aggregate tokens per second can translate into a small lead in elapsed time. The patch and other time-consuming jobs determine when a wave drains.

| Server | Core eight at C4 | Core eight at C8 | Refilled C4 queue | Refilled C8 queue |
|---|---:|---:|---:|---:|
| Qwen | 8/8 in 30.7 s | 7/8 in 20.0 s | 30/32 in 34.3 s | 30/32 in 36.0 s |
| Muse K15 | 8/8 in 31.3 s | 8/8 in 19.7 s | 32/32 in 33.8 s | 32/32 in 31.6 s |
| Muse K7 | 8/8 in 25.9 s | 8/8 in 13.4 s | 32/32 in 31.1 s | 32/32 in 24.9 s |

The core jobs cover UI rendering, Qwen recovery, a benchmark review, a launcher review, dashboard context, capacity planning, tool evaluation and a Python parser repair. Each refill pool immediately assigns the next job to the first available worker. Repeats do not add new independent cases.

### What actually failed

Qwen missed the same five dashboard output contracts at C4 and C8. Four included prose after valid JSON and one used the wrong key for correct cost figures. At C8 Qwen also answered that two additional passing tests would raise a 5/7 score to 98%. With the two failures retained, the actual requirement is 93 more passes. Both Muse profiles got this right. The 100% valid-call rates cover tool names and argument schemas. They do not imply 100% task correctness or establish reliability on unfamiliar tools.

The original Python patch checker ran 16 held-out cases. All three configurations passed them in both fixed waves and refill tests. After inspecting the submissions, I checked malformed fence information strings and nested openers inside an unfinished outer block. Qwen’s fixed C8 submission failed both extra cases. Its refilled C4 submission failed the second. Both Muse settings passed the additional checks throughout. These were selected after review and leave the original scores unchanged. A K15 submission also included a self-test weakened by an unconditional true branch. Independent checks determined the outcomes.

## Coding and prompt processing

| Server | C1 LRU decode | C1 LRU wall | Fixed C4 / C8 | Refilled C4 / C8 | 4K CSV decode | Cold PP | First token |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 195 | 189 | 373 / 499 | 383 / 497 | 175 | 3,476 | 1.40 s |
| Muse K15 | 329 | 292 | 567 / 715 | 552 / 658 | 184 | 2,444 | 1.73 s |
| Muse K7 | 216 | 200 | 461 / 657 | 521 / 697 | 151 | 2,427 | 1.74 s |

Rates are tokens per second. C1 decode pools three first-to-last stream intervals. Wall rates include prefill and the last worker finishing. C4 and C8 coding rates are aggregate wall rates across simultaneous LRU-with-tests requests. A continuously refilled pool handled 16 more requests at each concurrency. The CSV prompt has identical text but uses 4,777 Qwen tokens or 4,101 vLLM Muse tokens. Its PP and first-token values are medians across three cold prompts. These tests include reasoning.

K15 cleared 300 during C1 decode only for the shorter coding workload. All three profiles passed 51/51 extracted LRU implementations in independent CPU sandboxes after separating bundled test scaffolding. One Qwen response reached the length cap after emitting usable code. For CSV, both fork profiles passed 3/3. Qwen passed one, and two were unscored because their imports were restricted. These checks do not measure the quality of generated tests. This small set repeatedly exercises one LRU specification.

The [earlier C1 test](results/single/128k/methods.md) measured 131.5 tok/s median on coding after 129,434 input tokens. The short-prompt target has not been demonstrated at that depth.

## 128K capacity and stability

The ordinary agent prompts peaked below 8K. On the matched independent retrieval prompts, Qwen and the two Muse profiles all passed 4/4 and 8/8. The same text consumed 125,236 and 122,482 tokens total in Qwen. Each Muse request was about 23.6K at C4 or 11.6K at C8. Qwen finished the waves in 37.8 and 37.6 seconds. Both Muse profiles took about 42 and 41 seconds.

With one shared 128,817-token document, K7 took 76.3 seconds to answer the first cold query. It then passed 4/4 in 2.25 seconds and 8/8 in 6.60 seconds. K15 passed in 2.76 and 6.81 seconds after a 76.1-second cold query. The C8 waves reused 1,030,144 logical input tokens and computed only 392 new ones each.

**Four or eight independent full windows remain unverified.** The K15 and K7 runtime estimates were 304,622 and 310,745 cache tokens, enough for about two independent full windows. The slower INT4 cache screen estimated 1,010,618 tokens, below the 1,048,576 required for eight full windows. The independent near-limit stress run was never started. Neither finalist reported a preemption or transport error. The highest sampled temperature was 80 °C. No 24-hour stability run was performed.

## Magnitude comparison, stopped early

[Magnitude 0.3.41](https://github.com/magnitudedev/magnitude/releases/tag/%40magnitudedev%2Fcli%400.3.41) served the official Q4 QAT GGUF at 131,072. The local stream reported proposals and accepted draft tokens, confirming DFlash2. Its automatic placement and GGUF representation differ from the fork's TP1 fractional INT4, INT8 activation and BF16 KV setup. Treat this as a comparison of complete serving setups.

Magnitude measured 172 tok/s C1 pooled decode, 194 C4 and 143 C8 aggregate wall throughput on the matched LRU controls. Cold PP was 1,396 tok/s. It completed the first four agent jobs correctly in 32.4 seconds. Testing ended before the full suite. There is no full agent score or independent code grade for Magnitude. Its partial results are identified separately in the [measurements](results/single/concurrent/summary.csv).

[Full results](results/single/concurrent/summary.csv) · [Paired scores](results/single/concurrent/paired.csv) · [Kernel selection](results/single/concurrent/tiles.csv) · [Scoring and workloads](results/single/concurrent/methods.md)

## Deployment acceptance

The deployed profile used 2,048 batched tokens, eight sequences, BF16 KV, 77 selected TP1 overrides and a 32 GiB CPU cache with 36 GiB shared memory. Startup took 76.5 seconds in the acceptance run. A single process answered waves of 1, 4, 5, 8 and 1 requests. A mock tool call, authenticated metrics and local API routing also passed. The engine registered 300,030 GPU KV positions. We observed 36 MiB transferred to host memory. Recovery after eviction, a reboot, a 24-hour soak and eight independent full windows remain unverified.

## Reproduction limits

The repository includes the coding and synthetic long-log replay clients. The engineering replays used private project files. We publish scoring rules, timing records, job families and aggregate outcomes with generic labels. Private inputs and generated answers are excluded, so exact agent and historic QA replays require the original fixtures. No new benchmark was performed for this publication.

Check the headline figures against the included tables with `python3 tests/verify_results.py`. This checks arithmetic and consistency without loading a model. It cannot independently grade the excluded private answers.
