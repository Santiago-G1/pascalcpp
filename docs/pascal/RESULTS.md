# Results

Everything below was measured on the hardware described in the README, with the protocol in [METHOD.md](METHOD.md). Where a number is arithmetic rather than measured, it says so.

## Throughput

Reference model: 27B-class hybrid (gated delta net), Q4_1 weights, q8_0 KV, `-sm tensor -ts 1,1`, ubatch 1024, MTP n-max 2, `-fa on`.

| Test | Result | Conditions |
|---|---|---|
| `pp2048` | **442.6 t/s** | 4 reps; ceiling ~469 t/s |
| Prefill at 20k | 318-320 t/s | production request |
| Prefill at 90k | ~273 t/s | production request |
| Prefill at 246k | 203.2 t/s | 257,398 tokens, no OOM |
| `tg256` | **31.7-32.1 t/s** | seed 42, greedy |
| Decode with MTP, prose, 262k | 36.3 t/s | 62 % draft acceptance, n-max 2 |
| Perplexity | 2.6485 ± 0.0208 | q4_1, KV q8_0, 30 chunks |
| Model load | 68-80 s | cold page cache |

An earlier version of this table carried 323 t/s of prefill and 72 t/s of decode. Those were not measurements of this setup and are withdrawn: 72 t/s of plain decode is not reachable for a 27B at Q4_1 on two P100s, where the weights alone are 16.6 GB and the measured decode is 31.7-32.1 t/s (with MTP, 36.3).

## Where an interactive turn goes

A cached turn with 14 new tokens costs **355-362 ms**. What is inside it, from the phase marks and from measuring the state copies on their own:

| Part | Cost | Why it cannot simply be removed |
|---|---|---|
| State traffic (one save + one restore of ~150 MiB) | **139 + 86 ms** | This is what makes the next turn reuse the prefix. With `ctx-checkpoints 0` the turn drops to 168 ms but the next one reprocesses the whole conversation (~5 s) |
| Two decode batches | ~110 ms | The batch is split 4 tokens before the end so a checkpoint can exist with `pos_max < pos_next`, which is what the restore search requires |
| Everything else | ~25-30 ms | sampler, HTTP, chat layer |

Two other numbers appear in this file and in [ROADMAP](ROADMAP.md), and they measure different things:

- **176 ms** (two 88 ms copies) was an early per-checkpoint estimate. The same work counted per turn is the 139 + 86 ms above.
- **136 → 104 ms** is the *standalone* restore path measured while trying to batch the synchronisations. It is not the in-turn restore, and it is why that attempt looked like a win in isolation and moved nothing on the turn.

What the copies do is set by the link: ~1.7 GB/s aggregate against a ~1.5 GB/s ceiling for the half that crosses the x4 card, so the cost is the wire, not the code.

## Nulls

Some of these were measured before this deployment moved from the inherited Q6_K/q4_0 configuration to Q4_1 with a q8_0 KV; where the number only makes sense in that earlier setup, the row says so. Each was implemented or configured, measured, and discarded. They are listed so nobody spends another night on them.

| Candidate | Result |
|---|---|
| AllReduce decode path (knobs, block count, backoff, pool depth) | already at the link floor: 64 exchanges × ~29 µs = 1.86 ms/token, floor ~1.7 ms. Five separate nulls on its own knobs |
| Copy-engine path for 20 KB batch-1 exchanges | null (72.4 vs 72.3 t/s — measured on the inherited Q6_K/q4_0 configuration, before this deployment switched to Q4_1/q8_0) |
| `GGML_CUDA_GRAPH_OPT=1` | null |
| P2P on/off | null |
| Batch size 1024 vs 2048 | null |
| GEMM fold raster 2/4/8 | null |
| `GGML_CUDA_FA_SASS=0` | null |
| 512-thread fold GEMM | −3.7 % |
| MTP prefill crop | null |
| Q4_1 dequant with 16-byte stores | null (kernel time is not wall time: it overlaps the copy stream) |
| Backend sampling (`LLAMA_ARG_BACKEND_SAMPLING=1`) | bit-identical output, **+0.25 %**: null |
| Tokenizer unicode patch (#33164) | 2.26× on its stage, but ~6 ms per 30k tokens: below the bar |
| Chat template render | 1.5 / 7.1 / 17.3 ms for 1 / 40 / 120 messages: not the bottleneck |
| Router overhead | +5.3 ms: not the bottleneck |
| Checkpoint prefault off | null (288 vs 285 ms) |
| `LLAMA_CKPT_USER_SPLIT=0` | null on latency, but it **moves the canary hash**: do not use it as a control |
| Removing the n−4 batch split | −110 ms on one turn, +165 ms on the next: net worse, and it moves the canary |
| Checkpoint after the last decode | net +139 ms: the restore search rejects a checkpoint whose `pos_max == pos_next` |
| Skipping the restore when nothing needs rewinding | never fires: the prefix comparison cuts before the previous response |
| `ctx-checkpoints 0` | turn −53 %, but the next turn reprocesses the conversation (~5 s) |
| Evicting the superseded checkpoint | the server already replaces the index, but still copies twice; the guard never fires |
| Caching the state in VRAM (`ON_DEVICE`) | works, but **2.1× slower** (770 vs 358 ms): the `mbufs` machinery dominates, not the synchronisations |
| Batching the state copies | the standalone restore path went 136 → 104 ms, but the user-facing turn did not move (355 vs 358). The 139 + 86 ms above is the in-turn save and restore, a different measurement; see the note under that table |
| Porting GDN replay (#31669) | −289 MiB VRAM and a latent bug fix, **not** latency; it would grow the checkpoint by ~10 MiB and add 144 transfers |
| Moving GPU1 to an x16 slot | impossible: the board has no free PCIe port |

## The changes in this branch, one by one

These are the commits above the base snapshot. The column on the right says where the number comes from: **measured** here with the protocol in [METHOD.md](METHOD.md), taken from the proof-of-work log of the machine that runs it, or **none**, which means the change is plumbing, opt-in, or not exercised by the served model.

| Commit | Effect | Where the number comes from |
|---|---|---|
| build fixes (attention kernels) | two of the base's four compile breaks | measured: `0162ff450` fails in `fattn-vec.cuh` and `fattn-q4p.cuh`; the other two are dangling `LLM_ARCH_ZAYA1` and `LLM_ARCH_KOKORO` references, cleared by the last commit |
| vmad dp4a | decode 39.88 → 40.42 t/s (+1.4 %), prefill flat, canary identical | measured: ABBA, seed 42, 2×P100, 4 arms |
| block formats | — | none: no backend selects them, and the SoA pair does not work; see KNOWN-ISSUES |
| loader SoA repack | — | none: opt-in, `LLAMA_Q4_1_SOA=0` in the served config |
| convert/copy/getrows | — | none: plumbing |
| mmq/mmvq SoA | — | none: only reachable through the repack |
| 128-value KV blocks | — | none: candidate, the served KV is q8_0 with 32-value blocks |
| indexed bias | — | none: graph API, unused, and no backend reads it |
| vmm trim | 15,005 → 14,585 MiB per card after a 90k request | measured: production, per-card readings before and after |
| gdn state gather | GET_ROWS 367.6 → 152.1 ms, GATED_DELTA_NET 396.2 → 419.3 ms, net −0.46 ms per verify pass; −0.37 ms more with the conv gather | measured: op profile, same pass count, text byte-identical at 2k and 260k |
| checkpoint dedup | short turns 279 → 194 ms (−31 %); neutral at 14 tokens (356 → 359 ms) | measured: ABBA, canary and perplexity identical |
| router without a context | −512 MiB of driver memory | measured: VRAM after restart |
| draft length by depth | off by default; when enabled, n-max 2 near the start and 1 beyond `LLAMA_SPEC_NMAX_DEEP_AT` | the fork measured n-max 3 at +6.2 % at 90k but -10 % at 32k, which is why the switch is by position; the two acceptance guards are always on |
| build without ui assets | — | none: build only |
| arch table | — | none: inherited from the production tree, flagged |

## VRAM

Wins that are in the base fork and that this project keeps:

| Change | Freed |
|---|---|
| VRAM pool trim (`LLAMA_TRIM_VRAM=1`) | −420 MiB per card |
| Embedding service on CPU | −942 MiB |
| Meta compute buffer, per-device sizing | ~120 MiB per card, but costs +25-35 ms per graph rebuild: not worth it while 2 GB are free |
