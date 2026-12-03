# llama.cpp for two Tesla P100

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) with CUDA work for **Pascal (sm_60)**, which upstream leaves on generic paths.

This branch is not a showcase: it is the tree that runs on one machine — the author's live server, one user, two P100s, a 27B hybrid at Q4_1 with a q8_0 KV cache and a 262144-token window — imported commit by commit so the delta can be read and checked. The record of what was measured, and of what failed, is in [docs/pascal/](docs/pascal/README.md).

The numbers below are from that server's own records. The published tree was verified by building it and by comparing tree hashes, **not** by re-running the benchmarks; [KNOWN-ISSUES.md](docs/pascal/KNOWN-ISSUES.md) says what that means.

## Results

Measured on the hardware described in the next section.

| | value | how |
|---|---|---|
| prefill, `pp2048` | **442.6 t/s** | 4 reps; the measured ceiling is ~469 |
| prefill at 20k / 90k / 257k | 318-320 / ~273 / 203.2 t/s | served configuration, single requests from the live server's log (unpublished trace); the 257k point is a 257,398-token prompt |
| decode, `tg256` | **31.7-32.1 t/s** | seed 42, greedy, no speculative decoding |
| decode with MTP, prose at 262k | **36.3 t/s** | 62 % draft acceptance, n-max 2 |
| perplexity | **2.6485 ± 0.0208** | q4_1 weights, q8_0 KV, 30 chunks; the quality gate |
| VRAM | 13.6 / 14.4 GiB on GPU0 / GPU1 at rest; a 90k request takes both cards to 15,005 MiB and the vmm trim brings them back to 14,585 MiB | weights + KV at 262144 + projector |
| interactive turn | 355-362 ms | 14 new tokens on a warm prefix; 225 ms of it is state traffic |

The inherited guide in [`p100-docs/`](p100-docs/README.md) belongs to a different branch and a different configuration — Qwen3.8-27B at Q6_K with a q4_0 KV cache and a 2048 ubatch, against this one's Q4_1 with q8_0 KV and 1024. **None of its numbers are this tree's**: not the higher prefill (up to 493 t/s), not the decode (33.2 t/s), not the MTP figure (54 t/s), not the perplexity (2.6101) and certainly not its gate band. Both sets are correct measurements of two different setups; do not mix them.

## The setup, and what it rules out

Two Tesla P100-PCIE-16GB (GP100, sm_60), CUDA 12.8. Every number on this page was taken there, and the constraints are the reason several obvious optimisations are absent.

| Constraint | Consequence |
|---|---|
| **No P2P between the cards.** Tensor split exchanges every layer through the host | The AllReduce is 64 exchanges × ~29 µs = **1.86 ms/token**, against a floor of ~1.7 ms. Five separate nulls on its own knobs measured flat |
| **GPU0 is on PCIe Gen3 x16, GPU1 on the PCH's Gen2 x4**: 9.96 vs **1.50 GB/s** pinned copies (75 copies with a sync each) | The recurrent state is split 1:1, so half of every save crosses the x4 link: **139 ms to save + 86 ms to restore** per turn |
| **The board has no free PCIe slot.** GPU1 cannot be moved to an x16 slot, now or later | The x4 link is a permanent floor, not a configuration mistake. "Put the card in the other slot" is not available |
| **16 GiB per card, and the context is a requirement, not a tuning** | 262144 tokens at q8_0 KV = 8.7 GiB on top of 16.6 GB of weights: 13.6 / 14.4 GiB used at rest, 15,005 MiB per card after a 90k request, 14,585 MiB once the vmm trim runs. The KV must stay `q8_0` or `f16` |
| **One user, one slot** | No batching under load, no multi-tenant numbers. Throughput here is latency, not aggregate |
| Achievable bandwidth is ~605 GB/s per card, not the 732 on the sheet; long prefill runs against the power cap (~1290 MHz at 175 W) | Decode runs at 87-93 % of its measured floor. There is no bandwidth left to win |

The measurement rules that follow from this hardware are in [METHOD.md](docs/pascal/METHOD.md), and they matter as much as the numbers. Under ABBA with both starting temperatures recorded, the noise is ±0.2 % and a change is adopted at **≥1.5 %**. Across sessions the thermal drift alone reaches ~2 %, so a difference below that, measured with the cards at different temperatures, is not evidence of anything.

## What works, and what does not

The 15 delta commits in this branch are not all wins. Publishing only the wins would make the branch useless to anyone who tries to enable them.

| Change | State |
|---|---|
| `vmad` dp4a emulation | works, bit-exact, **+1.4 % decode** |
| checkpoint dedup (`LLAMA_CKPT_DEDUP`) | works, **−30.5 % on short turns**, neutral on ~14-token messages |
| VMM pool trim (`LLAMA_TRIM_VRAM`) | works in this configuration, **−420 MiB per card** after a long request. It does not make the device current before `cuMemUnmap`, and the meta-backend forwarding looks up a name nothing registers: both latent, see KNOWN-ISSUES |
| GDN state read in place | works, −0.83 ms per verify pass, text byte-identical. The index array is 16 KiB per device with a thread-local cursor, so two contexts driving the backend can collide, and the optimisation silently stops applying past 4096 tokens in a graph |
| router without a CUDA context | works, **−512 MiB** of driver memory (this one is in the branch; the base fork's win is the AllReduce) |
| draft length by depth + acceptance guards | the guards are always on; the depth switch is **off** by default and stays off unless you set it |
| `q4_1_soa` (`LLAMA_Q4_1_SOA`) | **does not work as published.** The loader writes tensor-wide planes, the MMQ and GET_ROWS kernels read row-local ones, and MMQ never reads half of each block. Off by default and never enabled in production |
| 128-value KV blocks (`q8_0_128`, `q6_0_128`) | compile, and flash attention supports them, but the tile path mis-reads when a K chunk is 64 values wide. Not used; the served KV is q8_0 with 32-value blocks |
| indexed bias on the attention mask | API only: no backend reads the extra sources, so a model that asked for it would silently get attention without the bias |
| build fixes (two attention kernels, two dangling enums, UI assets) | required to compile at all; see [KNOWN-ISSUES.md](docs/pascal/KNOWN-ISSUES.md) |

The full list, with file and line references, is in [KNOWN-ISSUES.md](docs/pascal/KNOWN-ISSUES.md). Nothing in that table touches the served numbers except where it says so.

## Build

```sh
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
        -DGGML_CUDA_NCCL=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Four things that matter here:

- **Build for `sm_60` only.** A second architecture silently disables the Pascal-specific paths: `mmvq.cu` gates its tuning on `__CUDA_ARCH_LIST__ == 600`.
- **Turn NCCL off.** `GGML_CUDA_NCCL` defaults to `ON`, and with two cards there is no collective to offload; if NCCL is found, peer access gets forced on a board that has none.
- **Do not assume FP16 is slow on this card.** GP100 runs it at 2:1 over FP32; the 1:64 ratio belongs to GP104/106/107. The fastest prefill kernel here is an HFMA2 fold GEMM, and it only makes sense because of that ratio.
- The web UI assets come from a bundle published per build number, and that bundle is missing a file (`workbox[hash].js`), so this branch drops it and embeds no page: the server builds and serves its API. The CUDA files are compiled with `-use_fast_math` unconditionally: there is no CMake switch for it, and the quality gate (2.6485) was calibrated with it on.

`scripts/build-sm60.sh` runs the command above into `build-sm60/`, and both the binaries and the libraries land in its `bin/`, so the server needs that directory on the library path:

```sh
export LD_LIBRARY_PATH="$PWD/build-sm60/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
./build-sm60/bin/llama-server --version
```

## Run

Almost every flag here is upstream's; the base fork adds `--spec-draft-n-ubatch`, and the work in this branch is in the kernels and the backends, not in the command line.

```sh
./build-sm60/bin/llama-server \
  --model     /path/to/model-Q4_1.gguf \
  --mmproj    /path/to/mmproj-Q8_0.gguf --mmproj-device CUDA1 \
  --n-gpu-layers 99 --split-mode tensor --tensor-split 1,1 --parallel 1 \
  --ctx-size 262144 --batch-size 2048 --ubatch-size 1024 \
  --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 9216 --ctx-checkpoints 16 \
  --flash-attn on --fit off --load-mode dio \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 64 \
  --n-gpu-layers-draft 99 --draft-p-min 0.2 \
  --cache-type-k-draft q8_0 --cache-type-v-draft q8_0 \
  --jinja --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0.0
```

`--fit off` is deliberate: this setup loads the whole model or dies, instead of auto-adjusting to fit. `--mmproj-device CUDA1` is where the served configuration puts the projector; with it loaded the free margins are 1.7 GiB on GPU0 and 0.5 GiB on GPU1, which is the number to watch before enabling anything else. `--n-gpu-layers-draft` only applies to a separate draft model: with the built-in MTP head the draft inherits the target's offload, so it is here to match the served argv, not because it does anything.

## The fast paths are off by default

Most of the kernel work is on by default, but the two biggest wins are not:
the fp16 expert GEMM is strictly opt-in, and Pascal gets **no CUDA graphs at
all** until told to. A stock build of this tree, run with no environment set, is
not the configuration in the table above. These are the variables the served
binary runs with:

| variable | served | default | what it changes |
|---|---|---|---|
| `GGML_CUDA_P60_MOE_GEMM` | `1` | off | the fp16 expert GEMM, the only fast MoE path on Pascal; without it MoE takes the generic one |
| `GGML_CUDA_FA_FOLD` | `2` | `1` | fold the KV dequant into the attention GEMM: `1` for q4_0/q8_0, `2` also for f16 |
| `GGML_CUDA_FA_FOLD_SPLIT` | `4` | — | how the fold splits across the two cards |
| `GGML_CUDA_GEMM_FOLD_MINROWS` | `512` | — | below this row count the fold does not pay |
| `GGML_CUDA_FA_GEMM_MINKV` | `1024` | — | depth at which the folded GEMM takes over from tile attention |
| `GGML_CUDA_GRAPHS_PRE_VOLTA` | `4` | `0` | `0` is no graphs on Pascal; `4` captures the decode and the padded verify |
| `LLAMA_SPEC_SAMPLE_TEMP` | `1.0` | — | the draft samples instead of taking its top token |
| `LLAMA_SPEC_DRAFT_TOPK` | `20` | — | how many draft candidates are kept |
| `LLAMA_SPEC_DRAFT_TOPP` | `0.95` | — | lossless: draft mass outside the target's nucleus is never accepted |
| `LLAMA_SPEC_DRAFT_TOPP_DEPTH` | `16384` | — | above this depth the nucleus stops paying |
| `LLAMA_CKPT_USER_SPLIT` | `1` | off | also checkpoint at the last user message (one extra copy per short turn) |
| `GGML_CUDA_P2P` | `1` | — | no-op on this board: cross-device copies already stage through host RAM |

A dash means the default lives where the variable is read — or behind the
helper that reads it — rather than in a table; check it there before assuming
what an unset build does. Four more knobs live in host drop-ins rather than in this
repository because they are about the machine, not the code: `LLAMA_TRIM_VRAM=1`,
`GGML_CUDA_POOL_TRIM_MIN_MB=64`, `GGML_CUDA_GEMM_FOLD_SASS=0` and
`LLAMA_SPEC_NMAX_DEEP_AT=200000`.

## The branch

```
1   snapshot: the base fork at 0162ff450, minus the machine's private notes
15  the production delta, one commit per feature
+   the build fix and the documentation
```

The tree at commit 16 — the last of the delta — is the tree that serves the model, and that is checkable: [VERIFY.md](docs/pascal/VERIFY.md) gives the hashes and the commands. The commits after it rewrite comments and remove the material that does not belong in public, and add this documentation; none of them changes a statement. The commits are meant to be read, not bisected — the base has four compile breaks, and the last one is only cleared by the fifteenth.

## Documents

| | |
|---|---|
| [docs/pascal/](docs/pascal/README.md) | this deployment: protocol, results, the nulls, per-commit effects, known issues |
| [docs/pascal/RESULTS.md](docs/pascal/RESULTS.md) | every number, including the ones that did not work |
| [docs/pascal/KNOWN-ISSUES.md](docs/pascal/KNOWN-ISSUES.md) | what is wrong in this tree and was left alone, with the evidence |
| [docs/pascal/METHOD.md](docs/pascal/METHOD.md) | how a number is taken here, and the traps that cost the most time |
| [docs/pascal/ROADMAP.md](docs/pascal/ROADMAP.md) | what is left, and what lives inside the snapshot rather than in these commits |
| [p100-docs/](p100-docs/README.md) | inherited guide for a different branch and configuration: quickstart, build, changes, findings. Its numbers are not this tree's |
| [ATTRIBUTION.md](ATTRIBUTION.md) | who wrote what, and which upstream pull requests were evaluated |

## License

MIT, as llama.cpp. The upstream `LICENSE` is unmodified, and every file added here is under the same terms.
