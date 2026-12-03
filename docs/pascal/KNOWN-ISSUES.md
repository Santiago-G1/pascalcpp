# Known issues in this tree

What is wrong here, with the file and line that says so. They are listed instead of fixed because the branch reproduces the tree that serves the model, and repairing them would move it; where a fix is possible without moving the served path it is already in the branch, and where it is not, the entry says what a reader should do.

Most of these were found by reviewing the fifteen commits line by line after they were published, not before. That is worth saying out loud: the branch is the production delta, and the production delta had not been reviewed.

## 1. The base does not compile, and neither do the commits before the last one

`0162ff450` has **four** compile breaks, and they are all fixed by this branch, two at the start and two at the end:

| Break | Where | Cleared by |
|---|---|---|
| `head` used before it is defined | `fattn-vec.cuh` | commit 2 |
| `flash_attn_ext_q4p`'s signature disagrees with `launch_fattn` | `fattn-q4p.cuh` | commit 2 |
| `LLM_ARCH_ZAYA1` does not exist | `src/llama-model.cpp` (`create_memory`) | commit 16 |
| `LLM_ARCH_KOKORO` does not exist | `src/llama-model.cpp` (`llama_model_rope_type`) | commit 16 |

Both arch hunks are compile fixes, not behaviour changes: `src/llama-arch.h` ends at `INKLING2_LOOP, DOMYN_EDGE, UNKNOWN` and neither name is defined anywhere in the tree. A model of those architectures cannot be loaded, because the fork cannot express it.

Consequence: **the tree builds from the last code commit onwards, not commit by commit.** The split is there to make the delta readable, not to be bisectable.

## 2. `q4_1_soa` does not work as published

`LLAMA_Q4_1_SOA=1` flips q4_1 tensors to the SoA layout at load. As published it cannot be enabled:

- **The loader and the kernels disagree on the layout.** `src/llama-model-loader.cpp:1824-1830` writes tensor-wide planes (`[all qs | all dm]`), while the MMQ loaders (`ggml/src/ggml-cuda/mmq-load-tiles.cuh:311-313`), the CPU reference (`ggml-cpu/ops.cpp`), CUDA GET_ROWS (`getrows.cu:78`) and MMVQ (`mmvq.cu:1121`) read row-local plane pairs. With the same packing, dequantising a 4x256 tensor gives a maximum error of 1.3e5 to 5.3e5 where the quantisation error is 0.13.
- **MMQ never reads half of each block.** `mmq-load-tiles.cuh:314` keeps `qs0 = kqsx == 0 ? q.x : q.y` while `kqsx` runs 0..3 (`QI4_1` is 4), so `q.z` and `q.w` are never used and values 8-15 and 24-31 of every 32-value block are wrong even with a correct layout.
- The repack also skips `size_done += n_size`, so the load progress never reaches 100 % and the mmap fragments are never unmapped.

It is off by default (`LLAMA_Q4_1_SOA` unset) and was never enabled on the served model, which is why none of this affects the numbers in [RESULTS.md](RESULTS.md). The commits are published because they are part of the delta, not because they work.

## 3. The 128-value KV blocks mis-read at a 64-wide K chunk

`fattn-tile.cuh:763` relaxed the alignment assert from `J % QK8_0 == 0` to `J % qk == 0 || qk % J == 0`, but the addressing below it needs `k_dim_0 % qk == 0`. At `D=256` with GQA 6 the tile uses `nbatch_K=64` for some head counts, and with a `q8_0_128` cache the second K chunk then reads the first 64 values twice and the second 64 never.

Not reachable on the served model: the KV cache is `q8_0` with 32-value blocks. Treat `q8_0_128`/`q6_0_128` as an unfinished experiment.

## 4. The trim does not make the device current

`ggml_cuda_pool_vmm::trim()` and `ggml_backend_cuda_trim_pool` call `cuMemUnmap` without `ggml_cuda_set_device(device)`, while every other entry point of that context does set it. With two cards and `LLAMA_TRIM_VRAM=1` — the served configuration — the second backend's trim runs against whatever context happens to be current. It measured −420 MiB per card in production, so in practice the context is current when it runs, but the ordering is not guaranteed by the code.

Related: `ggml-backend-meta.cpp` forwards the trim by looking up `ggml_backend_meta_trim_pool` through each device registry, and the CUDA backend registers only `ggml_backend_trim_pool`, so the forwarding can never fire.

## 5. The indexed bias is an API that nothing reads

`ggml_flash_attn_ext_add_indexed_bias` sets `src[6]`/`src[7]`, and neither the CUDA nor the CPU flash-attention implementation reads them; `supports_op` accepts the op anyway. A model that used it would silently get attention without the bias. The validator that would have caught that is only referenced to silence `-Wunused-function`.

The served model does not use it.

## 6. The GDN gather has a per-device array and a silent cap

`gated_delta_net.cu` keeps the gather indices in one 16 KiB `__device__` array with a thread-local cursor. Two contexts driving the same backend — target and draft — can overwrite each other's slot. The capacity is 4096 entries and registration silently falls back to the GET_ROWS when it overflows, so a long prefill quietly loses the optimisation this commit is about.

Correctness is not affected: a failed registration degrades to the old path, and the copy is stream-ordered.

## 7. Other things left alone

- **`LLM_ARCH_DOMYN_EDGE` is unlisted** in `llama_model_rope_type`, which only produces a `-Wswitch` warning: the switch has no `default`, it ends in `case LLM_ARCH_UNKNOWN: GGML_ABORT(...)`, and an unlisted architecture returns `LLAMA_ROPE_TYPE_NONE`.
- **`ggml_compute_forward_clamp`** (`ggml-cpu/ops.cpp:6128`) does not list the new types: they fall past the switch and the operation is silently skipped. It is the only defaultless type switch in the CPU backend; the others have a `default: GGML_ABORT` and do not warn.
- **Six stray blank lines** in the checkpoint commit, and a `SLT_TRC` to `SLT_INF` log-level change with no stated reason.
- **The fork's own docs link to files that are not published**: `OPTLOG.md`, `p100-handoff/`, the gate corpora, a `qwen-server` wrapper. `tools/gate.sh` therefore exits with "missing gate corpus", and the two SASS headers under `ggml/src/ggml-cuda/` are opaque blobs generated by scripts that are not here.
- **The web UI**: the build number resolves to a bundle in the upstream Hugging Face bucket, and that bundle is missing `workbox[hash].js`, so the validation aborted the build. This branch checks the tree, drops it when it is incomplete and embeds nothing: the server builds and serves its API without the bundled page.

## 8. What was not verified at runtime

- The build was verified, not a run per commit: the GPUs were serving the model, so nothing here was executed except the binary's `--version` on a clean build.
- `q4_1_soa`, the 128-value KV path, the indexed bias and the meta-backend trim forwarding were not exercised; items 2, 3, 4 and 5 are static findings, with the q4_1_soa layout mismatch additionally reproduced by packing a tensor both ways and measuring the error.
- No number in `docs/pascal/` was re-measured for this publication. They come from the record of the machine that runs it, and the tables say so.
