# Two P100s on this machine

Notes from wiring the second Tesla P100 into the host and choosing
what to serve with it. The rest of `p100-docs/` describes this fork on one card;
this file is the two-card, 16 GB host case.

## Hardware

| | card 0 | card 1 |
|---|---|---|
| slot | CPU root port `00:01.0` | PCH root port `00:1c.0` (M.2 riser) |
| link | PCIe 3.0 x16 | PCIe 2.0 x4 |
| BAR1 window | 16 GiB @ 32 GiB | 16 GiB @ 48 GiB |

Host: Xeon E3 v2, 16 GB DDR3, 36-bit physical address space (64 GiB ceiling).
The kernel needs a patch for both 16 GiB BAR1 windows to fit with 16 GB of RAM
(`pci_demote_small_pref_bars()` + `pci_evict_small_mem()`; see
a local patch (`p100-dual-gpu-16gb.patch`) applied on the host). Unpatched, only the
card in the CPU slot initialises.

The second card's x4 Gen2 link is the reason everything below is measured rather
than assumed.

## Build

Same as [BUILD.md](BUILD.md): sm_60 **only**, and the default flash-attention
quant set is enough here.

    cmake -B build-opt -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 \
      -DGGML_CUDA_NCCL=OFF -DCMAKE_BUILD_TYPE=Release

`GGML_CUDA_FA_QUANTS` stays at its **default** set (q4_0/q8_0/f16/bf16) instead of
`all`: the served KV types are `q8_0` and `f16`, both covered, and every extra FA
template grows `libggml-cuda.so`, which is loaded into VRAM on each card — VRAM is
the scarce resource at long context.

`GGML_CUDA_NCCL=OFF`: this container only has NCCL builds for CUDA 13 while the
toolkit here is 12.8, and the reported NCCL gains are a three-card, long-prefill
story (see [THREE-GPU.md](THREE-GPU.md)). Two cards have a single peer pair.

## Runtime

the server's drop-in sets:

    Environment=GGML_CUDA_P2P=1                 # peer copies instead of via host
    Environment=GGML_CUDA_GRAPHS_PRE_VOLTA=3    # graphs for the MTP draft step only

No `-lm none`: the container has 12 GB and the models are ~13 GB, so mmap stays
on. No `-ctk/-ctv q4_0` either — this deployment keeps the KV cache at `q8_0`
(or `f16`) and never below.

## Split mode: layer, not tensor

`llama-bench`, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 3`,
`GGML_CUDA_P2P=1`, 125 W cap, model warm.

Qwen3.8-27B-UD-IQ4_XS (dense, 13.26 GiB):

| mode | pp512 | tg128 |
|---|---|---|
| one card | 72.3 | 16.6 |
| **layer** (default) | **143.8** | **18.8** |
| tensor `-ts 1,1` | 80.7 | 16.5 |
| tensor `-ts 2,1` | 83.4 | 16.6 |

Qwen3.6-35B-A3B-UD-IQ3_S (MoE, 12.73 GiB):

| mode | pp512 | tg128 |
|---|---|---|
| one card | 94.1 | 41.4 |
| **layer, `-ts 1,1`** | **553.6** | **59.2** |
| layer (single best run) | 556.3 | 57.3 |
| tensor `-ts 1,1` | 422.9 | 55.1 |
| tensor `-ts 2,1` | 96.8 | 41.0 |
| tensor `-ts 3,1` | 171.3 | 45.9 |

Conclusion: **keep the default layer split and an even tensor split**; tensor
parallel always loses here, by ~25% prefill and ~4% decode on the MoE and by
~45% prefill on the dense model, because every layer pays the exchange over the
x4 Gen2 link. `GGML_CUDA_P2P=0` changed nothing measurable (81.2/16.6 vs
80.7/16.5), so the copy path was never the bottleneck — the synchronisation is.

`-sm row` does not work on Pascal at all: `llama_model_load: error loading
model: device CUDA0 does not support split buffers`.

Caveats on the numbers: the cards are capped at 125 W, so sustained prefill
throttles (the same configuration reads 250-560 t/s pp512 depending on how hot
the cards are), and the container (12 GB) is smaller than the models (~13 GB), so
mmap leaves run-to-run noise. Treat one-card-vs-two and layer-vs-tensor as the
signal, not the absolute values.

## What two cards are actually for here

Layer split roughly doubles prefill and adds ~10-30% decode for the models that
fit on one card, and it is what makes 13 GB models fit next to a long KV cache
at `q8_0`. Two independent workloads, one per card, remain the better use of the
second card when the request rate matters more than single-request latency.

## Qwen3.6-35B-A3B at the full 262144 context

The served recipe (preset `Qwen3.6-35B-A3B-UD-Q4_K_XL` in `/etc/llama/models.ini`):

    unsloth/Qwen3.6-35B-A3B-GGUF -> Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf   (20.82 GiB)
    ctx-size 262144, cache-type-k/v q8_0, flash-attn on, split-mode layer,
    tensor-split 1,1, parallel 1, batch 2048, ubatch 2048, fit off

Why this quant: the model is a hybrid, 40 blocks of which only 10 carry full
attention (`head_dim 256`, 2 KV heads), so the KV cache at 262144 tokens is
~2.9 GB total in `q8_0`, not the bottleneck. What limits us is the weight size
against 2x16 GB: Q5_K_XL (24.8 GiB) would land at ~15.4 GiB per card with the KV
filled, so UD-Q4_K_XL is the largest quant that keeps headroom at full context.
Measured at 262144: **13.6 GiB on the CPU-slot card, 13.0 GiB on the PCH card**.

Measured on this box (server timings, cards at 125 W):

| | ub 512 | ub 2048 |
|---|---|---|
| prefill at ~91k depth | 738 t/s | **996 t/s** |
| prefill, deep (152.9k re-eval on top of a 91k cache) | 356 t/s | **429 t/s** |
| decode at ~91k depth | 32.6 t/s | 32.4 t/s |
| decode at ~244k depth | 21.2 t/s | 21.1 t/s |

Full-context check: a 243,830-token prompt with a fact buried at the top was
served with `truncated = 0` and the fact recovered from the answer, so the whole
262144 window is usable. First load takes ~5 minutes because the container
(12 GB) cannot hold the 20.8 GB file in page cache and reads it from the pool.

Two things this GGUF does not give you: no vision unless `mmproj-F16.gguf` is
added (it costs ~600-900 MiB on top of the numbers above), and **no MTP head** —
the file has no `blk.40` tensors, so `--spec-type draft-mtp` cannot be used and
decode stays at the plain numbers in the table.

Sampling from the model card (thinking mode, general tasks): `temp 1.0,
top_p 0.95, top_k 20, min_p 0.0, presence_penalty 1.5, repetition_penalty 1.0`.
Thinking is on by default, so a `max_tokens` below ~100 returns only reasoning
content and an empty `content` field.

## Qwen3.6-35B-A3B **MTP** — the one that is actually served

`unsloth/Qwen3.6-35B-A3B-MTP-GGUF` -> `Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf`
(21.28 GiB, +0.46 GiB over the non-MTP file: that is the `blk.40` draft head).
Preset `[Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL]`:

    ctx-size 262144, cache-type-k/v f16, flash-attn on, split-mode layer,
    tensor-split 1,1, parallel 1, batch 2048, ubatch 1024, fit off
    spec-type draft-mtp, spec-draft-n-max 3, spec-draft-p-min 0.2,
    spec-draft-ngl 99, spec-draft-n-ubatch 64, spec-draft-type-k/v f16

KV in **f16**, not `q8_0`: the spare VRAM pays for it (2.68 GiB per card instead
of 1.43) and it buys nothing measurable otherwise, but it is what the operator
asked for. Measured 14.2 GiB (CPU slot) + 14.9 GiB (PCH slot) at full context.

Two configurations do **not** work and should not be retried:

- `ub 2048` + `parallel 2` + f16 KV: the graph reserve asks for a 4.9 GiB
  compute buffer on CUDA0, falls back to a non-pipelined schedule and then dies
  with `CUDA error: an illegal memory access was encountered` during a long
  prefill.
- f16 KV with `ub 2048`, `parallel 1`: `CUDA error: the resource allocation
  failed` while loading (weights + KV + 2048-token buffers do not fit).

`ub 1024` + `parallel 1` is the stable point, and prefill barely notices: 994 t/s
at 91k, 543 t/s for a full 243,830-token prompt processed from scratch.

MTP effect (server timings, 125 W):

| | no MTP (same model family, `q8_0` KV) | MTP |
|---|---|---|
| decode at short context | 32.4 t/s | **56-69 t/s** |
| draft acceptance | - | 58-69%, mean draft length 2.7-3.1 |
| decode at ~244k context | 21.1 t/s | 21.6 t/s |
| prefill, 243,830 tokens | 543 t/s (`q8_0`, ub 2048) | 543 t/s (f16, ub 1024) |

Drafted tokens help short-context decode (roughly 2x) and stop mattering at
depth, which is expected: at 244k the verification pass dominates.

Serving path: `llamacpp router` -> `litellm` (`model_list` entry with the same
name, `api_base http://HOST:8080/v1`) -> `zeroclaw`
(`providers.models.litellm.local.model`, `context_window 262144`,
`max_context_tokens 196608`). The litellm **virtual key** used by zeroclaw has an
explicit `models` allowlist, so a new model needs `POST /key/update` too,
otherwise the agent gets `403 Forbidden`.

### CUDA graphs on Pascal (the only "pre-Volta" knob)

`GGML_CUDA_GRAPHS_PRE_VOLTA` is the one setting whose name mentions Volta, and it
is already a *pre*-Volta workaround: upstream disables CUDA graphs on cc < 7.0,
the fork lets you turn them back on for Pascal. Measured on the served MTP model,
300-token answer, everything else equal:

| value | decode | draft acceptance | 36k prefill | peak VRAM |
|---|---|---|---|---|
| 0 (graphs off, upstream behaviour) | 69.7 t/s | 57.8 % | - | 14.2 + 14.8 GiB |
| **3 (single-token graphs only, what we run)** | **69.6 t/s** | 57.4 % | (543 t/s at 244k) | 14.2 + 14.9 GiB |
| 1 (full graphs, i.e. the Volta/Ampere path) | 64.5 t/s | 55.8 % | 681 t/s | 14.2 + 15.0 GiB |

So on two cards the graphs make no difference for decode (the win the fork
documents is a three-card, enqueue-bound case), and the "enable everything"
setting is 7 % slower and eats the remaining VRAM. Keep 3.

Nothing else in the build or the presets is architecture-specific: the CUDA
library carries **only sm_60** cubins (`cuobjdump --list-elf` -> 151x `sm_60`,
74 MB) and the cards report compute capability 6.0.

### P2P between these two cards: not available

`GGML_CUDA_P2P=1` is set in the unit, the build has `GGML_CUDA_NO_PEER_COPY=OFF`,
and `nvidia-smi topo -m` prints `PHB` (both cards under the CPU host bridge),
which reads like P2P territory. It is not:

    nvidia-smi topo -p2p r   ->  CNS   (chip not supported)
    nvidia-smi topo -p2p w   ->  CNS
    cudaDeviceCanAccessPeer(0,1) = 0 ; (1,0) = 0

so `ggml_cuda_init()` walks the pairs, sees `can_access_peer == 0` and quietly
does not call `cudaDeviceEnablePeerAccess`. Every cross-device transfer is
therefore staged through host memory, measured at **1.4 GB/s** for a 256 MiB D2D
copy — the ceiling of the PCH card's PCIe 2.0 x4 link, not of the x16 one.

Two consequences worth remembering:

- `GGML_CUDA_P2P` is a **no-op on this board**. Worse, the code only checks that
  the variable *exists* (`getenv(...) != nullptr`), so `GGML_CUDA_P2P=0` would
  enable it just the same; to turn it off you would have to unset it.
- Layer split survives this because the handoff between the two halves is one
  hidden state per token (2048 floats ≈ 8 KiB), which is nothing next to a token.
  Tensor split does not, which is why it lost in the measurements above.

### Cyber-Tiel-Coder-35B-A3B (MTP) — a coding fine-tune of the same shape

`peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP`, tier **UD-Q4_K_XL**
(21.19 GiB, the card's "start here"). Same hybrid 40-block/10-attention MoE as
Qwen3.6, MTP head shipped at Q3_K, sampling from the model card
(`temp 0.6, top_p 0.95, top_k 20, min_p 0`), f16 KV, layer split, one slot.

| variant | decode | acceptance | prefill 6.2k | VRAM |
|---|---|---|---|---|
| **ub 1024, n-max 3, p-min 0.2** | **60-71 t/s** | **73 %** | 722 t/s | 14.3 + 14.7 GiB |
| ub 1024, n-max 4 | 51 t/s | 42 % | 709 t/s | 14.7 + 15.1 GiB |
| ub 1024, n-max 5, p-min 0 | 43 t/s | 39 % | 722 t/s | 14.4 + 14.8 GiB |
| ub 2048, n-max 3 | 66 t/s | 55 % | 708 t/s | 14.7 + 15.1 GiB |

Full 262144 window: a 244,010-token prompt was served with `truncated = 0` and
the buried fact recovered; prefill **278 t/s** from scratch and decode **36 t/s**
at that depth (better than the Qwen build's 21.6 t/s). Draft further than 3
tokens and acceptance collapses, which is the same conclusion as above.

Keep `ub 1024`: at 6.2k it is indistinguishable from 2048 and it leaves ~1.6 GiB
of headroom per card instead of ~1.2. (The 244k comparison at `ub 2048` did not
finish: the host hard-reset mid-prefill, see the note below.)

### Corrección 8-nov: la tabla de n-max del Cyber-Tiel estaba al revés

Medido con el árbol de hoy (632cc65b5 + puerta del núcleo del draft), a **40k de profundidad**, seed fijo
1234, entorno de producción completo, 2 repeticiones de 512 tokens:

| n-max | decode | aceptación | media |
|---|---|---|---|
| 1 | 73,4 t/s | 0,714 | 1,71 |
| **2 (el del preset)** | **84,85 t/s** | **0,881** | 2,76 |
| 3 | 66,1 t/s | 0,540 | 2,61 |
| 4 | 46,5 t/s | 0,403 | 2,59 |

La tabla de arriba (n-max 3 mejor, 60-71 t/s) **ya no se reproduce**: el prompt de aquella medida era de
6,2k y el verificador de hoy es más barato, así que el óptimo se movió a 2. No se sube el draft.
Evidence: two tsv files measured on the host.

Y en el 27B denso, medido igual: `topp` del draft truncado al núcleo del target **sólo por debajo de 16k de
KV** (`LLAMA_SPEC_DRAFT_TOPP=0.95` + `LLAMA_SPEC_DRAFT_TOPP_DEPTH=16384`, OPTLOG 331) es +16,5 % a 2k
(41,4 → 48,3 t/s, aceptación 0,674 → 0,849) y **exactamente neutral a 40k**. Sin la puerta, a 40k pierde 2,5 %.
