# Attribution

This repository is a continuation of work done by others. Nothing here was built from scratch.

## Base

- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** — upstream, MIT. All architecture, the CUDA backend, the server and the tooling are theirs. This repository tracks it as the base.

- **[Kmic-68/llama.cpp](https://github.com/Kmic-68/llama.cpp)** — the fork this work was developed on (`inkling2-night` branch, commit `0162ff450`, which is not publicly reachable). The Pascal-specific CUDA work that this project documents originates there, in particular:
  - the **fold GEMM** prefill path (dequantise q4_1 into f16 and fold it into the GEMM) and its precompiled-SASS switch;
  - the **meta backend** used for `-sm tensor` across two GPUs, including the split-state machinery;
  - the **host-bounced AllReduce** with a bf16 wire (needed because the two P100s have no P2P);
  - the mmq/mmvq tuning for a GPU without DP4A.
  The first commit of the `p100` branch is a snapshot of that commit, minus the machine's private working notes, and it is their authorship.

### The production delta

The 15 commits above that snapshot are the working-tree delta the machine was carrying uncommitted, authored by **Santiago-G1**; the snapshot content under them is Kmic-68's. Its own attempt log and handoff bundle are not published (see [docs/pascal/VERIFY.md](docs/pascal/VERIFY.md)): the fork author's in-flight kernel work, the tuning done on that machine, and the measurements behind each change. They are published as they are, except for the redactions, the path substitutions and the seven comments listed in [docs/pascal/VERIFY.md](docs/pascal/VERIFY.md): the tree that serves the model is the reference here, not a cleaned-up reconstruction. Where a change is a fix to the base instead of an addition (the two compile breaks, the arch table), the commit message says so.

The measurement protocol, the nulls and the numbers are in [docs/pascal/](docs/pascal/).

## Ideas and code taken from other projects

- **[ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)** — reference for Pascal-era kernel behaviour and quantisation. Two of its documented positions were checked directly against this hardware and are recorded as negative results: its Pascal flash-attention falls back to the CPU for several head sizes, and its quantised matmul path is disabled below compute capability 6.1, so its kernels are not a source of wins for sm_60.

- **[Tom1tk/llama.cpp-Pascal](https://github.com/Tom1tk/llama.cpp-Pascal)**, **[rgb-128/llama.cpp-p100](https://github.com/rgb-128/llama.cpp-p100)**, **[AlexSkellington/llama.cpp-pascal](https://github.com/AlexSkellington/llama.cpp-pascal)** — independent efforts on the same hardware. They were used as cross-checks for expectations, not as a source of code.

## Upstream changes evaluated

These upstream pull requests were read, and either adopted, measured as neutral, or rejected with a reason. The verdicts are in the table above.

| Upstream | Subject | Verdict here |
|---|---|---|
| #33164 | unicode: speed up tokenization | 2.26× on its stage, but only ~6 ms per 30k tokens: below the adoption threshold |
| #32859 | vocab: speed up BPE tokenization | already present in the base fork |
| #25479 | mmvq nwarps for Pascal DP4A | gated to compute 6.1/6.2, does not apply to sm_60 |
| #30139 | read recurrent states in place | dead under MTP: its in-place condition is false when snapshots are on |
| #31669 | GDN: use replay instead of rollback | a VRAM project (−289 MiB) and a latent bug fix, **not** a latency one; it would grow the checkpoint by ~10 MiB |
| #22679 | save state in device buffers (`ON_DEVICE`) | measured here: 2.1× slower than the host round trip, because of the per-tensor `mbufs` machinery |
| #32500 | fuse RMS_NORM+MUL+MROPE | already present in the base fork |

## License

llama.cpp is MIT. The `LICENSE` file is the upstream one, unmodified, and every file added here is released under the same terms.
