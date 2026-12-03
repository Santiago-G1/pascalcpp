# Roadmap

## Extracted, at last

The CUDA work is no longer "in the base fork". The 15 commits above the snapshot are the whole uncommitted delta the production build carried, split by feature, and the tree at `b71375e` is byte-identical to it. If a change was in the tree that serves the model, it is one of those commits.

## What is still inside the base snapshot

Some of the biggest wins are in Kmic-68's committed history rather than in that delta, so they arrive with the snapshot and there is no per-change commit here for them:

| Piece | Why it matters |
|---|---|
| Fold GEMM (dequantise q4_1 into f16, fold it into the GEMM) and its precompiled-SASS switch | this is the 318-320 t/s prefill path at 20k |
| Meta backend for `-sm tensor` across two GPUs | the split-state machinery and per-device addressing |
| Host-bounced AllReduce with a bf16 wire | no P2P on this hardware, so every exchange crosses the host |
| mmvq/mmq tuning for a GPU without DP4A | the matvec is at 87-93 % of its measured floor |
| Router without a CUDA context, `n-max` acceptance tuning | part of the −512 MiB and the MTP band |

Note that `p100-docs/CHANGES.md` cites commit hashes of the upstream fork (Kmic-68's `inkling2-night`); those hashes do not resolve in this repository, because the snapshot is a single root commit. They are references to the original history, not to commits here.

They are readable in the snapshot, but they are not separable as patches: they are woven through the backend and the model graph. Extracting them one commit at a time would mean rewriting them, which is a different job from publishing the tree that runs.

## The open technical project: the state copy

The only remaining latency work with real upside. An interactive turn spends **225 ms** — 139 saving and 86 restoring — copying ~150 MiB of recurrent state to the host and back. The two cheap routes have been measured and both fail:

- batching the synchronisations: −32 ms on the restore, nothing on the user-facing turn;
- the existing device-resident path (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`): 2.1× slower, because `llama_io_write_device` builds views, compares ranges and reallocates on every save.

What is left is to write a **flat device-resident state path**: copy the state tensors linearly into a VRAM buffer of the state size, one synchronisation, and restore the same way — no `mbufs`, no range comparison, same layout as the host path. With a size cap (e.g. 512 MiB) and the host path kept as the fallback.

- Expected: not measured yet. The 225 ms is dominated by the copy itself, so a path that keeps the state on the device has to beat the copy, not just the synchronisations; the two attempts that only batched the synchronisations gained nothing on the user-facing turn.
- Effort: 2-4 days.
- Risk: medium; gated by canary and perplexity, and reversible because the host path stays.

If that fails, the ceiling stays where it is: the link, the recurrent state and the small batches are measured and do not give more. The other way out is not code — a dense model has no recurrent state and would not pay those 225 ms at all.

## Rebasing onto current upstream

This branch sits on the fork's base so that it can be built and compared. Only `patches/0001-server-checkpoint-dedup.patch` is written against current upstream `master`. The rest would have to be replayed onto a newer base, which is where the next months of drift will be spent — the base fork tracks a moving target, and so does upstream.

## Housekeeping

- Re-baseline the canary protocol: run it on a freshly started server with a clean slot, so its hash is comparable across sessions.
- Keep `patches/0001` applying cleanly against upstream `master`.
