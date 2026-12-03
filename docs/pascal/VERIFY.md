# Checking that this is the tree that runs

The claim in the root [README](../../README.md) is that the code here is the tree that serves the model in production. That is checkable.

## The hashes

| What | Commit | Tree |
|---|---|---|
| snapshot of the base, Kmic-68's `0162ff450`, minus the machine's private notes | `9cc8c24` | `bca86cde3d28a87dee2b9b8f0b65b0d0c3120ce4` |
| the production delta applied — **this is the code that runs** | `b71375e` | `7ff2f33443042e1b6748590802a446a43c40dc4f` |
| the production checkout it reproduces (not in this repository) | — | `78eb4a8a84bc2a806016e478f7612e1ec1e9a121` |
| build fix, comment cleanup, path redaction, corpus, documentation | the commits after it | — |

The tip is therefore **not** byte-identical: it is the anchor plus a build fix and a set of edits that change no statement. `git diff b71375e HEAD -- '*.c' '*.cpp' '*.h' '*.cuh' '*.cu'` shows ten files and nothing but comment lines: 17 insertions, 19 deletions.

```sh
git rev-parse 9cc8c24^{tree}
# bca86cde3d28a87dee2b9b8f0b65b0d0c3120ce4

# 78eb4a8a84bc2a806016e478f7612e1ec1e9a121 is the tree of the *unmodified* production
# checkout, computed on the machine that runs it. It is not in this repository: it is the
# number the 15 patches have to reproduce, and the reason the delta is what it claims.

git diff --stat 9cc8c24 b71375e
# 56 files changed, 1700 insertions(+), 102 deletions(-)
```

## How the series was built, and how it was checked

1. The production working tree was copied into a checkout of `0162ff450`, and that checkout was committed as the snapshot, so its tree hash became a fixed reference.
2. The working-tree delta was parsed at hunk level and every hunk was assigned to exactly one feature. All 163 hunks were assigned: none twice, none left over.
3. Each commit was materialised from that assignment line by line, not by `git apply` with context matching, which silently picks the wrong one of two identical `case` blocks. The last commit had to reproduce a tree hash computed on the production tree, and it did: `78eb4a8a84bc2a806016e478f7612e1ec1e9a121`.
4. The 15 patches were re-applied to a clean checkout of the snapshot, in order, with `git am`, and the same hash came out again.
5. The published snapshot is that base with the machine's private material removed and five strings redacted. **The same 15 patches, applied to that reduced base, reproduce the tree of `b71375e`** — checked in a second checkout, comparing the two hashes. So the code cannot have drifted while the private material was taken out: removing files changes the base hash, and the series lands on the same delta.

## What differs from production

The code is the production tree except for these, all deliberate:

- `OPTLOG.md` (the machine's attempt log), `p100-handoff/` (its handoff bundle) and `HANDOFF.md` (the fork author's working notes: a branch that does not exist here, a gate that cannot run) are not published: local paths, internal host names, model file names, and a TODO list that is not this repository's.
- Four strings in `p100-docs/DUAL-GPU-2XP100.md` and one in `common/speculative.cpp` are redacted for the same reason.
- One comment in `common/speculative.cpp` describes the draft-depth defaults wrongly in production (`0/1` means "off", not "one token deep"); here it says what the code does.
- The build fix in `scripts/ui-assets.cmake` is not in production: without it a clean build directory cannot compile `llama-server` when a partial asset tree is present, and embedding that tree would ship a broken page.
- Comments in the delta were rewritten to read as documentation rather than as notes to the author: 12 files, 35 lines added and 34 removed, none of them a statement. `git diff b71375e HEAD -- '*.c' '*.cpp' '*.h' '*.cuh' '*.cu' '*.cmake'` shows the whole change.
- The harness scripts under `tools/` had the original author's home and mount paths baked in; they now carry neutral ones (`/opt/llama.cpp`, `/models`, `/scratch`).
- The documentation.

Nothing else. `git diff 9cc8c24 b71375e` is the whole delta: 56 files of C/C++/CUDA plus the CMake lists.

## The commits before the last one do not build

The base has four compile breaks: two in the attention kernels, two references to enums it no longer defines. The first two are cleared by the second commit, the last two by the fifteenth. The series is meant to be read, not bisected. [KNOWN-ISSUES.md](KNOWN-ISSUES.md) has the details.
