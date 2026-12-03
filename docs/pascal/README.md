# The record of this deployment

The root [README](../../README.md) says what this branch is. This directory is the part that is specific to the machine the numbers came from: the protocol, the results including the nulls, the per-commit effect, what is still wrong, and how to check that the tree here is the tree that runs.

| | |
|---|---|
| [RESULTS.md](RESULTS.md) | throughput, where an interactive turn goes, the nulls, the per-commit table |
| [METHOD.md](METHOD.md) | how a number is taken here, and the traps that cost the most time |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | what is wrong in this tree, with file and line, and why it was not fixed here |
| [VERIFY.md](VERIFY.md) | the hashes and the commands that prove the tree is the one that runs |
| [ROADMAP.md](ROADMAP.md) | what is left, what is inside the snapshot rather than in these commits, and why |

## What this directory is not

It is not the fork's guide. That is [`p100-docs/`](../../p100-docs/README.md): how to build, how to run, every change by subsystem, and what transfers to other Pascal cards. Two sets of numbers coexist here and they are not comparable:

| | this deployment | the fork's guide |
|---|---|---|
| weights | 27B hybrid at Q4_1 | Qwen3.8-27B at Q6_K |
| KV cache | q8_0 | q4_0 |
| ubatch | 1024 | 2048 |
| prefill `pp2048` | 442.6 t/s | up to 493 t/s |

Different quantisation, different KV precision, different memory pressure. Both are measured; neither replaces the other.

## How the record is kept

Everything here follows [METHOD.md](METHOD.md): fixed seed, three repetitions, ABBA when comparing binaries, the starting temperature of both cards recorded, and the quality gate (perplexity on a pinned corpus, plus a canary hash) before anything ships. A change below 1.5 % is noise, with one exception written down in METHOD.md.

The nulls are in [RESULTS.md](RESULTS.md) on purpose. On this hardware the difference between a 5 % win and a flat result is usually one measurement away, and repeating somebody else's measurement is where the time goes.
