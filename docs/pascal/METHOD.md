# Measurement method

Most of the negative results in [RESULTS.md](RESULTS.md) were caught by this protocol, not by intuition. It exists because Pascal is slow enough that a 2 % difference is inside the thermal drift, and fast enough that a 5 % win is worth shipping.

## Rules

1. **Fixed seed, always** (`seed: 42`). Without it, speculative-decoding acceptance swings 45-60 % between rounds and the harness carries ±4 % of noise; with it, ±0.2 %.
2. **At least three repetitions**, even with a fixed seed: it catches thermal drift.
3. **Record the starting temperature of both cards.** Thermal drift reaches ~2 % across sessions; one measured pair, the same build at 39 °C and 55 °C, differs by 0.93 % (442.59 against 438.49 t/s). **Treat any delta below ~2 % as not code.**
4. **ABBA when comparing binaries**: same order, inverted on the second pass. A single A/B across a reboot or a thermal step will invent a win that is not there.
5. **Kill the server between arms** (`pkill -9 -f llama-server`): the router keeps the model child alive and holds ~15 GB.
6. **Measure three numbers every time**: prefill (`pp2048`), decode (`tg256`) and speculative decoding in prose with its acceptance rate.
7. **Synthetic probing is not real text.** A `n-max 5` configuration measured +12 % on repetitive padding and loses 8-14 % on prose.
8. **Never measure with the service in use**: it competes for the cards and for VRAM.
9. To isolate a kernel without loading the model: `test-backend-ops perf -o <OP>`.
10. **Do not measure the same thing twice with a different method and call it a confirmation.** If two methods disagree, one of them is measuring something else.

## Quality gates

- **Perplexity** on a pinned corpus, `tools/ppl-orig.txt`: 420,098 bytes, sha256 `b18e21d1353cdc19…`, 30 chunks. It ships here so the band is reproducible; it is a concatenation of llama.cpp's own documentation, not a private dataset. The command:

  ```sh
  ./build-sm60/bin/llama-perplexity -m <model> -f tools/ppl-orig.txt \
      -c 4096 -fa on -sm tensor -ctk q8_0 -ctv q8_0 -ub 1024
  ```

  The band below belongs to **that** corpus: a different one reads 2.7566 on any build, stock included, and gating on it once reverted good work. Treat 2.6485 as a regression gate on this corpus, not as a portable quality score. Reference on the 27B hybrid: **2.6485 ± 0.02077**.
- **Canary hash**: a greedy request whose exact output is hashed. Cheap and fast, but note two traps found the hard way:
  - the exact prompt and hash are **not published** (they are part of the machine's records), so a canary here is a local regression check, not a shared one;
  - it depends on the **slot history**, so a canary is only comparable if the server was restarted and the slot is clean;
  - a leftover environment drop-in can move it, and then every later conclusion is wrong. Check the service's environment before interpreting a changed hash.
- Perplexity does **not** exercise the server's state path (it runs `llama-perplexity`). For server-side changes the canary and a conversation harness are the gates; perplexity is necessary but blind.

## Adoption rule

A change ships only if it is reproducible and at least **1.5 %** better on the served route, with no quality regression. Below that it is noise, and shipping noise costs a restart and pollutes the record.

The one exception is a change that is **bit-exact and free**: no arithmetic moves, no configuration changes, nothing to restart. `vmad` (+1.4 %) was kept that way, and the commit says so. Anything that can move the output has to clear the 1.5 % bar.

A change that is faster but fails the quality gate is rejected **even if it wins 8 % and 1.6 GB** — that is how Q4_0 KV was discarded here.

## Reporting

- Separate what was **measured** (command and date) from what was **inferred** (arithmetic) from what a **source** says (link). If there is no evidence, write "no evidence".
- When a previous number turns out to be wrong, say so explicitly. Several entries in this repository exist only to correct an earlier one.
- Never inflate a ceiling. If the margin is 0 MiB, it is 0 MiB.
