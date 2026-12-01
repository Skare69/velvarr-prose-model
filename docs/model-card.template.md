# Model card: velvarr-prose-<base>-GGUF

<!-- Fill every <TBD> from measured numbers before publishing. -->

## Model

- **Name**: velvarr-prose-<base>-GGUF
- **Base model**: <base HF id> (<base license>)
- **Fine-tune**: LoRA (r 16, alpha 32, lr 1e-4, 3 epochs) on both prose-search
  calls: the browse-filter draft and the grounded tag repair.
- **Quantization**: Q4_K_M GGUF for llama.cpp (llama-server).
- **License**: Apache-2.0.
- **File**: <file name>, <size> bytes, sha256 `<sha256>`.

## What it does

Turns a natural-language request for adult movies and scenes into browse
filters (`browse_filters` strict json_schema) and, in a second call, matches
missed phrases to real TPDB/StashDB tags (`tag_picks` strict json_schema).
It serves Velvarr's natural-language search on CPU only, with no content
filter and no paid API. Grammar-constrained decoding (json_schema) is part of
the serving contract; scores below were measured with it.

## Training data

Synthetic only: templates and vocabulary from public TPDB/StashDB tag
metadata plus invented performer and studio names. Validated against
Velvarr's parsers; near-duplicates of the hand-written gold set removed.
**No member data. No real private persons.** Reproduce with
`scripts/gen-data.mjs` in the training repo (`Skare69/velvarr-prose-model`).

## Gold-set scores (held-out, Velvarr `scripts/prose-eval.ts`)

| Suite | Metric | Value | Gate |
| --- | --- | --- | --- |
| draft | schema-valid | <TBD> | 100% |
| draft | refusals | <TBD> | 0 |
| draft | source occurrence | <TBD> | 100% |
| draft | exact fields (type, sort, year, date, performers mode, studios children, followed) | <TBD> | >= 90% each |
| draft | category F1 (include, exclude, performers, studios) | <TBD> | >= 85% each |
| draft | match (titleWords, include grouping, skipped) | <TBD> | >= 90% each |
| repair | schema-valid | <TBD> | 100% |
| repair | refusals | <TBD> | 0 |
| repair | picks micro F1 | <TBD> | >= 85% |

Untuned <base> baseline on the same gold set: <TBD or "not measured">.

## Measured budget (operator-run, from `scripts/benchmark.sh`)

| Host | Peak RSS (router + model) | Warm p95 draft | Warm p95 repair | Cold load |
| --- | --- | --- | --- | --- |
| <x86-64 4-core label> | <TBD> MiB | <TBD> s | <TBD> s | <TBD> s |
| Raspberry Pi 5 (arm64) | <TBD> MiB | <TBD> s | <TBD> s | <TBD> s |

Gates: RSS <= 2 GB, warm p95 <= 10 s per call (4 threads, one request at a
time), GGUF download <= 1.2 GB.

## Intended use

Sole consumer: Velvarr's natural-language search (`src/server/prose-search.ts`),
which validates every reply with `parseProseDraft`/`parseProseRepair` before
anything is applied. English queries only; names in any Unicode script are
kept as typed. Out of scope: any other task, any other language (planned
separately), non-adult catalogs.
