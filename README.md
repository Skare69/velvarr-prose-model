# velvarr-prose-model

Training and selection pipeline for Velvarr's built-in natural-language search
model. One small LoRA-tuned model does both chat calls of a member search:

1. **Draft**: member text (max 300 characters) to a `ProseDraft` JSON
   (`browse_filters` strict json_schema).
2. **Repair**: missed phrases plus real TPDB/StashDB candidate tags to tag
   picks (`tag_picks` strict json_schema).

The published artifact is one GGUF (Q4_K_M class) that runs on llama-server,
CPU only, no content filter, no paid API. The model contract, prompts, schemas
and quality bars come from Velvarr at commit `5a606e3`
(`src/lib/prose-draft.ts`, `src/lib/prose-repair.ts`,
`src/server/prose-chat.ts`, `scripts/prose-eval.ts`,
`src/lib/prose-score.ts`). The parser port in `vendor/velvarr/` is pinned to
that commit.

## Layout

| Path | What it holds |
| --- | --- |
| `vendor/velvarr/prose-parse.mjs` | Parsers, schemas and prompt builders ported from Velvarr@5a606e3. Zero deps. |
| `scripts/test-vendor-parity.mjs` | Regression test: the port must accept and reject exactly like the TypeScript originals. |
| `data/vocab.json` | Seed vocabulary: real TPDB/StashDB tag names (public metadata), invented performers and studios. |
| `scripts/gen-data.mjs` | Synthetic training data generator. Parser-validated, near-duplicate filtered. |
| `data/train-draft.jsonl`, `data/train-repair.jsonl` | Generated training sets (committed; regenerate with the command below). |
| `scripts/train-lora.py` | LoRA fine-tune of one base model for both calls. CPU-friendly. |
| `scripts/export-gguf.py` | Merge LoRA, convert to GGUF, quantize (Q4_K_M default), print sha256. |
| `scripts/get-llama-cpp.sh` | Fetch a llama.cpp working dir (clone + prebuilt release binaries). |
| `scripts/eval-gguf.sh` | Serve a GGUF with llama-server and run Velvarr's gold-set eval against it. |
| `scripts/benchmark.sh` | Cold load, peak RSS, warm p95 per suite, on x86-64 and Raspberry Pi 5. |
| `scripts/candidates.json` | Candidate base models, licenses, gate notes. |
| `docs/` | Data recipe, training plan, benchmark plan, model card template, training handoff. |

## Prerequisites

- node >= 20, bash, curl, git.
- python3 >= 3.11 with venv, for training and export.
- A Velvarr checkout at commit `5a606e3` or later, with deps installed
  (`bun install --frozen-lockfile`). Below it is `$VELVARR`. It holds the gold
  fixtures and the eval script.
- llama.cpp from `scripts/get-llama-cpp.sh` (clone for
  `convert_hf_to_gguf.py`, prebuilt release binaries for `llama-server` and
  `llama-quantize`). Below its dir is `$LLAMA_CPP`.

## Reproduce

### 1. Data generation (offline, seeded)

```bash
node scripts/gen-data.mjs \
  --vocab data/vocab.json \
  --gold-dir "$VELVARR/tests/fixtures" \
  --out-draft data/train-draft.jsonl \
  --out-repair data/train-repair.jsonl \
  --draft-count 800 --repair-count 300 --seed 42
```

Every pair is validated against the vendored parsers before it is written.
Near-duplicates of the gold cases (token-set equal or Jaccard >= 0.8) are
dropped. See `docs/data-plan.md`. Optional: `--paraphraser URL` rewords the
surface text through a local OpenAI-style server; never the expected JSON.

### 2. Vendor parity test (fast; run it after any re-vendor)

```bash
node scripts/test-vendor-parity.mjs --velvarr "$VELVARR"
```

### 3. Training (one LoRA for both calls)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/train-lora.py \
  --draft-data data/train-draft.jsonl \
  --repair-data data/train-repair.jsonl \
  --base Qwen/Qwen2.5-0.5B-Instruct \
  --out runs/qwen05
```

Repeat per candidate with `--base` from `scripts/candidates.json`. Policy:
train the 0.5B primary first; try the 1.5B and 1.7B only if a bar fails.
SmolLM2-360M is the latency floor; expect it to miss quality bars.
See `docs/train-plan.md`.

### 4. GGUF export

```bash
.venv/bin/python scripts/export-gguf.py \
  --base Qwen/Qwen2.5-0.5B-Instruct \
  --lora runs/qwen05/adapter \
  --out models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf \
  --quant Q4_K_M \
  --llama-cpp "$LLAMA_CPP"
```

Prints `path:`, `size_bytes:`, `sha256:`.

### 5. Gold-set evaluation through Velvarr's eval script

```bash
GGUF=models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf \
LLAMA_SERVER="$LLAMA_CPP/llama-server" \
VELVARR_DIR="$VELVARR" \
bash scripts/eval-gguf.sh
```

The script serves the GGUF, runs `scripts/prose-eval.ts` (same prompts,
schema and parsers as a member search) and exits with the eval's code. The
bars: schema-valid 100%, no refusals, every source in the text, exact fields
>= 90%, category F1 >= 85%, match rates >= 90%, repair picks F1 >= 85%.

### 6. Benchmark (operator, per host)

```bash
GGUF=models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf \
LLAMA_SERVER="$LLAMA_CPP/llama-server" \
GOLD_DIR="$VELVARR/tests/fixtures" \
HOSTLABEL=x86-64-4core \
bash scripts/benchmark.sh
```

Paste the whole output block back to the card. Gates: peak RSS <= 2 GB, warm
p95 <= 10 s per call, GGUF download <= 1.2 GB. See `docs/bench-plan.md`.

### 7. Publish (after every gate passes on both hosts)

The operator creates the Hugging Face repo
`Skare69/velvarr-prose-<base>-GGUF` (public, Apache-2.0), then:

```bash
huggingface-cli upload "Skare69/velvarr-prose-qwen2.5-0.5b-instruct-GGUF" \
  models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf \
  velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf
```

The model card (`docs/model-card.template.md`, placeholders filled from the
measured numbers) goes into the HF repo's README.

## Maintainer: repo metadata

```bash
gh repo edit Skare69/velvarr-prose-model \
  --description "LoRA-tuned small-model pipeline for Velvarr natural-language search: synthetic data, training, GGUF export, gold-set eval, CPU benchmarks" \
  --add-topic velvarr --add-topic lora --add-topic fine-tuning \
  --add-topic gguf --add-topic llama-cpp --add-topic synthetic-data \
  --add-topic json-schema --add-topic cpu-inference --add-topic qwen2
```

## Data statement

Synthetic data only, generated from public provider tag vocabulary and
invented names. No member data, no real private persons. Performer names in
the vocabulary are invented; title phrases are mainstream film words.

## License

Apache-2.0. Base models are Apache-2.0 (Qwen2.5 0.5B/1.5B, SmolLM2, Inkling
2 Mini); Qwen2.5-3B and Llama 3.2 are excluded by license, see
`scripts/candidates.json`.
