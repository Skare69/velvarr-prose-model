# Training handoff: run on your box

The card's training runs on the operator's machine (gate decision), not in
the tracker container and never on the homelab. Everything below is two
installation steps and five commands; you paste three output blocks back to
the card. Estimated wall time for the primary run (Qwen2.5-0.5B LoRA, 3
epochs over ~1100 short examples, CPU): roughly 1-3 h on a modern 8-core
desktop; faster with more cores.

## 0. One-time setup

Windows: run all commands inside WSL2 (Ubuntu). Native Linux: as written.

```bash
# node >= 20, python3 >= 3.11 with venv, git, curl must be on PATH
git clone https://github.com/Skare69/velvarr-prose-model.git
cd velvarr-prose-model

# llama.cpp working dir: shallow clone + prebuilt release binaries
bash scripts/get-llama-cpp.sh
export LLAMA_CPP="$PWD/llama.cpp"
export LLAMA_SERVER="$LLAMA_CPP/build-bin/llama-server"

# python training env
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Velvarr checkout with deps (gold fixtures + eval script live there)
export VELVARR=/mnt/c/workspace/velvarr   # adjust to your checkout
cd "$VELVARR" && bun install --frozen-lockfile && cd -
```

## 1. Sanity: vendor parity + dataset gate (seconds)

```bash
node scripts/test-vendor-parity.mjs --velvarr "$VELVARR"
node scripts/verify-dataset.mjs \
  --draft data/train-draft.jsonl --repair data/train-repair.jsonl \
  --gold-dir "$VELVARR/tests/fixtures"
```

Both print a summary and exit 0 when clean.

## 2. Train the primary candidate (the long step)

On a host with an NVIDIA GPU, install the CUDA torch wheel instead of the
CPU wheel (`--index-url https://download.pytorch.org/whl/cu130`): this step
then takes minutes, not hours. See `docs/train-plan.md`, "Compute behavior".

```bash
.venv/bin/python scripts/train-lora.py \
  --draft-data data/train-draft.jsonl \
  --repair-data data/train-repair.jsonl \
  --base Qwen/Qwen2.5-0.5B-Instruct \
  --out runs/qwen05
```

## 3. Export the GGUF

```bash
mkdir -p models
.venv/bin/python scripts/export-gguf.py \
  --base Qwen/Qwen2.5-0.5B-Instruct \
  --lora runs/qwen05/adapter \
  --out models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf \
  --quant Q4_K_M \
  --llama-cpp "$LLAMA_CPP"
```

## 4. Gold-set eval (about 10-30 min on CPU; `--concurrency 4` is fine here)

```bash
GGUF=models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf \
VELVARR_DIR="$VELVARR" \
LLAMA_SERVER="$LLAMA_SERVER" \
CONCURRENCY=4 \
bash scripts/eval-gguf.sh
```

## 5. Benchmark (gate conditions: 4 threads, one request at a time)

```bash
GGUF=models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf \
GOLD_DIR="$VELVARR/tests/fixtures" \
LLAMA_SERVER="$LLAMA_SERVER" \
HOSTLABEL=x86-64-4core \
bash scripts/benchmark.sh
```

## 6. Paste back

Reply on the card with these three blocks:

1. From step 2: the last ~10 loss entries and the final eval loss from
   `runs/qwen05/train-log.json`.
2. From step 3: the full `path: / size_bytes: / sha256:` line.
3. From step 4: the eval's bars table and exit note; from step 5: the whole
   `=== velvarr-prose benchmark ===` block.

If a quality bar fails, the same sequence reruns with
`--base Qwen/Qwen2.5-1.5B-Instruct` (then SmolLM2-1.7B); keep the failing
run's numbers - the selection report lists every candidate with its scores.
