#!/usr/bin/env bash
# The one-command benchmark for a velvarr-prose GGUF (VELV-309), for every
# host (x86-64 Linux, Raspberry Pi 5 arm64). Measures: cold-load seconds,
# peak RSS of the whole llama-server process tree during load and one warm
# call, warm latency per gold suite (draft, then repair; strictly one
# request at a time), and wall time for the first 20 draft+repair pairs.
# Portable bash: timestamps come from bash 5's EPOCHREALTIME (no GNU-only
# date flags), sampling uses plain ps + awk, sort uses -n.
#
# Usage (env vars, or the same names as lowercase --flags):
#   GGUF=models/velvarr-prose-...Q4_K_M.gguf \
#   LLAMA_SERVER="$LLAMA_CPP/build-bin/llama-server" \
#   GOLD_DIR="$VELVARR/tests/fixtures" \
#   HOSTLABEL=x86-64-4core \
#   bash scripts/benchmark.sh
# Defaults: PORT=8176 THREADS=4 WARMUP=3 HOSTLABEL=$(uname -m).
# The report block on stdout starts with "=== velvarr-prose benchmark ===";
# progress notes go to stderr. Paste the whole block back to the card.
# Request bodies come from scripts/request-bodies.mjs and are generated
# BEFORE any server starts. The EXIT trap kills only the llama-server and
# the sampler this script started, and removes its own temp dir.
set -euo pipefail

die() {
  echo "benchmark: $*" >&2
  exit 1
}

# ---- inputs: env vars or --flags ------------------------------------------
GGUF="${GGUF:-}"
LLAMA_SERVER="${LLAMA_SERVER:-}"
GOLD_DIR="${GOLD_DIR:-}"
PORT="${PORT:-8176}"
THREADS="${THREADS:-4}"
WARMUP="${WARMUP:-3}"
HOSTLABEL="${HOSTLABEL:-}"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --gguf) GGUF="${2:?--gguf needs a value}"; shift 2 ;;
    --llama-server) LLAMA_SERVER="${2:?--llama-server needs a value}"; shift 2 ;;
    --gold-dir) GOLD_DIR="${2:?--gold-dir needs a value}"; shift 2 ;;
    --port) PORT="${2:?--port needs a value}"; shift 2 ;;
    --threads) THREADS="${2:?--threads needs a value}"; shift 2 ;;
    --warmup) WARMUP="${2:?--warmup needs a value}"; shift 2 ;;
    --host-label) HOSTLABEL="${2:?--host-label needs a value}"; shift 2 ;;
    *) die "unknown argument $1 (use --gguf --llama-server --gold-dir --port --threads --warmup --host-label)" ;;
  esac
done

[ -n "$GGUF" ] || die "set GGUF to the .gguf model file"
[ -n "$LLAMA_SERVER" ] || die "set LLAMA_SERVER to the llama-server binary"
[ -n "$GOLD_DIR" ] || die "set GOLD_DIR to the gold fixture dir (tests/fixtures)"
[ -f "$GGUF" ] || die "GGUF is not a file: $GGUF"
[ -x "$LLAMA_SERVER" ] || die "LLAMA_SERVER is not executable: $LLAMA_SERVER"
[ -f "$GOLD_DIR/prose-gold.jsonl" ] || die "missing $GOLD_DIR/prose-gold.jsonl"
[ -f "$GOLD_DIR/prose-repair-gold.jsonl" ] || die "missing $GOLD_DIR/prose-repair-gold.jsonl"
case "$PORT$THREADS$WARMUP" in ''|*[!0-9]*) die "PORT, THREADS and WARMUP must be whole numbers" ;; esac
[ "$THREADS" -ge 1 ] || die "THREADS must be >= 1"
HOSTLABEL="${HOSTLABEL:-$(uname -m)}"
HEALTH_TIMEOUT=120

for cmd in node curl awk ps sort sha256sum; do
  command -v "$cmd" >/dev/null 2>&1 || die "$cmd is not on PATH"
done
if curl -s --max-time 2 -o /dev/null "http://127.0.0.1:$PORT/health"; then
  die "port $PORT already answers /health; another llama-server seems to run there"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/velvarr-bench.XXXXXX")"

# ---- helpers --------------------------------------------------------------
now_s() {
  # Fractional seconds without external processes (bash >= 5); falls back to
  # whole seconds from date when EPOCHREALTIME is missing.
  printf '%s' "${EPOCHREALTIME:-$(date +%s)}"
}
elapsed() {
  awk -v a="$1" -v b="$2" 'BEGIN { printf "%.2f", b - a }'
}

SERVER_PID=""
SAMPLER_PID=""
cleanup() {
  if [ -n "$SAMPLER_PID" ] && kill -0 "$SAMPLER_PID" 2>/dev/null; then
    kill "$SAMPLER_PID" 2>/dev/null || true
    wait "$SAMPLER_PID" 2>/dev/null || true
  fi
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT
# INT/TERM: turn the signal into an exit so the EXIT trap cleans up.
trap 'exit 130' INT
trap 'exit 143' TERM

wait_health() { # $1 = server pid; dies when the server dies or hangs
  local pid="$1" code=000
  local deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
  while :; do
    if ! kill -0 "$pid" 2>/dev/null; then
      die "llama-server exited before /health turned 200"
    fi
    code=$(curl -s --max-time 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
    if [ "$code" = "200" ]; then
      return 0
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
      die "/health not 200 within ${HEALTH_TIMEOUT}s (last code $code)"
    fi
    sleep 0.5
  done
}

start_sampler() { # $1 = server pid, $2 = peak file
  cat > "$TMP_DIR/sampler.sh" <<'SAMPLER'
# Peak-RSS sampler child of benchmark.sh: every 200 ms sum the RSS (kB) of
# the process tree rooted at $1 and keep the peak in the file $2. Plain ps
# + awk ppid walk, portable; no pgrep/pstree.
root="$1"
peak_file="$2"
peak=0
while :; do
  kb=$(ps -eo pid=,ppid=,rss= 2>/dev/null | awk -v root="$root" '
    { pid[$1] = $2; rss[$1] = $3 }
    function walk(r,    sum, n, i, child) {
      if (r in seen) return 0
      seen[r] = 1
      sum = (r in rss) ? rss[r] : 0
      n = split(kids[r], child, " ")
      for (i = 1; i <= n; i++) sum += walk(child[i])
      return sum
    }
    END {
      for (p in pid) kids[pid[p]] = kids[pid[p]] " " p
      print walk(root)
    }')
  case "$kb" in ''|*[!0-9]*) kb=0 ;; esac
  if [ "$kb" -gt "$peak" ]; then
    peak=$kb
    printf '%s\n' "$kb" > "$peak_file"
  fi
  sleep 0.2
done
SAMPLER
  bash "$TMP_DIR/sampler.sh" "$1" "$2" &
  SAMPLER_PID=$!
}
stop_sampler() {
  local pid="$SAMPLER_PID"
  SAMPLER_PID=""
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

post_body() { # $1 = body file; prints "<http_code> <time_total>"
  curl -s --max-time 120 -o /dev/null -w '%{http_code} %{time_total}' \
    -X POST -H 'Content-Type: application/json' \
    --data-binary @"$1" \
    "http://127.0.0.1:$PORT/v1/chat/completions"
}

post_checked() { # $1 = body file, $2 = label; dies unless HTTP 200
  local out code
  out=$(post_body "$1") || die "$2: curl failed"
  code="${out%% *}"
  [ "$code" = "200" ] || die "$2: HTTP $code"
}

run_suite() { # $1 = bodies file, $2 = label, $3 = stats out file
  local bodies="$1" label="$2" stats="$3" line i=0 out code
  head -n 1 "$bodies" > "$TMP_DIR/one-body.json"
  while [ "$i" -lt "$WARMUP" ]; do
    post_checked "$TMP_DIR/one-body.json" "$label warmup $((i + 1))"
    i=$((i + 1))
  done
  : > "$TMP_DIR/times.txt"
  i=0
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    i=$((i + 1))
    printf '%s' "$line" > "$TMP_DIR/one-body.json"
    out=$(post_body "$TMP_DIR/one-body.json") || die "$label call $i: curl failed"
    code="${out%% *}"
    [ "$code" = "200" ] || die "$label call $i: HTTP $code"
    printf '%s\n' "${out##* }" >> "$TMP_DIR/times.txt"
  done < "$bodies"
  sort -n "$TMP_DIR/times.txt" | awk -v label="$label" '
    { v[NR] = $1 }
    END {
      if (NR == 0) { printf "%s: n=0\n", label; exit }
      over = 0
      for (j = 1; j <= NR; j++) if (v[j] > 10) over++
      printf "%s: n=%d min=%.3f p50=%.3f p95=%.3f max=%.3f over_10s=%d\n",
        label, NR, v[1], v[int((NR + 1) / 2)], v[int((NR + 1) * 0.95)], v[NR], over
    }' > "$stats"
}

# ---- 1. request bodies first (no server running yet) ----------------------
echo "benchmark: generating request bodies from $GOLD_DIR" >&2
# request-bodies.mjs prints {text, today|items, body}; llama-server takes
# only the chat body, so keep .body, one JSON object per line.
BODY_ONLY='require("readline").createInterface({ input: process.stdin })
  .on("line", (l) => { if (l.trim()) console.log(JSON.stringify(JSON.parse(l).body)); });'
if ! node "$SCRIPT_DIR/request-bodies.mjs" draft --gold-dir "$GOLD_DIR" \
  | node -e "$BODY_ONLY" > "$TMP_DIR/draft.jsonl"; then
  die "request-bodies.mjs draft failed"
fi
if ! node "$SCRIPT_DIR/request-bodies.mjs" repair --gold-dir "$GOLD_DIR" \
  | node -e "$BODY_ONLY" > "$TMP_DIR/repair.jsonl"; then
  die "request-bodies.mjs repair failed"
fi
[ -s "$TMP_DIR/draft.jsonl" ] || die "no draft bodies generated"
[ -s "$TMP_DIR/repair.jsonl" ] || die "no repair bodies generated"
head -n 20 "$TMP_DIR/draft.jsonl" > "$TMP_DIR/pair-draft.jsonl"
head -n 20 "$TMP_DIR/repair.jsonl" > "$TMP_DIR/pair-repair.jsonl"
N_DRAFT="$(wc -l < "$TMP_DIR/draft.jsonl")"
N_REPAIR="$(wc -l < "$TMP_DIR/repair.jsonl")"
PAIR_N="$(wc -l < "$TMP_DIR/pair-draft.jsonl")"

# ---- 2. model metadata ----------------------------------------------------
GGUF_NAME="$(basename "$GGUF")"
GGUF_SHA="$(sha256sum "$GGUF" | awk '{print $1}')"
GGUF_MIB="$(awk -v b="$(wc -c < "$GGUF")" 'BEGIN { printf "%.1f", b / 1048576 }')"
VERSION_LINE="$("$LLAMA_SERVER" --version 2>/dev/null | head -n 1 || true)"
[ -n "$VERSION_LINE" ] || VERSION_LINE="unknown"

# ---- 3. cold load with peak-RSS sampling ----------------------------------
echo "benchmark: starting llama-server (cold load)" >&2
t_start="$(now_s)"
# -c 4096: the default is the model's full context (32k for Qwen2.5), whose KV
# cache alone adds about 900 MiB; every gold request fits in 4096 tokens.
"$LLAMA_SERVER" -m "$GGUF" --port "$PORT" --host 127.0.0.1 --threads "$THREADS" -c 4096 &
SERVER_PID=$!
start_sampler "$SERVER_PID" "$TMP_DIR/peak-kb.txt"
wait_health "$SERVER_PID"
t_ready="$(now_s)"
COLD_LOAD="$(elapsed "$t_start" "$t_ready")"

# One warm call, still sampling: the peak covers load + this call.
head -n 1 "$TMP_DIR/draft.jsonl" > "$TMP_DIR/one-body.json"
post_checked "$TMP_DIR/one-body.json" "warm call"
stop_sampler
PEAK_KB="$(cat "$TMP_DIR/peak-kb.txt" 2>/dev/null || echo 0)"
PEAK_MIB="$(awk -v kb="$PEAK_KB" 'BEGIN { printf "%.1f", kb / 1024 }')"

# ---- 4. warm latency per suite, strictly one request at a time ------------
echo "benchmark: draft suite ($N_DRAFT calls after $WARMUP warmups)" >&2
run_suite "$TMP_DIR/draft.jsonl" "draft_suite" "$TMP_DIR/stats-draft.txt"
echo "benchmark: repair suite ($N_REPAIR calls after $WARMUP warmups)" >&2
run_suite "$TMP_DIR/repair.jsonl" "repair_suite" "$TMP_DIR/stats-repair.txt"

# ---- 5. full-search wall time, first 20 draft+repair pairs ----------------
echo "benchmark: first $PAIR_N draft+repair pairs" >&2
t_pairs_start="$(now_s)"
i=0
while IFS= read -r dline && IFS= read -r rline <&3; do
  i=$((i + 1))
  printf '%s' "$dline" > "$TMP_DIR/one-body.json"
  post_checked "$TMP_DIR/one-body.json" "pair $i draft"
  printf '%s' "$rline" > "$TMP_DIR/one-body.json"
  post_checked "$TMP_DIR/one-body.json" "pair $i repair"
done < "$TMP_DIR/pair-draft.jsonl" 3< "$TMP_DIR/pair-repair.jsonl"
t_pairs_end="$(now_s)"
PAIRS_WALL="$(elapsed "$t_pairs_start" "$t_pairs_end")"

# ---- 6. report block ------------------------------------------------------
{
  echo "=== velvarr-prose benchmark ==="
  echo "date_utc: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "host: $HOSTLABEL"
  echo "gguf: $GGUF_NAME"
  echo "gguf_size_mib: $GGUF_MIB"
  echo "sha256: $GGUF_SHA"
  echo "llama-server: $VERSION_LINE"
  echo "threads: $THREADS ctx: 4096 warmup_calls: $WARMUP port: $PORT"
  echo "cold_load_s: $COLD_LOAD"
  echo "peak_rss_mib: $PEAK_MIB"
  cat "$TMP_DIR/stats-draft.txt"
  cat "$TMP_DIR/stats-repair.txt"
  echo "first20_pairs_wall_s: $PAIRS_WALL (n_pairs=$PAIR_N)"
}
# Explicit exit so the EXIT trap (server + sampler cleanup) runs everywhere,
# including shells that skip traps after an implicit end of script.
exit 0
