#!/usr/bin/env bash
# Eval a velvarr-prose GGUF against Velvarr's gold set (VELV-309): serve it
# with llama-server, wait for /health, replay the gold fixtures through
# scripts/prose-eval.ts (same prompts, schema and parsers as a member
# search), tee the output, and exit with the eval's exit code. The EXIT trap
# kills only the llama-server this script started.
#
# Env (all required unless a default is shown):
#   GGUF        path to the .gguf model file
#   LLAMA_SERVER path to the llama-server binary
#   VELVARR_DIR  Velvarr checkout holding scripts/prose-eval.ts and the gold
#                fixtures. Needs its deps installed once
#                (bun install --frozen-lockfile); prose-eval.ts imports the
#                checkout's own TypeScript sources.
#   PORT=8176  THREADS=4  CONCURRENCY=1
#   EVAL_LOG=eval-gguf.log  where tee writes the eval output
set -euo pipefail

: "${GGUF:?set GGUF to the .gguf model file}"
: "${LLAMA_SERVER:?set LLAMA_SERVER to the llama-server binary}"
: "${VELVARR_DIR:?set VELVARR_DIR to the Velvarr checkout}"
PORT="${PORT:-8176}"
THREADS="${THREADS:-4}"
CONCURRENCY="${CONCURRENCY:-1}"
EVAL_LOG="${EVAL_LOG:-eval-gguf.log}"
HEALTH_TIMEOUT=120

for f in "$GGUF" "$LLAMA_SERVER" "$VELVARR_DIR/scripts/prose-eval.ts"; do
  if [ ! -e "$f" ]; then
    echo "eval-gguf: missing $f" >&2
    exit 1
  fi
done
if ! command -v node >/dev/null 2>&1; then
  echo "eval-gguf: node is not on PATH" >&2
  exit 1
fi
if curl -s --max-time 2 -o /dev/null "http://127.0.0.1:$PORT/health"; then
  echo "eval-gguf: port $PORT already answers /health; another llama-server seems to run there" >&2
  exit 1
fi

SERVER_PID=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
# INT/TERM: turn the signal into an exit so the EXIT trap cleans up.
trap 'exit 130' INT
trap 'exit 143' TERM

# Same server context as scripts/benchmark.sh and Velvarr's bundled server.
"$LLAMA_SERVER" -m "$GGUF" --port "$PORT" --host 127.0.0.1 --threads "$THREADS" -c 4096 &
SERVER_PID=$!

# /health answers 503 while the model loads and 200 when ready. Stop early
# when the server process dies; give up after HEALTH_TIMEOUT seconds.
deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
code=000
while :; do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "eval-gguf: llama-server exited before /health turned 200" >&2
    exit 1
  fi
  code=$(curl -s --max-time 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
  if [ "$code" = "200" ]; then
    break
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "eval-gguf: /health not 200 within ${HEALTH_TIMEOUT}s (last code $code)" >&2
    exit 1
  fi
  sleep 0.5
done

# Suspend errexit around the pipeline so the eval's exit code survives tee.
set +e
node --experimental-strip-types "$VELVARR_DIR/scripts/prose-eval.ts" \
  --url "http://127.0.0.1:$PORT/v1" \
  --model prose \
  --concurrency "$CONCURRENCY" 2>&1 | tee "$EVAL_LOG"
rc=${PIPESTATUS[0]}
set -e

exit "$rc"
