<!-- Benchmark and eval plan for the velvarr-prose GGUF (VELV-309): how to
     get llama-server on each host, the exact commands, what to paste back,
     and the gates a GGUF must pass before release. -->

# Benchmark and eval plan

One GGUF must pass two checks on each host: the gold-set eval and the
latency and RAM benchmark. This file gives the steps for an x86-64 Linux
host and for a Raspberry Pi 5 (arm64). Run the checks on an idle host. No
other load may run during a measurement.

## Prepare the host

You need on the host:

- node >= 20, bash >= 5, curl, git, sha256sum, awk. Both hosts ship these.
- This repo, so that `scripts/` is reachable. Below it is the repo root.
- A Velvarr checkout at commit `5a606e3` or later. Below it is `$VELVARR`.
  Install its deps once:

  ```bash
  cd "$VELVARR" && bun install --frozen-lockfile
  ```

  The eval script imports the checkout's TypeScript sources, so the deps
  are necessary.
- The GGUF file, for example
  `models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf`. The download
  must stay at or under 1.2 GB (1200000000 bytes, about 1.15 GiB). Check
  the size after the download:

  ```bash
  wc -c < models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf
  ```

## Get llama-server

### x86-64 Linux

The prebuilt release asset is enough. `scripts/get-llama-cpp.sh` clones
llama.cpp at tag `b12847` and downloads the ubuntu-x64 asset into
`llama.cpp/build-bin/`. The clone also holds `convert_hf_to_gguf.py` for
the export step.

```bash
bash scripts/get-llama-cpp.sh
LLAMA_SERVER="$(pwd)/llama.cpp/build-bin/llama-server"
"$LLAMA_SERVER" --version
```

### Raspberry Pi 5 (arm64)

First try the same script. It picks the ubuntu-arm64 asset when the
release tag has one:

```bash
bash scripts/get-llama-cpp.sh
LLAMA_SERVER="$(pwd)/llama.cpp/build-bin/llama-server"
"$LLAMA_SERVER" --version
```

If the asset download fails because the tag has no arm64 asset, build from
source. This needs cmake, a C and C++ compiler, and about 1 GB of disk.
The build takes tens of minutes on a Pi 5:

```bash
git clone --depth 1 --branch b12847 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build llama.cpp/build --config Release -j 4 --target llama-server
LLAMA_SERVER="$(pwd)/llama.cpp/build/bin/llama-server"
"$LLAMA_SERVER" --version
```

Keep the first `--version` line. The benchmark block includes it, so both
hosts show the exact llama.cpp build.

## Run the gold-set eval

The eval replays 215 draft and 50 repair gold cases through the production
request path and prints a JSON summary for every quality bar. It exits 0
only when every bar passes.

```bash
GGUF=models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf \
LLAMA_SERVER="$LLAMA_SERVER" \
VELVARR_DIR="$VELVARR" \
bash scripts/eval-gguf.sh
```

Defaults: PORT=8176, THREADS=4, CONCURRENCY=1. The script writes the eval
output to `eval-gguf.log` (change it with EVAL_LOG) and always stops the
llama-server it started.

## Run the benchmark

Run it after the eval passes. Keep the host idle for the whole run.

```bash
GGUF=models/velvarr-prose-qwen2.5-0.5b-instruct-Q4_K_M.gguf \
LLAMA_SERVER="$LLAMA_SERVER" \
GOLD_DIR="$VELVARR/tests/fixtures" \
HOSTLABEL=x86-64-4core \
bash scripts/benchmark.sh
```

On the Pi use for example `HOSTLABEL=pi5-arm64-4core`. The same names also
exist as flags, for example `--gguf models/... --host-label pi5-arm64-4core`.
Defaults: PORT=8176, THREADS=4, WARMUP=3, HOSTLABEL from `uname -m`.

The benchmark does these steps in this order:

1. Generates the request bodies from the gold fixtures with
   `scripts/request-bodies.mjs`, before any server starts.
2. Starts llama-server with `-c 4096` and measures the cold load, from
   process start to the first 200 answer of `/health`. Without `-c`, the
   server takes the model's full context (32k for Qwen2.5), and that KV
   cache adds about 900 MiB of RSS. Every gold request fits in 4096 tokens.
   Velvarr's bundled llama-server must start with the same `-c 4096`.
3. Samples the RSS of the whole llama-server process tree every 200 ms
   during the load and one warm call, and reports the peak sum in MiB.
4. Replays every draft case, then every repair case, one request at a
   time, after 3 warmup calls per suite. It reports n, min, p50, p95, max
   and the count over 10 s per suite, with per-call time from curl.
5. Sends the first 20 draft and repair pairs and reports one wall time.

Pi notes: keep the board cool, so the CPU does not throttle. Use fast
storage, for example USB SSD. Use the power supply rated for the board.

## What to paste back

Paste these three things to the card:

1. The eval exit code and the JSON summary block from the eval output. The
   block starts with `{` and holds the `draft` and `repair` results.
2. The whole `=== velvarr-prose benchmark ===` block from stdout.
3. The eval log file, only when a quality bar fails.

## Gates

The GGUF passes on a host only when every gate holds:

| Gate | Limit |
| --- | --- |
| GGUF file size | <= 1.2 GB (1200000000 bytes) |
| llama-server peak RSS (load + one warm call, `-c 4096`) | <= 2 GB (2048 MiB) |
| Warm p95 per call, each suite | <= 10 s |
| Schema-invalid replies | 0 |
| Refusals | 0 |
| Transport errors | 0 |
| Source occurrence (each source is in the text) | 100% |
| Exact fields: type, sort, year, date, performersMode, studiosWithChildren, followedPerformers | >= 90% |
| Micro F1: include, exclude, performers, studios | >= 85% |
| Match rates: titleWords, includeGrouping, skipped | >= 90% |
| Repair picks F1 | >= 85% |

A failed gate on one host stops the release. The publish steps live in
README.md under "Publish", and they start only after every gate passes on
both hosts.
