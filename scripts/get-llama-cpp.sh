#!/usr/bin/env bash
# Fetch a llama.cpp working dir for GGUF export and llama-server:
# a shallow clone holds convert_hf_to_gguf.py; prebuilt release binaries hold
# llama-server and llama-quantize (no compiler needed on the host).
# Usage: scripts/get-llama-cpp.sh [dest-dir] [release-tag]
#   dest-dir   default ./llama.cpp
#   release-tag default b12847 (known good: has ubuntu x64 and arm64 assets)
set -euo pipefail

DEST="${1:-llama.cpp}"
TAG="${2:-b12847}"

case "$(uname -m)" in
  x86_64) ASSET="llama-${TAG}-bin-ubuntu-x64.tar.gz" ;;
  aarch64|arm64) ASSET="llama-${TAG}-bin-ubuntu-arm64.tar.gz" ;;
  *) echo "unsupported arch: $(uname -m)" >&2; exit 1 ;;
esac

if [ ! -d "$DEST" ]; then
  git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$DEST"
fi

BIN_DIR="$DEST/build-bin"
mkdir -p "$BIN_DIR"
if [ ! -x "$BIN_DIR/llama-server" ]; then
  curl -sL -o "$BIN_DIR/$ASSET" \
    "https://github.com/ggml-org/llama.cpp/releases/download/${TAG}/${ASSET}"
  tar xzf "$BIN_DIR/$ASSET" -C "$BIN_DIR"
  chmod +x "$BIN_DIR"/llama-* 2>/dev/null || true
  rm -f "$BIN_DIR/$ASSET"
fi

echo "LLAMA_CPP=$DEST"
echo "llama-server: $BIN_DIR/llama-server"
echo "llama-quantize: $BIN_DIR/llama-quantize"
echo "convert script: $DEST/convert_hf_to_gguf.py"
"$BIN_DIR/llama-server" --version | head -1
