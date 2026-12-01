#!/usr/bin/env python3
# Merge a trained LoRA adapter into its base model and export a quantized GGUF.
# Chain: merge_and_unload -> bf16 safetensors in a private temp dir ->
# llama.cpp convert_hf_to_gguf.py (f16 GGUF, the quantize source) ->
# llama-quantize -> final Q4_K_M-class GGUF. Prints path:, size_bytes:, sha256:
# and removes only the temp dir it created. A local --base forces offline mode
# before transformers is imported.

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile


def parse_args():
    p = argparse.ArgumentParser(
        description="Merge LoRA into base, convert to GGUF f16, quantize, print sha256.")
    p.add_argument("--base", required=True, metavar="ID_OR_PATH",
                   help="HF model id or local path of the base model (same as training)")
    p.add_argument("--lora", required=True, metavar="DIR",
                   help="adapter dir from scripts/train-lora.py (<out>/adapter)")
    p.add_argument("--out", required=True, metavar="FILE.gguf",
                   help="output GGUF path")
    p.add_argument("--quant", default="Q4_K_M", metavar="TYPE",
                   help="llama-quantize type (default: Q4_K_M)")
    p.add_argument("--llama-cpp", required=True, metavar="DIR",
                   help="llama.cpp dir from scripts/get-llama-cpp.sh")
    return p.parse_args()


ARGS = parse_args()

# A local --base must load with no network access. HF_HUB_OFFLINE is read at
# import time by huggingface_hub, so set it before the transformers import
# below, and pass local_files_only to every from_pretrained call.
BASE_IS_LOCAL = os.path.exists(os.path.expanduser(ARGS.base))
if BASE_IS_LOCAL:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch  # noqa: E402  (must come after the offline env setup above)
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def find_convert_script(llama_cpp):
    path = os.path.join(llama_cpp, "convert_hf_to_gguf.py")
    return path if os.path.isfile(path) else None


def find_quantizer(llama_cpp):
    # get-llama-cpp.sh drops prebuilt release binaries into DIR/build-bin;
    # a from-source build has them in DIR/build/bin.
    for rel in ("llama-quantize", os.path.join("build", "bin", "llama-quantize"),
                os.path.join("build-bin", "llama-quantize")):
        path = os.path.join(llama_cpp, rel)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def require_gguf_package():
    # convert_hf_to_gguf.py runs in this interpreter; a missing gguf package
    # would only surface after the merge, so check up front.
    try:
        import gguf  # noqa: F401
    except ImportError:
        sys.exit("error: convert_hf_to_gguf.py needs the 'gguf' python package "
                 "in this venv; install it with: pip install gguf")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    args = ARGS
    require_gguf_package()

    convert = find_convert_script(args.llama_cpp)
    if convert is None:
        sys.exit(f"error: convert_hf_to_gguf.py not found under {args.llama_cpp}; "
                 "run scripts/get-llama-cpp.sh first")
    quantizer = find_quantizer(args.llama_cpp)
    if quantizer is None:
        sys.exit(f"error: llama-quantize not found under {args.llama_cpp} "
                 "(looked in ., build/bin, build-bin); run scripts/get-llama-cpp.sh first")

    out_path = os.path.abspath(args.out)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"loading base: {args.base}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=torch.bfloat16,
        local_files_only=BASE_IS_LOCAL,
        low_cpu_mem_usage=True,
    )
    print(f"loading lora: {args.lora}")
    model = PeftModel.from_pretrained(model, args.lora, local_files_only=True)
    print("merging adapter weights")
    model = model.merge_and_unload()

    # F16 intermediate: llama-quantize reads f16/f32 and does the quantization
    # itself, so the convert step must not pre-quantize.
    merged_dir = tempfile.mkdtemp(prefix="velvarr-merged-")
    f16_path = os.path.join(merged_dir, "merged-f16.gguf")
    try:
        model.save_pretrained(merged_dir, safe_serialization=True)
        tok = AutoTokenizer.from_pretrained(args.base, local_files_only=BASE_IS_LOCAL)
        tok.save_pretrained(merged_dir)
        print(f"converting to f16 GGUF: {convert}")
        subprocess.run([sys.executable, convert, merged_dir,
                        "--outfile", f16_path, "--outtype", "f16"], check=True)
        print(f"quantizing to {args.quant}: {quantizer}")
        subprocess.run([quantizer, f16_path, out_path, args.quant], check=True)
    finally:
        shutil.rmtree(merged_dir)  # only the dir this run created

    size = os.path.getsize(out_path)
    digest = sha256_file(out_path)
    print(f"path: {out_path}")
    print(f"size_bytes: {size}")
    print(f"sha256: {digest}")


if __name__ == "__main__":
    main()
