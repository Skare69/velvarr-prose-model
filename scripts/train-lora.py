#!/usr/bin/env python3
# Train ONE LoRA adapter for both prose-search calls (draft + repair) on CPU.
# Input rows use the shared JSONL shape:
#   {"kind":"draft"|"repair","schema_name":"...","messages":[system,user,assistant]}
# where the assistant content is the compact JSON string of the target schema.
# Output: <out>/adapter (PEFT adapter + tokenizer) and <out>/train-log.json
# (run metadata, per-step train loss, per-epoch eval loss, final eval loss).
# CPU only: bf16 when the host supports it, else fp32; no GPU, no API calls,
# no paid services.

import argparse
import json
import os
import random


def parse_args():
    p = argparse.ArgumentParser(
        description="LoRA fine-tune one base model for both prose calls (draft + repair).")
    p.add_argument("--draft-data", required=True, metavar="FILE",
                   help="JSONL training set for the draft call (shared shape)")
    p.add_argument("--repair-data", required=True, metavar="FILE",
                   help="JSONL training set for the repair call (shared shape)")
    p.add_argument("--base", required=True, metavar="ID_OR_PATH",
                   help="HF model id or local path of the base model")
    p.add_argument("--out", default="lora-out", metavar="DIR",
                   help="output dir; holds adapter/ and train-log.json (default: lora-out)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--eval-fraction", type=float, default=0.05)
    p.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="auto",
                   help="'auto' picks bf16 on CUDA, or on CPU only when torch reports native "
                        "CPU bf16 support; on CPUs without bf16 vector units (avx512_bf16/AMX) "
                        "that math is emulated and ~50x slower than fp32, so pass fp32 there")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="'auto' uses CUDA when torch sees a GPU, else CPU. CPU-only hosts "
                        "without a GPU keep the original CPU-only behavior")
    p.add_argument("--threads", type=int, default=0,
                   help="torch threads; 0 uses all logical CPUs. On SMT hosts physical "
                        "cores are faster for GEMM (12 of 24 measured ~1.7x)")
    p.add_argument("--seed", type=int, default=42)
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
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

try:
    from transformers.utils import is_torch_bf16_cpu_available
except ImportError:  # older transformers keep the probe in torch itself
    def is_torch_bf16_cpu_available():
        try:
            a = torch.eye(2, dtype=torch.bfloat16)
            return bool((a @ a).sum().isfinite())
        except RuntimeError:
            return False


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("kind") not in ("draft", "repair"):
                raise ValueError(f"{path}:{lineno}: kind must be \"draft\" or \"repair\"")
            msgs = row.get("messages")
            if not (isinstance(msgs, list) and len(msgs) == 3
                    and isinstance(msgs[2].get("content"), str)
                    and [m.get("role") for m in msgs] == ["system", "user", "assistant"]):
                raise ValueError(f"{path}:{lineno}: messages must be [system, user, assistant]")
            rows.append(msgs)
    if not rows:
        raise ValueError(f"{path}: no training rows")
    return rows


def split_indices(n, eval_fraction, seed):
    """Shuffled train/eval index split, drawn per suite with the run seed."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    if n > 1 and eval_fraction > 0:
        n_eval = min(max(1, int(round(n * eval_fraction))), n - 1)
    else:
        n_eval = 0
    return order[n_eval:], order[:n_eval]


def encode_row(tok, messages, seq_len):
    """Tokenize one chat row; supervise (label) only the assistant tokens.

    Relies on the template's prefix property: rendering [system, user] with
    add_generation_prompt=True is a token prefix of the full render. ChatML
    templates (Qwen2.5, SmolLM2) have that property.

    Returns (example_dict, was_truncated).
    """
    prompt_ids = tok.apply_chat_template(messages[:-1], tokenize=True,
                                         add_generation_prompt=True)
    full_ids = tok.apply_chat_template(messages, tokenize=True,
                                       add_generation_prompt=False)
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "chat template lacks the prefix property: assistant-only loss "
            "masking needs a ChatML-style template (Qwen2.5 and SmolLM2 have one)")
    labels = [-100] * len(prompt_ids)
    labels.extend(full_ids[len(prompt_ids):])
    truncated = False
    if len(full_ids) > seq_len:
        # Keep the tail: the supervised assistant JSON sits at the end, so
        # left-truncation cuts only masked system/user tokens.
        full_ids = full_ids[-seq_len:]
        labels = labels[-seq_len:]
        truncated = True
    if all(lab == -100 for lab in labels):
        raise ValueError("empty assistant content: nothing to supervise")
    return {"input_ids": full_ids, "labels": labels}, truncated


def make_collator(pad_id):
    def collate(features):
        width = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attention = [], [], []
        for f in features:
            pad = width - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attention.append([1] * (width - pad) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }
    return collate


def main():
    args = ARGS
    draft = load_jsonl(args.draft_data)
    repair = load_jsonl(args.repair_data)
    print(f"loaded rows: draft={len(draft)} repair={len(repair)}")

    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=BASE_IS_LOCAL)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_ds, eval_ds, n_trunc = [], [], 0
    suites = (
        (draft, "draft"),
        (repair, "repair"),
    )
    for rows, name in suites:
        train_idx, eval_idx = split_indices(len(rows), args.eval_fraction, args.seed)
        for i in train_idx:
            ex, trunc = encode_row(tok, rows[i], args.seq_len)
            train_ds.append(ex)
            n_trunc += trunc
        for i in eval_idx:
            eval_ds.append(encode_row(tok, rows[i], args.seq_len)[0])
        print(f"{name}: {len(train_idx)} train, {len(eval_idx)} eval rows")
    random.Random(args.seed).shuffle(train_ds)  # mix draft and repair rows
    if n_trunc:
        print(f"note: {n_trunc} rows exceeded seq_len={args.seq_len} and were "
              "left-truncated (masked prefix cut; supervised JSON tail kept)")

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if args.dtype == "auto":
        use_bf16 = device == "cuda" or (device == "cpu" and is_torch_bf16_cpu_available())
    else:
        use_bf16 = args.dtype == "bf16"
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    if device == "cpu":
        torch.set_num_threads(args.threads or (os.cpu_count() or 1))
    print(f"precision: {'bfloat16' if use_bf16 else 'float32'}, device: {device}, "
          f"torch threads: {torch.get_num_threads()}")

    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        torch_dtype=dtype,
        local_files_only=BASE_IS_LOCAL,
        low_cpu_mem_usage=True,
    )
    model.config.pad_token_id = tok.pad_token_id

    # Target every attention and MLP projection of Llama-family blocks;
    # Qwen2.5 and SmolLM2 (the candidates in scripts/candidates.json) share them.
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    # Frozen inputs must require grad for checkpointing+LoRA to backprop.
    model.enable_input_require_grads()

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        use_cpu=(device == "cpu"),  # transformers 4.57 treats bf16 as GPU-only unless use_cpu
        bf16=use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="epoch",
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        label_names=["labels"],
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=make_collator(tok.pad_token_id),
    )
    trainer.train()

    adapter_dir = os.path.join(args.out, "adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)

    final_eval_loss = None
    for entry in trainer.state.log_history:
        if "eval_loss" in entry:
            final_eval_loss = entry["eval_loss"]

    log = {
        "run": {
            "base": args.base,
            "draft_data": os.path.abspath(args.draft_data),
            "repair_data": os.path.abspath(args.repair_data),
            "draft_rows": len(draft),
            "repair_rows": len(repair),
            "train_rows": len(train_ds),
            "eval_rows": len(eval_ds),
            "truncated_rows": n_trunc,
            "precision": "bfloat16" if use_bf16 else "float32",
            "device": device,
            "seq_len": args.seq_len,
            "epochs": args.epochs,
            "lr": args.lr,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "eval_fraction": args.eval_fraction,
            "seed": args.seed,
            "torch_threads": torch.get_num_threads(),
        },
        "final_eval_loss": final_eval_loss,
        "history": trainer.state.log_history,
    }
    log_path = os.path.join(args.out, "train-log.json")
    with open(log_path, "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)

    print(f"adapter saved: {adapter_dir}")
    print(f"train log saved: {log_path}")
    print(f"final eval loss: {final_eval_loss}")


if __name__ == "__main__":
    main()
