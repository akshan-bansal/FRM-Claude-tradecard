"""LoRA fine-tune of Qwen2.5-1.5B-Instruct on data/train.jsonl. Needs a CUDA GPU.

  pip install -r requirements.txt
  python train_lora.py                         # about 15-30 min on an A10/L4, 45-90 min on a free Colab T4
  python train_lora.py --max-steps 20 --base Qwen/Qwen2.5-0.5B-Instruct    # smoke run: proves the pipeline
  python train_lora.py --merge out/lora        # merge the adapter into full weights for GGUF conversion
  python train_lora.py --check                 # CPU: check the data files and the assistant-only masking

Loss is computed on the assistant turn only. Uses bf16 where the GPU supports it (Ampere and newer)
and fp16 with fp32 LoRA weights otherwise (T4, V100). Written against the stable transformers/peft
APIs (Trainer, get_peft_model). Colab runbook: ../colab/portos_llm_lora.ipynb.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
HERE = Path(__file__).resolve().parent
MAX_LEN = 2048


def _ids(result) -> list[int]:
    """apply_chat_template returns a list in most versions and a BatchEncoding in some: accept both."""
    if hasattr(result, "keys") and "input_ids" in result:
        result = result["input_ids"]
    if result and isinstance(result[0], list):     # batched form
        result = result[0]
    return list(result)


def build_examples(path: Path, tokenizer, max_len: int = MAX_LEN) -> tuple[list[dict], dict]:
    """Tokenized conversations with labels masked to the final assistant reply. Plain lists: no torch needed."""
    items, skipped = [], {"too_long": 0, "prefix_mismatch": 0, "no_assistant": 0}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        msgs = json.loads(line)["messages"]
        if not msgs or msgs[-1]["role"] != "assistant":
            skipped["no_assistant"] += 1
            continue
        prompt_ids = _ids(tokenizer.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=True))
        full_ids = _ids(tokenizer.apply_chat_template(msgs, tokenize=True))
        if len(full_ids) > max_len:
            skipped["too_long"] += 1
            continue
        if full_ids[:len(prompt_ids)] != prompt_ids:
            skipped["prefix_mismatch"] += 1
            continue
        items.append({"input_ids": full_ids, "labels": [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]})
    return items, skipped


def collate(batch, pad_id: int):
    import torch

    width = max(len(x["input_ids"]) for x in batch)
    ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), -100)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        ids[i, :n] = torch.tensor(x["input_ids"])
        labels[i, :n] = torch.tensor(x["labels"])
        mask[i, :n] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def _dtype_kw(dtype) -> dict:
    """transformers renamed torch_dtype to dtype in 4.56; pass whichever this version expects."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def train(args) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Use the Colab runbook (../colab/portos_llm_lora.ipynb).")
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)}; training in {'bf16' if bf16 else 'fp16 with fp32 LoRA weights'}")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, device_map="auto", **_dtype_kw(dtype))
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    if not bf16:
        for p in model.parameters():            # fp16 AMP needs fp32 master weights for what it trains
            if p.requires_grad:
                p.data = p.data.float()
    model.print_trainable_parameters()

    train_set, skipped = build_examples(args.data / "train.jsonl", tokenizer)
    val_set, _ = build_examples(args.data / "val.jsonl", tokenizer)
    print(f"{len(train_set)} training and {len(val_set)} validation conversations; skipped {skipped}")
    targs = TrainingArguments(output_dir=str(args.out), num_train_epochs=args.epochs, max_steps=args.max_steps,
                              per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.grad_accum,
                              learning_rate=2e-4, lr_scheduler_type="cosine", warmup_ratio=0.03, logging_steps=20,
                              save_strategy="epoch" if args.max_steps < 0 else "no", bf16=bf16, fp16=not bf16,
                              per_device_eval_batch_size=args.batch, report_to=[], remove_unused_columns=False)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    trainer = Trainer(model=model, args=targs, train_dataset=train_set, eval_dataset=val_set,
                      data_collator=lambda b: collate(b, pad))
    trainer.train()
    print(trainer.evaluate())
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"adapter saved in {args.out}; next: python train_lora.py --merge {args.out}")


def merge(adapter: Path, base: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, **_dtype_kw(torch.float16))
    merged = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    target = adapter.parent / "merged"
    merged.save_pretrained(target)
    AutoTokenizer.from_pretrained(base).save_pretrained(target)
    print(f"merged model in {target}; convert it to GGUF next (see ../README.md)")


def check(data: Path, tokenizer=None) -> dict:
    """Without a GPU: count conversations, and if a tokenizer is given, check the masking."""
    report = {}
    for split in ("train", "val"):
        rows = [json.loads(line) for line in (data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        roles = {tuple(m["role"] for m in r["messages"]) for r in rows}
        report[split] = {"conversations": len(rows), "role_patterns": sorted(roles)}
        if tokenizer is not None:
            items, skipped = build_examples(data / f"{split}.jsonl", tokenizer)
            report[split].update(kept=len(items), skipped=skipped,
                                 min_trained_tokens=min(sum(t != -100 for t in x["labels"]) for x in items))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--out", type=Path, default=HERE / "out" / "lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (smoke runs)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--gradient-checkpointing", action="store_true", help="less GPU memory, about 30%% slower")
    ap.add_argument("--merge", type=Path, help="adapter folder to merge instead of training")
    ap.add_argument("--check", action="store_true", help="check the dataset on CPU and exit")
    a = ap.parse_args()
    if a.check:
        print(json.dumps(check(a.data), indent=1))
    elif a.merge:
        merge(a.merge, a.base)
    else:
        train(a)
