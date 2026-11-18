"""LoRA fine-tune of Qwen2.5-1.5B-Instruct on data/train.jsonl. Needs a CUDA GPU (one 16-24 GB card).

  pip install -r requirements.txt
  python train_lora.py                     # about 15-30 minutes on one A10/L4-class GPU
  python train_lora.py --merge out/lora    # merge the adapter into full weights for GGUF conversion

Loss is computed on the assistant turn only. Written against the stable transformers/peft APIs
(Trainer, get_peft_model); not run on the development PC, which has no GPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
HERE = Path(__file__).resolve().parent
MAX_LEN = 2048


class ChatDataset(torch.utils.data.Dataset):
    """Tokenized conversations with labels masked to the assistant reply."""

    def __init__(self, path: Path, tokenizer):
        self.items = []
        for line in path.read_text(encoding="utf-8").splitlines():
            msgs = json.loads(line)["messages"]
            prompt_ids = tokenizer.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=True)
            full_ids = tokenizer.apply_chat_template(msgs, tokenize=True)
            if len(full_ids) > MAX_LEN or full_ids[:len(prompt_ids)] != prompt_ids:
                continue
            labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
            self.items.append({"input_ids": full_ids, "labels": labels})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch, pad_id: int):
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


def train(out: Path, epochs: float) -> None:
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    train_set = ChatDataset(HERE / "data" / "train.jsonl", tokenizer)
    val_set = ChatDataset(HERE / "data" / "val.jsonl", tokenizer)
    args = TrainingArguments(output_dir=str(out), num_train_epochs=epochs, per_device_train_batch_size=8,
                             gradient_accumulation_steps=2, learning_rate=2e-4, lr_scheduler_type="cosine",
                             warmup_ratio=0.03, logging_steps=20, save_strategy="epoch", bf16=True,
                             per_device_eval_batch_size=8, report_to=[])
    trainer = Trainer(model=model, args=args, train_dataset=train_set, eval_dataset=val_set,
                      data_collator=lambda b: collate(b, tokenizer.pad_token_id or tokenizer.eos_token_id))
    trainer.train()
    print(trainer.evaluate())
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)


def merge(adapter: Path) -> None:
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    target = adapter.parent / "merged"
    merged.save_pretrained(target)
    AutoTokenizer.from_pretrained(BASE).save_pretrained(target)
    print(f"merged model in {target}; convert it to GGUF next (see README)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out" / "lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--merge", type=Path, help="adapter folder to merge instead of training")
    a = ap.parse_args()
    merge(a.merge) if a.merge else train(a.out, a.epochs)
