#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, gzip, math, random, argparse
import numpy as np
from dataclasses import dataclass
from typing import List, Dict
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from tqdm.auto import tqdm

MODEL_ID = "Qwen/Qwen3-Embedding-8B"

@dataclass
class TrainEx:
    query: str
    pos: str
    negs: List[str]

class JsonlDataset(Dataset):
    def __init__(self, paths: List[str], max_negs=5, seed=42):
        self.data: List[TrainEx] = []
        rng = random.Random(seed)
        for p in paths:
            op = gzip.open if p.endswith(".gz") else open
            with op(p, "rt", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    q = obj["query"]; pos = obj["pos"]; negs = obj.get("negs", [])
                    if not q or not pos: continue
                    rng.shuffle(negs)
                    self.data.append(TrainEx(q, pos, negs[:max_negs]))
        rng.shuffle(self.data)

    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]

def last_token_pool(h, attn_mask):
    idx = attn_mask.sum(dim=1) - 1
    return h[torch.arange(h.size(0), device=h.device), idx]

def build_model(load_in_4bit=True, grad_ckpt=False):
    qconf = BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    base = AutoModel.from_pretrained(
        MODEL_ID, trust_remote_code=True, device_map="cuda:0",
        dtype=torch.bfloat16, quantization_config=qconf, attn_implementation="sdpa"
    )
    base = prepare_model_for_kbit_training(base)
    base.config.use_cache = False
    if grad_ckpt:
        base.gradient_checkpointing_enable()
    base = prepare_model_for_kbit_training(base)
    # LoRA на attention + MLP
    lconf = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        bias="none", task_type="FEATURE_EXTRACTION"
    )
    model = get_peft_model(base, lconf)
    model.print_trainable_parameters()
    return tok, model

def collate(batch: List[TrainEx], tok: AutoTokenizer, q_max=96, d_max=384):
    queries = [b.query for b in batch]
    docs = []
    pos_offsets = []
    for i,b in enumerate(batch):
        pos_offsets.append(len(docs))  # позиция позитивного дока в docs
        docs.append(b.pos)
        docs.extend(b.negs)
    q = tok(queries, padding=True, truncation=True, max_length=q_max, return_tensors="pt")
    d = tok(docs,    padding=True, truncation=True, max_length=d_max, return_tensors="pt")
    return q, d, pos_offsets

def train(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    tok, model = build_model(load_in_4bit=not args.no_4bit,grad_ckpt=args.grad_ckpt)

    ds = JsonlDataset(args.train_files, max_negs=args.negs)

    # Optionally subsample dataset by percentage
    use_pct = getattr(args, "use_dataset", 100)
    if use_pct is not None and use_pct < 100:
        total_before = len(ds)
        # clamp to 1..100 and compute count
        use_pct = max(1, min(100, int(use_pct)))
        keep_n = max(1, int(math.ceil(total_before * (use_pct / 100.0))))
        # JsonlDataset is already shuffled deterministically; take the first N
        if keep_n < total_before:
            ds.data = ds.data[:keep_n]
        print(f"use_dataset={use_pct}% -> using {len(ds)}/{total_before} examples")

    steps_per_epoch = math.ceil(len(ds) / args.batch_size / args.accum_steps)
    print(f"dataset: {len(ds)} examples; steps/epoch≈{steps_per_epoch}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = steps_per_epoch * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.05*total_steps), num_training_steps=total_steps)

    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=False)  # bf16
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        collate_fn=lambda b: collate(b, tok, args.q_max, args.d_max))

    global_step = 0
    optim_steps_per_epoch = max(1, len(loader) // args.accum_steps)
    for epoch in range(args.epochs):
        with tqdm(total=optim_steps_per_epoch, desc=f"Epoch {epoch+1}/{args.epochs}", unit="step", leave=True) as pbar:
            for step, (q, d, pos_offsets) in enumerate(loader):
                q = {k:v.to(model.device) for k,v in q.items()}
                d = {k:v.to(model.device) for k,v in d.items()}
                B = q["input_ids"].size(0)
                M = (len(pos_offsets) // B) - 1  # negs per query

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    q_h = model(**q).last_hidden_state
                    d_h = model(**d).last_hidden_state
                    q_vec = torch.nn.functional.normalize(last_token_pool(q_h, q["attention_mask"]), p=2, dim=1)  # [B,H]
                    d_vec = torch.nn.functional.normalize(last_token_pool(d_h, d["attention_mask"]), p=2, dim=1)  # [B*(1+M),H]

                    # логиты: [B, B*(1+M)]
                    logits = (q_vec @ d_vec.t()) / args.tau
                    # правильный индекс для каждой строки = i*(M+1)
                    labels = torch.arange(B, device=logits.device) * (M+1)

                    loss = torch.nn.functional.cross_entropy(logits, labels)

                loss.backward()
                if (step + 1) % args.accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True); global_step += 1
                    # обновляем прогресс по шагам оптимизатора
                    pbar.update(1)
                    # показываем текущий loss и LR
                    try:
                        lr_val = sched.get_last_lr()[0]
                    except Exception:
                        lr_val = next(iter(opt.param_groups), {}).get("lr", 0.0)
                    pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{lr_val:.2e}"})

                if global_step > 0 and global_step % 50 == 0:
                    pbar.write(f"ep{epoch} step{global_step} loss={loss.item():.4f}")

        # чекпоинт конца эпохи
        os.makedirs(args.output_dir, exist_ok=True)
        model.save_pretrained(os.path.join(args.output_dir, f"epoch{epoch+1}"))
        tok.save_pretrained(os.path.join(args.output_dir, f"epoch{epoch+1}"))

    # финальный адаптер
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print(f"saved LoRA adapter -> {args.output_dir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_files", nargs="+", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--accum_steps", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--q_max", type=int, default=96)
    ap.add_argument("--d_max", type=int, default=384)
    ap.add_argument("--negs", type=int, default=5)
    ap.add_argument("--grad_ckpt", action="store_true", help="Enable gradient checkpointing")
    ap.add_argument("--tau", type=float, default=0.05)  # температура для InfoNCE
    ap.add_argument("--no_4bit", action="store_true")
    ap.add_argument("--use_dataset", type=int, default=100, help="Процент данных для обучения (1-100)")
    args = ap.parse_args()
    train(args)
