#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, gzip, math, random, argparse, re
from dataclasses import dataclass
from typing import List, Set
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from tqdm.auto import tqdm

MODEL_ID = "intfloat/multilingual-e5-large"

@dataclass
class TrainEx:
    q: str
    pos: str
    negs: List[str]

class JsonlDataset(Dataset):
    def __init__(self, paths: List[str], max_negs=5, seed=42, pct: float = 100.0):
        """
        paths: список путей к .jsonl / .jsonl.gz
        pct: процент примеров, который оставить после перемешивания (0< pct <=100)
        """
        self.data = []
        rng = random.Random(seed)

        for p in paths:
            op = gzip.open if p.endswith(".gz") else open
            with op(p, "rt", encoding="utf-8") as f:
                for line in f:
                    o = json.loads(line)
                    q = (o.get("query") or "").strip()
                    pos = (o.get("pos") or "").strip()
                    negs = [n for n in (o.get("negs") or []) if n]
                    if not q or not pos:
                        continue
                    rng.shuffle(negs)
                    negs = negs[:max_negs]
                    self.data.append(TrainEx(q, pos, negs))

        rng.shuffle(self.data)
        self.orig_len = len(self.data)

        # Процентное подмножество
        pct = float(pct)
        if not (pct > 0.0 and pct <= 100.0):
            raise ValueError(f"--dataset_pct должен быть в (0, 100], получено: {pct}")
        if pct < 100.0 and self.orig_len > 0:
            keep = max(1, int(self.orig_len * (pct / 100.0)))
            self.data = self.data[:keep]

    def __len__(self): return len(self.data)
    def __getitem__(self, i): return self.data[i]

def mean_pool(h, m):
    m = m.unsqueeze(-1).expand(h.size()).float()
    return (h * m).sum(1) / torch.clamp(m.sum(1), min=1e-9)

def _detect_lora_targets(model) -> Set[str]:
    """
    Автоопределение целевых модулей для разных семейств энкодеров.
    Возвращает множество подстрок, которыми PEFT будет матчить имена слоёв.
    """
    names = [n for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)]
    found = set()

    # DeBERTa(-v2/v3): query_proj/key_proj/value_proj/o_proj
    if any(".query_proj" in n for n in names): found.update(["query_proj", "key_proj", "value_proj", "o_proj"])
    # LLaMA/OPT: q_proj/k_proj/v_proj/o_proj
    if any(".q_proj" in n for n in names):     found.update(["q_proj", "k_proj", "v_proj", "o_proj", "out_proj"])
    # BERT/Roberta/XLM-R: query/key/value + dense
    if any(re.search(r"\.query$", n) for n in names): found.update(["query", "key", "value", "dense"])

    if not found:
        for n in names:
            if any(k in n for k in ["query","key","value","q_proj","k_proj","v_proj","o_proj","out_proj","query_proj","key_proj","value_proj"]):
                for k in ["query","key","value","dense","q_proj","k_proj","v_proj","o_proj","out_proj","query_proj","key_proj","value_proj"]:
                    if k in n: found.add(k)

    # Если нашли только слишком общий 'dense' — убираем
    if found == {"dense"}:
        found.clear()

    if not found:
        raise ValueError(
            "Не удалось определить целевые модули для LoRA. "
            "Покажи вывод model.named_modules() или зафиксируй вручную target_modules."
        )
    return found

def build_model(lora=True):
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    base = AutoModel.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    base.config.use_cache = False

    if not lora:
        return tok, base

    # Подготовка к k-bit тренингу (безопасно вызывать даже если модель не квантизована)
    base = prepare_model_for_kbit_training(base)

    targets = sorted(_detect_lora_targets(base))
    print("LoRA target modules:", targets)

    lconf = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=targets, task_type="FEATURE_EXTRACTION"
    )
    model = get_peft_model(base, lconf)
    model.print_trainable_parameters()
    return tok, model

def collate(batch: List[TrainEx], tok, q_max=128, d_max=512):
    q = ["query: " + b.q for b in batch]
    d = []
    pos_offsets = []
    for b in batch:
        pos_offsets.append(len(d))
        d.append("passage: " + b.pos)
        for n in b.negs:
            d.append("passage: " + n)

    q_tok = tok(q, padding=True, truncation=True, max_length=q_max, return_tensors="pt")
    d_tok = tok(d, padding=True, truncation=True, max_length=d_max, return_tensors="pt")
    return q_tok, d_tok, torch.tensor(pos_offsets, dtype=torch.long)

def train(args):
    # TF32 (если поддерживается)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tok, model = build_model(lora=not args.no_lora)
    model.train()

    ds = JsonlDataset(args.train_files, max_negs=args.negs, seed=args.seed, pct=args.dataset_pct)
    steps_per_epoch = math.ceil(len(ds) / args.batch_size / args.accum_steps)
    print(f"dataset: {len(ds)} из {getattr(ds, 'orig_len', len(ds))} (~{args.dataset_pct:.2f}%) ; steps/epoch≈{steps_per_epoch}")
    if len(ds) < args.batch_size:
        print(f"WARNING: dataset smaller than batch_size ({len(ds)} < {args.batch_size}); "
              f"с drop_last=True даталоадер может не выдать батчи.")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(
        opt,
        int(0.05 * steps_per_epoch * args.epochs),
        steps_per_epoch * args.epochs
    )

    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        collate_fn=lambda b: collate(b, tok, args.q_max, args.d_max)
    )

    global_step = 0
    for ep in range(args.epochs):
        ep_loss = 0.0
        seen = 0
        pbar = tqdm(total=max(1, len(loader) // args.accum_steps), desc=f"Epoch {ep+1}/{args.epochs}", unit="step")
        opt.zero_grad(set_to_none=True)

        for step, (q_tok, d_tok, pos_offsets) in enumerate(loader):
            q_tok = {k: v.to(model.device) for k, v in q_tok.items()}
            d_tok = {k: v.to(model.device) for k, v in d_tok.items()}
            pos_offsets = pos_offsets.to(model.device)
            B = q_tok["input_ids"].size(0)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                q_h = model(**q_tok).last_hidden_state
                d_h = model(**d_tok).last_hidden_state
                q_vec = torch.nn.functional.normalize(mean_pool(q_h, q_tok["attention_mask"]), p=2, dim=1)
                d_vec = torch.nn.functional.normalize(mean_pool(d_h, d_tok["attention_mask"]), p=2, dim=1)

                # Для каждого i: позитив на позиции i*(K+1)
                K = (len(d_vec) // B) - 1
                logits = (q_vec @ d_vec.t()) / args.tau
                labels = torch.arange(B, device=logits.device) * (K + 1)
                loss = torch.nn.functional.cross_entropy(logits, labels)

            loss.backward()
            if (step + 1) % args.accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                pbar.update(1)
                pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{sched.get_last_lr()[0]:.2e}"})
                ep_loss += loss.item() * B
                seen += B
                global_step += 1

        pbar.close()

        os.makedirs(args.output_dir, exist_ok=True)
        model.save_pretrained(os.path.join(args.output_dir, f"epoch{ep+1}"))
        tok.save_pretrained(os.path.join(args.output_dir, f"epoch{ep+1}"))
        print(f"[epoch {ep+1}] mean loss: {ep_loss / max(1, seen):.6f}")

    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print("saved ->", args.output_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_files", nargs="+", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--accum_steps", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--q_max", type=int, default=128)
    ap.add_argument("--d_max", type=int, default=512)
    ap.add_argument("--negs", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--no_lora", action="store_true")
    ap.add_argument("--dataset_pct", type=float, default=100.0,
                    help="Процент используемых тренировочных примеров (0–100]. Пример: 10.0 = использовать 10%.")
    ap.add_argument("--seed", type=int, default=42,
                    help="Seed для детерминированной выборки процента датасета и перетасовки.")
    args = ap.parse_args()
    train(args)
