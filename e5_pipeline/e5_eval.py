#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, json, argparse, math, random
import numpy as np, polars as pl, faiss, torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel

MODEL_ID = "intfloat/multilingual-e5-large"

def mean_pool(h, m):
    m = m.unsqueeze(-1).expand(h.size()).float()
    return (h*m).sum(1)/torch.clamp(m.sum(1),min=1e-9)

@torch.inference_mode()
def embed_queries(tok, mdl, texts, bs=64, max_len=96):
    out=[]
    for i in tqdm(range(0,len(texts),bs), desc="Embed", unit="batch", dynamic_ncols=True):
        batch = ["query: "+t for t in texts[i:i+bs]]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k:v.to(mdl.device) for k,v in enc.items()}
        h = mdl(**enc).last_hidden_state
        v = mean_pool(h, enc["attention_mask"])
        v = torch.nn.functional.normalize(v, p=2, dim=1).cpu().numpy().astype("float32")
        out.append(v)
    return np.vstack(out) if out else np.zeros((0,1),dtype="float32")

def load_index(emb_dir, index_name="faiss_both.index", nprobe=64):
    index = faiss.read_index(os.path.join(emb_dir, index_name))
    try: index.nprobe = nprobe
    except Exception: pass
    ids = np.load(os.path.join(emb_dir,"doc_ids_both.npy"), allow_pickle=True)
    return index, ids

def sample_queries(en_pq, ru_pq, n, seed=0, lang_filter="any"):
    rnd = random.Random(seed)
    picks=[]
    def pick_from(p, need_lang):
        if not p: return []
        df = pl.read_parquet(p, use_pyarrow=True).select("id","language","title")
        if need_lang!="any": df = df.filter(pl.col("language")==need_lang)
        rows=list(df.iter_rows(named=True))
        rnd.shuffle(rows)
        return rows
    rows = pick_from(en_pq, "en" if lang_filter!="any" else "any") + \
           pick_from(ru_pq, "ru" if lang_filter!="any" else "any")
    rnd.shuffle(rows)
    for r in rows:
        t = (r["title"] or "").strip()
        if not t: continue
        picks.append({"id": r["id"], "q": t})
        if len(picks)>=n: break
    return picks

def metrics(gt_ids, retrieved_ids, ks):
    """
    gt_ids:        [N] — по одному релевантному id на запрос
    retrieved_ids: [N][K] — списки id, упорядоченные по убыванию похожести
    Возвращает: {f'P@{k}':..., f'R@{k}':..., f'MRR@{k}':...}
    """
    N = len(gt_ids)
    out = {}
    for k in ks:
        p_sum = 0.0
        r_sum = 0.0
        mrr_sum = 0.0
        for i in range(N):
            topk = retrieved_ids[i][:k]
            # Precision@k: доля релевантных среди первых k (у нас максимум 1 релевант на запрос)
            if gt_ids[i] in topk:
                p_sum += 1.0 / float(k)
                r_sum += 1.0            # Recall@k (при одном релеванте) = 1, если нашли
                # MRR@k: 1/rank, если релевант попал в топ-k
                rank = topk.index(gt_ids[i]) + 1
                mrr_sum += 1.0 / rank
            else:
                # иначе все три добавляют 0
                pass
        out[f"P@{k}"] = p_sum / float(N)
        out[f"R@{k}"] = r_sum / float(N)
        out[f"MRR@{k}"] = mrr_sum / float(N)
    return out

def load_model(lora_dir=None):
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    base = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto").eval()
    if lora_dir:
        base = PeftModel.from_pretrained(base, lora_dir).eval()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    return tok, base

def run_eval(emb_dir, index_name, en_pq, ru_pq, n_queries, ks, seed, lang_filter, lora_dir=None, batch=64):
    index, doc_ids = load_index(emb_dir, index_name, nprobe=64)
    picks = sample_queries(en_pq, ru_pq, n_queries, seed=seed, lang_filter=lang_filter)
    if not picks:
        raise RuntimeError("Не удалось набрать запросы — проверь parquet или фильтры языка.")
    tok, mdl = load_model(lora_dir)
    queries = [p["q"] for p in picks]
    qvec = embed_queries(tok, mdl, queries, bs=batch, max_len=96)
    D, I = index.search(qvec, max(ks))
    # перевод row -> id
    rows_to_ids = doc_ids
    retrieved = [[rows_to_ids[j] for j in I[i].tolist()] for i in range(len(picks))]
    gt = [p["id"] for p in picks]
    return metrics(gt, retrieved, ks)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en_parquet", required=True)
    ap.add_argument("--ru_parquet", required=True)
    ap.add_argument("--emb_dir_base", required=True)
    ap.add_argument("--index_name_base", default="faiss_both.index")
    ap.add_argument("--emb_dir_ft")
    ap.add_argument("--index_name_ft", default="faiss_both.index")
    ap.add_argument("--lora_dir")  # если оцениваешь ft, и запросы тоже должны быть с адаптером
    ap.add_argument("--n_queries", type=int, default=2000)
    ap.add_argument("--ks", type=str, default="1,5,10")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lang_filter", choices=["any","en","ru"], default="any")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    ks = [int(x) for x in args.ks.split(",")]

    print("=== Baseline ===")
    res_b = run_eval(args.emb_dir_base, args.index_name_base, args.en_parquet, args.ru_parquet,
                     args.n_queries, ks, args.seed, args.lang_filter, lora_dir=None, batch=args.batch)
    for k in ks:
        print(f"P@{k}={res_b[f'P@{k}']:.4f}  R@{k}={res_b[f'R@{k}']:.4f}  MRR@{k}={res_b[f'MRR@{k}']:.4f}")

    if args.emb_dir_ft:
        print("\n=== Fine-tuned ===")
        res_f = run_eval(args.emb_dir_ft, args.index_name_ft, args.en_parquet, args.ru_parquet,
                         args.n_queries, ks, args.seed, args.lang_filter, lora_dir=args.lora_dir, batch=args.batch)
        for k in ks:
            print(f"P@{k}={res_f[f'P@{k}']:.4f}  R@{k}={res_f[f'R@{k}']:.4f}  MRR@{k}={res_f[f'MRR@{k}']:.4f}")

if __name__ == "__main__":
    main()
