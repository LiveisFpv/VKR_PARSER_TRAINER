#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, re, faiss, json, gzip, argparse, numpy as np, polars as pl, torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel

MODEL_ID="intfloat/multilingual-e5-large"

def mean_pool(h, m):
    m = m.unsqueeze(-1).expand(h.size()).float()
    return (h*m).sum(1)/torch.clamp(m.sum(1),min=1e-9)

@torch.inference_mode()
def embed_queries(tok, mdl, texts, max_len=96, bs=128):
    out=[]
    for i in range(0,len(texts),bs):
        b = ["query: "+t for t in texts[i:i+bs]]
        enc = tok(b, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k:v.to(mdl.device) for k,v in enc.items()}
        h = mdl(**enc).last_hidden_state
        v = mean_pool(h, enc["attention_mask"])
        v = torch.nn.functional.normalize(v, p=2, dim=1).cpu().numpy().astype("float32")
        out.append(v)
    return np.vstack(out) if out else np.zeros((0,1),dtype="float32")

def load_model(lora_dir=None):
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    base= AutoModel.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto").eval()
    if lora_dir: base = PeftModel.from_pretrained(base, lora_dir).eval()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    return tok, base

def load_lookup(parquet_en, parquet_ru):
    cols=["id","abstract_text"]
    lut={}
    for p in [parquet_en, parquet_ru]:
        if not p: continue
        if not os.path.exists(p): continue
        df = pl.read_parquet(p, use_pyarrow=True).select(cols)
        for r in df.iter_rows(named=True):
            a=(r["abstract_text"] or "").strip()
            if a: lut[r["id"]] = a
    return lut

def load_index(emb_dir, index_name="faiss_both.index", nprobe=64):
    idx = faiss.read_index(os.path.join(emb_dir,index_name))
    try: idx.nprobe=nprobe
    except: pass
    ids = np.load(os.path.join(emb_dir,"doc_ids_both.npy"), allow_pickle=True)
    return idx, ids

def group_pos_ids(pos_path):
    # qid -> set(pos_ids)  и список исходных записей
    q2pos=set()
    qmap={}
    ops = gzip.open if pos_path.endswith(".gz") else open
    with ops(pos_path,"rt",encoding="utf-8") as f:
        for line in f:
            o=json.loads(line)
            qid=o["qid"]; pid=o["pos_id"]
            qmap.setdefault(qid, []).append(o)
            q2pos.add((qid,pid))
    # также словарь: qid -> set всех pos_ids
    Q={}
    for (qid,pid) in q2pos:
        Q.setdefault(qid,set()).add(pid)
    return Q, qmap

def main():
    ap=argparse.ArgumentParser(description="Mine hard negatives for title->abstract.")
    ap.add_argument("--pos_file", required=True)
    ap.add_argument("--parquet_en")
    ap.add_argument("--parquet_ru")
    ap.add_argument("--emb_dir", required=True, help="эмбеддинги ДОКОВ (abstract-only) + FAISS индекс")
    ap.add_argument("--index_name", default="faiss_both.index")
    ap.add_argument("--lora_dir", help="LoRA для эмбеддинга ЗАПРОСОВ во время майнинга")
    ap.add_argument("--topk_fetch", type=int, default=200)
    ap.add_argument("--negs", type=int, default=5)
    ap.add_argument("--nprobe", type=int, default=64)
    ap.add_argument("--out", required=True)
    args=ap.parse_args()

    # индекс и id-карта
    index, doc_ids = load_index(args.emb_dir, args.index_name, args.nprobe)
    # тексты абстрактов по id
    abs_lut = load_lookup(args.parquet_en, args.parquet_ru)
    # группы позитивов
    pos_ids_by_qid, raw_lines = group_pos_ids(args.pos_file)

    tok, mdl = load_model(args.lora_dir)

    out = gzip.open(args.out,"wt",encoding="utf-8") if args.out.endswith(".gz") else open(args.out,"w",encoding="utf-8")
    total=0; with_neg=0

    for qid, items in tqdm(raw_lines.items(), desc="Mining", unit="q"):
        # один вектор запроса на все позитивы этого qid
        q_text = items[0]["query"]
        qv = embed_queries(tok, mdl, [q_text], max_len=96, bs=64)
        D,I = index.search(qv, args.topk_fetch)
        # black-list позитива
        pos_ids = pos_ids_by_qid.get(qid, set())

        cand = []
        for row in I[0].tolist():
            did = doc_ids[row]
            if did in pos_ids: 
                continue  # исключаем self + refs/related
            if did not in abs_lut:
                continue
            cand.append(did)
            if len(cand)>=args.negs: break

        for o in items:
            ex = {
                "qid": o["qid"],
                "query": o["query"],
                "pos_id": o["pos_id"],
                "pos": o["pos"],
                "negs": [abs_lut[d] for d in cand]
            }
            out.write(json.dumps(ex, ensure_ascii=False)+"\n")
            total += 1
            if cand: with_neg += 1

    out.close()
    print(f"written: {total}  (with_negatives for {with_neg} queries) -> {args.out}")

if __name__=="__main__":
    main()
