#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, gzip, json, argparse
import numpy as np, polars as pl, faiss, torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

MODEL_ID = "intfloat/multilingual-e5-large"

def mean_pool(h, m):
    m = m.unsqueeze(-1).expand(h.size()).float()
    return (h*m).sum(1)/torch.clamp(m.sum(1),min=1e-9)

@torch.inference_mode()
def embed_queries(tok, mdl, queries, max_len=128, bs=64):
    out=[]
    for i in tqdm(range(0,len(queries),bs), desc="Embed queries", unit="batch", dynamic_ncols=True):
        batch = ["query: "+q for q in queries[i:i+bs]]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc = {k:v.to(mdl.device) for k,v in enc.items()}
        h = mdl(**enc).last_hidden_state
        v = mean_pool(h, enc["attention_mask"])
        v = torch.nn.functional.normalize(v, p=2, dim=1).cpu().numpy().astype("float32")
        out.append(v)
    return np.vstack(out) if out else np.zeros((0,1),dtype="float32")

def load_lookup(parquet_paths):
    lut_txt, lut_lang = {}, {}
    for p in parquet_paths:
        if not p: continue
        df = pl.read_parquet(p, use_pyarrow=True).select("id","language","title","abstract_text")
        for r in df.iter_rows(named=True):
            txt = (r["title"] or "") + "\n\n" + (r["abstract_text"] or "")
            lut_txt[r["id"]] = txt
            lut_lang[r["id"]] = r["language"]
    return lut_txt, lut_lang

def read_pos_files(paths):
    items=[]
    for p in paths:
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                q = (o.get("query") or "").strip()
                pid = o.get("pos_id")
                ptxt = o.get("pos_text")
                if not q or (not pid and not ptxt): continue
                items.append({"query":q, "pos_id":pid, "pos_text":ptxt})
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos_files", nargs="+", required=True)
    ap.add_argument("--parquet_en")
    ap.add_argument("--parquet_ru")
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--faiss_index", default=None, help="если не указано, берем <emb_dir>/faiss_both.index")
    ap.add_argument("--nprobe", type=int, default=64)
    ap.add_argument("--topk_fetch", type=int, default=200)
    ap.add_argument("--negs", type=int, default=5)
    ap.add_argument("--lang_filter", choices=["any","same"], default="any")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # загрузка индекса и id-таблиц
    faiss_path = args.faiss_index or os.path.join(args.emb_dir, "faiss_both.index")
    index = faiss.read_index(faiss_path)
    try:
        index.nprobe = args.nprobe
    except Exception:
        pass
    ids = np.load(os.path.join(args.emb_dir,"doc_ids_both.npy"), allow_pickle=True)
    langs = np.load(os.path.join(args.emb_dir,"doc_lang_both.npy"), allow_pickle=True)
    id_by_row = ids  # row -> id
    # строим id->row
    row_by_id = {id_by_row[i]: i for i in range(len(id_by_row))}
    # лукапы текста/языка из parquet
    lut_txt, lut_lang = load_lookup([args.parquet_en, args.parquet_ru])

    # читаем позитивы
    pos = read_pos_files(args.pos_files)
    queries = [x["query"] for x in pos]
    # готовим модель
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    mdl = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto").eval()
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True

    Q = embed_queries(tok, mdl, queries, max_len=128, bs=args.batch)

    op = gzip.open if args.out.endswith(".gz") else open
    with op(args.out, "wt", encoding="utf-8") as fout:
        for i, ex in enumerate(tqdm(pos, desc="Mine", dynamic_ncols=True)):
            qv = Q[i:i+1]
            D, I = index.search(qv, args.topk_fetch)  # (1, topk)
            pos_text = ex["pos_text"]
            pos_id = ex["pos_id"]
            if not pos_text and pos_id in lut_txt:
                pos_text = lut_txt[pos_id]

            # фильтры
            cand = []
            for j, row in enumerate(I[0].tolist()):
                did = id_by_row[row]
                if pos_id and did == pos_id:  # выкидываем позитив
                    continue
                if args.lang_filter == "same" and pos_id and lut_lang.get(pos_id) and langs[row] != lut_lang[pos_id]:
                    continue
                cand.append(did)
                if len(cand) >= args.negs: break

            neg_texts = []
            for did in cand:
                t = lut_txt.get(did)
                if t: neg_texts.append(t)

            if not pos_text or not neg_texts:  # если не удалось собрать
                continue

            out = {"query": ex["query"], "pos": pos_text, "negs": neg_texts}
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")

    print("saved:", args.out)

if __name__ == "__main__":
    main()
