#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, gzip, json, argparse, numpy as np, polars as pl
import torch
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from tqdm import tqdm  # NEW

MODEL_ID = "Qwen/Qwen3-Embedding-8B"
INSTRUCT_PREFIX = ""  # в твоих pos уже есть "Instruct: ...\nQuery: ...", ничего не добавляем

def load_lookup(parquet_path):
    df = pl.read_parquet(parquet_path, use_pyarrow=True).select(
        "id","language","title","abstract_text","referenced_works","related_works"
    )
    lut = {}
    # прогресс по строкам parquet
    for r in tqdm(df.iter_rows(named=True), total=df.height, desc="Load lookup", unit="row", dynamic_ncols=True):
        lut[r["id"]] = {
            "lang": r["language"],
            "text": (r["title"] or "") + "\n\n" + (r["abstract_text"] or ""),
            "refs": r["referenced_works"] or "",
            "rels": r["related_works"] or ""
        }
    return lut

def load_model():
    qconf = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mdl = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, device_map="cuda:0",
                                    dtype=torch.bfloat16, quantization_config=qconf, attn_implementation="sdpa").eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return tok, mdl

@torch.inference_mode()
def embed_queries(tok, mdl, queries, max_len=2048, bs=32):
    outs = []
    total_batches = (len(queries) + bs - 1) // bs
    for i in tqdm(range(0, len(queries), bs),
                  total=total_batches, desc="Embed queries", unit="batch", dynamic_ncols=True):
        b = queries[i:i+bs]
        inp = tok(b, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        inp = {k:v.to(mdl.device) for k,v in inp.items()}
        h = mdl(**inp).last_hidden_state
        idx = inp["attention_mask"].sum(dim=1) - 1
        v = torch.nn.functional.normalize(h[torch.arange(h.size(0), device=h.device), idx], p=2, dim=1)
        outs.append(v.detach().float().cpu().numpy())
    return np.vstack(outs) if outs else np.zeros((0,1), dtype=np.float32)

def faiss_search(emb_dir, xq, topk=200, nprobe=64):
    import faiss
    idx = faiss.read_index(os.path.join(emb_dir, "faiss_ivfpq_both.index"))
    if hasattr(idx, "nprobe"): idx.nprobe = nprobe
    D, I = idx.search(xq.astype(np.float32), topk)
    ids = np.load(os.path.join(emb_dir, "doc_ids_both.npy"), allow_pickle=True).tolist()
    I_ids = [[ids[j] for j in row] for row in I]
    return D, I_ids

def build_blacklist(example, id2meta):
    bl = set()
    qid = example.get("id")
    if qid: bl.add(qid)
    m = id2meta.get(qid, {})
    for field in ("refs","rels"):
        raw = m.get(field, "")
        if raw:
            bl.update(x.strip() for x in raw.split(" | ") if x.strip())
    return bl

def process(pos_path, parquet_path, emb_dir, out_path, topk=200, negs=5, nprobe=64, lang_filter=None):
    # 1) загрузим метаданные для текста негатива и blacklist по ссылкам/related
    id2meta = load_lookup(parquet_path)

    # 2) прочитаем все запросы из твоего pos-файла
    pos = []
    op = gzip.open if pos_path.endswith(".gz") else open
    with op(pos_path, "rt", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Read POS ({lang_filter or 'any'})", unit="line", dynamic_ncols=True):
            ex = json.loads(line)
            # ex: {"id","lang","query","pos":[...], "neg":[], ...}
            if lang_filter and ex.get("lang") != lang_filter:
                continue
            q = ex["query"]  # уже содержит "Instruct: ...\nQuery: ..."
            p_list = ex.get("pos") or []
            if not p_list:
                continue
            pos.append({"id": ex.get("id"), "lang": ex.get("lang"), "query": q, "pos": p_list[0]})

    if not pos:
        print(f"[warn] empty positives: {pos_path}")
        return

    # 3) эмбеддинги запросов и поиск кандидатов
    tok, mdl = load_model()
    xq = embed_queries(tok, mdl, [INSTRUCT_PREFIX + e["query"] for e in pos], max_len=2048, bs=32)
    _, I_ids = faiss_search(emb_dir, xq, topk=topk, nprobe=nprobe)

    # 4) сформируем финальные записи
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as out:
        for i, e in enumerate(tqdm(pos, desc="Build & write", unit="query", dynamic_ncols=True)):
            bl = build_blacklist(e, id2meta)
            # по желанию — держим отрицания в том же языке, что запрос
            want_lang = e.get("lang")
            neg_texts = []
            for did in I_ids[i]:
                if did in bl:
                    continue
                meta = id2meta.get(did)
                if not meta:
                    continue
                if want_lang and meta.get("lang") != want_lang:
                    continue
                txt = meta.get("text") or ""
                if len(txt) < 50:
                    continue
                neg_texts.append(txt)
                if len(neg_texts) >= negs:
                    break
            obj = {"query": e["query"], "pos": e["pos"], "negs": neg_texts, "lang": e.get("lang")}
            out.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"[done] {out_path}  ({len(pos)} queries)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos_en", required=True)
    ap.add_argument("--pos_ru", required=True)
    ap.add_argument("--en_parquet", required=True)
    ap.add_argument("--ru_parquet", required=True)
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--out_en", required=True)
    ap.add_argument("--out_ru", required=True)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--negs", type=int, default=5)
    ap.add_argument("--nprobe", type=int, default=256)
    args = ap.parse_args()

    process(args.pos_en, args.en_parquet, args.emb_dir, args.out_en,
            topk=args.topk, negs=args.negs, nprobe=args.nprobe, lang_filter="en")
    process(args.pos_ru, args.ru_parquet, args.emb_dir, args.out_ru,
            topk=args.topk, negs=args.negs, nprobe=args.nprobe, lang_filter="ru")
