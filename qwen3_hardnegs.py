import os, argparse, json, gzip
import numpy as np
import polars as pl
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

MODEL_ID = "Qwen/Qwen3-Embedding-8B"
INSTRUCT = ("Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query.\nQuery: ")

def get_model(device_map="auto", load_in_4bit=True, dtype=torch.float16):
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
    tok.padding_side = "left"
    model = AutoModel.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        device_map=device_map,
        torch_dtype=dtype,
        load_in_4bit=load_in_4bit
    )
    model.eval()
    return tok, model

@torch.no_grad()
def embed_queries(tokenizer, model, queries, max_len=96, batch_size=32):
    embs = []
    for i in range(0, len(queries), batch_size):
        batch = queries[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        inputs = {k: v.to(model.device) for k,v in inputs.items()}
        out = model(**inputs)
        pooled = torch.nn.functional.normalize(out.last_hidden_state[:, -1, :], p=2, dim=1)
        embs.append(pooled.detach().to(torch.float16).cpu().numpy())
    return np.vstack(embs) if embs else np.zeros((0,1), dtype=np.float16)

def load_docs(outdir):
    with open(os.path.join(outdir, "doc_emb_both.f16.memmap.shape.json"), "r", encoding="utf-8") as f:
        N, D = json.load(f)
    xb = np.memmap(os.path.join(outdir, "doc_emb_both.f16.memmap"), dtype=np.float16, mode="r").reshape(N, D).astype(np.float32)
    doc_ids = np.load(os.path.join(outdir, "doc_ids_both.npy"), allow_pickle=True).tolist()
    doc_lang = np.load(os.path.join(outdir, "doc_lang_both.npy"), allow_pickle=True).tolist()
    return xb, doc_ids, doc_lang

def search_faiss(index_path, xq, topk=50):
    import faiss
    index = faiss.read_index(index_path)
    D, I = index.search(xq.astype(np.float32), topk)  # similarity (IP) и индексы
    return D, I

def make_hardnegs(clean_parquet, lang, emb_outdir, index_path, out_jsonl_gz,
                  topk=50, neg_per_query=5, min_title_len=5):
    xb, doc_ids, doc_lang = load_docs(emb_outdir)

    # берём запросы из очищенного корпуса
    df = pl.read_parquet(clean_parquet, use_pyarrow=True).select(
        "id","title","referenced_works","related_works","language"
    ).filter((pl.col("language")==lang) & (pl.col("title").str.len_chars()>=min_title_len))

    # подготовим blacklist для каждого запроса: сам id + referenced + related (чтобы не словить ложных негативов)
    ids = df["id"].to_list()
    titles = df["title"].to_list()
    ref = df["referenced_works"].fill_null("").to_list()
    rel = df["related_works"].fill_null("").to_list()

    # кодируем запросы (с инструкцией)
    tokenizer, model = get_model()
    queries = [INSTRUCT + t for t in titles]
    xq = embed_queries(tokenizer, model, queries, max_len=96, batch_size=32)

    # поиск
    _, I = search_faiss(index_path, xq, topk=topk)

    # быстрый map id->row
    id2row = {did:i for i, did in enumerate(doc_ids)}

    os.makedirs(os.path.dirname(out_jsonl_gz) or ".", exist_ok=True)
    with gzip.open(out_jsonl_gz, "wt", encoding="utf-8") as f:
        for qi, qid in enumerate(ids):
            # чёрный список (потенциальные позитивы)
            bl = set([qid])
            if ref[qi]:
                bl.update(x.strip() for x in ref[qi].split(" | ") if x.strip())
            if rel[qi]:
                bl.update(x.strip() for x in rel[qi].split(" | ") if x.strip())

            # кандидаты по похожести
            cand_rows = I[qi].tolist()
            negs = []
            for ridx in cand_rows:
                if ridx < 0: continue
                did = doc_ids[ridx]
                if did in bl:  # пропускаем истинно релевантные/связанные
                    continue
                negs.append(did)
                if len(negs) >= neg_per_query:
                    break

            obj = {
                "qid": qid,
                "lang": lang,
                "neg_doc_ids": negs
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"hard-negs for {lang}: {out_jsonl_gz}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean_dir", required=True)
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--neg_per_query", type=int, default=5)
    args = ap.parse_args()

    index_path = os.path.join(args.emb_dir, "faiss_ivfpq_both.index")

    make_hardnegs(
        clean_parquet=os.path.join(args.clean_dir, "openalex_en.clean.parquet"),
        lang="en",
        emb_outdir=args.emb_dir,
        index_path=index_path,
        out_jsonl_gz=os.path.join(args.out_dir, "hardnegs_en.jsonl.gz"),
        topk=args.topk, neg_per_query=args.neg_per_query
    )
    make_hardnegs(
        clean_parquet=os.path.join(args.clean_dir, "openalex_ru.clean.parquet"),
        lang="ru",
        emb_outdir=args.emb_dir,
        index_path=index_path,
        out_jsonl_gz=os.path.join(args.out_dir, "hardnegs_ru.jsonl.gz"),
        topk=args.topk, neg_per_query=args.neg_per_query
    )

if __name__ == "__main__":
    main()
