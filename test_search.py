# pretty_search.py
import os, numpy as np, polars as pl, torch, json
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen3-Embedding-8B"
INSTRUCT = ("Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query.\nQuery: ")

def load_model():
    qconf = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mdl = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, device_map="cuda:0",
                                    dtype=torch.bfloat16, quantization_config=qconf, attn_implementation="sdpa")
    mdl.eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return tok, mdl

@torch.inference_mode()
def embed_queries(tok, mdl, queries, max_len=96, bs=32):
    out=[]
    for i in range(0, len(queries), bs):
        batch = queries[i:i+bs]
        inp = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        inp = {k:v.to(mdl.device) for k,v in inp.items()}
        h = mdl(**inp).last_hidden_state
        idx = inp["attention_mask"].sum(dim=1) - 1
        vec = torch.nn.functional.normalize(h[torch.arange(h.size(0), device=h.device), idx], p=2, dim=1)
        out.append(vec.detach().float().cpu().numpy())
    return np.vstack(out)

def load_lookup(en_parquet, ru_parquet):
    cols = ["id","language","title","publication_year","cited_by_count",
            "primary_loc_source_display_name","best_oa_loc_source_display_name"]
    dfs=[]
    for p in [en_parquet, ru_parquet]:
        df = pl.read_parquet(p, use_pyarrow=True)
        keep = [c for c in cols if c in df.columns]
        dfs.append(df.select(keep))
    df = pl.concat(dfs)
    # предпочитаем primary venue, иначе best_oa
    df = df.with_columns([
        pl.when(pl.col("primary_loc_source_display_name").is_not_null() & (pl.col("primary_loc_source_display_name")!=""))
          .then(pl.col("primary_loc_source_display_name"))
          .otherwise(pl.col("best_oa_loc_source_display_name")).alias("venue")
    ]).select(["id","language","title","publication_year","cited_by_count","venue"])
    return {r["id"]: r for r in df.iter_rows(named=True)}

def faiss_search(emb_dir, q_vecs, topk=5, nprobe=64):
    import faiss
    idx = faiss.read_index(os.path.join(emb_dir, "faiss_ivfpq_both.index"))
    if hasattr(idx, "nprobe"): idx.nprobe = nprobe
    D, I = idx.search(q_vecs.astype(np.float32), topk)
    ids = np.load(os.path.join(emb_dir, "doc_ids_both.npy"), allow_pickle=True).tolist()
    return D, [[ids[j] for j in row] for row in I]

if __name__ == "__main__":
    emb_dir = r"E:\VKR_DATA\emb_qwen3"
    en_pq   = r"E:\VKR_DATA\openalex_clear\openalex_en.clean.parquet"
    ru_pq   = r"E:\VKR_DATA\openalex_clear\openalex_ru.clean.parquet"

    tok, mdl = load_model()
    lookup = load_lookup(en_pq, ru_pq)

    queries = [
        "Семантический поиск",
        "Музыка в жизни",
        "обнаружение фейков в социальных сетях методами НЛП",
    ]
    q_vecs = embed_queries(tok, mdl, [INSTRUCT+q for q in queries], max_len=96, bs=32)
    D, I_ids = faiss_search(emb_dir, q_vecs, topk=5, nprobe=64)

    for qi, q in enumerate(queries):
        print(f"\nQ: {q}")
        for rank, (score, doc_id) in enumerate(zip(D[qi], I_ids[qi]), start=1):
            meta = lookup.get(doc_id, {})
            title = (meta.get("title") or "")[:120].replace("\n"," ")
            year  = meta.get("publication_year")
            venue = meta.get("venue") or ""
            cites = meta.get("cited_by_count")
            lang  = meta.get("language")
            print(f" {rank:>2}. {doc_id}  sim={score:.4f}  [{lang} {year} | cites={cites} | {venue}]")
            print(f"     {title}")
