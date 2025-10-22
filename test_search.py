# search_cli.py — интерактивный тест поиска (с expansion + фильтрами + лёгким rerank)
import os, re, math, argparse
import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen3-Embedding-8B"
INSTRUCT = ("Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query.\nQuery: ")

# ----------------- model utils -----------------

def ensure_pad_left(tok):
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok

@torch.inference_mode()
def load_model():
    qconf = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
    tok = ensure_pad_left(tok)
    mdl = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, device_map="cuda:0",
                                    dtype=torch.bfloat16, quantization_config=qconf, attn_implementation="sdpa")
    mdl.eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return tok, mdl

@torch.inference_mode()
def last_token_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    idx = attention_mask.sum(dim=1) - 1
    return hidden_states[torch.arange(hidden_states.size(0), device=hidden_states.device), idx]

@torch.inference_mode()
def embed_queries(tok, mdl, queries, max_len=96, bs=32):
    out = []
    for i in range(0, len(queries), bs):
        batch = queries[i:i+bs]
        inp = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        inp = {k: v.to(mdl.device) for k, v in inp.items()}
        h = mdl(**inp).last_hidden_state
        vec = last_token_pool(h, inp["attention_mask"])  # [B, H]
        vec = torch.nn.functional.normalize(vec, p=2, dim=1)
        out.append(vec.detach().float().cpu().numpy())
    return np.vstack(out)

# ----------------- query expansion -----------------

EXPAND = {
    "llm": [
        "large language models in machine learning and natural language processing",
        "large language model training and optimization with transformers",
        "neural language models such as GPT and transformer-based LLMs",
    ],
    "semantic search": [
        "semantic vector search with embeddings in information retrieval",
        "neural IR dense retrieval semantic search transformer embeddings"
    ],
    "gnn": [
        "graph neural networks for machine learning",
        "GNN architectures such as GAT and GraphSAGE"
    ],
    "gan": [
        "generative adversarial networks for deep learning",
        "GAN training stability and applications"
    ]
}

def expand_query_text(q: str) -> list[str]:
    key = q.strip().lower()
    if key in EXPAND:
        return [q] + EXPAND[key]
    # короткие аббревиатуры
    if len(key) <= 3 and key.isalpha():
        return [q, f"{q} large language models transformer GPT BERT neural networks"]
    return [q]

@torch.inference_mode()
def embed_queries_expanded(tok, mdl, queries, max_len=96, bs=32, use_instruct=True):
    expanded = [expand_query_text(q) for q in queries]
    flat = [((INSTRUCT if use_instruct else "") + s) for sub in expanded for s in sub]
    vecs = embed_queries(tok, mdl, flat, max_len=max_len, bs=bs)  # L2-normalized
    out = []
    i = 0
    for forms in expanded:
        k = len(forms)
        v = vecs[i:i+k].mean(axis=0, keepdims=True)
        v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
        out.append(v)
        i += k
    return np.vstack(out)

# ----------------- metadata & filters -----------------

def load_lookup(en_parquet, ru_parquet, concepts_field="concepts_names"):
    base_cols = ["id","language","title","publication_year","cited_by_count",
                 "primary_loc_source_display_name","best_oa_loc_source_display_name"]
    opt_cols  = [concepts_field, "abstract_text"]
    dfs=[]
    for p in [en_parquet, ru_parquet]:
        df = pl.read_parquet(p, use_pyarrow=True)
        keep = [c for c in base_cols+opt_cols if c in df.columns]
        dfs.append(df.select(keep))
    df = pl.concat(dfs)
    df = df.with_columns([
        pl.when(pl.col("primary_loc_source_display_name").is_not_null() & (pl.col("primary_loc_source_display_name")!=""))
          .then(pl.col("primary_loc_source_display_name"))
          .otherwise(pl.col("best_oa_loc_source_display_name")).alias("venue")
    ])
    for c in opt_cols:
        if c not in df.columns:
            df = df.with_columns(pl.lit("").alias(c))
    df = df.select(["id","language","title","publication_year","cited_by_count","venue"] + opt_cols)
    return {r["id"]: r for r in df.iter_rows(named=True)}

CS_VENUES = {"neurips","iclr","acl","emnlp","naacl","coling","sigir","www",
             "kdd","wsdm","jmlr","tacl","information retrieval","ir",
             "transactions of the acl","arxiv"}
CS_KEYS = {"semantic search","information retrieval","dense retrieval","vector search",
           "embedding","transformer","bert","gpt","language model","large language model",
           "retrieval augmented","rag","neural ir","ranking","bm25","colbert"}

STOP_EN = {"the","a","an","of","and","in","for","on","to","with","by","at","or","is","are"}
STOP_RU = {"и","в","на","с","по","для","как","из","к","или","это","что","а"}

def pass_filters(meta, lang_filter, year_from):
    if lang_filter != "any" and meta.get("language") != lang_filter:
        return False
    if year_from and (meta.get("publication_year") or 0) < year_from:
        return False
    return True

def light_score(q, meta, base_sim, cs_boost=False):
    title = (meta.get("title") or "").lower()
    venue = (meta.get("venue") or "").lower()
    concepts = (meta.get("concepts_names") or "").lower()
    toks = re.findall(r"[\w]+", q.lower())
    toks = [t for t in toks if t not in STOP_EN and t not in STOP_RU and len(t) > 2]
    overlap = sum(1 for t in toks if t in title)
    cover   = sum(1 for t in toks if t in concepts)
    s = float(base_sim) + 0.10*overlap + 0.05*cover
    if cs_boost:
        if any(k in title for k in CS_KEYS): s += 0.06
        if any(v in venue for v in CS_VENUES): s += 0.04
    return s

# ----------------- faiss search -----------------

def faiss_search(emb_dir, q_vecs, topk_fetch=100, nprobe=64):
    import faiss
    idx = faiss.read_index(os.path.join(emb_dir, "faiss_ivfpq_both.index"))
    if hasattr(idx, "nprobe"): idx.nprobe = nprobe
    D, I = idx.search(q_vecs.astype(np.float32), topk_fetch)
    ids = np.load(os.path.join(emb_dir, "doc_ids_both.npy"), allow_pickle=True).tolist()
    try:
        ntotal = idx.ntotal
        if len(ids) != ntotal:
            print(f"[warn] doc_ids_both ({len(ids)}) != index.ntotal ({ntotal}) — проверьте согласованность!")
    except Exception:
        pass
    return D, [[ids[j] for j in row] for row in I]

# ----------------- main -----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--en_parquet", required=True)
    ap.add_argument("--ru_parquet", required=True)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--topk_fetch", type=int, default=100)
    ap.add_argument("--nprobe", type=int, default=128)
    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--no_instruct", action="store_true")
    ap.add_argument("--lang_filter", choices=["any","en","ru"], default="any")
    ap.add_argument("--year_from", type=int, default=0)
    ap.add_argument("--domain_cs", action="store_true")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--rerank_k", type=int, default=100)
    ap.add_argument("--concepts_field", default="concepts_names")
    ap.add_argument("queries", nargs="*", help="Запросы через пробел; если пусто — интерактивно")
    args = ap.parse_args()

    tok, mdl = load_model()
    lookup = load_lookup(args.en_parquet, args.ru_parquet, concepts_field=args.concepts_field)

    qs = args.queries
    if not qs:
        print("Введите запросы построчно (пустая строка — запуск поиска):")
        while True:
            s = input().strip()
            if not s: break
            qs.append(s)
    if not qs:
        print("Нет запросов — выходим."); return

    # эмбеддинги запросов с expansion (и усреднением формулировок)
    q_vecs = embed_queries_expanded(tok, mdl, qs, max_len=args.max_len, bs=32, use_instruct=(not args.no_instruct))
    print("debug L2 norms:", np.linalg.norm(q_vecs, axis=1).round(4))

    D, I_ids = faiss_search(args.emb_dir, q_vecs, topk_fetch=args.topk_fetch, nprobe=args.nprobe)

    # предкеш метаданных
    uniq_ids = list({j for row in I_ids for j in row})
    id2meta = {i: lookup.get(i, {}) for i in uniq_ids}

    for qi, q in enumerate(qs):
        # собрать кандидатов
        cand = []
        for sim, doc_id in zip(D[qi], I_ids[qi]):
            meta = id2meta.get(doc_id, {})
            if not meta: continue
            if not pass_filters(meta, args.lang_filter, args.year_from):
                continue
            cand.append({"id": doc_id, "sim": float(sim), **meta})

        if not cand:
            print(f"\nQ: {q}\n  (no candidates after filters)")
            continue

        # локальная нормализация цитирований
        max_log_c = max((math.log1p(c.get("cited_by_count") or 0) for c in cand), default=1.0)
        def cites_norm(c):
            return (math.log1p(c.get("cited_by_count") or 0)/max(1e-6, max_log_c))

        if args.rerank:
            for c in cand[:args.rerank_k]:
                base = c["sim"]
                s = light_score(q, c, base, cs_boost=args.domain_cs) + 0.02 * cites_norm(c)
                c["_s"] = s
            cand[:args.rerank_k] = sorted(cand[:args.rerank_k], key=lambda x: x["_s"], reverse=True)
        else:
            cand.sort(key=lambda x: x["sim"], reverse=True)

        print(f"\nQ: {q}")
        for rank, meta in enumerate(cand[:args.topk], start=1):
            title = (meta.get("title") or "")[:160].replace("\n"," ")
            year  = meta.get("publication_year")
            venue = (meta.get("venue") or "")
            cites = meta.get("cited_by_count")
            lang  = meta.get("language")
            score = meta.get("_s", meta.get("sim"))
            print(f" {rank:>2}. {meta['id']}  sim={score:.4f}  [{lang} {year} | cites={cites} | {venue}]")
            print(f"     {title}")

if __name__ == "__main__":
    main()
