#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, math, argparse, gzip, random
from typing import List, Dict, Tuple, Set
import numpy as np
import polars as pl
from tqdm.auto import tqdm

import torch
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
try:
    from peft import PeftModel
    HAVE_PEFT = True
except Exception:
    HAVE_PEFT = False

# INSTRUCT = "Instruct: Given a web search query, retrieve relevant passages that answer the query.\nQuery:"
INSTRUCT = ""

# -----------------------
# Utils: model & embed
# -----------------------

def load_embedder(model_id: str,
                  device: str = "cuda:0",
                  load_in_4bit: bool = True,
                  lora_dir: str = None,
                  attn_impl: str = "sdpa"):
    """Load Qwen3-Embedding-8B (optionally with LoRA adapter)."""
    qconf = None
    if load_in_4bit:
        qconf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    base = AutoModel.from_pretrained(
        model_id,
        trust_remote_code=True,
        device_map=device,
        dtype=torch.bfloat16,
        quantization_config=qconf,
        attn_implementation=attn_impl
    )
    base.config.use_cache = False
    if lora_dir:
        assert HAVE_PEFT, "peft не установлен, а lora_dir задан"
        model = PeftModel.from_pretrained(base, lora_dir)
    else:
        model = base
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return tok, model

@torch.inference_mode()
def last_token_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    idx = attention_mask.sum(dim=1) - 1  # [B]
    return hidden_states[torch.arange(hidden_states.size(0), device=hidden_states.device), idx]

@torch.inference_mode()
def embed_queries(tok, model, queries: List[str], max_len: int = 96, bs: int = 64) -> np.ndarray:
    """Return L2-normalized embeddings [N, D] for query texts."""
    out = []
    for i in range(0, len(queries), bs):
        batch = queries[i:i+bs]
        inp = tok(batch, padding=True, truncation=True, max_length=max_len,
                  pad_to_multiple_of=8, return_tensors="pt")
        inp = {k: v.to(model.device) for k, v in inp.items()}
        h = model(**inp).last_hidden_state
        v = last_token_pool(h, inp["attention_mask"])
        v = torch.nn.functional.normalize(v, p=2, dim=1).detach().float().cpu().numpy()
        out.append(v)
    return np.vstack(out) if out else np.zeros((0, 1), dtype=np.float32)

# -----------------------
# Utils: corpus & eval set
# -----------------------

def build_eval_set(parquets: List[str],
                   lang_filter: str = "any",
                   n_queries: int = 2000,
                   seed: int = 42,
                   min_title_len: int = 5,
                   include_refs: bool = False,
                   include_related: bool = False) -> List[Dict]:
    """
    Returns list of dicts:
      {"id": str, "lang": str, "query": str, "relevants": set(doc_ids)}
    """
    dfs = []
    for p in parquets:
        df = pl.read_parquet(p, use_pyarrow=True)
        keep = [c for c in [
            "id","title","language","referenced_works","related_works"
        ] if c in df.columns]
        df = df.select(keep)
        dfs.append(df)
    df = pl.concat(dfs)
    if lang_filter != "any":
        df = df.filter(pl.col("language") == lang_filter)
    df = df.filter(pl.col("title").is_not_null() & (pl.col("title").str.len_chars() >= min_title_len))
    # shuffle & sample
    rng = random.Random(seed)
    idx = list(range(df.height))
    rng.shuffle(idx)
    if n_queries and n_queries < len(idx):
        idx = idx[:n_queries]
    sampled = df[idx]

    eval_set = []
    for r in sampled.iter_rows(named=True):
        rel: Set[str] = {r["id"]}
        if include_refs and "referenced_works" in r and r["referenced_works"]:
            rel.update(x.strip() for x in str(r["referenced_works"]).split(" | ") if x.strip())
        if include_related and "related_works" in r and r["related_works"]:
            rel.update(x.strip() for x in str(r["related_works"]).split(" | ") if x.strip())

        eval_set.append({
            "id": r["id"],
            "lang": r.get("language", ""),
            "query": INSTRUCT + (r["title"] or ""),
            "relevants": rel
        })
    return eval_set

# -----------------------
# FAISS search
# -----------------------

def load_faiss_index(emb_dir: str, nprobe: int = 64):
    import faiss
    index = faiss.read_index(os.path.join(emb_dir, "faiss_ivfpq_both.index"))
    if hasattr(index, "nprobe"):
        index.nprobe = nprobe
    ids = np.load(os.path.join(emb_dir, "doc_ids_both.npy"), allow_pickle=True).tolist()
    try:
        if len(ids) != index.ntotal:
            print(f"[warn] doc_ids_both ({len(ids)}) != index.ntotal ({index.ntotal})")
    except Exception:
        pass
    return index, ids

def faiss_search(index, topk: int, q_vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (D, I) as FAISS does."""
    D, I = index.search(q_vecs.astype(np.float32), topk)
    return D, I

# -----------------------
# Metrics
# -----------------------

def precision_recall_mrr(eval_set: List[Dict],
                         I: np.ndarray,
                         idx2id: List[str],
                         ks: List[int]) -> Dict[int, Dict[str, float]]:
    """
    I: [N, topk] indices into idx2id
    returns dict: {k: {"precision": P@k, "recall": R@k, "mrr": MRR}}
    """
    N, topk = I.shape
    # Prepare relevance sets aligned to eval_set order
    rel_sets = [e["relevants"] for e in eval_set]

    results = {}
    for k in ks:
        prec_sum = 0.0
        rec_sum = 0.0
        rr_sum = 0.0
        for i in range(N):
            retrieved_ids = [idx2id[j] for j in I[i, :k]]
            rel = rel_sets[i]
            hits = [rid for rid in retrieved_ids if rid in rel]
            # precision@k
            prec = len(hits) / float(k)
            # recall@k
            # if no rel => skip? здесь rel минимум 1 (self), так что безопасно
            rec = len(hits) / float(len(rel)) if len(rel) > 0 else 0.0
            # MRR (first relevant rank)
            rr = 0.0
            for rpos, rid in enumerate(retrieved_ids, start=1):
                if rid in rel:
                    rr = 1.0 / rpos
                    break
            prec_sum += prec; rec_sum += rec; rr_sum += rr
        results[k] = {
            "precision": prec_sum / N,
            "recall": rec_sum / N,
            "mrr": rr_sum / N
        }
    return results

# -----------------------
# Main evaluation flow
# -----------------------

def run_eval(model_id_base: str,
             emb_dir_base: str,
             model_id_ft: str = None,
             emb_dir_ft: str = None,
             lora_dir: str = None,
             parquets: List[str] = None,
             lang_filter: str = "any",
             n_queries: int = 2000,
             seed: int = 42,
             include_refs: bool = False,
             include_related: bool = False,
             max_len: int = 96,
             batch_size: int = 64,
             topk: int = 100,
             ks_report: List[int] = [1, 5, 10],
             nprobe: int = 64,
             device: str = "cuda:0"):

    assert parquets and len(parquets) > 0, "нужно указать хотя бы один parquet"
    eval_set = build_eval_set(
        parquets=parquets,
        lang_filter=lang_filter,
        n_queries=n_queries,
        seed=seed,
        include_refs=include_refs,
        include_related=include_related
    )
    queries = [e["query"] for e in eval_set]

    # BASELINE
    print("\n=== Baseline ===")
    tok_b, mdl_b = load_embedder(model_id_base, device=device, load_in_4bit=True, lora_dir=None)
    qvec_b = embed_queries(tok_b, mdl_b, queries, max_len=max_len, bs=batch_size)
    faiss_b, ids_b = load_faiss_index(emb_dir_base, nprobe=nprobe)
    _, I_b = faiss_search(faiss_b, topk=topk, q_vecs=qvec_b)
    res_b = precision_recall_mrr(eval_set, I_b, ids_b, ks=ks_report)
    for k in ks_report:
        print(f"P@{k}={res_b[k]['precision']:.4f}  R@{k}={res_b[k]['recall']:.4f}  MRR@{k}={res_b[k]['mrr']:.4f}")

    # FINE-TUNED (optional)
    if emb_dir_ft:
        print("\n=== Fine-tuned ===")
        # если задан lora_dir → вешаем адаптер на ту же базовую модель
        tok_f, mdl_f = load_embedder(model_id_ft or model_id_base, device=device,
                                     load_in_4bit=True, lora_dir=lora_dir)
        qvec_f = embed_queries(tok_f, mdl_f, queries, max_len=max_len, bs=batch_size)
        faiss_f, ids_f = load_faiss_index(emb_dir_ft, nprobe=nprobe)
        _, I_f = faiss_search(faiss_f, topk=topk, q_vecs=qvec_f)
        res_f = precision_recall_mrr(eval_set, I_f, ids_f, ks=ks_report)
        for k in ks_report:
            print(f"P@{k}={res_f[k]['precision']:.4f}  R@{k}={res_f[k]['recall']:.4f}  MRR@{k}={res_f[k]['mrr']:.4f}")

    print("\nDone.")

# -----------------------
# CLI
# -----------------------

def parse_ks(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet_en", type=str, default=None)
    ap.add_argument("--parquet_ru", type=str, default=None)
    ap.add_argument("--lang_filter", choices=["any","en","ru"], default="any")
    ap.add_argument("--n_queries", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include_refs", action="store_true")
    ap.add_argument("--include_related", action="store_true")

    ap.add_argument("--model_id_base", type=str, default="Qwen/Qwen3-Embedding-8B")
    ap.add_argument("--emb_dir_base", type=str, required=True)

    ap.add_argument("--model_id_ft", type=str, default=None)
    ap.add_argument("--emb_dir_ft", type=str, default=None)
    ap.add_argument("--lora_dir", type=str, default=None)

    ap.add_argument("--max_len", type=int, default=96)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--ks", type=parse_ks, default=[1,5,10])
    ap.add_argument("--nprobe", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda:0")

    args = ap.parse_args()

    parquets = []
    if args.parquet_en: parquets.append(args.parquet_en)
    if args.parquet_ru: parquets.append(args.parquet_ru)
    if not parquets:
        raise SystemExit("Укажи хотя бы один из --parquet_en / --parquet_ru")

    run_eval(
        model_id_base=args.model_id_base,
        emb_dir_base=args.emb_dir_base,
        model_id_ft=args.model_id_ft,
        emb_dir_ft=args.emb_dir_ft,
        lora_dir=args.lora_dir,
        parquets=parquets,
        lang_filter=args.lang_filter,
        n_queries=args.n_queries,
        seed=args.seed,
        include_refs=args.include_refs,
        include_related=args.include_related,
        max_len=args.max_len,
        batch_size=args.batch_size,
        topk=args.topk,
        ks_report=args.ks,
        nprobe=args.nprobe,
        device=args.device
    )
