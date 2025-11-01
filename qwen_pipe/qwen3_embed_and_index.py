import os, argparse, math, json
import numpy as np
import polars as pl
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from peft import PeftModel

MODEL_ID = "Qwen/Qwen3-Embedding-8B"

# --- utils ---------------------------------------------------------------

def ensure_pad_left(tok):
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok

@torch.inference_mode()
def last_token_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    # hidden_states: [B, L, H], attention_mask: [B, L]
    idx = attention_mask.sum(dim=1) - 1  # last non-pad token per sequence
    return hidden_states[torch.arange(hidden_states.size(0), device=hidden_states.device), idx]

@torch.inference_mode()
def embed_texts(tokenizer, model, texts, max_len=2048, batch_size=16):
    embs = []
    if not texts: return np.zeros((0, 1), dtype=np.float16)
    total_batches = (len(texts) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(texts), batch_size), total=total_batches, desc="Embedding", unit="batch", dynamic_ncols=True):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        out = model(**inputs)
        pooled = last_token_pool(out.last_hidden_state, inputs["attention_mask"])  # [B, H]
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embs.append(pooled.detach().to(torch.float16).cpu().numpy())
    return np.vstack(embs)

# --- IO -----------------------------------------------------------------

def read_corpus(parquet_path, lang, limit=0):
    df = pl.read_parquet(parquet_path, use_pyarrow=True).select(
        "id", "title", "abstract_text", "language"
    ).filter(pl.col("language") == lang)
    if limit and limit > 0:
        df = df.head(limit)
    df = df.with_columns([
        (pl.col("title").fill_null("").cast(pl.Utf8) + pl.lit("\n\n") +
         pl.col("abstract_text").fill_null("").cast(pl.Utf8)).alias("doc_text")
    ])
    ids  = df["id"].to_list()
    docs = df["doc_text"].to_list()
    return ids, docs


def save_memmap(path, arr, chunk_rows=8192, desc="Saving"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fp = np.memmap(path, dtype=np.float16, mode="w+", shape=arr.shape)
    N = arr.shape[0]
    if N == 0:
        del fp; return
    for s in tqdm(range(0, N, chunk_rows), total=(N + chunk_rows - 1)//chunk_rows, desc=desc, unit="chunk", dynamic_ncols=True):
        e = min(s + chunk_rows, N)
        fp[s:e] = arr[s:e]
    del fp

# --- main ---------------------------------------------------------------

def get_model(device_map="auto", load_in_4bit=True, dtype=torch.float16, peft_adapter=None):
    qconf = None
    if load_in_4bit:
        qconf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
    tok = ensure_pad_left(tok)
    base = AutoModel.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        device_map=device_map,
        dtype=dtype,
        quantization_config=qconf,
        attn_implementation="sdpa"
    )
    base.eval()
    model=base
    if peft_adapter:
        model = PeftModel.from_pretrained(base, peft_adapter)
        model.eval()
    return tok, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en_parquet", required=True)
    ap.add_argument("--ru_parquet", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--doc_max_len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--no_4bit", action="store_true")
    ap.add_argument("--limit_en", type=int, default=0)
    ap.add_argument("--limit_ru", type=int, default=0)
    ap.add_argument("--peft_adapter", default=None, help="Путь к LoRA-адаптеру (папка output_dir)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    tokenizer, model = get_model(device_map=args.device_map, load_in_4bit=not args.no_4bit, peft_adapter=args.peft_adapter)

    # EN
    en_ids, en_docs = read_corpus(args.en_parquet, "en", limit=args.limit_en)
    en_embs = embed_texts(tokenizer, model, en_docs, max_len=args.doc_max_len, batch_size=args.batch)
    en_shape = [len(en_ids), en_embs.shape[1]]
    np.save(os.path.join(args.outdir, "doc_ids_en.npy"), np.array(en_ids, dtype=object))
    en_mem = os.path.join(args.outdir, "doc_emb_en.f16.memmap")
    save_memmap(en_mem, en_embs, desc="Saving EN memmap")
    with open(en_mem + ".shape.json", "w", encoding="utf-8") as f: json.dump(en_shape, f)

    # RU
    ru_ids, ru_docs = read_corpus(args.ru_parquet, "ru", limit=args.limit_ru)
    ru_embs = embed_texts(tokenizer, model, ru_docs, max_len=args.doc_max_len, batch_size=args.batch)
    ru_shape = [len(ru_ids), ru_embs.shape[1]]
    np.save(os.path.join(args.outdir, "doc_ids_ru.npy"), np.array(ru_ids, dtype=object))
    ru_mem = os.path.join(args.outdir, "doc_emb_ru.f16.memmap")
    save_memmap(ru_mem, ru_embs, desc="Saving RU memmap")
    with open(ru_mem + ".shape.json", "w", encoding="utf-8") as f: json.dump(ru_shape, f)

    # BOTH
    enN, enD = en_shape; ruN, ruD = ru_shape
    assert enD == ruD, f"Dim mismatch: EN {enD} vs RU {ruD}"
    D = enD
    both = np.vstack([
        np.memmap(en_mem, dtype=np.float16, mode="r").reshape(enN, D),
        np.memmap(ru_mem, dtype=np.float16, mode="r").reshape(ruN, D),
    ])
    both_mem = os.path.join(args.outdir, "doc_emb_both.f16.memmap")
    save_memmap(both_mem, both, desc="Saving BOTH memmap")
    with open(both_mem + ".shape.json", "w", encoding="utf-8") as f: json.dump([enN + ruN, D], f)
    np.save(os.path.join(args.outdir, "doc_ids_both.npy"), np.array(en_ids + ru_ids, dtype=object))
    np.save(os.path.join(args.outdir, "doc_lang_both.npy"), np.array(["en"]*enN + ["ru"]*ruN, dtype='<U2'))

if __name__ == "__main__":
    main()