import os, argparse, math, json
from time import perf_counter
import numpy as np
import polars as pl
import torch
torch.backends.cuda.matmul.fp32_precision = "tf32"
torch.backends.cudnn.conv.fp32_precision = "tf32"
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig

MODEL_ID = "Qwen/Qwen3-Embedding-8B"  # при необходимости поправь на актуальный id

def get_model(device_map="auto", load_in_4bit=True, dtype=torch.float16):
    qconf = None
    if load_in_4bit:
        qconf = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
        )
    tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)
    tok.padding_side = "left"  # под last-token pooling удобно
    model = AutoModel.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        device_map=device_map,
        dtype=dtype,
        quantization_config=qconf,
        attn_implementation="sdpa"
    )
    model.eval()
    return tok, model

@torch.inference_mode()
def embed_texts(tokenizer, model, texts, max_len=384, batch_size=16):
    embs = []
    total_batches = math.ceil(len(texts) / batch_size) if len(texts) else 0
    for i in tqdm(range(0, len(texts), batch_size), total=total_batches, desc="Embedding", unit="batch", dynamic_ncols=True, position=1, leave=False):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        inputs = {k: v.to(model.device) for k,v in inputs.items()}
        out = model(**inputs)
        last_hidden = out.last_hidden_state          # [B, L, H]
        # индекс последнего непаддингового токена: sum(mask)-1
        idx = inputs["attention_mask"].sum(dim=1) - 1   # [B]
        pooled = last_hidden[torch.arange(last_hidden.size(0), device=last_hidden.device), idx]  # [B, H]
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embs.append(pooled.detach().to(torch.float16).cpu().numpy())
    return np.vstack(embs) if embs else np.zeros((0, 1), dtype=np.float16)

def read_corpus(parquet_path, lang, limit=0, return_titles=False):
    df = pl.read_parquet(parquet_path, use_pyarrow=True).select(
        "id","title","abstract_text","language"
    ).filter(pl.col("language")==lang)
    if limit and limit > 0:
        df = df.head(limit)
    df = df.with_columns([
        (pl.col("title").fill_null("").cast(pl.Utf8) + pl.lit("\n\n") +
         pl.col("abstract_text").fill_null("").cast(pl.Utf8)).alias("doc_text")
    ])
    ids   = df["id"].to_list()
    docs  = df["doc_text"].to_list()
    titles = df["title"].to_list() if return_titles else None
    return ids, docs, titles


def save_memmap(path, arr, chunk_rows=8192, desc="Saving"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fp = np.memmap(path, dtype=np.float16, mode="w+", shape=arr.shape)
    N = arr.shape[0]
    if N == 0:
        del fp
        return
    total_chunks = math.ceil(N / chunk_rows)
    for start in tqdm(range(0, N, chunk_rows), total=total_chunks, desc=desc, unit="chunk", dynamic_ncols=True, position=1, leave=False):
        end = min(start + chunk_rows, N)
        fp[start:end] = arr[start:end]
    del fp

def build_faiss(index_path, xb_path, metric="ip", nlist=65536, pq_m=64, pq_bits=8, train_size=200000):
    import faiss
    xb = np.memmap(xb_path, dtype=np.float16, mode="r")
    # восстанавливаем форму: (N, D)
    # храним размеры рядом
    shape_json = xb_path + ".shape.json"
    with open(shape_json, "r", encoding="utf-8") as f:
        N, D = json.load(f)
    xb = xb.reshape(N, D).astype(np.float32)  # faiss ожидает float32
    quantizer = faiss.IndexFlatIP(D) if metric=="ip" else faiss.IndexFlatL2(D)
    index = faiss.IndexIVFPQ(quantizer, D, nlist, pq_m, pq_bits)
    # учим на подвыборке
    np.random.seed(42)
    train_idx = np.random.choice(N, size=min(train_size, N), replace=False)
    index.train(xb[train_idx])
    # добавляем
    index.add(xb)
    faiss.write_index(index, index_path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--en_parquet", required=True)
    ap.add_argument("--ru_parquet", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--doc_max_len", type=int, default=384)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--no_4bit", action="store_true")
    ap.add_argument("--dim_hint", type=int, default=4096)  # ожидаемая размерность эмбеддинга
    ap.add_argument("--limit_en", type=int, default=0, help="Сколько EN документов взять для теста (0 = все)")
    ap.add_argument("--limit_ru", type=int, default=0, help="Сколько RU документов взять для теста (0 = все)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    steps = [
        "Load model",
        "Read EN corpus",
        "Embed EN",
        "Save EN embeddings",
        "Read RU corpus",
        "Embed RU",
        "Save RU embeddings",
        "Merge embeddings",
        "Save BOTH embeddings",
        "Build FAISS index",
    ]
    pipeline_bar = tqdm(total=len(steps), desc="Pipeline", unit="step", dynamic_ncols=True, position=0)

    t_load0 = perf_counter()
    tokenizer, model = get_model(device_map=args.device_map, load_in_4bit=not args.no_4bit)
    pipeline_bar.set_postfix(load_s=f"{perf_counter()-t_load0:.1f}s")
    pipeline_bar.update(1)

    # Считаем EN
    en_ids, en_docs, _ = read_corpus(args.en_parquet, "en", limit=args.limit_en, return_titles=False)
    pipeline_bar.update(1)
    en_embs = embed_texts(tokenizer, model, en_docs, max_len=args.doc_max_len, batch_size=args.batch)
    pipeline_bar.update(1)
    en_shape = [len(en_ids), en_embs.shape[1]]
    np.save(os.path.join(args.outdir, "doc_ids_en.npy"), np.array(en_ids, dtype=object))
    # сохраняем memmap + форму
    en_mem = os.path.join(args.outdir, "doc_emb_en.f16.memmap")
    save_memmap(en_mem, en_embs, desc="Saving EN memmap")
    with open(en_mem + ".shape.json","w",encoding="utf-8") as f: json.dump(en_shape, f)
    pipeline_bar.update(1)

    # RU
    ru_ids, ru_docs, _ = read_corpus(args.ru_parquet, "ru", limit=args.limit_ru, return_titles=False)
    pipeline_bar.update(1)
    ru_embs = embed_texts(tokenizer, model, ru_docs, max_len=args.doc_max_len, batch_size=args.batch)
    pipeline_bar.update(1)
    ru_shape = [len(ru_ids), ru_embs.shape[1]]
    np.save(os.path.join(args.outdir, "doc_ids_ru.npy"), np.array(ru_ids, dtype=object))
    ru_mem = os.path.join(args.outdir, "doc_emb_ru.f16.memmap")
    save_memmap(ru_mem, ru_embs, desc="Saving RU memmap")
    with open(ru_mem + ".shape.json","w",encoding="utf-8") as f: json.dump(ru_shape, f)
    pipeline_bar.update(1)

    # Объединённый корпус (EN+RU) -> общий индекс (удобно для кросс-языка)
    enN, enD = en_shape
    ruN, ruD = ru_shape
    assert enD == ruD, f"Dim mismatch: EN {enD} vs RU {ruD}"
    D = enD

    # собираем общий memmap (без копирования невозможно; сделаем массив и сохраним)
    both = np.vstack([
        np.memmap(en_mem, dtype=np.float16, mode="r").reshape(enN, D).astype(np.float16),
        np.memmap(ru_mem, dtype=np.float16, mode="r").reshape(ruN, D).astype(np.float16),
    ])
    pipeline_bar.update(1)
    both_mem = os.path.join(args.outdir, "doc_emb_both.f16.memmap")
    save_memmap(both_mem, both, desc="Saving BOTH memmap")
    with open(both_mem + ".shape.json","w",encoding="utf-8") as f: json.dump([enN+ruN, D], f)
    pipeline_bar.update(1)
    np.save(os.path.join(args.outdir, "doc_ids_both.npy"), np.array(en_ids + ru_ids, dtype=object))
    np.save(os.path.join(args.outdir, "doc_lang_both.npy"), np.array(["en"]*enN + ["ru"]*ruN, dtype='<U2'))

    # FAISS индекс (IP + IVFPQ)
    build_faiss(
        index_path=os.path.join(args.outdir, "faiss_ivfpq_both.index"),
        xb_path=both_mem,
        metric="ip",
        nlist=65536, pq_m=64, pq_bits=8, train_size=200000
    )
    pipeline_bar.update(1)
    pipeline_bar.close()

if __name__ == "__main__":
    main()
