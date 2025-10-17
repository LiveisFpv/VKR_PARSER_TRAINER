import os, gzip, json, random, argparse, polars as pl

random.seed(42)

def sample_pairs(parquet_path: str, out_jsonl_gz: str, lang: str, n_queries: int = 2000):
    df = pl.read_parquet(parquet_path, use_pyarrow=True).select(
        "id","title","abstract_text","language","publication_year","cited_by_count"
    ).filter(
        (pl.col("language") == lang) &
        (pl.col("title").str.len_chars() >= 5) &
        (pl.col("abstract_text").str.len_chars() >= 100)
    )
    # стратификация: сначала отсортируем по году и цитируемости, потом возьмём равномерно
    df = df.sort(["publication_year","cited_by_count"], descending=[True, True])
    step = max(1, df.height // n_queries)
    df_sample = df[::step][:n_queries]

    os.makedirs(os.path.dirname(out_jsonl_gz) or ".", exist_ok=True)
    with gzip.open(out_jsonl_gz, "wt", encoding="utf-8") as f:
        for r in df_sample.iter_rows(named=True):
            obj = {
                "id": r["id"],
                "lang": lang,
                "query": r["title"],
                "gold": [r["id"]],  # эталон: сама статья
                "meta": {
                    "year": int(r["publication_year"]) if r["publication_year"] is not None else None,
                    "cited_by": int(r["cited_by_count"]) if r["cited_by_count"] is not None else 0
                }
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"valid: {parquet_path} -> {out_jsonl_gz} ({df_sample.height} queries)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n_en", type=int, default=2000)
    ap.add_argument("--n_ru", type=int, default=1000)
    args = ap.parse_args()

    sample_pairs(os.path.join(args.indir, "openalex_en.clean.parquet"),
                 os.path.join(args.outdir, "valid_en.jsonl.gz"), "en", n_queries=args.n_en)
    sample_pairs(os.path.join(args.indir, "openalex_ru.clean.parquet"),
                 os.path.join(args.outdir, "valid_ru.jsonl.gz"), "ru", n_queries=args.n_ru)
