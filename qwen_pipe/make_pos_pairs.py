import os, gzip, json, argparse, polars as pl

INSTRUCT = ("Instruct: Given a web search query, retrieve relevant passages "
            "that answer the query.\nQuery: ")

def write_pairs(parquet_path: str, out_jsonl_gz: str, lang: str,
                min_title_len: int = 5, min_abs_len: int = 100):
    df = pl.read_parquet(parquet_path, use_pyarrow=True).select(
        "id","title","abstract_text","language","publication_year","cited_by_count"
    )
    # фильтр на всякий случай
    df = df.filter(
        (pl.col("language") == lang) &
        (pl.col("title").str.len_chars() >= min_title_len) &
        (pl.col("abstract_text").str.len_chars() >= min_abs_len)
    )
    os.makedirs(os.path.dirname(out_jsonl_gz) or ".", exist_ok=True)
    with gzip.open(out_jsonl_gz, "wt", encoding="utf-8") as f:
        for r in df.iter_rows(named=True):
            obj = {
                "id": r["id"],
                "lang": lang,
                "query": INSTRUCT + r["title"],
                "pos": [r["abstract_text"]],
                # negatives добавим позже отдельным шагом
                "neg": [],
                "meta": {
                    "year": int(r["publication_year"]) if r["publication_year"] is not None else None,
                    "cited_by": int(r["cited_by_count"]) if r["cited_by_count"] is not None else 0
                }
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"pairs: {parquet_path} -> {out_jsonl_gz} ({df.height} lines)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    write_pairs(os.path.join(args.indir, "openalex_en.clean.parquet"),
                os.path.join(args.outdir, "pairs_pos_en.jsonl.gz"), "en")
    write_pairs(os.path.join(args.indir, "openalex_ru.clean.parquet"),
                os.path.join(args.outdir, "pairs_pos_ru.jsonl.gz"), "ru")
