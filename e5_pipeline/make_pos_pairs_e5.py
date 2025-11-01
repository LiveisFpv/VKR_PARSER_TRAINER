#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, gzip, json, argparse, polars as pl

def write_pairs(parquet_path: str, out_jsonl_gz: str, lang: str,
                min_title_len: int = 5, min_abs_len: int = 100):
    df = pl.read_parquet(parquet_path, use_pyarrow=True).select(
        "id","title","abstract_text","language","publication_year","cited_by_count"
    ).filter(
        (pl.col("language") == lang) &
        (pl.col("title").str.len_chars() >= min_title_len) &
        (pl.col("abstract_text").str.len_chars() >= min_abs_len)
    )

    os.makedirs(os.path.dirname(out_jsonl_gz) or ".", exist_ok=True)
    with gzip.open(out_jsonl_gz, "wt", encoding="utf-8") as f:
        for r in df.iter_rows(named=True):
            # Для E5 не добавляем никаких INSTRUCT/Query-префиксов в данные.
            # Префиксы будут добавлены на этапе токенизации ("query: ", "passage: ").
            obj = {
                "id": r["id"],          # id запроса (та же статья)
                "lang": lang,
                "query": r["title"],    # запрос = заголовок статьи (сырой текст)
                "pos_id": r["id"],      # позитив = сама статья; текст возьмём по id из parquet при майнинге
                # "pos_text": можно не писать, чтобы не дублировать; miner достанет по pos_id
                "negs": [],             # негатива пока нет — доберём hard-negatives позже
                "meta": {
                    "year": int(r["publication_year"]) if r["publication_year"] is not None else None,
                    "cited_by": int(r["cited_by_count"]) if r["cited_by_count"] is not None else 0
                }
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"[{lang}] pairs: {parquet_path} -> {out_jsonl_gz} ({df.height} lines)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build POS pairs for E5 (title -> same doc by id).")
    ap.add_argument("--indir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--min-title-len", type=int, default=5)
    ap.add_argument("--min-abs-len", type=int, default=100)
    args = ap.parse_args()

    write_pairs(
        os.path.join(args.indir, "openalex_en.clean.parquet"),
        os.path.join(args.outdir, "pairs_pos_en.e5.jsonl.gz"), "en",
        min_title_len=args.min_title_len, min_abs_len=args.min_abs_len
    )
    write_pairs(
        os.path.join(args.indir, "openalex_ru.clean.parquet"),
        os.path.join(args.outdir, "pairs_pos_ru.e5.jsonl.gz"), "ru",
        min_title_len=args.min_title_len, min_abs_len=args.min_abs_len
    )
