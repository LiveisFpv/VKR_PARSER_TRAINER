#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, argparse, polars as pl

def norm_text(e: pl.Expr) -> pl.Expr:
    return e.fill_null("").cast(pl.Utf8).str.to_lowercase().str.replace_all(r"\s+", " ").str.strip_chars()

def norm_doi(e: pl.Expr) -> pl.Expr:
    return (e.fill_null("")
              .cast(pl.Utf8)
              .str.to_lowercase()
              .str.replace_all(r"^https?://(dx\.)?doi\.org/", "")
              .str.replace_all(r"^doi:", "")
              .str.strip_chars())

def add_keys(df: pl.DataFrame) -> pl.DataFrame:
    # Нормализуем как в clean_openalex.py и считаем контентный фингерпринт
    df = (df
          .with_columns([
              norm_text(pl.col("title")).alias("_title_norm"),
              norm_text(pl.col("abstract_text")).alias("_abstract_norm"),
              norm_doi(pl.col("doi")).alias("_doi_norm"),
          ])
          .with_columns([
              # Хэш «заголовок||аннотация» (seed 42 — как в clean_openalex)
              pl.concat_str([pl.col("_title_norm"), pl.lit("||"), pl.col("_abstract_norm")], separator="")
                .hash(seed=42).alias("_fp")
          ]))
    # Универсальный ключ «идентичности»: сначала DOI, иначе контент-фингерпринт, иначе id
    # (id в OpenAlex стабильный, но DOI/контент помогают склеивать совпадения между наборами)
    df = df.with_columns([
        pl.when(pl.col("_doi_norm") != "")
          .then(pl.col("_doi_norm"))
          .otherwise(pl.col("_fp").cast(pl.Utf8))  # приведение типов для единообразия
          .alias("_dupe_key")
    ])
    return df

def dedupe_union(base_path: str, extra_path: str, out_dir: str, lang_tag: str):
    os.makedirs(out_dir, exist_ok=True)

    base = pl.read_parquet(base_path, use_pyarrow=True)
    extra = pl.read_parquet(extra_path, use_pyarrow=True)

    base_k = add_keys(base).select(["id","_dupe_key"])
    extra_k = add_keys(extra)

    # Новые-только: те, чьи ключи не встречаются в базе
    extra_new = (extra_k.join(base_k, on="_dupe_key", how="anti")
                        .drop(["_title_norm","_abstract_norm","_doi_norm","_fp","_dupe_key"]))

    # Объединение: соединяем и снова удаляем дубли по ключу
    merged = (pl.concat([add_keys(base), add_keys(extra)], how="vertical_relaxed")
                .unique(subset=["_dupe_key"], keep="first")
                .drop(["_title_norm","_abstract_norm","_doi_norm","_fp","_dupe_key"]))

    p_new = os.path.join(out_dir, f"openalex_{lang_tag}.new_only.parquet")
    p_all = os.path.join(out_dir, f"openalex_{lang_tag}.merged.parquet")
    extra_new.write_parquet(p_new, compression="zstd", statistics=True)
    merged.write_parquet(p_all, compression="zstd", statistics=True)

    print(f"[{lang_tag}] new_only: {extra_new.height}  -> {p_new}")
    print(f"[{lang_tag}] merged  : {merged.height}    -> {p_all}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Merge OpenAlex clean parquets: drop cross-set duplicates and build new_only + merged.")
    ap.add_argument("--base_dir", required=True, help="Путь к базовым .clean.parquet")
    ap.add_argument("--extra_dir", required=True, help="Путь к extra .clean.parquet")
    ap.add_argument("--out_dir",  required=True, help="Куда писать результаты объединения")
    args = ap.parse_args()

    dedupe_union(
      os.path.join(args.base_dir,  "openalex_en.clean.parquet"),
      os.path.join(args.extra_dir, "openalex_en.clean.parquet"),
      args.out_dir, "en"
    )
    dedupe_union(
      os.path.join(args.base_dir,  "openalex_ru.clean.parquet"),
      os.path.join(args.extra_dir, "openalex_ru.clean.parquet"),
      args.out_dir, "ru"
    )
