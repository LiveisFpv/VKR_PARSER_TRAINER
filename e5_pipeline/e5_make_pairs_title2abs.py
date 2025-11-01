#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, gzip, json, argparse, polars as pl

def _as_list(x):
    if x is None: return []
    if isinstance(x, list): return x
    if isinstance(x, str):
        s=x.strip()
        if not s: return []
        # OpenAlex кладёт массивы как JSON-строки
        if s.startswith("[") and s.endswith("]"):
            try:
                arr=json.loads(s); 
                return [str(t) for t in arr if t]
            except Exception:
                pass
        # запасной вариант: через запятую
        return [t.strip() for t in s.split(",") if t.strip()]
    return []

def load_lookup(parquet_path, lang_filter):
    df = pl.read_parquet(parquet_path, use_pyarrow=True).select(
        "id","language","title","abstract_text","referenced_works","related_works"
    )
    if lang_filter!="any":
        df = df.filter(pl.col("language")==lang_filter)
    lut={}
    for r in df.iter_rows(named=True):
        aid = r["id"]
        title = (r["title"] or "").strip()
        abstract = (r["abstract_text"] or "").strip()
        if not title or not abstract: 
            continue
        lut[aid] = {
            "lang": r["language"],
            "title": title,
            "abstract": abstract,
            "refs": _as_list(r.get("referenced_works")),
            "rels": _as_list(r.get("related_works")),
        }
    return lut

def main():
    ap=argparse.ArgumentParser(description="Make title->abstract pairs; refs/related as extra positives.")
    ap.add_argument("--en_parquet")
    ap.add_argument("--ru_parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang_filter", choices=["any","en","ru"], default="any")
    ap.add_argument("--max_refs_pos", type=int, default=0, help="сколько цитируемых добавлять как позитивы (0=не добавлять)")
    ap.add_argument("--max_related_pos", type=int, default=0, help="сколько related добавлять как позитивы (0=не добавлять)")
    ap.add_argument("--shuffle_refs", action="store_true", help="случайная подвыборка refs/related (иначе первые)")
    args=ap.parse_args()

    # собираем lookup по двум языкам
    lut={}
    if args.en_parquet and os.path.exists(args.en_parquet):
        lut.update(load_lookup(args.en_parquet, "en" if args.lang_filter=="en" else "any"))
    if args.ru_parquet and os.path.exists(args.ru_parquet):
        lut.update(load_lookup(args.ru_parquet, "ru" if args.lang_filter=="ru" else "any"))
    if not lut:
        raise SystemExit("Нет данных после фильтра.")

    import random; rnd=random.Random(42)

    cnt_out = 0
    with gzip.open(args.out, "wt", encoding="utf-8") if args.out.endswith(".gz") else open(args.out,"w",encoding="utf-8") as w:
        for wid, rec in lut.items():
            q = rec["title"]
            # 1) self-позитив: abstract текущей статьи
            ex = {"qid": wid, "query": q, "pos_id": wid, "pos": rec["abstract"], "negs": []}
            w.write(json.dumps(ex, ensure_ascii=False)+"\n"); cnt_out += 1

            # 2) дополнительные позитивы — цитируемые
            refs = [r for r in rec["refs"] if r in lut]
            if args.shuffle_refs: rnd.shuffle(refs)
            if args.max_refs_pos>0:
                for rid in refs[:args.max_refs_pos]:
                    ex = {"qid": wid, "query": q, "pos_id": rid, "pos": lut[rid]["abstract"], "negs": []}
                    w.write(json.dumps(ex, ensure_ascii=False)+"\n"); cnt_out += 1

            # 3) дополнительные позитивы — related
            rels = [r for r in rec["rels"] if r in lut]
            if args.shuffle_refs: rnd.shuffle(rels)
            if args.max_related_pos>0:
                for rid in rels[:args.max_related_pos]:
                    ex = {"qid": wid, "query": q, "pos_id": rid, "pos": lut[rid]["abstract"], "negs": []}
                    w.write(json.dumps(ex, ensure_ascii=False)+"\n"); cnt_out += 1

    print(f"written: {cnt_out} lines -> {args.out}")

if __name__=="__main__":
    main()
