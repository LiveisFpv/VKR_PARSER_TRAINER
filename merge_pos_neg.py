import os, gzip, json, argparse

def load_neg(path):
    d = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            d[obj["qid"]] = obj.get("neg_doc_ids", [])
    return d

def merge(pos_path, neg_map, out_path):
    with gzip.open(pos_path, "rt", encoding="utf-8") as fpos, \
         gzip.open(out_path, "wt", encoding="utf-8") as fout:
        for line in fpos:
            ex = json.loads(line)
            qid = ex.get("id") or ex.get("qid")
            ex["neg"] = neg_map.get(qid, [])  # список id документов
            fout.write(json.dumps(ex, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos_en", required=True)
    ap.add_argument("--pos_ru", required=True)
    ap.add_argument("--neg_en", required=True)
    ap.add_argument("--neg_ru", required=True)
    ap.add_argument("--out_en", required=True)
    ap.add_argument("--out_ru", required=True)
    args = ap.parse_args()

    neg_en = load_neg(args.neg_en)
    neg_ru = load_neg(args.neg_ru)
    merge(args.pos_en, neg_en, args.out_en)
    merge(args.pos_ru, neg_ru, args.out_ru)
