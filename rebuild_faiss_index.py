import os, json, argparse, math
import numpy as np
from tqdm import tqdm
import faiss

faiss.omp_set_num_threads(16)
print("[faiss] threads:", faiss.omp_get_max_threads())

def build_faiss(index_path, xb_path, metric="ip",
                nlist=None, pq_m=64, pq_bits=8,
                train_size=320_000, add_bs=100_000,
                use_opq=False, renorm=True):
    with open(xb_path + ".shape.json", "r", encoding="utf-8") as f:
        N, D = json.load(f)
    xb = np.memmap(xb_path, dtype=np.float16, mode="r").reshape(N, D).astype(np.float32)

    if renorm:
        faiss.normalize_L2(xb)

    if nlist is None:
        nlist = int(max(2048, min(131072, (math.sqrt(max(1.0, float(N))) * 4))))

    quantizer = faiss.IndexFlatIP(D) if metric == "ip" else faiss.IndexFlatL2(D)
    if args.flat:
        base = faiss.IndexIVFFlat(
            quantizer, D, nlist,
            faiss.METRIC_INNER_PRODUCT if metric == "ip" else faiss.METRIC_L2
        )
    else:
        base = faiss.IndexIVFPQ(quantizer, D, nlist, pq_m, pq_bits)

    if use_opq:
        opq = faiss.OPQMatrix(D, pq_m); opq.niter = 25
        index = faiss.IndexPreTransform(opq, base)
    else:
        index = base

    sel = np.random.choice(N, size=min(train_size, N), replace=False)
    print(f"[train] N={N}, D={D}, nlist={nlist}, train_size={len(sel)}, OPQ={use_opq}")
    index.train(xb[sel])

    idmap = faiss.IndexIDMap2(index)
    for s in tqdm(range(0, N, add_bs), desc="FAISS add", unit="chunk", dynamic_ncols=True):
        e = min(s + add_bs, N)
        ids = np.arange(s, e, dtype=np.int64)
        idmap.add_with_ids(xb[s:e], ids)

    os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)
    faiss.write_index(idmap if not use_opq else faiss.downcast_index(idmap), index_path)
    print(f"[done] wrote index -> {index_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--nlist", type=int, default=0, help="0 = auto")
    ap.add_argument("--pq_m", type=int, default=64)
    ap.add_argument("--pq_bits", type=int, default=8)
    ap.add_argument("--train_size", type=int, default=320_000)
    ap.add_argument("--add_bs", type=int, default=100_000)
    ap.add_argument("--metric", choices=["ip","l2"], default="ip")
    ap.add_argument("--opq", action="store_true")
    ap.add_argument("--renorm", action="store_true")
    ap.add_argument("--flat", action="store_true", help="Use IVF-Flat instead of IVFPQ (higher recall, more RAM)")
    args = ap.parse_args()

    xb = os.path.join(args.emb_dir, "doc_emb_both.f16.memmap")
    out = args.out or os.path.join(args.emb_dir, "faiss_ivfpq_both.index")
    build_faiss(out, xb, metric=args.metric,
                nlist=(None if args.nlist == 0 else args.nlist),
                pq_m=args.pq_m, pq_bits=args.pq_bits,
                train_size=args.train_size, add_bs=args.add_bs,
                use_opq=args.opq, renorm=args.renorm)