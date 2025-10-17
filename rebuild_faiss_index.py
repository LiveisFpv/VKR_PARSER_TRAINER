import os, json, argparse
import numpy as np
from tqdm import tqdm

import os
import faiss

faiss.omp_set_num_threads(16)
print("[faiss] threads:", faiss.omp_get_max_threads())

def build_faiss(index_path, xb_path, metric="ip",
                nlist=8192, pq_m=64, pq_bits=8,
                train_size=320_000, add_bs=100_000,
                use_opq=False):
    import faiss

    with open(xb_path + ".shape.json","r",encoding="utf-8") as f:
        N, D = json.load(f)
    xb = np.memmap(xb_path, dtype=np.float16, mode="r").reshape(N, D)

    # квантизатор
    quantizer = faiss.IndexFlatIP(D) if metric=="ip" else faiss.IndexFlatL2(D)
    base = faiss.IndexIVFPQ(quantizer, D, nlist, pq_m, pq_bits)

    # (опционально) OPQ-предтрансформ
    if use_opq:
        opq = faiss.OPQMatrix(D, pq_m)  # делит на m подпроекций
        opq.niter = 25
        index = faiss.IndexPreTransform(opq, base)
    else:
        index = base

    # обучаем на float32 сэмпле
    sel = np.random.choice(N, size=min(train_size, N), replace=False)
    print(f"[train] N={N}, D={D}, nlist={nlist}, train_size={len(sel)}, OPQ={use_opq}")
    index.train(np.asarray(xb[sel], dtype=np.float32))  # FAISS тренирует и OPQ и IVF

    # добавляем векторы батчами
    for s in tqdm(range(0, N, add_bs), desc="FAISS add", unit="chunk", dynamic_ncols=True):
        e = min(s + add_bs, N)
        index.add(np.asarray(xb[s:e], dtype=np.float32))

    # сохраним
    os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)
    faiss.write_index(index if not use_opq else faiss.downcast_index(index), index_path)
    print(f"[done] wrote index -> {index_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb_dir", required=True, help="Папка с doc_emb_both.f16.memmap и .shape.json")
    ap.add_argument("--out", default=None, help="Путь к индексу (по умолчанию faiss_ivfpq_both.index)")
    ap.add_argument("--nlist", type=int, default=8192)
    ap.add_argument("--pq_m", type=int, default=64)
    ap.add_argument("--pq_bits", type=int, default=8)
    ap.add_argument("--train_size", type=int, default=320_000)
    ap.add_argument("--add_bs", type=int, default=100_000)
    ap.add_argument("--metric", choices=["ip","l2"], default="ip")
    ap.add_argument("--opq", action="store_true", help="Включить OPQ претрнасформ")
    args = ap.parse_args()

    xb = os.path.join(args.emb_dir, "doc_emb_both.f16.memmap")
    out = args.out or os.path.join(args.emb_dir, "faiss_ivfpq_both.index")
    build_faiss(out, xb, metric=args.metric,
                nlist=args.nlist, pq_m=args.pq_m, pq_bits=args.pq_bits,
                train_size=args.train_size, add_bs=args.add_bs,
                use_opq=args.opq)
