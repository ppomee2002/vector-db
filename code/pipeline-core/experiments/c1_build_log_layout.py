"""ConStore 방식(로그 기반) 배치 만들기 — C1 14주차 비교용 (김지현 2024134018).

    CUDA_VISIBLE_DEVICES=0 python experiments/c1_build_log_layout.py            # 전체 (로그 132,803개)
    CUDA_VISIBLE_DEVICES=0 python experiments/c1_build_log_layout.py --n-log 2000 --out /workspace/jihyeon/c1_w14/log_test
                                                                                 # 빠른 시험 (작은 로그)

무엇을 만드나 (W12 layout3.py의 P64를 NQ 100만 chunk에 맞게 옮김)
1. 로그 = NQ train 질문 132,803개(q_train_minilm.npy, nq_seq와 같은 MiniLM). c2x_test 2,000개도 이 안에 있음
   → 파이프라인에서 c2x_test = "로그에 있는 질문(본 쿼리)", nq_test_real = "처음 보는 질문".
2. 질문마다 chunk_vecs 전체에서 내적 top-10 (GPU 전수 계산. nq_seq HNSW ef64 결과와 조금 다를 수 있음 → 일치율 기록 안 함, 메타에 명시)
3. 같은 질문의 top-10에 함께 나온 chunk 쌍마다 간선 가중치 +1 → METIS로 그룹당 약 64개로 분할 → 그룹 안에서 가중치 큰 이웃을 따라 정렬
4. 로그에 한 번도 안 나온 chunk는 임베딩 k-means(그룹당 약 64개)로 묶고 (군집, chunk_id) 순으로 뒤에 붙임
5. 결과 순서대로 본문을 다시 써서 파일 저장소를 만든다 (doc.bin과 같은 형식: 이어 붙이고 4KB로 끝 채움)

출력 (--out, 기본 /workspace/jihyeon/c1_w14/log)
  order_log.npy  위치 → chunk_id        pk_log.npy  chunk_id → 위치(= pk)
  log.bin        본문 (순서대로)        log_off.npy chunk_id → log.bin 안 시작 위치
  log_top10.npy  로그 질문별 top-10     meta.json   만든 시각, 입력 파일, 설정, 통계, 검증 결과

지키는 것: 입력 파일은 읽기만 한다. /workspace/jihyeon/ 아래에만 쓴다. 이미 있으면 --force 없이는 덮어쓰지 않는다.
CPU 스레드 4 이하(서버 수칙). GPU는 CUDA_VISIBLE_DEVICES로 하나만.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from modules.config_loader import load_config  # noqa: E402

KST = timezone(timedelta(hours=9))
BLOCK = 4096
SAFE_ROOT = "/workspace/jihyeon/"
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


# ------------------------------------------------------------------ top-k (GPU 우선, 없으면 numpy)
def topk_ip(Q: np.ndarray, C: np.ndarray, k: int, batch: int) -> np.ndarray:
    try:
        import torch
        if not torch.cuda.is_available():
            raise ImportError("cuda 없음")
        torch.set_num_threads(4)
        dev = torch.device("cuda:0")
        Ct = torch.from_numpy(np.ascontiguousarray(C)).to(dev)
        out = []
        for s in range(0, len(Q), batch):
            q = torch.from_numpy(np.ascontiguousarray(Q[s:s + batch])).to(dev)
            out.append((q @ Ct.T).topk(k, dim=1).indices.cpu().numpy().astype(np.int64))
            if (s // batch) % 50 == 0:
                log(f"top-{k} {s + len(q):,}/{len(Q):,} (gpu)")
        del Ct
        torch.cuda.empty_cache()
        return np.concatenate(out)
    except ImportError as e:
        log(f"torch/cuda 없음({e}) → numpy로 계산 (느림)")
        out = []
        for s in range(0, len(Q), batch):
            sc = Q[s:s + batch] @ C.T
            idx = np.argpartition(-sc, k, axis=1)[:, :k]
            ordr = np.take_along_axis(sc, idx, 1).argsort(axis=1)[:, ::-1]
            out.append(np.take_along_axis(idx, ordr, 1).astype(np.int64))
        return np.concatenate(out)


# ------------------------------------------------------------------ k-means (로그에 없는 chunk)
def kmeans_labels(X: np.ndarray, k: int, iters: int, seed: int, batch: int = 65536) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cent = X[rng.choice(len(X), size=k, replace=False)].copy()
    try:
        import torch
        if not torch.cuda.is_available():
            raise ImportError
        dev = torch.device("cuda:0")
        Xt = torch.from_numpy(np.ascontiguousarray(X)).to(dev)
        Ct = torch.from_numpy(cent).to(dev)
        for it in range(iters):
            lab = torch.cat([(Xt[s:s + batch] @ Ct.T - 0.5 * (Ct * Ct).sum(1)).argmax(1) for s in range(0, len(Xt), batch)])
            cnt = torch.bincount(lab, minlength=k).float()
            new = torch.zeros_like(Ct).index_add_(0, lab, Xt)
            keep = cnt > 0
            Ct[keep] = new[keep] / cnt[keep, None]
            log(f"k-means {it + 1}/{iters} (gpu), 빈 군집 {int((~keep).sum())}")
        lab = torch.cat([(Xt[s:s + batch] @ Ct.T - 0.5 * (Ct * Ct).sum(1)).argmax(1) for s in range(0, len(Xt), batch)])
        out = lab.cpu().numpy().astype(np.int64)
        del Xt, Ct
        torch.cuda.empty_cache()
        return out
    except ImportError:
        for it in range(iters):
            lab = np.concatenate([(X[s:s + batch] @ cent.T - 0.5 * (cent * cent).sum(1)).argmax(1)
                                  for s in range(0, len(X), batch)])
            cnt = np.bincount(lab, minlength=k)
            new = np.zeros_like(cent)
            np.add.at(new, lab, X)
            keep = cnt > 0
            cent[keep] = new[keep] / cnt[keep, None]
            log(f"k-means {it + 1}/{iters} (numpy)")
        return np.concatenate([(X[s:s + batch] @ cent.T - 0.5 * (cent * cent).sum(1)).argmax(1)
                               for s in range(0, len(X), batch)]).astype(np.int64)


# ------------------------------------------------------------------ 그룹 안 정렬 (W12 layout3.py chain 그대로)
def chain(A: sp.csr_matrix, parts: np.ndarray) -> np.ndarray:
    M = A.shape[0]
    ip, ix, dt = A.indptr, A.indices, A.data
    row = np.repeat(np.arange(M), np.diff(ip))
    same = parts[row] == parts[ix]
    deg = np.bincount(row[same], weights=dt[same], minlength=M)
    ipl, ixl, dtl, sml = ip.tolist(), ix.tolist(), dt.tolist(), same.tolist()
    placed = [False] * M
    seq = []
    for u in np.lexsort((-deg, parts)).tolist():
        while u >= 0 and not placed[u]:
            placed[u] = True
            seq.append(u)
            best, bw = -1, 0
            for j in range(ipl[u], ipl[u + 1]):
                if sml[j] and dtl[j] > bw and not placed[ixl[j]]:
                    bw = dtl[j]
                    best = ixl[j]
            u = best
    return np.array(seq, dtype=np.int64)


def partition(A: sp.csr_matrix, nparts: int, allow_fallback: bool) -> tuple[np.ndarray, str]:
    try:
        import pymetis
    except ImportError:
        if not allow_fallback:
            raise SystemExit("pymetis가 없음. 서버 venv에서 실행하세요 (로컬 시험만 --allow-fallback).")
        log("[시험용] pymetis 없음 → 연결 요소 + 크기 자르기로 대신 분할 (결과를 실험에 쓰지 말 것)")
        from scipy.sparse.csgraph import connected_components
        _, comp = connected_components(A, directed=False)
        order = np.argsort(comp, kind="stable")
        parts = np.empty(A.shape[0], np.int64)
        parts[order] = np.arange(A.shape[0]) // max(1, A.shape[0] // nparts)
        return parts, "fallback(test only)"
    _, parts = pymetis.part_graph(nparts, xadj=A.indptr.tolist(), adjncy=A.indices.tolist(),
                                  eweights=A.data.astype(int).tolist())
    return np.asarray(parts, np.int64), f"pymetis {getattr(pymetis, '__version__', '?')}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/workspace/jihyeon/c1_w14/log")
    ap.add_argument("--group", type=int, default=64, help="그룹당 chunk 수 (W12 P64와 같음)")
    ap.add_argument("--topk", type=int, default=10, help="로그 간선에 쓰는 top-k (W12 P64와 같음)")
    ap.add_argument("--n-log", type=int, default=None, help="로그 질문 수 (기본 전체). 시험용으로 줄일 때")
    ap.add_argument("--kmeans-iters", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=512, help="GPU top-k 배치 (512 → 점수 행렬 약 2GB)")
    ap.add_argument("--force", action="store_true", help="출력 폴더에 이미 파일이 있어도 덮어씀")
    ap.add_argument("--allow-fallback", action="store_true", help="[로컬 시험 전용] pymetis 없으면 대체 분할")
    # 로컬 시험용 경로 덮어쓰기 (서버에서는 config.yaml 값을 씀)
    ap.add_argument("--chunk-vecs"); ap.add_argument("--q-log"); ap.add_argument("--doc-bin")
    ap.add_argument("--doc-off"); ap.add_argument("--len"); ap.add_argument("--c2x")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    if not str(out).startswith(SAFE_ROOT) and not a.allow_fallback:
        raise SystemExit(f"출력은 {SAFE_ROOT} 아래만 허용: {out}")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "log.bin").exists() and not a.force:
        raise SystemExit(f"{out}/log.bin이 이미 있음. 덮어쓰려면 --force")

    cfg, _ = load_config(ROOT / "config.yaml", [])
    ds = cfg["dataset"]
    n = int(ds["chunks"])
    p_vec = a.chunk_vecs or ds["files"]["chunk_vecs"]["path"]
    p_q = a.q_log or cfg["query_sets"]["c2x_test"]["vectors"]
    p_bin = a.doc_bin or ds["file_store"]["doc"]["data"]
    p_off = a.doc_off or ds["file_store"]["doc"]["offset"]
    p_len = a.len or ds["file_store"]["length"]
    p_c2x = a.c2x or cfg["query_sets"]["c2x_test"]["queries"]

    # ---- 입력
    C = np.load(p_vec, mmap_mode="r")
    if a.chunk_vecs:
        n = len(C)
    if C.shape[0] != n:
        raise SystemExit(f"chunk_vecs 행 수 {C.shape[0]} != {n}")
    C = np.ascontiguousarray(C, dtype=np.float32)
    Qall = np.load(p_q, mmap_mode="r")
    n_log = len(Qall) if a.n_log is None else min(a.n_log, len(Qall))
    Q = np.ascontiguousarray(Qall[:n_log], dtype=np.float32)
    doc_off = np.load(p_off).astype(np.int64)[:n]
    ln = np.load(p_len).astype(np.int64)[:n]
    src = np.memmap(p_bin, dtype=np.uint8, mode="r")
    log(f"chunk {n:,}, 로그 질문 {n_log:,}/{len(Qall):,}, 그룹 {a.group}, top-{a.topk}")

    c2x_rows = [int(json.loads(l)["train_row"]) for l in open(p_c2x, encoding="utf-8")]
    c2x_in_log = int(sum(r < n_log for r in c2x_rows))
    log(f"c2x_test {len(c2x_rows):,}개 중 로그 안: {c2x_in_log:,}")

    # ---- 1) 로그 질문별 top-k
    top = topk_ip(Q, C, a.topk, a.batch)
    np.save(out / "log_top10.npy", top)
    log(f"top-{a.topk} 완료 {top.shape}")

    # ---- 2) 공동 검색 그래프 (같은 질문 top-k 안의 쌍마다 +1)
    nodes, inv = np.unique(top, return_inverse=True)
    inv = inv.reshape(top.shape).astype(np.int64)
    M = len(nodes)
    iu = np.triu_indices(a.topk, 1)
    A = None
    for s in range(0, len(inv), 20000):
        blk = inv[s:s + 20000]
        r, c = blk[:, iu[0]].ravel(), blk[:, iu[1]].ravel()
        Cm = sp.coo_matrix((np.ones(len(r), np.int64), (r, c)), shape=(M, M)).tocsr()
        A = Cm if A is None else A + Cm
    A = (A + A.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    A.sort_indices()
    nparts = max(1, -(-M // a.group))
    log(f"그래프: 로그에 나온 chunk {M:,}개({M / n:.1%}), 간선 {A.nnz // 2:,}, 그룹 {nparts:,}")

    # ---- 3) METIS 분할 + 그룹 안 정렬
    parts, part_impl = partition(A, nparts, a.allow_fallback)
    seq = chain(A, parts)
    if len(seq) != M:
        raise SystemExit(f"chain 결과 {len(seq)} != {M}")
    hot_order = nodes[seq]
    log(f"분할·정렬 완료 ({part_impl})")

    # ---- 4) 로그에 없는 chunk: k-means
    hot = np.zeros(n, bool)
    hot[nodes] = True
    cold = np.flatnonzero(~hot)
    k_cold = max(1, -(-len(cold) // a.group))
    if len(cold):
        lab = kmeans_labels(C[cold], min(k_cold, len(cold)), a.kmeans_iters, a.seed)
        cold_order = cold[np.lexsort((cold, lab))]
    else:
        cold_order = cold
    log(f"로그 밖 chunk {len(cold):,}개 → k-means {k_cold:,}군집")

    # ---- 5) 순서 확정 + 파일 저장소 쓰기
    order = np.concatenate([hot_order, cold_order]).astype(np.int64)
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise SystemExit("order가 0..n-1 순열이 아님")
    pk = np.empty(n, np.int64)
    pk[order] = np.arange(n, dtype=np.int64)
    off = np.empty(n, np.int64)
    pos = 0
    with open(out / "log.bin", "wb", buffering=1 << 24) as fo:
        for cid in order.tolist():
            s, l = int(doc_off[cid]), int(ln[cid])
            off[cid] = pos
            fo.write(src[s:s + l].tobytes())
            pos += l
        pad = (-pos) % BLOCK
        fo.write(b"\0" * pad)
    np.save(out / "order_log.npy", order)
    np.save(out / "pk_log.npy", pk)
    np.save(out / "log_off.npy", off)
    log(f"log.bin {(pos + pad) / 2**20:.1f} MB 씀")

    # ---- 검증: 무작위 2,000개 본문이 doc.bin과 같은지, 같은 문서 이웃이 붙어 있는 비율
    rng = np.random.default_rng(1)
    chk = rng.choice(n, size=min(2000, n), replace=False)
    dst = np.memmap(out / "log.bin", dtype=np.uint8, mode="r")
    bad = int(sum(not np.array_equal(src[doc_off[c]:doc_off[c] + ln[c]], dst[off[c]:off[c] + ln[c]]) for c in chk))
    blk_of = off // BLOCK
    same_blk = float(np.mean(blk_of[1:] == blk_of[:-1])) if n > 1 else 0.0  # chunk_id 이웃(같은 문서 다음 조각)이 같은 4KB 블록인 비율
    meta = {
        "built_at_kst": datetime.now(KST).isoformat(timespec="seconds"),
        "method": "ConStore 방식 P64 (W12 layout3.py와 같은 절차): 로그 top-k 공동 검색 그래프 → METIS → 그룹 안 chain 정렬, "
                  "로그 밖 chunk는 임베딩 k-means 후 (군집, chunk_id) 순",
        "inputs": {"chunk_vecs": p_vec, "q_log": p_q, "doc_bin": p_bin, "doc_off": p_off, "len": p_len, "c2x_test": p_c2x},
        "params": {"group": a.group, "topk": a.topk, "n_log": n_log, "kmeans_iters": a.kmeans_iters, "seed": a.seed,
                   "search": "chunk_vecs 전수 내적 top-k (GPU). nq_seq HNSW(ef64) 결과와 다를 수 있음"},
        "stats": {"n_chunks": n, "hot_chunks": int(M), "hot_ratio": round(M / n, 4), "edges": int(A.nnz // 2),
                  "metis_parts": int(nparts), "partition_impl": part_impl, "cold_chunks": int(len(cold)),
                  "cold_kmeans_k": int(k_cold), "c2x_test_in_log": c2x_in_log, "c2x_test_total": len(c2x_rows),
                  "log_bin_bytes": int(pos + pad),
                  "neighbor_same_block_ratio": round(same_blk, 4)},
        "verify": {"text_sample": len(chk), "text_mismatch": bad},
        "elapsed_s": round(time.time() - T0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"검증: 본문 불일치 {bad}/{len(chk)}, 같은 문서 다음 조각이 같은 블록 {same_blk:.1%}")
    log(f"완료 → {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
