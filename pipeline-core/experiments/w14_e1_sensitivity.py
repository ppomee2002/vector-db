"""w14_e1 결과 확인 후 추가한 민감도 분석 (PLAN_w14_e1.md 마지막 절). 원래 판정·k*·b*는 바꾸지 않는다.

    /workspace/jaeeun/venv/bin/python experiments/w14_e1_sensitivity.py --run runs/w14_e1.yaml \
        --out results/w14_e1_20261128_142248
결과: <out>/sensitivity/
  grid_refine.csv            : A1 b=7,8,9,10,11 vs BC1 (calibration/test), 비열등 판정, 절감률
  corpus_coverage.csv        : 질의별 정답 문자열의 corpus(문서 전체 본문) 존재 여부
  corpus_subset_verdict.json : 부분집합 k*·b*, ①②
  c1_then_c2.csv             : C1 적용 후 C2 추가 효과 (파일 배치 기준 블록·요청)
  sensitivity.json           : 요약
Milvus는 쓰지 않는다 (hits.jsonl 재사용).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import w14_e1_quality_cost as E  # noqa: E402
from modules.config_loader import load_config  # noqa: E402
from modules.evaluate import answer_hit, norm_answers, read_chunks_jsonl, toks  # noqa: E402

B_FINE = [7, 8, 9, 10, 11]
G = {}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _hit_fine(q):
    s, tx, A, doc = G["S"][q], G["tx"], G["ans"][q], G["doc"]
    return q, {b: float(answer_hit(set(s["top"][: E.CTX + b]), tx, doc, A)) for b in B_FINE}


def _toks_batch(lines):
    return [toks(json.loads(l)["text"]) for l in lines]


def _covered(q):
    A = norm_answers(G["ans"][q])
    big = G["big"]
    return q, int(any(a in big for a in A))


def blocks_stats(ids, off, nb):
    bl = E.blocks_of(ids, off, nb)
    return len(bl), E.n_runs(bl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg, _ = load_config(a.run)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    so = out / "sensitivity"
    so.mkdir(exist_ok=True)
    meta, qd, hits, split = E.load_common(cfg, out)
    S = E.build_sets(meta, cfg, qd, hits)
    qs = np.array(qd.q_idx)
    cal, te = qs < E.N_CAL, qs >= E.N_CAL
    rng = np.random.default_rng(E.BOOT_SEED)
    mc = json.load(open(out / "matched_configs.json"))

    # 기존 질의별 결과 (per_query_quality.csv): cond 키 → q → (n, tok, bytes, hit)
    P = {}
    for r in csv.DictReader(open(out / "per_query_quality.csv")):
        key = r["cond"] + (f"_{r['b']}" if r["b"] != "" else "")
        P.setdefault(key, {})[int(r["q_idx"])] = (float(r["n_chunks"]), float(r["tokens"]), float(r["bytes"]), float(r["hit"]))
    col = lambda key, j: np.array([P[key][q][j] for q in qd.q_idx])  # noqa: E731

    # ---------- 1. 격자 세분화 ----------
    need = set()
    for s in S.values():
        need |= set(s["top"][: E.CTX + max(B_FINE)])
    tx = read_chunks_jsonl(cfg["dataset"]["files"]["chunks"]["path"], need)
    G.update(S=S, tx=tx, ans=qd.answers, doc=np.asarray(meta.doc_idx))
    with Pool(48) as pool:
        HF = dict(pool.imap_unordered(_hit_fine, qd.q_idx, chunksize=50))
    ntok = np.load(E.TOKENS)
    nbytes = np.asarray(meta.nbytes, np.int64)
    n = len(nbytes)
    off_doc = np.concatenate([[0], np.cumsum(nbytes)[:-1]])
    pk = np.load(cfg["milvus"]["c1_compare"]["rand"]["pk_map"]).astype(np.int64)
    off_rand = np.empty(n, np.int64); off_rand[pk] = np.concatenate([[0], np.cumsum(nbytes[pk])[:-1]])
    lay = {"doc": off_doc, "rand": off_rand}
    # 일치 확인: b=8,10은 기존 결과와 같아야 함
    chk_same = {b: int(sum(HF[q][b] != P[f"A1_{b}"][q][3] for q in qd.q_idx)) for b in (8, 10)}
    hitA3 = col("A3", 3)
    tokA3, nA3, byA3 = col("A3", 1), col("A3", 0), col("A3", 2)
    blkA3 = {L: np.array([blocks_stats(S[q]["t10"] + S[q]["bc1"], lay[L], nbytes) for q in qd.q_idx]) for L in lay}
    rows = []
    for b in B_FINE:
        h = np.array([HF[q][b] for q in qd.q_idx])
        tok = np.array([int(ntok[S[q]["top"][: E.CTX + b]].sum()) for q in qd.q_idx])
        by = np.array([int(nbytes[S[q]["top"][: E.CTX + b]].sum()) for q in qd.q_idx])
        blk = {L: np.array([blocks_stats(S[q]["top"][: E.CTX + b], lay[L], nbytes) for q in qd.q_idx]) for L in lay}
        for sp, m in (("calibration", cal), ("test", te)):
            mu, lo, hi = E.boot(hitA3[m] - h[m], rng)
            r = {"split": sp, "b": b, "A1_chunks": E.CTX + b, "n": int(m.sum()), "A1_hit": h[m].mean(), "BC1_hit": hitA3[m].mean(),
                 "BC1_minus_A1_pp": mu * 100, "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100,
                 "noninferior": bool(lo * 100 > -1), "BC1_ge_A1_point": bool(hitA3[m].mean() >= h[m].mean()),
                 "save_chunks": 1 - nA3[m].mean() / (E.CTX + b), "save_tokens": 1 - tokA3[m].mean() / tok[m].mean(),
                 "save_bytes": 1 - byA3[m].mean() / by[m].mean()}
            for L in lay:
                r[f"save_blocks_{L}"] = 1 - blkA3[L][m, 0].mean() / blk[L][m, 0].mean()
                r[f"save_requests_{L}"] = 1 - blkA3[L][m, 1].mean() / blk[L][m, 1].mean()
            r["save_blocks_docBC1_vs_randA1"] = 1 - blkA3["doc"][m, 0].mean() / blk["rand"][m, 0].mean()
            r["save_requests_docBC1_vs_randA1"] = 1 - blkA3["doc"][m, 1].mean() / blk["rand"][m, 1].mean()
            rows.append(r)
    with open(so / "grid_refine.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    log("grid done", chk_same)
    del tx

    # ---------- 2. corpus 범위 ----------
    path = cfg["dataset"]["files"]["chunks"]["path"]
    lines = open(path, encoding="utf-8").read().splitlines()
    assert len(lines) == n
    step = 20000
    with Pool(48) as pool:
        T = [t for part in pool.imap(_toks_batch, [lines[i:i + step] for i in range(0, n, step)]) for t in part]
    del lines
    doc = np.asarray(meta.doc_idx)
    cuts = np.flatnonzero(np.diff(doc)) + 1
    starts = np.concatenate([[0], cuts]); ends = np.concatenate([cuts, [n]])
    big = "\n".join(" " + " ".join(T[s:e]) + " " for s, e in zip(starts, ends))   # 문서 경계 = "\n" (정답 " x "가 넘어가지 않음)
    del T
    G.clear(); G.update(big=big, ans=qd.answers)
    with Pool(48) as pool:
        COV = dict(pool.imap_unordered(_covered, qd.q_idx, chunksize=20))
    del big; G.clear()
    cov = np.array([COV[q] for q in qd.q_idx], bool)
    with open(so / "corpus_coverage.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["q_idx", "split", "answer_in_corpus"])
        for q in qd.q_idx:
            w.writerow([q, split[q], COV[q]])
    # 정합성: 기존 A4 hit=1이면 반드시 corpus 안
    viol = int(sum(1 for q in qd.q_idx if P["A4"][q][3] > 0 and not COV[q]))
    cs = {f"A1_{b}": col(f"A1_{b}", 3) for b in E.B_A1}
    cs.update({f"A2_{b}": col(f"A2_{b}", 3) for b in E.B_A2})
    for c in ("A0", "A3", "A4", "A5", "A6"):
        cs[c] = col(c, 3)
    mc_ = cal & cov
    a3 = cs["A3"][mc_].mean()
    k2 = next((b for b in E.B_A1 if cs[f"A1_{b}"][mc_].mean() >= a3), None)
    b2 = next((b for b in E.B_A2 if cs[f"A2_{b}"][mc_].mean() >= a3), None)
    mt = te & cov

    def pair(x, y, m):
        mu, lo, hi = E.boot(x[m] - y[m], rng)
        return [mu * 100, lo * 100, hi * 100]
    j1 = lambda t: "선택 규칙 효과 있음" if t[1] > 0 else ("반대 방향" if t[2] < 0 else "불명확(CI가 0 포함)")  # noqa: E731
    j2 = lambda t: "BC1 비열등" if t[1] > -1 else "비열등 아님"  # noqa: E731
    k_use = k2 if k2 is not None else max(E.B_A1)
    b_use = b2 if b2 is not None else max(E.B_A2)
    V = {"definition": "정답 문자열(별칭 포함, 정규화)이 어떤 문서 전체 본문(chunk 이어 붙임)에도 없는 질의 제외. 검색 결과 미사용",
         "excluded": {"calibration": {"n": int((cal & ~cov).sum()), "frac": float((cal & ~cov).sum() / cal.sum())},
                      "test": {"n": int((te & ~cov).sum()), "frac": float((te & ~cov).sum() / te.sum())},
                      "all": {"n": int((~cov).sum()), "frac": float((~cov).mean())}},
         "consistency_A4hit_but_not_in_corpus": viol,
         "n_cal_subset": int(mc_.sum()), "n_test_subset": int(mt.sum()),
         "A3_cal_subset_hit": float(a3), "k_star_subset": k2, "b_star_subset": b2,
         "A1_cal_subset_curve": {b: float(cs[f"A1_{b}"][mc_].mean()) for b in E.B_A1},
         "A2_cal_subset_curve": {b: float(cs[f"A2_{b}"][mc_].mean()) for b in E.B_A2},
         "test_subset_hit": {c: float(cs[c][mt].mean()) for c in ("A0", "A3", "A4", "A5", "A6", f"A1_{k_use}", f"A2_{b_use}", "A1_10", "A2_12")}}
    t1a, t1b = pair(cs["A3"], cs["A5"], mt), pair(cs["A3"], cs["A6"], mt)
    t2, t2o = pair(cs["A3"], cs[f"A1_{k_use}"], mt), pair(cs["A3"], cs["A1_10"], mt)
    t2b = pair(cs["A3"], cs[f"A2_{b_use}"], mt)
    V["verdict_test_subset"] = {
        "1_vs_A5": {"diff_ci_pp": t1a, "verdict": j1(t1a)},
        "1_vs_A6": {"diff_ci_pp": t1b, "verdict": j1(t1b)},
        "2_vs_A1_kstar_subset": {"k": k_use, "diff_ci_pp": t2, "verdict": j2(t2),
                                 "save_tokens": float(1 - col("A3", 1)[mt].mean() / col(f"A1_{k_use}", 1)[mt].mean()),
                                 "save_chunks": float(1 - col("A3", 0)[mt].mean() / col(f"A1_{k_use}", 0)[mt].mean())},
        "2_vs_A1_10_original_kstar": {"diff_ci_pp": t2o, "verdict": j2(t2o)},
        "2b_vs_A2_bstar_subset": {"b": b_use, "diff_ci_pp": t2b, "verdict": j2(t2b)}}
    # 같은 부분집합에 세분 격자도
    V["grid_refine_test_subset"] = {b: pair(cs["A3"], np.array([HF[q][b] for q in qd.q_idx]), mt) for b in B_FINE}
    (so / "corpus_subset_verdict.json").write_text(json.dumps(V, ensure_ascii=False, indent=1))
    log("corpus done", V["excluded"], k2, b2)

    # ---------- 3. C1 적용 후 C2 추가 효과 ----------
    io = {}
    for r in csv.DictReader(open(out / "io_offline_summary.csv")):
        if r["kind"] == "condition":
            io[(r["layout"], r["cond"])] = r
    names = [("A0", "A0 Top-10"), ("A5", "A5 ANN(BC1 개수)"), ("A1_kstar", f"A1(k*={mc['k_used_on_test']}) Top-{10 + mc['k_used_on_test']}"),
             ("A6", "A6 무작위 이웃(BC1 개수)"), ("A3", "BC1"), ("A4", "all 이웃")]
    hit_te = {c: (col(c, 3)[te].mean() if c != "A1_kstar" else col(f"A1_{mc['k_used_on_test']}", 3)[te].mean()) for c, _ in names}
    rows3 = []
    for L in ("doc", "rand"):
        for c, lab in names:
            r = io[(L, c)]
            rows3.append({"layout": L, "cond": c, "label": lab, "hit_test": hit_te[c], "chunks": float(r["chunks_mean"]),
                          "blocks": float(r["blocks_mean"]), "requests": float(r["requests_mean"]),
                          "extra_blocks_vs_top10": float(r["extra_blocks_mean"])})
    red = {}
    for x in ("A1_kstar", "A5", "A6", "A0"):
        for m in ("blocks", "requests"):
            v = float(io[("doc", "A3")][f"{m}_mean"]); u = float(io[("doc", x)][f"{m}_mean"])
            red[f"doc {x} -> doc BC1 {m}"] = {"from": u, "to": v, "diff": v - u, "reduction": 1 - v / u}
    with open(so / "c1_then_c2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows3[0].keys()))
        w.writeheader()
        for r in rows3:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    summ = {"grid_refine_check_same_as_original": chk_same, "corpus": V, "c1_then_c2_reductions": red,
            "note": "블록·요청은 파일 배치 기준 계산 (Milvus 실측 아님). 원래 판정·k*·b* 변경 없음"}
    (so / "sensitivity.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    log("all done")


if __name__ == "__main__":
    main()
