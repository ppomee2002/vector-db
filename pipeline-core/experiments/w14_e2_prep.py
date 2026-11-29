"""PLAN_w14_e2 3장·2장: 측정·예열 질의, 조건별 chunk ID 집합(seed 0), 실험 1 대조, 예측값, 품질(보고용).

Milvus를 쓰지 않는다. 실험 1 산출물(hits.jsonl, per_query_quality.csv, io_offline_per_query.csv)과 실험 1 코드
(experiments/w14_e1_quality_cost.build_sets / cond_sets)를 그대로 쓴다. modules/*는 수정하지 않는다.

    PY=/workspace/jaeeun/venv/bin/python
    $PY experiments/w14_e2_prep.py --e1 results/w14_e1_20261128_142248 --out results/w14_e2_prep
산출물 (<out>/):
  measure_queries.csv, warm_queries.csv          측정 2,000개(뽑힌 순서) / 예열 500개
  sets_seed0.jsonl                               q_idx별 조건 A0~A6의 chunk_id 목록 (측정+예열 질의)
  e1_crosscheck.json                             실험 1과 같은지 (chunk 수, 블록 수)
  predicted_io.csv                               파일 배치 기준 블록·요청 (7,000 / 2,000, seed 0과 seed 평균)
  subset_quality.json                            2,000개 부분집합 BC1−A1(k*), BC1−A5, BC1−A6 (보고만)
  random_seed_quality.json                       A2(b*)·A6의 seed 0 품질 vs seed 20개 평균
  prep_meta.json                                 seed, md5
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import w14_e1_quality_cost as E1  # noqa: E402
from modules.chunk_meta import FileChunkMetaLoader  # noqa: E402
from modules.config_loader import load_config  # noqa: E402
from modules.evaluate import answer_hit, read_chunks_jsonl  # noqa: E402
from modules.queries import QueryLoader  # noqa: E402

SEED_MEASURE, SEED_WARM = 20261130, 20261131
N_MEASURE, N_WARM = 2000, 500
K_STAR, B_STAR = 10, 12
CONDS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
BLOCK = 4096


def seed0_sets(s):
    """조건 → chunk_id 집합 (무작위 조건은 seed 0)."""
    t10 = set(s["t10"])
    p0 = s["perms"][0]
    return {"A0": t10, "A1": set(s["top"][: 10 + K_STAR]), "A2": t10 | set(p0[:B_STAR]),
            "A3": t10 | set(s["bc1"]), "A4": t10 | set(s["all"]), "A5": set(s["top"][: 10 + s["k"]]),
            "A6": t10 | set(p0[: s["k"]])}


def blocks_req(ids, off, ln):
    bs = set()
    for c in ids:
        a = int(off[c])
        bs.update(range(a // BLOCK, (a + int(ln[c]) - 1) // BLOCK + 1))
    bl = sorted(bs)
    req = sum(1 for i, b in enumerate(bl) if i == 0 or b != bl[i - 1] + 1)
    return len(bl), req


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default=str(ROOT / "runs" / "w14_e1.yaml"))
    a = ap.parse_args(argv)
    e1, out = Path(a.e1), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, _ = load_config(a.run)
    meta = FileChunkMetaLoader(cfg, md5_mode="quick", cache_condition="warm").load(layouts=("seq", "doc", "rand"))
    qd = QueryLoader(cfg).load(cfg["run"]["query_set"])
    hits = {}
    for l in open(e1 / "hits.jsonl"):
        r = json.loads(l)
        hits[r["q_idx"]] = r["chunk_ids"]
    mc = json.loads((e1 / "matched_configs.json").read_text())
    assert mc["k_star"] == K_STAR and mc["b_star"] == B_STAR, mc

    # --- 질의 (결과와 무관, 고정 seed) ---
    test = np.array([q for q in qd.q_idx if q >= E1.N_CAL])
    assert len(test) == 7000
    measure = [int(x) for x in np.random.default_rng(SEED_MEASURE).choice(test, N_MEASURE, replace=False)]
    rest = np.array(sorted(set(test.tolist()) - set(measure)))
    warm = [int(x) for x in np.random.default_rng(SEED_WARM).choice(rest, N_WARM, replace=False)]
    assert not set(measure) & set(warm) and len(set(measure)) == N_MEASURE and len(set(warm)) == N_WARM
    for name, qs in (("measure_queries.csv", measure), ("warm_queries.csv", warm)):
        with open(out / name, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["order", "q_idx"]); w.writerows(enumerate(qs))

    # --- 조건 집합 (실험 1 코드) ---
    S = E1.build_sets(meta, cfg, qd, hits)
    sets0 = {q: seed0_sets(S[q]) for q in test.tolist()}
    with open(out / "sets_seed0.jsonl", "w") as f:
        for q in measure + warm:
            f.write(json.dumps({"q_idx": q, **{c: sorted(int(x) for x in sets0[q][c]) for c in CONDS}}) + "\n")

    # --- 실험 1 대조: chunk 수 ---
    pq = {}
    with open(e1 / "per_query_quality.csv") as f:
        for r in csv.DictReader(f):
            q = int(r["q_idx"])
            if q < E1.N_CAL:
                continue
            key = r["cond"] + (f"_{r['b']}" if r["b"] else "")
            pq[(q, key)] = (float(r["n_chunks"]), float(r["hit"]))
    mism = {c: 0 for c in CONDS}
    for q in test.tolist():
        cs = E1.cond_sets(S[q], K_STAR, B_STAR)
        ref = {"A0": "A0", "A1": f"A1_{K_STAR}", "A3": "A3", "A4": "A4", "A5": "A5"}
        for c, k in ref.items():
            if abs(len(sets0[q][c]) - pq[(q, k)][0]) > 1e-9:
                mism[c] += 1
        # A2·A6: seed 20개 평균 chunk 수가 실험 1과 같은지 (집합 생성 식이 같은지)
        if abs(np.mean([len(x) for x in cs["A2_bstar"]]) - pq[(q, f"A2_{B_STAR}")][0]) > 1e-3:
            mism["A2"] += 1
        if abs(np.mean([len(x) for x in cs["A6"]]) - pq[(q, "A6")][0]) > 1e-3:
            mism["A6"] += 1
        # seed 0이 실험 1 seed 0 순열과 같은지
        assert sets0[q]["A2"] == cs["A2_bstar"][0] and sets0[q]["A6"] == cs["A6"][0]

    # --- 실험 1 대조: 블록 수 (결정적 조건) + 예측값 ---
    off = {"doc": meta.offset["doc"], "rand": meta.offset["rand"]}
    ln = meta.length
    e1io = {}
    with open(e1 / "io_offline_per_query.csv") as f:
        for r in csv.DictReader(f):
            e1io[(int(r["q_idx"]), r["layout"], r["cond"])] = (float(r["blocks"]), float(r["requests"]))
    e1name = {"A0": "A0", "A1": "A1_kstar", "A3": "A3", "A4": "A4", "A5": "A5", "A2": "A2_bstar", "A6": "A6"}
    bmism = {f"{L}/{c}": 0 for L in off for c in ("A0", "A1", "A3", "A4", "A5")}
    rows = []
    per = {}
    for q in test.tolist():
        cs = E1.cond_sets(S[q], K_STAR, B_STAR)
        for L in off:
            for c in CONDS:
                b0, r0 = blocks_req(sets0[q][c], off[L], ln)
                if c in ("A2", "A6"):
                    sets20 = cs["A2_bstar"] if c == "A2" else cs["A6"]
                    br = [blocks_req(x, off[L], ln) for x in sets20]
                    bm, rm_ = float(np.mean([x[0] for x in br])), float(np.mean([x[1] for x in br]))
                else:
                    bm, rm_ = b0, r0
                    eb, er = e1io[(q, L, e1name[c])]
                    if eb != b0 or er != r0:
                        bmism[f"{L}/{c}"] += 1
                per[(q, L, c)] = (len(sets0[q][c]), b0, r0, bm, rm_)
    mset = set(measure)
    for subset, qs in (("test7000", test.tolist()), ("measure2000", measure)):
        for L in off:
            for c in CONDS:
                v = np.array([per[(q, L, c)] for q in qs])
                rows.append({"subset": subset, "layout": L, "cond": c, "n": len(qs), "chunks": v[:, 0].mean(),
                             "blocks_seed0": v[:, 1].mean(), "requests_seed0": v[:, 2].mean(),
                             "blocks_e1def": v[:, 3].mean(), "requests_e1def": v[:, 4].mean()})
    with open(out / "predicted_io.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    cross = {"chunk_count_mismatch_vs_e1": mism, "block_mismatch_vs_e1_deterministic": bmism,
             "seed0_equals_e1_seed0_permutation": True,
             "e1_io_note": "A2·A6 블록은 실험 1이 seed 20개 평균만 저장 → seed 20개 평균을 다시 계산해 predicted_io의 *_e1def에 둠",
             "n_test": len(test), "file_offsets": "dataset.file_store doc/rand offset (실험 1과 같은 배치)"}
    (out / "e1_crosscheck.json").write_text(json.dumps(cross, ensure_ascii=False, indent=1))

    # --- 품질: 2,000개 부분집합 (보고만, 실험 1과 같은 bootstrap) ---
    rng = np.random.default_rng(E1.BOOT_SEED)
    sq = {}
    for name, x, y in (("BC1-A1(k*)", "A3", f"A1_{K_STAR}"), ("BC1-A5", "A3", "A5"), ("BC1-A6", "A3", "A6")):
        for subset, qs in (("test7000", test.tolist()), ("measure2000", measure)):
            d = np.array([pq[(q, x)][1] - pq[(q, y)][1] for q in qs])
            mu, lo, hi = E1.boot(d, rng)
            sq[f"{subset}/{name}"] = {"diff_pp": mu * 100, "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100, "n": len(qs)}
    for subset, qs in (("test7000", test.tolist()), ("measure2000", measure)):
        for c, k in (("A0", "A0"), ("A1", f"A1_{K_STAR}"), ("A3", "A3"), ("A4", "A4"), ("A5", "A5"), ("A6_seedmean", "A6"),
                     ("A2_seedmean", f"A2_{B_STAR}")):
            sq[f"{subset}/hit/{c}"] = float(np.mean([pq[(q, k)][1] for q in qs]))
    sq["note"] = "품질 판정은 실험 1 7,000개(사전 등록). 2,000개는 대표성 확인용 보고만 (PLAN 3.2)"
    (out / "subset_quality.json").write_text(json.dumps(sq, ensure_ascii=False, indent=1))

    # --- 무작위 이웃 seed 0 품질 vs seed 20개 평균 ---
    need = set()
    for q in test.tolist():
        need |= set(S[q]["t10"]) | set(S[q]["all"])
    tx = read_chunks_jsonl(cfg["dataset"]["files"]["chunks"]["path"], need)
    doc = np.asarray(meta.doc_idx)
    rq = {}
    for c in ("A2", "A6"):
        h0 = {q: float(answer_hit(sets0[q][c], tx, doc, qd.answers[q])) for q in test.tolist()}
        k = f"A2_{B_STAR}" if c == "A2" else "A6"
        for subset, qs in (("test7000", test.tolist()), ("measure2000", measure)):
            rq[f"{subset}/{c}"] = {"seed0_hit": float(np.mean([h0[q] for q in qs])),
                                   "seed20_mean_hit": float(np.mean([pq[(q, k)][1] for q in qs])),
                                   "seed0_chunks": float(np.mean([len(sets0[q][c]) for q in qs]))}
    (out / "random_seed_quality.json").write_text(json.dumps(rq, ensure_ascii=False, indent=1))

    pm = {"seed_measure": SEED_MEASURE, "seed_warm": SEED_WARM, "n_measure": N_MEASURE, "n_warm": N_WARM,
          "k_star": K_STAR, "b_star": B_STAR, "e1_dir": str(e1), "random_seed_used": 0,
          "md5": {p.name: md5(p) for p in (out / "measure_queries.csv", out / "warm_queries.csv", out / "sets_seed0.jsonl")},
          "e1_md5": {n: md5(e1 / n) for n in ("hits.jsonl", "per_query_quality.csv", "io_offline_per_query.csv")}}
    (out / "prep_meta.json").write_text(json.dumps(pm, ensure_ascii=False, indent=1))
    print(json.dumps({"crosscheck": cross["chunk_count_mismatch_vs_e1"], "blocks": bmism, "seedq": rq,
                      "subset": {k: v for k, v in sq.items() if "/BC1" in k}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
