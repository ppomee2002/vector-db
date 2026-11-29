"""14주차 C2 실험 1 (품질-비용 비교) + 실험 3 사전 계산 (오프라인 블록 수). PLAN_w14_e1.md.

experiments/b1_c2_controls.py를 복사해 만든 실험 계층 스크립트 (modules/*, interfaces.py는 수정하지 않음).
단계(--stage):
  build   : w14_indep 질의 집합 생성 (data/w14_indep_queries.jsonl, <out>/query_manifest.csv)
  search  : check_busy.sh → RunLock → MilvusGuard(load → 검색 → release). hits 40개 + 표본 200개 search_topk 10 재검색
  eval    : 조건 A0~A6 구성, 정답 문자열 포함률, per_query_quality.csv / quality_summary.csv / matched_configs.json / 그래프
  offline : 파일 배치 기준 4KB 블록 수 (Milvus 아님) io_offline_*.csv, ladder.png

    PY=/workspace/jaeeun/venv/bin/python
    $PY experiments/w14_e1_quality_cost.py --run runs/w14_e1.yaml --stage build   --out results/w14_e1_<시각>
    $PY experiments/w14_e1_quality_cost.py --run runs/w14_e1.yaml --stage search  --out results/w14_e1_<시각>
    $PY experiments/w14_e1_quality_cost.py --run runs/w14_e1.yaml --stage eval    --out results/w14_e1_<시각>
    $PY experiments/w14_e1_quality_cost.py --run runs/w14_e1.yaml --stage offline --out results/w14_e1_<시각>
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules import registry  # noqa: E402
from modules.chunk_meta import FileChunkMetaLoader  # noqa: E402
from modules.config_loader import load_config  # noqa: E402
from modules.evaluate import answer_hit, norm_answers, read_chunks_jsonl  # noqa: E402
from modules.queries import QueryLoader  # noqa: E402
from modules.run_meta import KST, MilvusGuard, RunLock, now_kst  # noqa: E402
from modules.search_milvus import MilvusSearchAdapter  # noqa: E402
import modules.c2_bc1  # noqa: E402,F401  (registry 등록)

TOKENS = "/workspace/jaeeun/sel_fetch_c2x/results/chunk_tokens_gpt2.npy"
NQO = ("/workspace/jaeeun/hf/datasets/google-research-datasets___nq_open/nq_open/0.0.0/"
       "5dd9790a83002ad084ddeb7c420dc716852c6f28/nq_open-train.arrow")
TRAIN_META = "/workspace/jaeeun/sel_fetch/data/q_train_minilm_meta.jsonl"
NQ_TEST = "/workspace/junlim/data_nq/queries.jsonl"
C2X_TEST = "/workspace/jaeeun/sel_fetch_c2x/results/test_queries.jsonl"
CHECK_BUSY = "/workspace/junlim/check_busy.sh"
QFILE = ROOT / "data" / "w14_indep_queries.jsonl"
LOCK_FILE = ROOT / "locks" / "milvus_run.lock"

SEED_Q = 20261128
N_CAL, N_TEST = 1000, 7000
N_SEEDS = 20
N_BOOT = 10_000
BOOT_SEED = 12345
B_A1 = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 30]
B_A2 = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
BLOCK = 4096
SEARCH_TOPK, CTX, EF = 40, 10, 64


def norm_q(s):  # c2x_prep.py / gold_map.py와 같음
    return " ".join(re.findall(r"\w+", s.lower()))


def is_short(A):  # b1_c2_controls.is_short와 같음 (A = 정규화·공백 패딩된 정답)
    return any((len(a.split()) <= 2) or a.strip().replace(" ", "").isdigit() for a in A)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def wjson(p: Path, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def stage_build(cfg, out: Path):
    import pyarrow as pa
    with pa.memory_map(NQO) as src:
        try:
            t = pa.ipc.open_stream(src).read_all()
        except Exception:  # noqa: BLE001
            t = pa.ipc.open_file(src).read_all()
    nqo = t.to_pandas()
    amap = {}
    for q, a in zip(nqo.question, nqo.answer):
        a = [x for x in (list(a) if a is not None else []) if str(x).strip()]
        if a:
            amap.setdefault(norm_q(q), [str(x) for x in a])
    meta = [json.loads(l) for l in open(TRAIN_META, encoding="utf-8")]
    test_q = set()
    for i, l in enumerate(open(NQ_TEST, encoding="utf-8")):
        if i >= 3452:
            break
        r = json.loads(l)
        assert r["kind"] == "real"
        test_q.add(norm_q(r["text"]))
    c2x = [json.loads(l) for l in open(C2X_TEST, encoding="utf-8")]
    c2x_rows = {int(r["train_row"]) for r in c2x}
    c2x_q = {norm_q(r["text"]) for r in c2x}
    cnt = {"train_meta_rows": len(meta), "nq_open_train_questions": len(nqo), "c2x_test": len(c2x)}
    cand = []
    seen = set()
    n_noans = n_test = n_c2x = n_dup = 0
    for row, r in enumerate(meta):            # train_row 오름차순 → 중복은 가장 작은 train_row 유지
        nq = norm_q(r["text"])
        A = amap.get(nq)
        if not A or not norm_answers(A):
            n_noans += 1; continue
        if nq in test_q:
            n_test += 1; continue
        if row in c2x_rows or nq in c2x_q:
            n_c2x += 1; continue
        if nq in seen:
            n_dup += 1; continue
        seen.add(nq)
        cand.append((row, r["_id"], r["text"], A))
    cnt.update(excluded_no_answer=n_noans, excluded_nq_test_overlap=n_test, excluded_c2x_test=n_c2x,
               excluded_duplicate=n_dup, eligible=len(cand))
    perm = np.random.default_rng(SEED_Q).permutation(len(cand))[: N_CAL + N_TEST]
    QFILE.parent.mkdir(exist_ok=True)
    rows = []
    with open(QFILE, "w", encoding="utf-8") as f:
        for q, pi in enumerate(perm):
            row, tid, text, A = cand[int(pi)]
            split = "calibration" if q < N_CAL else "test"
            rows.append((q, split, row, SEED_Q))
            f.write(json.dumps({"q_idx": q, "split": split, "train_row": row, "train_id": tid, "text": text,
                                "ans": A}, ensure_ascii=False) + "\n")
    with open(out / "query_manifest.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["q_idx", "split", "train_row", "seed"]); w.writerows(rows)
    cnt["selected"] = len(rows)
    cnt["split"] = {"calibration": N_CAL, "test": N_TEST}
    cnt["seed"] = SEED_Q
    cnt["queries_file"] = {"path": str(QFILE), "md5": hashlib.md5(QFILE.read_bytes()).hexdigest()}
    cnt["filter_by_search"] = False
    cnt["note"] = ("c2x_test는 최종 2,000개만 제외 (c2x가 검사만 하고 버린 990개는 제외 대상 아님). "
                   "중복 = norm_q 기준, 가장 작은 train_row 유지")
    wjson(out / "query_build.json", cnt)
    log("build", cnt)


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
def check_busy(out: Path) -> bool:
    p = subprocess.run(["bash", CHECK_BUSY], cwd="/workspace/junlim", capture_output=True, text=True, timeout=120)
    (out / "check_busy.log").write_text(f"exit={p.returncode}\n{p.stdout}\n{p.stderr}")
    log(f"check_busy exit {p.returncode}: {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''}")
    return p.returncode == 0


async def do_search(cfg, meta, ql, qset, keys, sample):
    search = MilvusSearchAdapter(meta, cfg, queries=ql)
    hits, top10 = {}, {}
    t0 = time.perf_counter()
    try:
        for i, k in enumerate(keys):
            hs = await search.search(k, topk=SEARCH_TOPK, ef=EF)
            if len(hs) != SEARCH_TOPK:
                raise RuntimeError(f"q {k[1]}: hits {len(hs)} != {SEARCH_TOPK}")
            hits[k[1]] = [(h.chunk_id, h.score) for h in hs]
            if (i + 1) % 1000 == 0:
                log(f"  search {i + 1}/{len(keys)}")
        for q in sample:
            hs = await search.search((qset, q), topk=CTX, ef=EF)
            top10[q] = [h.chunk_id for h in hs]
    finally:
        await search.aclose()
    return hits, top10, time.perf_counter() - t0


def stage_search(cfg, out: Path):
    run = cfg["run"]
    rm = {"stage": "search", "start_kst": now_kst(), "settings": {"search_topk": SEARCH_TOPK, "ef": EF,
                                                                    "collection": "junlim/nq_seq", "rerank": None}}
    if not check_busy(out):
        rm["aborted"] = "check_busy.sh 결과가 조용함(0)이 아님"; wjson(out / "run_meta_search.json", rm)
        log("[abort] check_busy 조용함 아님 → 멈춤"); return 3
    meta = FileChunkMetaLoader(cfg, md5_mode="quick", cache_condition="warm").load(layouts=("seq",))
    ql = QueryLoader(cfg)
    qset = run["query_set"]
    qd = ql.load(qset)
    keys = [(qset, q) for q in qd.q_idx]
    sample = sorted(int(x) for x in np.random.default_rng(SEED_Q).choice(qd.q_idx, 200, replace=False))
    lock = RunLock(LOCK_FILE)
    try:
        lock.acquire({"run": "w14_e1_search", "out": str(out)})
    except BlockingIOError as e:
        rm["aborted"] = str(e); wjson(out / "run_meta_search.json", rm); log("[abort]", e); return 7
    rc = 0
    try:
        targets = ["junlim/nq_seq"]
        guard = MilvusGuard(cfg["milvus"]["uri"], run["metrics_url"], run["milvus_allowed_load"],
                            allow_preloaded=bool(run["allow_preloaded_targets"]))
        free, act = guard.preflight(targets, sample_s=float(run["preflight_sample_s"]))
        rm["preflight"] = {"ok": free, "reasons": act["busy_reasons"], "state": act["target_load_state"]}
        if not free:
            rm["milvus_ops"] = guard.log; rm["aborted"] = "Milvus 사용 중"; wjson(out / "run_meta_search.json", rm)
            log("[abort] preflight:", act["busy_reasons"]); return 3
        try:
            guard.load_needed()
            hits, top10, sec = asyncio.run(do_search(cfg, meta, ql, qset, keys, sample))
        except BaseException as e:  # noqa: BLE001
            rm["exception"] = f"{type(e).__name__}: {e}"; rc = 1; log("[error]", rm["exception"])
        finally:
            rel = guard.release_safe(sample_s=float(run["release_check_s"]))
            rm["release_report"] = rel; rm["milvus_ops"] = guard.log
            for r in rel:
                log(f"  release: {r['collection']} → {r['action']} ({r['reason']})")
                if r["action"] != "released" and r.get("manual_cmd"):
                    rc = rc or 6
    finally:
        lock.release()
    if rc and "exception" in rm:
        wjson(out / "run_meta_search.json", rm); return rc
    with open(out / "hits.jsonl", "w") as f:
        for q in qd.q_idx:
            f.write(json.dumps({"q_idx": q, "chunk_ids": [c for c, _ in hits[q]],
                                "scores": [round(s, 6) for _, s in hits[q]]}) + "\n")
    chk = {"n": len(sample), "sample_seed": SEED_Q,
           "n_same_order": sum(top10[q] == [c for c, _ in hits[q][:CTX]] for q in sample),
           "n_same_set": sum(set(top10[q]) == {c for c, _ in hits[q][:CTX]} for q in sample),
           "set_overlap_mean": float(np.mean([len(set(top10[q]) & {c for c, _ in hits[q][:CTX]}) / CTX for q in sample])),
           "mismatch_q_idx": [q for q in sample if top10[q] != [c for c, _ in hits[q][:CTX]]],
           "note": "search_topk 10 (ef 64) 재검색 vs search_topk 40의 상위 10개"}
    wjson(out / "top10_consistency.json", chk)
    rm.update(search_sec=round(sec, 1), n_queries=len(keys), top10_consistency=chk, end_kst=now_kst(), rc=rc)
    wjson(out / "run_meta_search.json", rm)
    log("search done", {k: chk[k] for k in ("n", "n_same_order", "n_same_set")}, f"{sec:.0f}s rc={rc}")
    return rc


# ---------------------------------------------------------------------------
# 조건 구성 (eval·offline 공통)
# ---------------------------------------------------------------------------
def build_sets(meta, cfg, qd, hits):
    c2 = registry.build("c2", "bc1_v1", meta, cfg)
    S = {}
    for q in qd.q_idx:
        top = hits[q]
        t10 = top[:CTX]
        bc1 = c2.select_neighbors(t10, policy="BC1")
        allv = c2.select_neighbors(t10, policy="all")
        assert set(bc1) <= set(allv)
        k = len(bc1)
        perms = []
        for s in range(N_SEEDS):
            p = list(allv)
            random.Random(s * 1_000_003 + q).shuffle(p)
            perms.append(p)
        S[q] = {"top": top, "t10": t10, "bc1": bc1, "all": allv, "k": k, "perms": perms}
    return S


def cond_sets(s, k_star=None, b_star=None):
    """조건 이름 → list of sets (무작위 조건은 seed 20개)."""
    t10 = set(s["t10"])
    out = {"A0": [t10], "A3": [t10 | set(s["bc1"])], "A4": [t10 | set(s["all"])],
           "A5": [set(s["top"][: CTX + s["k"]])], "A6": [t10 | set(p[: s["k"]]) for p in s["perms"]]}
    for b in B_A1:
        out[f"A1_{b}"] = [set(s["top"][: CTX + b])]
    for b in B_A2:
        out[f"A2_{b}"] = [t10 | set(p[:b]) for p in s["perms"]]
    if k_star is not None:
        out["A1_kstar"] = [set(s["top"][: CTX + k_star])]
    if b_star is not None:
        out["A2_bstar"] = [t10 | set(p[:b_star]) for p in s["perms"]]
    return out


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------
G = {}


def _eval_q(q):
    s, tx, A, doc, ntok = G["S"][q], G["tx"], G["ans"][q], G["doc"], G["ntok"]
    res = []
    for c, sets in cond_sets(s).items():
        hs = [float(answer_hit(x, tx, doc, A)) for x in sets]
        res.append((c, float(np.mean([len(x) for x in sets])),
                    float(np.mean([int(ntok[sorted(x)].sum()) for x in sets])),
                    float(np.mean([sum(G["nb"][c_] for c_ in x) for x in sets])),
                    float(np.mean(hs))))
    return q, res


def boot(diff, rng):
    n = len(diff)
    m = np.empty(N_BOOT)
    for i in range(0, N_BOOT, 1000):
        idx = rng.integers(0, n, size=(1000, n))
        m[i:i + 1000] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def load_common(cfg, out):
    meta = FileChunkMetaLoader(cfg, md5_mode="quick", cache_condition="warm").load(layouts=("seq",))
    ql = QueryLoader(cfg)
    qd = ql.load(cfg["run"]["query_set"])
    hits = {}
    for l in open(out / "hits.jsonl"):
        r = json.loads(l)
        hits[r["q_idx"]] = r["chunk_ids"]
    assert set(hits) == set(qd.q_idx)
    split = {q: ("calibration" if q < N_CAL else "test") for q in qd.q_idx}
    return meta, qd, hits, split


def stage_eval(cfg, out: Path):
    meta, qd, hits, split = load_common(cfg, out)
    S = build_sets(meta, cfg, qd, hits)
    need = set()
    for s in S.values():
        need |= set(s["top"]) | set(s["all"])
    log(f"read {len(need)} chunks from chunks.jsonl")
    tx = read_chunks_jsonl(cfg["dataset"]["files"]["chunks"]["path"], need)
    nb = {c: len(t.encode("utf-8")) for c, t in tx.items()}
    nb_mismatch = sum(int(meta.nbytes[c]) != v for c, v in nb.items())
    ntok = np.load(TOKENS)
    assert len(ntok) == meta.n_chunks
    G.update(S=S, tx=tx, ans=qd.answers, doc=np.asarray(meta.doc_idx), ntok=ntok, nb=nb)
    log("evaluating")
    with Pool(48) as pool:
        R = dict(pool.imap_unordered(_eval_q, qd.q_idx, chunksize=20))
    short = {q: int(is_short(norm_answers(qd.answers[q]))) for q in qd.q_idx}
    # per_query_quality.csv
    with open(out / "per_query_quality.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["q_idx", "split", "short", "k_bc1", "n_cand_all", "cond", "b", "n_chunks", "tokens", "bytes", "hit"])
        for q in qd.q_idx:
            for c, n, t, by, h in R[q]:
                b = c.split("_")[1] if c.startswith(("A1_", "A2_")) else ""
                w.writerow([q, split[q], short[q], S[q]["k"], len(S[q]["all"]), c.split("_")[0] if b != "" else c, b,
                            f"{n:.4f}", f"{t:.2f}", f"{by:.2f}", f"{h:.4f}"])
    conds = [c for c, *_ in R[qd.q_idx[0]]]
    arr = {}
    for j, c in enumerate(conds):
        arr[c] = np.array([R[q][j][1:] for q in qd.q_idx])   # cols: n, tok, bytes, hit
        assert all(R[q][j][0] == c for q in qd.q_idx)
    qs = np.array(qd.q_idx)
    is_cal = qs < N_CAL
    sh = np.array([short[q] for q in qd.q_idx], bool)
    # k*, b* (calibration 전체)
    cal = {c: float(arr[c][is_cal, 3].mean()) for c in conds}
    a3 = cal["A3"]
    k_star = next((b for b in B_A1 if cal[f"A1_{b}"] >= a3), None)
    b_star = next((b for b in B_A2 if cal[f"A2_{b}"] >= a3), None)
    matched = {"rule": "calibration 전체에서 평균 hit ≥ A3(BC1) 평균 hit이 되는 최소 b (PLAN 4장, 결과 보기 전 고정)",
               "A3_cal_hit": a3, "k_star": k_star, "b_star": b_star,
               "A1_cal_curve": {b: cal[f"A1_{b}"] for b in B_A1}, "A2_cal_curve": {b: cal[f"A2_{b}"] for b in B_A2},
               "A1_cal_chunks": {b: float(arr[f"A1_{b}"][is_cal, 0].mean()) for b in B_A1},
               "A2_cal_chunks": {b: float(arr[f"A2_{b}"][is_cal, 0].mean()) for b in B_A2},
               "n_calibration": int(is_cal.sum()),
               "k_star_reached": k_star is not None, "b_star_reached": b_star is not None}
    k_use = k_star if k_star is not None else max(B_A1)
    b_use = b_star if b_star is not None else max(B_A2)
    matched["k_used_on_test"], matched["b_used_on_test"] = k_use, b_use
    wjson(out / "matched_configs.json", matched)
    log("k*", k_star, "b*", b_star, "A3 cal", a3)
    arr["A1_kstar"], arr["A2_bstar"] = arr[f"A1_{k_use}"], arr[f"A2_{b_use}"]
    # quality_summary.csv
    rng = np.random.default_rng(BOOT_SEED)
    pairs = [("A3", "A5"), ("A3", "A6"), ("A3", "A1_kstar"), ("A3", "A2_bstar"), ("A3", "A0"), ("A4", "A3"),
             ("A5", "A0"), ("A6", "A0"), ("A6", "A5")]
    rows, verdict = [], {}
    for sp, msk_sp in (("calibration", is_cal), ("test", ~is_cal)):
        for sub, msk_sub in (("all", np.ones_like(sh)), ("no_short", ~sh)):
            m = msk_sp & msk_sub
            for c in conds + ["A1_kstar", "A2_bstar"]:
                a = arr[c][m]
                rows.append({"split": sp, "subset": sub, "n": int(m.sum()), "kind": "condition", "name": c,
                             "hit_rate": a[:, 3].mean(), "chunks_mean": a[:, 0].mean(), "tokens_mean": a[:, 1].mean(),
                             "bytes_mean": a[:, 2].mean(), "diff_pp": "", "ci_lo_pp": "", "ci_hi_pp": ""})
            for x, y in pairs:
                d = arr[x][m, 3] - arr[y][m, 3]
                mu, lo, hi = boot(d, rng)
                rows.append({"split": sp, "subset": sub, "n": int(m.sum()), "kind": "paired", "name": f"{x}-{y}",
                             "hit_rate": "", "chunks_mean": "", "tokens_mean": "", "bytes_mean": "",
                             "diff_pp": mu * 100, "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100})
                verdict[(sp, sub, f"{x}-{y}")] = (mu * 100, lo * 100, hi * 100)
    with open(out / "quality_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    def judge1(t):
        return "선택 규칙 효과 있음" if t[1] > 0 else ("반대 방향" if t[2] < 0 else "불명확(CI가 0 포함)")
    te = ~is_cal
    sav = lambda col, x, y: 1 - arr[x][te, col].mean() / arr[y][te, col].mean()  # noqa: E731
    J = {}
    for sub in ("all", "no_short"):
        J[sub] = {"1_vs_A5": {"diff_ci_pp": verdict[("test", sub, "A3-A5")], "verdict": judge1(verdict[("test", sub, "A3-A5")])},
                  "1_vs_A6": {"diff_ci_pp": verdict[("test", sub, "A3-A6")], "verdict": judge1(verdict[("test", sub, "A3-A6")])},
                  "2_vs_A1kstar": {"diff_ci_pp": verdict[("test", sub, "A3-A1_kstar")],
                                   "verdict": "BC1 비열등" if verdict[("test", sub, "A3-A1_kstar")][1] > -1 else "비열등 아님"},
                  "2b_vs_A2bstar": {"diff_ci_pp": verdict[("test", sub, "A3-A2_bstar")],
                                    "verdict": "BC1 비열등" if verdict[("test", sub, "A3-A2_bstar")][1] > -1 else "비열등 아님"}}
    J["savings_test_all"] = {"chunks_vs_A1kstar": sav(0, "A3", "A1_kstar"), "tokens_vs_A1kstar": sav(1, "A3", "A1_kstar"),
                             "bytes_vs_A1kstar": sav(2, "A3", "A1_kstar"),
                             "chunks_vs_A2bstar": sav(0, "A3", "A2_bstar"), "tokens_vs_A2bstar": sav(1, "A3", "A2_bstar")}
    J["k_star"], J["b_star"], J["note"] = k_star, b_star, "주 판정 = test·all. no_short는 민감도(판정에 쓰지 않음)"
    wjson(out / "verdict.json", J)
    wjson(out / "eval_meta.json", {"n_chunks_read": len(tx), "nbytes_vs_utf8_mismatch": int(nb_mismatch),
                                   "tokens_file": TOKENS, "n_short_test": int((sh & te).sum()),
                                   "k_bc1_mean_test": float(np.mean([S[q]["k"] for q in qd.q_idx if q >= N_CAL])),
                                   "n_cand_all_mean_test": float(np.mean([len(S[q]["all"]) for q in qd.q_idx if q >= N_CAL])),
                                   "frac_cand_lt_20_test": float(np.mean([len(S[q]["all"]) < 20 for q in qd.q_idx if q >= N_CAL])),
                                   "end_kst": now_kst()})
    plots(out, arr, te, B_A1, B_A2, k_use, b_use)
    log("eval done", json.dumps(J, ensure_ascii=False, default=str)[:1500])


def plots(out, arr, te, B1, B2, k_use, b_use):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for col, xl, fn in ((0, "mean chunks in context", "answer_hit_vs_chunks.png"),
                        (1, "mean GPT-2 tokens in context", "answer_hit_vs_tokens.png")):
        fig, ax = plt.subplots(figsize=(7, 4.6))
        x1 = [arr[f"A1_{b}"][te, col].mean() for b in B1]; y1 = [arr[f"A1_{b}"][te, 3].mean() * 100 for b in B1]
        x2 = [arr[f"A2_{b}"][te, col].mean() for b in B2]; y2 = [arr[f"A2_{b}"][te, 3].mean() * 100 for b in B2]
        ax.plot(x1, y1, "-o", ms=3.5, color="#2a6fdb", label="A1 ANN Top-(10+b)")
        ax.plot(x2, y2, "-o", ms=3.5, color="#999999", label="A2 Top-10 + random ±1 nbr b (20 seeds)")
        for c, mk, colr, lab in (("A0", "s", "#333333", "A0 Top-10"), ("A3", "*", "#d1442a", "A3 BC1"),
                                 ("A4", "D", "#7a3fb0", "A4 all nbrs"), ("A5", "^", "#2a6fdb", "A5 ANN, BC1 count"),
                                 ("A6", "v", "#777777", "A6 random nbr, BC1 count")):
            ax.plot(arr[c][te, col].mean(), arr[c][te, 3].mean() * 100, mk, ms=11 if mk == "*" else 7,
                    color=colr, label=lab, zorder=5, markeredgecolor="white")
        ax.axhline(arr["A3"][te, 3].mean() * 100, color="#d1442a", lw=0.6, ls=":")
        ax.set_xlabel(xl); ax.set_ylabel("answer string hit rate (%)")
        ax.set_title(f"w14_indep test (n={int(te.sum())}), k*={k_use}, b*={b_use}")
        ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
        fig.tight_layout(); fig.savefig(out / fn, dpi=140); plt.close(fig)


# ---------------------------------------------------------------------------
# offline blocks (파일 배치 기준 계산, Milvus 실측 아님)
# ---------------------------------------------------------------------------
def blocks_of(ids, off, nbytes):
    bl = set()
    for c in ids:
        a = off[c] // BLOCK
        b = (off[c] + nbytes[c] - 1) // BLOCK
        bl.update(range(int(a), int(b) + 1))
    return bl


def n_runs(bl):
    if not bl:
        return 0
    s = sorted(bl)
    return 1 + sum(1 for x, y in zip(s, s[1:]) if y != x + 1)


def stage_offline(cfg, out: Path):
    meta, qd, hits, split = load_common(cfg, out)
    mc = json.load(open(out / "matched_configs.json"))
    k_use, b_use = mc["k_used_on_test"], mc["b_used_on_test"]
    S = build_sets(meta, cfg, qd, hits)
    nbytes = np.asarray(meta.nbytes, dtype=np.int64)
    n = len(nbytes)
    off_doc = np.concatenate([[0], np.cumsum(nbytes)[:-1]])
    pk = np.load(cfg["milvus"]["c1_compare"]["rand"]["pk_map"]).astype(np.int64)
    assert np.array_equal(np.sort(pk), np.arange(n)), "pk_rand가 순열이 아님"
    # 위치 p에 놓인 chunk = pk_rand[p] ("pk_rand 순서로 재배치"; jihyeon store/rand.bin·rand_off.npy와 같은 배치).
    # 처음엔 config 주석(chunk_id → pk)대로 역순열 argsort(pk)를 썼으나 저장소와 달라 바꿈 (PLAN 변경 기록, 결과 pkinv_*)
    order = pk
    off_pos = np.concatenate([[0], np.cumsum(nbytes[order])[:-1]])
    off_rand = np.empty(n, np.int64); off_rand[order] = off_pos
    # 참고 대조: jihyeon 저장소 오프셋 (있으면)
    chk = {}
    for name, mine in (("doc", off_doc), ("rand", off_rand)):
        try:
            ref = np.load(cfg["dataset"]["file_store"][name]["offset"]).astype(np.int64)
            chk[name] = {"ref_len": int(len(ref)), "equal_first_n": bool(np.array_equal(ref[:n], mine))}
        except Exception as e:  # noqa: BLE001
            chk[name] = {"error": str(e)}
    lay = {"doc": off_doc, "rand": off_rand}
    conds = ["A0", "A1_kstar", "A2_bstar", "A3", "A4", "A5", "A6"]
    test_q = [q for q in qd.q_idx if q >= N_CAL]
    rows = []
    for q in test_q:
        cs = cond_sets(S[q], k_star=k_use, b_star=b_use)
        t10 = S[q]["t10"]
        for L, off in lay.items():
            b10 = blocks_of(t10, off, nbytes)
            for c in conds:
                ub, rq, ov, ex = [], [], [], []
                for x in cs[c]:
                    bl = blocks_of(x, off, nbytes)
                    ub.append(len(bl)); rq.append(n_runs(bl)); ex.append(len(bl) - len(b10))
                    extra = [e for e in x if e not in set(t10)]
                    if extra:
                        ov.append(np.mean([blocks_of([e], off, nbytes) <= b10 for e in extra]))
                rows.append({"q_idx": q, "layout": L, "cond": c, "n_chunks": np.mean([len(x) for x in cs[c]]),
                             "blocks": np.mean(ub), "requests": np.mean(rq), "extra_blocks": np.mean(ex),
                             "nbr_overlap_top10_blocks": (np.mean(ov) if ov else "")})
    with open(out / "io_offline_per_query.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    V = {}
    for r in rows:
        V.setdefault((r["layout"], r["cond"]), []).append(r)
    rng = np.random.default_rng(BOOT_SEED)
    get = lambda L, c, m: np.array([float(r[m]) for r in V[(L, c)]])  # noqa: E731
    summ = []
    for (L, c), rs in V.items():
        ovs = [float(r["nbr_overlap_top10_blocks"]) for r in rs if r["nbr_overlap_top10_blocks"] != ""]
        summ.append({"kind": "condition", "layout": L, "cond": c, "n": len(rs),
                     "chunks_mean": get(L, c, "n_chunks").mean(), "blocks_mean": get(L, c, "blocks").mean(),
                     "requests_mean": get(L, c, "requests").mean(), "extra_blocks_mean": get(L, c, "extra_blocks").mean(),
                     "nbr_overlap_mean": (np.mean(ovs) if ovs else ""), "n_with_extra": len(ovs),
                     "diff": "", "ci_lo": "", "ci_hi": ""})
    ladder = [("1", "rand", "A1_kstar"), ("2", "rand", "A5"), ("3", "doc", "A5"), ("4", "doc", "A6"), ("5", "doc", "A3")]
    labels = {"2": "적게 읽기", "3": "C1 단독", "4": "지역성(이웃×C1)", "5": "규칙"}
    lad = {"steps": [], "levels": []}
    for i, (s, L, c) in enumerate(ladder):
        lad["levels"].append({"step": s, "layout": L, "cond": c, "blocks_mean": float(get(L, c, "blocks").mean()),
                              "requests_mean": float(get(L, c, "requests").mean()),
                              "chunks_mean": float(get(L, c, "n_chunks").mean())})
        if i:
            _, L0, c0 = ladder[i - 1]
            for m in ("blocks", "requests"):
                mu, lo, hi = boot(get(L, c, m) - get(L0, c0, m), rng)
                lad["steps"].append({"from": f"{L0}+{c0}", "to": f"{L}+{c}", "effect": labels[s], "metric": m,
                                     "diff": mu, "ci_lo": lo, "ci_hi": hi,
                                     "rel_to_step1": mu / float(get(ladder[0][1], ladder[0][2], m).mean())})
                summ.append({"kind": "ladder_step", "layout": f"{L0}->{L}", "cond": f"{c0}->{c}", "n": len(test_q),
                             "chunks_mean": "", "blocks_mean": "", "requests_mean": "", "extra_blocks_mean": "",
                             "nbr_overlap_mean": "", "n_with_extra": "", "diff": mu, "ci_lo": lo, "ci_hi": hi,
                             "metric": m, "effect": labels[s]})
    inter = {}
    for ctrl in ("A5", "A6"):
        for m in ("blocks", "requests"):
            d = (get("rand", "A3", m) - get("doc", "A3", m)) - (get("rand", ctrl, m) - get("doc", ctrl, m))
            mu, lo, hi = boot(d, rng)
            inter[f"BC1_vs_{ctrl}_{m}"] = {"diff": mu, "ci_lo": lo, "ci_hi": hi}
            summ.append({"kind": "interaction", "layout": "(rand-doc)", "cond": f"A3 - {ctrl}", "n": len(test_q),
                         "chunks_mean": "", "blocks_mean": "", "requests_mean": "", "extra_blocks_mean": "",
                         "nbr_overlap_mean": "", "n_with_extra": "", "diff": mu, "ci_lo": lo, "ci_hi": hi, "metric": m,
                         "effect": "상호작용"})
    keys = sorted({k for r in summ for k in r}, key=lambda k: list(summ[-1].keys()).index(k) if k in summ[-1] else 99)
    with open(out / "io_offline_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in summ:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    res = {"note": "파일 배치 기준 계산 (chunk_meta nbytes 누적, 4KB 블록). Milvus 실측 아님.",
           "k_used": k_use, "b_used": b_use, "offset_check_vs_store": chk, "ladder": lad, "interaction": inter,
           "n_test": len(test_q)}
    wjson(out / "io_offline.json", res)
    ladder_plot(out, lad)
    log("offline done", json.dumps(res, ensure_ascii=False, default=str)[:2500])


def ladder_plot(out, lad):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lv = lad["levels"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    names = [f"({l['step']}) {l['layout']}\n{l['cond'].replace('A1_kstar', 'A1(k*)')}" for l in lv]
    eff = ["", "fewer chunks", "C1 alone", "locality\n(nbr×C1)", "rule"]
    for ax, m in zip(axes, ("blocks_mean", "requests_mean")):
        v = [l[m] for l in lv]
        ax.bar(range(len(v)), v, color=["#bbbbbb", "#9ab6e6", "#2a6fdb", "#7a3fb0", "#d1442a"])
        for i, x in enumerate(v):
            ax.text(i, x, f"{x:.1f}", ha="center", va="bottom", fontsize=8)
            if i:
                ax.text(i - 0.5, max(v) * 0.92, f"{eff[i]}\n{v[i] - v[i - 1]:+.1f}", ha="center", fontsize=7, color="#444")
        ax.set_xticks(range(len(v))); ax.set_xticklabels(names, fontsize=7)
        ax.set_ylabel(m.replace("_mean", "") + " per query (4KB, file layout calc)")
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Offline block ladder (file-layout calculation, not Milvus measurement), test")
    fig.tight_layout(); fig.savefig(out / "ladder.png", dpi=140); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", required=True, choices=["build", "search", "eval", "offline"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args(argv)
    cfg, overlay = load_config(a.run, a.set)
    assert cfg["ann"]["search_topk"] == SEARCH_TOPK and cfg["ann"]["ef"] == EF and cfg["ann"]["context_topk"] == CTX
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    rc = {"build": stage_build, "search": stage_search, "eval": stage_eval, "offline": stage_offline}[a.stage](cfg, out)
    log(f"stage {a.stage} {time.time() - t:.0f}s")
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
