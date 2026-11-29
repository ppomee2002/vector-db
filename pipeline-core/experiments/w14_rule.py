"""PLAN_w14_rule.md: BC1 오류 분석 + 후보 규칙 비교 (오프라인, Milvus 없음). modules/*는 수정하지 않는다.

    nice -n 19 ionice -c3 /workspace/jaeeun/venv/bin/python experiments/w14_rule.py --stage prep    --out results/w14_rule_<시각>
    nice -n 19 ionice -c3 /workspace/jaeeun/venv/bin/python experiments/w14_rule.py --stage dev     --out ...
    nice -n 19 ionice -c3 /workspace/jaeeun/venv/bin/python experiments/w14_rule.py --stage test    --out ...
prep: dev 새 4,000개 구성 → chunk_vecs.npy 한 번 읽어 numpy 정확 검색 Top-40 → chunks.jsonl 한 번 읽어 dev·test에 필요한
      chunk의 정규화 토큰(toks)만 저장(texts_toks.pkl). 이후 단계는 큰 파일을 다시 읽지 않는다.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import random  # noqa: E402
import zlib  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import w14_e1_quality_cost as E1  # noqa: E402
from modules.c2_bc1 import nbrs as bc1_nbrs, select as bc1_select, _cut_nbrs  # noqa: E402
from modules.chunk_meta import FileChunkMetaLoader  # noqa: E402
from modules.config_loader import load_config  # noqa: E402
from modules.evaluate import answer_hit, norm_answers, toks  # noqa: E402
from modules.queries import QueryLoader  # noqa: E402

E1DIR = ROOT / "results" / "w14_e1_20261128_142248"
CHUNK_VECS = "/workspace/junlim/data_nq/chunk_vecs.npy"
QVECS = "/workspace/jaeeun/sel_fetch/data/q_train_minilm.npy"
TOKENS = "/workspace/jaeeun/sel_fetch_c2x/results/chunk_tokens_gpt2.npy"
SEED_DEV = 20261129
N_NEW = 4000
BLOCK = 4096
BASE = ["none", "A", "A3", "B", "C1", "C3", "BC1", "all", "C2", "C4", "C5", "BC2", "BC3",
        "S1", "S2", "S3", "S4", "S5", "Bg1", "Bg2", "Bg4", "Bg1C1", "Bg2C1", "Bg4C1"]
RULES = BASE + [r + "|IB" for r in BASE if r != "none"]
S_K = [2, 3, 4, 6, 8]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def wjson(p, o):
    Path(p).write_text(json.dumps(o, ensure_ascii=False, indent=1, default=str))


def load_meta(cfg):
    return FileChunkMetaLoader(cfg, md5_mode="quick", cache_condition="warm").load(layouts=("seq", "doc"))


# ---------------------------------------------------------------------------
# prep
# ---------------------------------------------------------------------------
def build_new(cfg, out):
    import pyarrow as pa
    with pa.memory_map(E1.NQO) as src:
        try:
            t = pa.ipc.open_stream(src).read_all()
        except Exception:  # noqa: BLE001
            t = pa.ipc.open_file(src).read_all()
    nqo = t.to_pandas()
    amap = {}
    for q, a in zip(nqo.question, nqo.answer):
        a = [x for x in (list(a) if a is not None else []) if str(x).strip()]
        if a:
            amap.setdefault(E1.norm_q(q), [str(x) for x in a])
    meta = [json.loads(l) for l in open(E1.TRAIN_META, encoding="utf-8")]
    ex_q, ex_row = set(), set()
    for i, l in enumerate(open(E1.NQ_TEST, encoding="utf-8")):
        if i >= 3452:
            break
        ex_q.add(E1.norm_q(json.loads(l)["text"]))
    for l in open(E1.C2X_TEST, encoding="utf-8"):
        r = json.loads(l); ex_q.add(E1.norm_q(r["text"])); ex_row.add(int(r["train_row"]))
    for l in open(ROOT / "data" / "w14_indep_queries.jsonl", encoding="utf-8"):
        r = json.loads(l); ex_q.add(E1.norm_q(r["text"])); ex_row.add(int(r["train_row"]))
    cand, seen = [], set()
    cnt = {"no_answer": 0, "excluded_overlap": 0, "dup": 0}
    for row, r in enumerate(meta):
        nq = E1.norm_q(r["text"])
        A = amap.get(nq)
        if not A or not norm_answers(A):
            cnt["no_answer"] += 1; continue
        if nq in ex_q or row in ex_row:
            cnt["excluded_overlap"] += 1; continue
        if nq in seen:
            cnt["dup"] += 1; continue
        seen.add(nq)
        cand.append((row, r["_id"], r["text"], A))
    perm = np.random.default_rng(SEED_DEV).permutation(len(cand))[:N_NEW]
    new = [{"key": f"n{i}", "train_row": cand[p][0], "train_id": cand[p][1], "text": cand[p][2], "ans": cand[p][3]}
           for i, p in enumerate(perm)]
    cnt.update(eligible=len(cand), selected=len(new), seed=SEED_DEV, filter_by_search=False)
    with open(out / "dev_new_queries.jsonl", "w") as f:
        for r in new:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    wjson(out / "dev_new_build.json", cnt)
    log("new dev", cnt)
    return new


def exact_search(new, cal_rows, out):
    t0 = time.time()
    X = np.load(CHUNK_VECS)                                     # 한 번만 읽음 (1M × 384 fp32)
    log(f"chunk_vecs loaded {X.shape} {time.time() - t0:.0f}s")
    Q = np.load(QVECS, mmap_mode="r")
    rows = [r["train_row"] for r in new] + cal_rows
    QV = np.asarray(Q[rows], dtype=np.float32)
    res_ids, res_sc = [], []
    for i in range(0, len(QV), 200):
        S = QV[i:i + 200] @ X.T
        idx = np.argpartition(-S, 40, axis=1)[:, :40]
        sc = np.take_along_axis(S, idx, 1)
        o = np.argsort(-sc, axis=1)
        res_ids.append(np.take_along_axis(idx, o, 1)); res_sc.append(np.take_along_axis(sc, o, 1))
    ids, sc = np.concatenate(res_ids), np.concatenate(res_sc)
    del X
    log(f"exact search {len(QV)} q in {time.time() - t0:.0f}s")
    return ids, sc


def stage_prep(cfg, out):
    meta = load_meta(cfg)
    qd = QueryLoader(cfg).load("w14_indep")
    new = build_new(cfg, out)
    e1 = {}
    for l in open(E1DIR / "hits.jsonl"):
        r = json.loads(l); e1[r["q_idx"]] = (r["chunk_ids"], r["scores"])
    cal = [q for q in qd.q_idx if q < 1000]
    test = [q for q in qd.q_idx if q >= 1000]
    wq = {json.loads(l)["q_idx"]: json.loads(l) for l in open(ROOT / "data" / "w14_indep_queries.jsonl")}
    cal_rows = [int(wq[q]["train_row"]) for q in cal]
    ids, sc = exact_search(new, cal_rows, out)
    Q = {}
    for i, r in enumerate(new):
        Q[r["key"]] = {"split": "dev", "src": "new_exact", "ids": ids[i].tolist(), "sc": sc[i].tolist(), "ans": r["ans"]}
    agree = {"top10_same_set": 0, "top10_same_order": 0, "n": len(cal)}
    for j, q in enumerate(cal):
        ex = ids[len(new) + j][:10].tolist()
        agree["top10_same_set"] += set(ex) == set(e1[q][0][:10]); agree["top10_same_order"] += ex == e1[q][0][:10]
        Q[f"c{q}"] = {"split": "dev", "src": "cal_milvus", "ids": e1[q][0], "sc": e1[q][1], "ans": qd.answers[q]}
    for q in test:
        Q[f"t{q}"] = {"split": "test", "src": "test_milvus", "ids": e1[q][0], "sc": e1[q][1], "ans": qd.answers[q]}
    wjson(out / "exact_vs_hnsw_calibration.json", agree)
    log("exact vs HNSW (calibration) top10", agree)
    # 필요한 chunk = Top-10과 그 ±1 이웃 (dev는 Top-40 전체도 분석용으로)
    doc = np.asarray(meta.doc_idx)
    need = set()
    for k, v in Q.items():
        top = v["ids"][:10]
        need |= set(top)
        for c in top:
            need |= set(bc1_nbrs(int(c), doc))
    t0 = time.time()
    tk = {}
    with open(cfg["dataset"]["files"]["chunks"]["path"], "rb") as f:   # 한 번만 순차 읽기
        for i, line in enumerate(f):
            if i in need:
                tk[i] = toks(json.loads(line)["text"])
    log(f"chunks.jsonl read once: {len(tk)} chunks toks in {time.time() - t0:.0f}s")
    with open(out / "queries_hits.pkl", "wb") as f:
        pickle.dump(Q, f)
    with open(out / "texts_toks.pkl", "wb") as f:
        pickle.dump(tk, f)
    # 검증용 원문 일부 (fast_hit == answer_hit 확인)
    wjson(out / "prep_meta.json", {"n_dev": sum(v["split"] == "dev" for v in Q.values()),
                                   "n_test": sum(v["split"] == "test" for v in Q.values()), "n_chunks_toks": len(tk)})


# ---------------------------------------------------------------------------
# 규칙
# ---------------------------------------------------------------------------
class Ctx:
    def __init__(self, cfg, out):
        self.meta = load_meta(cfg)
        self.doc = np.asarray(self.meta.doc_idx)
        self.cidx = np.asarray(self.meta.chunk_idx)
        self.flags = np.asarray(self.meta.flags)
        self.off = np.asarray(self.meta.offset["doc"])
        self.ln = np.asarray(self.meta.length)
        self.ntok = np.load(TOKENS)
        with open(out / "queries_hits.pkl", "rb") as f:
            self.Q = pickle.load(f)
        with open(out / "texts_toks.pkl", "rb") as f:
            self.tk = pickle.load(f)

    def blocks(self, c):
        a = int(self.off[c])
        return range(a // BLOCK, (a + int(self.ln[c]) - 1) // BLOCK + 1)

    def nb(self, c):
        return bc1_nbrs(int(c), self.doc)


def rule_neighbors(ctx, rule, R, sc, tau):
    """R: Top-10 chunk_id(순위 순), sc: 점수. 반환: 이웃 set (Top-10 제외)."""
    ib = rule.endswith("|IB")
    base = rule[:-3] if ib else rule
    Rs = set(R)
    out = set()
    if base in ("none", "A", "A3", "B", "C1", "C3", "BC1", "all"):
        out = set(bc1_select(base, R, ctx.doc, ctx.flags))
    elif base in ("C2", "C4", "C5"):
        for c in R[:int(base[1])]:
            out.update(ctx.nb(c))
    elif base in ("BC2", "BC3"):
        out = set(bc1_select("B", R, ctx.doc, ctx.flags))
        for c in R[:int(base[2])]:
            out.update(ctx.nb(c))
    elif base.startswith("S"):
        t = tau[int(base[1]) - 1] * sc[0]
        for c, s in zip(R, sc):
            if s >= t:
                out.update(ctx.nb(c))
    elif base.startswith("Bg"):
        g = int(base[2])
        for c in R:
            if any(c2 != c and ctx.doc[c2] == ctx.doc[c] and abs(int(ctx.cidx[c2]) - int(ctx.cidx[c])) <= g for c2 in R):
                out.update(ctx.nb(c))
        if base.endswith("C1"):
            out.update(ctx.nb(R[0]))
    else:
        raise ValueError(base)
    out -= Rs
    if ib and out:
        tb = set()
        for c in R:
            tb.update(ctx.blocks(c))
        out = {n for n in out if set(ctx.blocks(n)) <= tb}
    return out


def fast_hit(ctx, ids, A):
    """modules/evaluate.answer_hit과 같은 정의 (segments + toks), 미리 계산한 toks 사용."""
    segs, cur = [], []
    for c in sorted(ids):
        if cur and c == cur[-1] + 1 and ctx.doc[c] == ctx.doc[cur[-1]]:
            cur.append(c)
        else:
            if cur:
                segs.append(cur)
            cur = [c]
    if cur:
        segs.append(cur)
    S = [" " + " ".join(ctx.tk[c] for c in s) + " " for s in segs]
    return any(a in s for s in S for a in A)


def nblocks(ctx, ids):
    b = set()
    for c in ids:
        b.update(ctx.blocks(c))
    return len(b)


def eval_rules(ctx, keys, tau, rules, timing=False):
    rows = {}
    tm = {r: 0.0 for r in rules}
    for k in keys:
        v = ctx.Q[k]
        R = [int(c) for c in v["ids"][:10]]
        sc = [float(s) for s in v["sc"][:10]]
        A = norm_answers(v["ans"])
        res = {}
        for r in rules:
            t = time.perf_counter()
            nb = rule_neighbors(ctx, r, R, sc, tau)
            tm[r] += time.perf_counter() - t
            ids = set(R) | nb
            res[r] = (float(fast_hit(ctx, ids, A)), len(nb), int(ctx.ntok[sorted(ids)].sum()), nblocks(ctx, ids))
        rows[k] = res
    return rows, {r: tm[r] / len(keys) * 1e6 for r in rules}


def summarize(rows, keys, rules):
    S = {}
    for r in rules:
        a = np.array([rows[k][r] for k in keys])
        S[r] = {"hit": a[:, 0].mean(), "extra": a[:, 1].mean(), "tokens": a[:, 2].mean(), "blocks": a[:, 3].mean()}
    return S


def pareto(S, rules):
    pts = [(S[r]["tokens"], S[r]["hit"], r) for r in rules]
    front = []
    for t, h, r in pts:
        if not any((t2 <= t and h2 >= h) and (t2 < t or h2 > h) for t2, h2, _ in pts):
            front.append(r)
    return sorted(front, key=lambda r: S[r]["tokens"])


# ---------------------------------------------------------------------------
# 오류 분석
# ---------------------------------------------------------------------------
def error_analysis(ctx, keys, out):
    recs = []                          # 이웃 단위 기록
    qrec = []
    for k in keys:
        v = ctx.Q[k]
        R = [int(c) for c in v["ids"][:10]]
        sc = [float(s) for s in v["sc"][:10]]
        A = norm_answers(v["ans"])
        Rs = set(R)
        tb = set()
        for c in R:
            tb.update(ctx.blocks(c))
        bc1 = set(bc1_select("BC1", R, ctx.doc, ctx.flags))
        allv = set(bc1_select("all", R, ctx.doc, ctx.flags))
        p0 = sorted(allv); random.Random(0 * 1_000_003 + zlib.crc32(k.encode())).shuffle(p0)   # dev용 무작위(seed 0, 키 해시 고정)
        a6 = set(p0[:len(bc1)])
        h_t10 = fast_hit(ctx, Rs, A); h_bc1 = fast_hit(ctx, Rs | bc1, A); h_all = fast_hit(ctx, Rs | allv, A)
        h_a6 = fast_hit(ctx, Rs | a6, A)
        qrec.append({"key": k, "t10": h_t10, "bc1": h_bc1, "all": h_all, "a6": h_a6, "n_bc1": len(bc1), "n_all": len(allv)})
        cnt = {}
        for c in R:
            cnt[int(ctx.doc[c])] = cnt.get(int(ctx.doc[c]), 0) + 1
        for rank, (c, s) in enumerate(zip(R, sc), 1):
            same = [c2 for c2 in R if c2 != c and ctx.doc[c2] == ctx.doc[c]]
            gap = min((abs(int(ctx.cidx[c2]) - int(ctx.cidx[c])) for c2 in same), default=None)
            Nr = [n for n in ctx.nb(c) if n not in Rs]
            hit_r = fast_hit(ctx, Rs | set(Nr), A) if Nr else h_t10
            for n in Nr:
                has = any(a in " " + ctx.tk[n] + " " for a in A)
                recs.append({"key": k, "rank": rank, "score": s, "ratio": s / sc[0] if sc[0] else 0, "same_doc_cnt": cnt[int(ctx.doc[c])],
                             "gap": gap, "dir": n - c, "flag_cut_prev": int(ctx.flags[c]) & 1, "flag_cut_next": (int(ctx.flags[c]) >> 1) & 1,
                             "flag_dir": int(((int(ctx.flags[c]) & 1) and n == c - 1) or ((int(ctx.flags[c]) & 2) and n == c + 1)),
                             "inblock": int(set(ctx.blocks(n)) <= tb), "has_ans": int(has), "in_bc1": int(n in bc1), "in_a6": int(n in a6),
                             "q_bc1_fail_all_ok": int((not h_bc1) and h_all), "q_bc1_ok_a6_fail": int(h_bc1 and not h_a6),
                             "rank_gain": float(hit_r) - float(h_t10), "n_rank_nb": len(Nr)})
    with open(out / "dev_neighbors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)
    with open(out / "dev_query_flags.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(qrec[0])); w.writeheader(); w.writerows(qrec)
    return recs, qrec


def ea_tables(recs, qrec, out):
    import pandas as pd
    D = pd.DataFrame(recs); Qd = pd.DataFrame(qrec)
    T = {}
    T["query_counts"] = {"n": len(Qd), "hit_t10": Qd.t10.mean(), "hit_bc1": Qd.bc1.mean(), "hit_all": Qd["all"].mean(),
                         "hit_a6": Qd.a6.mean(), "bc1_fail_all_ok": int(((~Qd.bc1.astype(bool)) & Qd["all"].astype(bool)).sum()),
                         "bc1_ok_a6_fail": int((Qd.bc1.astype(bool) & ~Qd.a6.astype(bool)).sum())}

    def grp(col, df=D):
        g = df.groupby(col).agg(n=("has_ans", "size"), ans_rate=("has_ans", "mean"), in_bc1=("in_bc1", "mean"),
                                inblock_rate=("inblock", "mean"))
        return g.reset_index().to_dict("records")
    # (c) 순위별 + 이웃 1개당 품질 기여
    pr = D.drop_duplicates(["key", "rank"])[["key", "rank", "rank_gain", "n_rank_nb"]]
    rg = pr.groupby("rank").agg(gain=("rank_gain", "mean"), nb=("n_rank_nb", "mean")).reset_index()
    rg["gain_per_nb_pp"] = rg.gain / rg.nb * 100
    T["by_rank"] = pd.merge(pd.DataFrame(grp("rank")), rg, on="rank").to_dict("records")
    D["gap_bin"] = D.gap.apply(lambda g: "없음" if pd.isna(g) else ("1" if g == 1 else "2" if g == 2 else "3-4" if g <= 4 else "5+"))
    D["cnt_bin"] = D.same_doc_cnt.clip(upper=3).map({1: "1", 2: "2", 3: "3+"})
    T["by_same_doc_cnt"] = grp("cnt_bin"); T["by_gap"] = grp("gap_bin")
    D["score_q5"] = pd.qcut(D.score, 5, labels=["q1(낮음)", "q2", "q3", "q4", "q5(높음)"])
    D["ratio_bin"] = pd.cut(D.ratio, [-1, 0.90, 0.92, 0.95, 0.98, 1.01], labels=["<0.90", "0.90-0.92", "0.92-0.95", "0.95-0.98", ">=0.98"])
    T["by_score_q5"] = grp("score_q5"); T["by_ratio"] = grp("ratio_bin")
    T["by_inblock"] = grp("inblock"); T["frac_nb_need_extra_block"] = float(1 - D.inblock.mean())
    T["by_dir"] = grp("dir"); T["by_flag_dir"] = grp("flag_dir")
    # (a) BC1 실패 & all 성공: 놓친 정답 이웃
    miss = D[(D.q_bc1_fail_all_ok == 1) & (D.has_ans == 1) & (D.in_bc1 == 0)]
    # (b) BC1 성공 & A6 실패: BC1이 추가한 정답 이웃
    good = D[(D.q_bc1_ok_a6_fail == 1) & (D.has_ans == 1) & (D.in_bc1 == 1)]

    def prof(df):
        return {"n_nb": len(df), "n_q": int(df.key.nunique()), "rank_mean": df["rank"].mean(),
                "rank_dist": df["rank"].value_counts(normalize=True).sort_index().round(3).to_dict(),
                "ratio_median": df.ratio.median(), "same_doc_cnt_dist": df.cnt_bin.value_counts(normalize=True).round(3).to_dict(),
                "gap_dist": df.gap_bin.value_counts(normalize=True).round(3).to_dict(),
                "dir_dist": df.dir.value_counts(normalize=True).round(3).to_dict(), "flag_dir_rate": df.flag_dir.mean(),
                "inblock_rate": df.inblock.mean()}
    T["a_bc1_missed_answer_nb"] = prof(miss); T["b_bc1_good_answer_nb"] = prof(good); T["all_nb_reference"] = prof(D)
    wjson(out / "dev_error_analysis.json", T)
    # 그래프
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    br = pd.DataFrame(T["by_rank"]); ax[0].bar(br["rank"], br.ans_rate * 100); ax[0].set_title("neighbor answer rate by parent rank (%)")
    ax0b = ax[0].twinx(); ax0b.plot(br["rank"], br.gain_per_nb_pp, "o-", c="C3"); ax0b.set_ylabel("hit gain per neighbor (pp)", color="C3")
    for i, (key, title) in enumerate([("by_gap", "by gap to nearest same-doc Top-10"), ("by_ratio", "by score ratio s/s1"),
                                      ("by_inblock", "by in-block (doc layout)")], 1):
        g = pd.DataFrame(T[key]); x = g.iloc[:, 0].astype(str)
        ax[i].bar(x, g.ans_rate * 100); ax[i].set_title(title, fontsize=9); ax[i].tick_params(axis="x", labelsize=8)
    plt.tight_layout(); plt.savefig(out / "dev_error_analysis.png", dpi=110)
    return T


# ---------------------------------------------------------------------------
def stage_dev(cfg, out):
    ctx = Ctx(cfg, out)
    keys = [k for k, v in ctx.Q.items() if v["split"] == "dev"]
    # fast_hit == answer_hit 확인 (표본 300)
    texts = {c: None for c in []}
    mism = 0
    from modules.evaluate import read_chunks_jsonl  # noqa: F401  (원문 재읽기 안 함: toks 기반 동치 검사)
    for k in keys[:300]:
        v = ctx.Q[k]; R = [int(c) for c in v["ids"][:10]]
        ids = set(R) | set(bc1_select("all", R, ctx.doc, ctx.flags))
        fake = {c: ctx.tk[c] for c in ids}                     # toks(toks(x)) == toks(x)
        mism += answer_hit(ids, fake, ctx.doc, v["ans"]) != fast_hit(ctx, ids, norm_answers(v["ans"]))
    log("fast_hit vs answer_hit mismatch (300)", mism)
    # τ (정답 안 봄)
    ratios = {k: [] for k in S_K}
    for kk in keys:
        sc = ctx.Q[kk]["sc"]
        for k in S_K:
            ratios[k].append(sc[k - 1] / sc[0])
    tau = [float(np.median(ratios[k])) for k in S_K]
    log("tau", tau)
    recs, qrec = error_analysis(ctx, keys, out)
    T = ea_tables(recs, qrec, out)
    log("error analysis", json.dumps(T["query_counts"], ensure_ascii=False))
    rows, tm = eval_rules(ctx, keys, tau, RULES)
    S = summarize(rows, keys, RULES)
    for r in RULES:
        S[r]["select_us"] = tm[r]
    # BC1과 집합이 모든 질의에서 같은 규칙
    same_as_bc1 = []
    for r in RULES:
        if r == "BC1":
            continue
        if all(rows[k][r][1:] == rows[k]["BC1"][1:] and rows[k][r][0] == rows[k]["BC1"][0] for k in keys):
            # 집합 동일 여부는 크기·토큰·블록·hit 일치로 근사 → 직접 비교
            ok = True
            for k in keys[:5000]:
                v = ctx.Q[k]; R = [int(c) for c in v["ids"][:10]]; sc = [float(s) for s in v["sc"][:10]]
                if rule_neighbors(ctx, r, R, sc, tau) != rule_neighbors(ctx, "BC1", R, sc, tau):
                    ok = False; break
            if ok:
                same_as_bc1.append(r)
    b = S["BC1"]
    cand = []
    for r in RULES:
        if r in ("BC1",) or r in same_as_bc1:
            continue
        dq, tr = (S[r]["hit"] - b["hit"]) * 100, 1 - S[r]["tokens"] / b["tokens"]
        if dq >= -1.0 and tr >= 0.10:
            cand.append((r, "a", dq, tr))
        elif S[r]["tokens"] <= b["tokens"] and dq >= 1.0:
            cand.append((r, "b", dq, tr))
    sel = sorted([c for c in cand if c[1] == "b"], key=lambda c: -c[2]) + sorted([c for c in cand if c[1] == "a"], key=lambda c: -c[3])
    sel = sel[:3]
    front = pareto(S, RULES)
    res = {"tau": tau, "summary": S, "pareto": front, "bc1_on_pareto": "BC1" in front, "same_as_bc1": same_as_bc1,
           "candidates_meeting_criteria": cand, "selected": sel, "n_dev": len(keys),
           "fast_hit_check_mismatch_300": mism}
    wjson(out / "dev_rules.json", res)
    with open(out / "dev_rules.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["rule", "hit", "extra", "tokens", "blocks", "select_us", "pareto", "d_hit_pp_vs_BC1", "token_saving_vs_BC1"])
        for r in sorted(RULES, key=lambda r: S[r]["tokens"]):
            w.writerow([r, f"{S[r]['hit']:.4f}", f"{S[r]['extra']:.2f}", f"{S[r]['tokens']:.1f}", f"{S[r]['blocks']:.2f}",
                        f"{S[r]['select_us']:.1f}", int(r in front), f"{(S[r]['hit'] - b['hit']) * 100:+.2f}",
                        f"{(1 - S[r]['tokens'] / b['tokens']) * 100:+.1f}%"])
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for r in RULES:
        c = "C3" if r == "BC1" else ("C0" if r in front else "0.7")
        ax.scatter(S[r]["tokens"], S[r]["hit"] * 100, c=c, s=30 if r in front or r == "BC1" else 12)
        if r in front or r in ("BC1", "all", "none", "B", "C3"):
            ax.annotate(r, (S[r]["tokens"], S[r]["hit"] * 100), fontsize=7)
    fr = [(S[r]["tokens"], S[r]["hit"] * 100) for r in front]
    ax.plot([x for x, _ in fr], [y for _, y in fr], "-", c="C0", lw=0.8)
    ax.set_xlabel("GPT-2 tokens / query (dev)"); ax.set_ylabel("answer hit (%)"); ax.set_title("dev: rules, Pareto front (blue), BC1 (red)")
    plt.tight_layout(); plt.savefig(out / "dev_pareto.png", dpi=120)
    log("selected", sel, "BC1 on pareto", "BC1" in front)


def stage_test(cfg, out):
    ctx = Ctx(cfg, out)
    dev = json.loads((out / "dev_rules.json").read_text())
    sel = [c[0] for c in dev["selected"]]
    keys = [k for k, v in ctx.Q.items() if v["split"] == "test"]
    rules = ["BC1", "none"] + sel
    rows, tm = eval_rules(ctx, keys, dev["tau"], rules)
    S = summarize(rows, keys, rules)
    rng = np.random.default_rng(12345)
    res = {"selected": dev["selected"], "summary": S, "verdict": {}}
    for r, kind, _, _ in dev["selected"]:
        d = np.array([rows[k][r][0] - rows[k]["BC1"][0] for k in keys])
        mu, lo, hi = E1.boot(d, rng)
        res["verdict"][r] = {"kind": kind, "diff_pp": mu * 100, "ci": [lo * 100, hi * 100],
                             "token_saving": 1 - S[r]["tokens"] / S["BC1"]["tokens"], "block_diff": S[r]["blocks"] - S["BC1"]["blocks"],
                             "improved": bool((kind == "a" and lo * 100 > -1) or (kind == "b" and lo > 0))}
    # 같은 품질 A2(b*=12, 실험 1 seed 평균)·A1(k*=10) 대비 토큰 절감 (test, 실험 1 per_query_quality)
    pq = {}
    for r in csv.DictReader(open(E1DIR / "per_query_quality.csv")):
        if r["split"] == "test" and ((r["cond"] == "A1" and r["b"] == "10") or (r["cond"] == "A2" and r["b"] == "12")):
            pq.setdefault(r["cond"], []).append((float(r["tokens"]), float(r["hit"])))
    ref = {c: {"tokens": float(np.mean([x[0] for x in v])), "hit": float(np.mean([x[1] for x in v]))} for c, v in pq.items()}
    res["vs_same_quality"] = {c: {"ref": ref[c], **{r: {"token_saving": 1 - S[r]["tokens"] / ref[c]["tokens"], "hit": S[r]["hit"]}
                                                    for r in ["BC1"] + sel}} for c in ref}
    wjson(out / "test_verdict.json", res)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "dev", "test"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg, _ = load_config(ROOT / "runs" / "w14_e1.yaml")
    {"prep": stage_prep, "dev": stage_dev, "test": stage_test}[a.stage](cfg, out)


if __name__ == "__main__":
    main()
