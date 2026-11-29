"""PLAN_w14_gate.md: C2 개선 가능성 관문 지표 (dev만, 오프라인). 알고리즘 설계 없음. modules/*는 수정하지 않는다.

    nice -n 19 ionice -c3 /workspace/jaeeun/venv/bin/python experiments/w14_gate.py --out results/w14_gate_<시각>
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from modules.c2_bc1 import select as bc1_select  # noqa: E402
from modules.chunk_meta import FileChunkMetaLoader  # noqa: E402
from modules.config_loader import load_config  # noqa: E402
from modules.evaluate import norm_answers, toks  # noqa: E402

RULE = ROOT / "results" / "w14_rule_20261129_143913"
CHUNK_VECS = "/workspace/junlim/data_nq/chunk_vecs.npy"
QVECS = "/workspace/jaeeun/sel_fetch/data/q_train_minilm.npy"
TOKENS = "/workspace/jaeeun/sel_fetch_c2x/results/chunk_tokens_gpt2.npy"
BLOCK = 4096
POOLS = ["N1", "W2", "W3", "A", "H1", "H3"]
SIGNALS = ["self", "p_score", "p_rank", "p_samedoc", "p_dist"]
PARENT = ["p_score", "p_rank", "p_samedoc", "p_dist"]
SUBSETS = {"all": None, "hnsw1000": "cal_milvus", "exact4000": "new_exact"}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def wjson(p, o):
    Path(p).write_text(json.dumps(o, ensure_ascii=False, indent=1, default=lambda x: float(x) if isinstance(x, np.floating) else str(x)))


def qauc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg, _ = load_config(ROOT / "runs" / "w14_e1.yaml")
    meta = FileChunkMetaLoader(cfg, md5_mode="quick", cache_condition="warm").load(layouts=("seq", "doc"))
    doc = np.asarray(meta.doc_idx); off = np.asarray(meta.offset["doc"]); ln = np.asarray(meta.length)
    ntok = np.load(TOKENS)
    N = len(doc)
    with open(RULE / "queries_hits.pkl", "rb") as f:
        Qall = pickle.load(f)
    Q = {k: v for k, v in Qall.items() if v["split"] == "dev"}          # test는 쓰지 않음
    del Qall
    rows = {}
    for l in open(RULE / "dev_new_queries.jsonl"):
        r = json.loads(l); rows[r["key"]] = int(r["train_row"])
    for l in open(ROOT / "data" / "w14_indep_queries.jsonl"):
        r = json.loads(l)
        if r["q_idx"] < 1000:
            rows[f"c{r['q_idx']}"] = int(r["train_row"])
    keys = sorted(Q, key=lambda k: (Q[k]["src"], k))
    assert len(keys) == 5000 and all(k in rows for k in keys)

    def blocks(c):
        s = int(off[c]); return range(s // BLOCK, (s + int(ln[c]) - 1) // BLOCK + 1)

    # ---- 후보 풀 ----
    P = {}
    need = set()
    for k in keys:
        ids = [int(c) for c in Q[k]["ids"]]; sc = [float(s) for s in Q[k]["sc"]]
        T = ids[:10]; Ts = set(T)
        cnt = {}
        for c in T:
            cnt[int(doc[c])] = cnt.get(int(doc[c]), 0) + 1
        nb = {}                                        # 이웃 c → (최소 거리, 부모 점수 최대, 부모 최고 순위)
        for r, c in enumerate(T, 1):
            for d in (1, 2, 3):
                for n in (c - d, c + d):
                    if 0 <= n < N and doc[n] == doc[c] and n not in Ts:
                        o = nb.get(n)
                        cand = (d, sc[r - 1], r)
                        if o is None:
                            nb[n] = cand
                        else:
                            nb[n] = (min(o[0], d), max(o[1], sc[r - 1]), min(o[2], r))
        A = {c: (r, s) for r, (c, s) in enumerate(zip(ids[10:40], sc[10:40]), 11) if c not in Ts}
        P[k] = {"T": T, "sc": sc, "cnt": cnt, "nb": nb, "A": A}
        need |= Ts | set(nb) | set(A)
    log(f"need chunks {len(need)}")
    t0 = time.time()
    tk = {}
    with open(cfg["dataset"]["files"]["chunks"]["path"], "rb") as f:        # 한 번만 순차 읽기
        for i, line in enumerate(f):
            if i in need:
                tk[i] = toks(json.loads(line)["text"])
    log(f"chunks.jsonl read once {len(tk)} in {time.time() - t0:.0f}s")
    X = np.load(CHUNK_VECS, mmap_mode="r")
    nl = np.array(sorted(need))
    V = {}
    for i in range(0, len(nl), 50000):                                      # 필요한 행만, 정렬 순서로 한 번
        part = nl[i:i + 50000]
        arr = np.asarray(X[part], dtype=np.float32)
        for c, v in zip(part, arr):
            V[int(c)] = v
    QV = np.load(QVECS, mmap_mode="r")
    qv = {k: np.asarray(QV[rows[k]], dtype=np.float32) for k in keys}
    log(f"vectors loaded {len(V)}")

    def hit(ids, A_):
        segs, cur = [], []
        for c in sorted(ids):
            if cur and c == cur[-1] + 1 and doc[c] == doc[cur[-1]]:
                cur.append(c)
            else:
                if cur:
                    segs.append(cur)
                cur = [c]
        if cur:
            segs.append(cur)
        S = [" " + " ".join(tk[c] for c in s) + " " for s in segs]
        return any(x in s for s in S for x in A_)

    # ---- 질의별 기록 ----
    R = {}
    for k in keys:
        p = P[k]; T = p["T"]; Ts = set(T); A_ = norm_answers(Q[k]["ans"]); q = qv[k]
        Tb = set()
        for c in T:
            Tb.update(blocks(c))
        h0 = hit(Ts, A_)
        bc1 = set(bc1_select("BC1", T, doc, meta.flags)); allv = set(bc1_select("all", T, doc, meta.flags))
        cand = {}
        for n, (d, ps, pr) in p["nb"].items():
            cand[n] = {"d": d, "p_score": ps, "p_rank": -pr, "p_samedoc": p["cnt"][int(doc[n])], "p_dist": -d, "is_nb": 1}
        for c, (r, s) in p["A"].items():
            same = [t for t in T if doc[t] == doc[c]]
            e = cand.get(c, {"d": 99, "is_nb": 0})
            e.update(is_ann=1, ann_rank=r, ann_score=s)
            if not e.get("is_nb"):
                e.update(p_score=s, p_rank=-r, p_samedoc=p["cnt"].get(int(doc[c]), 0),
                         p_dist=-(min(abs(c - t) for t in same) if same else 99))
            cand[c] = e
        for c, e in cand.items():
            e["self"] = float(q @ V[c])
            e["label"] = int(any(x in " " + tk[c] + " " for x in A_))
            e["tok"] = int(ntok[c])
            e["xblk"] = len(set(blocks(c)) - Tb)
            e["rescue"] = int((not h0) and hit(Ts | {c}, A_))
        def tb(ids):
            b = set()
            for c in ids:
                b.update(blocks(c))
            return len(b)
        R[k] = {"src": Q[k]["src"], "h0": int(h0), "cand": cand, "A_": A_, "Ts": Ts,
                "bc1": {"hit": int(hit(Ts | bc1, A_)), "tok": int(ntok[sorted(Ts | bc1)].sum()), "blk": tb(Ts | bc1),
                        "xtok": int(ntok[sorted(bc1)].sum()) if bc1 else 0, "xblk": tb(Ts | bc1) - len(Tb)},
                "all1": {"hit": int(hit(Ts | allv, A_)), "tok": int(ntok[sorted(Ts | allv)].sum()), "blk": tb(Ts | allv)},
                "t10": {"tok": int(ntok[T].sum()), "blk": len(Tb)}}
        for pool in POOLS:
            mem = [c for c, e in cand.items() if in_pool(e, pool)]
            ids = Ts | set(mem)
            R[k][f"full_{pool}"] = {"hit": int(hit(ids, A_)), "tok": int(ntok[sorted(ids)].sum()), "blk": tb(ids), "n": len(mem)}
    log("per-query records done")
    # ---- 집계 (부분집합별) ----
    res = {"subsets": {}}
    for sname, src in SUBSETS.items():
        ks = [k for k in keys if src is None or R[k]["src"] == src]
        res["subsets"][sname] = analyze(R, ks, hit)
        log(sname, "done")
    res["expansion"] = {s: expansion(R, [k for k in keys if src is None or R[k]["src"] == src], P) for s, src in SUBSETS.items()}
    res["cost"] = cost_est(R, keys)
    res["gates"] = gates(res)
    wjson(out / "gate_results.json", res)
    plots(R, keys, out)
    log("gates", json.dumps(res["gates"], ensure_ascii=False))


def in_pool(e, pool):
    nb, d, ann = e.get("is_nb", 0), e.get("d", 99), e.get("is_ann", 0)
    return {"N1": nb and d == 1, "W2": nb and d <= 2, "W3": nb and d <= 3, "A": bool(ann),
            "H1": (nb and d == 1) or bool(ann), "H3": (nb and d <= 3) or bool(ann)}[pool]


def oracle(R, ks, pool, budget, cost_key):
    """구조 비용이 작은 질의부터. budget = 추가 비용 합 상한. 반환: 구조 수, 질의별 최소 비용 목록."""
    costs = []
    for k in ks:
        if R[k]["h0"]:
            continue
        cs = [e[cost_key] for c, e in R[k]["cand"].items() if in_pool(e, pool) and e["rescue"]]
        if cs:
            costs.append(min(cs))
    costs.sort()
    tot, n = 0, 0
    for c in costs:
        if tot + c > budget:
            break
        tot += c; n += 1
    return n, costs


def analyze(R, ks, hit):
    n = len(ks)
    h0 = sum(R[k]["h0"] for k in ks); hb = sum(R[k]["bc1"]["hit"] for k in ks)
    bt = sum(R[k]["bc1"]["tok"] for k in ks); bb = sum(R[k]["bc1"]["blk"] for k in ks)
    bxt = sum(R[k]["bc1"]["xtok"] for k in ks); bxb = sum(R[k]["bc1"]["xblk"] for k in ks)
    t10t = sum(R[k]["t10"]["tok"] for k in ks); t10b = sum(R[k]["t10"]["blk"] for k in ks)
    out = {"n": n, "hit_t10": h0 / n, "hit_bc1": hb / n, "hit_all1": sum(R[k]["all1"]["hit"] for k in ks) / n,
           "tok_bc1": bt / n, "blk_bc1": bb / n, "tok_t10": t10t / n, "blk_t10": t10b / n,
           "tok_all1": sum(R[k]["all1"]["tok"] for k in ks) / n, "blk_all1": sum(R[k]["all1"]["blk"] for k in ks) / n,
           "pools": {}}
    need = hb - h0
    for pool in POOLS:
        o = {}
        nt, ct = oracle(R, ks, pool, bxt, "tok"); nb_, cb = oracle(R, ks, pool, bxb, "xblk")
        o["oracle_hit_tokbudget"] = (h0 + nt) / n; o["oracle_hit_blkbudget"] = (h0 + nb_) / n
        o["q_room_tok_pp"] = (o["oracle_hit_tokbudget"] - hb / n) * 100; o["q_room_blk_pp"] = (o["oracle_hit_blkbudget"] - hb / n) * 100
        o["rescuable_queries"] = len(ct)
        if len(ct) >= need:
            mt = t10t + sum(ct[:need]); mb = t10b + sum(sorted(cb)[:need])
            o["cost_room_tok_saving"] = 1 - mt / bt; o["cost_room_blk_saving"] = 1 - mb / bb
            o["oracle_tok_at_bc1q"] = mt / n; o["oracle_blk_at_bc1q"] = mb / n
        else:
            o["cost_room_tok_saving"] = None; o["cost_room_blk_saving"] = None
        f = [R[k][f"full_{pool}"] for k in ks]
        o["full"] = {"hit": np.mean([x["hit"] for x in f]), "tok": np.mean([x["tok"] for x in f]), "blk": np.mean([x["blk"] for x in f]),
                     "n_cand": np.mean([x["n"] for x in f])}
        o["full"]["d_hit_vs_all1_pp"] = (o["full"]["hit"] - out["hit_all1"]) * 100
        o["full"]["d_blk_vs_all1"] = o["full"]["blk"] - out["blk_all1"]
        o["full"]["blk_ratio_vs_bc1"] = o["full"]["blk"] / out["blk_bc1"]
        # 신호
        sig = {}
        for s in SIGNALS:
            aucs, pk, pooled_y, pooled_s = [], {2: [], 4: [], 8: []}, [], []
            for k in ks:
                cs = [e for e in R[k]["cand"].values() if in_pool(e, pool)]
                if not cs:
                    continue
                y = [e["label"] for e in cs]; v = [e[s] for e in cs]
                pooled_y += y; pooled_s += v
                au = qauc(y, v)
                if au is not None:
                    aucs.append(au)
                    order = np.argsort(-np.asarray(v, float), kind="stable")
                    for kk in pk:
                        pk[kk].append(float(np.mean([y[i] for i in order[:kk]])))
            # 실현 가능: 질의별 BC1 추가 토큰까지 신호 순으로 채움
            hs = 0
            for k in ks:
                Ts = R[k]["Ts"]; bud = R[k]["bc1"]["xtok"]
                cs = sorted([(c, e) for c, e in R[k]["cand"].items() if in_pool(e, pool)], key=lambda x: -x[1][s])
                sel, used = set(), 0
                for c, e in cs:
                    if used + e["tok"] <= bud:
                        sel.add(c); used += e["tok"]
                hs += hit(Ts | sel, R[k]["A_"]) if sel else R[k]["h0"]
            q_fill = hs / n
            room = o["oracle_hit_tokbudget"] - hb / n
            sig[s] = {"auc_mean": float(np.mean(aucs)) if aucs else None, "n_q_auc": len(aucs),
                      "p@2": float(np.mean(pk[2])) if pk[2] else None, "p@4": float(np.mean(pk[4])) if pk[4] else None,
                      "p@8": float(np.mean(pk[8])) if pk[8] else None,
                      "auc_pooled": qauc(pooled_y, pooled_s), "hit_fill_bc1tok": q_fill,
                      "realizable": (q_fill - hb / n) / room if room > 0 else None}
        o["signals"] = sig
        out["pools"][pool] = o
    return out


def expansion(R, ks, P):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    F, L1, L2, gain_tok = [], [], [], []
    for k in ks:
        sc = np.array(P[k]["sc"][:10]); cnt = list(P[k]["cnt"].values())
        z = np.exp((sc - sc.max()) / 0.05); pz = z / z.sum()
        tot = sum(cnt); hh = sum((c / tot) ** 2 for c in cnt)
        F.append([sc[0], sc[0] - sc[9], -(pz * np.log(pz)).sum(), len(cnt), max(cnt), hh,
                  sum(c == 1 for c in cnt), sum(c == 2 for c in cnt), sum(c >= 3 for c in cnt)])
        h0 = R[k]["h0"]
        L1.append(int(R[k]["bc1"]["hit"] and not h0)); L2.append(int(R[k]["all1"]["hit"] and not h0))
        gain_tok.append(R[k]["bc1"]["xtok"])
    F = np.array(F); out = {"n": len(ks), "features": ["s1", "s1-s10", "entropy", "n_docs", "max_samedoc", "herfindahl", "n_doc1", "n_doc2", "n_doc3p"]}
    for name, y in (("L1", np.array(L1)), ("L2", np.array(L2))):
        pred = np.zeros(len(y))
        if y.sum() >= 5:
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(F, y):
                m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)); m.fit(F[tr], y[tr])
                pred[te] = m.predict_proba(F[te])[:, 1]
            out[name] = {"pos_rate": float(y.mean()), "n_pos": int(y.sum()), "auc": float(roc_auc_score(y, pred)),
                         "pr_auc": float(average_precision_score(y, pred)), "pr_auc_baseline": float(y.mean())}
            if name == "L1":
                o = np.argsort(-pred); g = y[o]; xt = np.array(gain_tok)[o]
                tot_g = g.sum(); cum = np.cumsum(g)
                idx = int(np.argmax(cum >= 0.9 * tot_g)) + 1
                t10 = sum(R[k]["t10"]["tok"] for k in ks); full = t10 + sum(gain_tok)
                used = t10 + xt[:idx].sum()
                out["operating_point_L1"] = {"x_frac": idx / len(y), "gain_retained": float(cum[idx - 1] / tot_g),
                                             "token_saving_vs_bc1_all": float(1 - used / full)}
    return out


def cost_est(R, keys):
    out = {}
    for pool in POOLS:
        nc = np.mean([sum(in_pool(e, pool) for e in R[k]["cand"].values()) for k in keys])
        nnb = np.mean([sum(in_pool(e, pool) and e.get("is_nb", 0) and not e.get("is_ann", 0) for e in R[k]["cand"].values()) for k in keys])
        out[pool] = {"cand_per_q": nc, "nonANN_neighbors_per_q": nnb, "vec_bytes_per_q": nc * 1536,
                     "nonANN_vec_bytes_per_q": nnb * 1536, "dot_macs_per_q": nc * 384}
    return out


def gates(res):
    g = {}
    for sname, S in res["subsets"].items():
        gb = {}
        for pool in ("H1", "H3"):
            sg = S["pools"][pool]["signals"]
            best_parent = max((sg[p]["auc_mean"] or 0) for p in PARENT)
            a = sg["self"]["auc_mean"] or 0; rz = sg["self"]["realizable"]
            gb[pool] = {"self_auc": a, "best_parent_auc": best_parent, "self_realizable": rz,
                        "pass": bool(a >= 0.65 and a >= best_parent + 0.05 and (rz or -1) >= 0.30)}
        w = S["pools"]["W3"]
        best_rz = max((w["signals"][s]["realizable"] or -9) for s in SIGNALS)
        gw = {"W3_full_hit_minus_all1_pp": w["full"]["d_hit_vs_all1_pp"], "W3_blk_ratio_vs_bc1": w["full"]["blk_ratio_vs_bc1"],
              "W3_best_realizable": best_rz,
              "pass": bool(w["full"]["d_hit_vs_all1_pp"] >= 1.0 and w["full"]["blk_ratio_vs_bc1"] <= 1.2 and best_rz >= 0.30)}
        ex = res["expansion"][sname]
        ga = {"L1_auc": ex.get("L1", {}).get("auc"), "token_saving_at_90pct_gain": ex.get("operating_point_L1", {}).get("token_saving_vs_bc1_all")}
        ga["pass"] = bool((ga["L1_auc"] or 0) >= 0.65 and (ga["token_saving_at_90pct_gain"] or 0) >= 0.20)
        g[sname] = {"B": gb, "B_pass": any(v["pass"] for v in gb.values()), "W": gw, "A": ga}
    return g


def plots(R, keys, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    nb_pos, nb_neg, an_pos, an_neg = [], [], [], []
    for k in keys:
        for e in R[k]["cand"].values():
            if e.get("is_nb") and e.get("d") == 1 and not e.get("is_ann"):
                (nb_pos if e["label"] else nb_neg).append(e["self"])
            if e.get("is_ann"):
                (an_pos if e["label"] else an_neg).append(e["ann_score"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0, 0.9, 60)
    for v, lab, c, ls in ((nb_neg, "±1 neighbor, no answer", "C0", "--"), (nb_pos, "±1 neighbor, answer", "C0", "-"),
                          (an_neg, "ANN 11-40, no answer", "C3", "--"), (an_pos, "ANN 11-40, answer", "C3", "-")):
        ax.hist(v, bins=bins, density=True, histtype="step", color=c, ls=ls, lw=1.5, label=f"{lab} (n={len(v)})")
    ax.set_xlabel("query similarity (self score)"); ax.set_ylabel("density"); ax.legend(fontsize=8)
    ax.set_title("dev: self similarity of ±1 neighbors vs ANN 11-40 score")
    plt.tight_layout(); plt.savefig(out / "signal_distribution.png", dpi=120)


if __name__ == "__main__":
    main()
