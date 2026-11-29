"""C3 C 실험 분석 (규칙: C3_C실험_규칙.md, 측정 전 고정). 결과 폴더를 읽기만 한다.
  python analyze_c3c.py rbps  --sess <ref SESS> --out rbps.json      # 참고 측정 → rbps 식, 예측 N_sat
  python analyze_c3c.py judge --sess <main SESS> --rbps rbps.json --out 결과.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

GRID = [1, 2, 3, 4, 6, 8, 12, 16]
WARM, DUR = 5.0, 20.0
L: list[str] = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


def load(sess):
    runs = []
    for line in open(os.path.join(sess, "runs.tsv"), encoding="utf-8"):
        lab, rep, cond, n, rc, out, s0, s1 = line.rstrip("\n").split("\t")
        d = os.path.join(sess, "out", os.path.basename(out)) if out else None
        rj = lambda f: json.load(open(os.path.join(d, f), encoding="utf-8")) if d and os.path.exists(os.path.join(d, f)) else {}
        res = [json.loads(l) for l in open(os.path.join(d, "results.jsonl"), encoding="utf-8")] if d and os.path.exists(os.path.join(d, "results.jsonl")) else []
        tr = list(csv.DictReader(open(os.path.join(sess, "trace", lab + ".csv"), encoding="utf-8"))) if os.path.exists(os.path.join(sess, "trace", lab + ".csv")) else []
        iom = open(os.path.join(sess, f"{lab}.io_max.txt"), encoding="utf-8").read() if os.path.exists(os.path.join(sess, f"{lab}.io_max.txt")) else ""
        meas = [r for r in res if not r.get("is_warmup") and not r.get("error")]
        devb = [((r.get("fetch_stats") or {}).get("device_bytes") or 0) for r in meas]
        allb = sum(((r.get("fetch_stats") or {}).get("device_bytes") or 0) for r in res)
        sm, mt = rj("summary.json"), rj("run_meta.json")
        runs.append(dict(label=lab, rep=int(rep), cond=cond, n=int(n), rc=int(rc), qps=sm.get("qps"), n_err=sm.get("n_error", 1),
                         p95=((sm.get("stage_ms") or {}).get("total") or {}).get("p95"),
                         search_p50=((sm.get("stage_ms") or {}).get("search") or {}).get("p50"),
                         total_mean=float(np.mean([float(t["t_done"]) - float(t["t_enq"]) for t in tr if t["is_warmup"] == "0"]) * 1e3) if tr else None,
                         fetch_mean=float(np.mean([float(t["fetch_ms"] or 0) for t in tr if t["is_warmup"] == "0"])) if tr else None,
                         search_mean=float(np.mean([float(t["search_ms"] or 0) for t in tr if t["is_warmup"] == "0"])) if tr else None,
                         b=float(np.mean(devb)) if devb else None, app_bytes=allb,
                         disk_bytes=(int(s1) - int(s0)) * 512 if s0 and s1 else None,
                         t0=float(tr[0]["t0_epoch"]) if tr else None, io_max=iom,
                         restarted=((mt.get("storage_read_delta") or {}).get("milvus_restarted"))))
    return runs


def rec_rate(sess, label, lo, hi, dev="loop1"):
    pts = []
    try:
        for r in csv.DictReader(open(os.path.join(sess, "rec.csv"), encoding="utf-8")):
            if r.get("label") != label:
                continue
            t = float(r["t_epoch"])
            if lo <= t <= hi:
                d = dict(x.split(":") for x in (r.get("diskstats_read_sectors") or "").split() if ":" in x)
                if dev in d:
                    pts.append((t, int(d[dev]) * 512))
    except OSError:
        return None
    if len(pts) < 2:
        return None
    return (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])


def cell_mean(runs, key):
    c = defaultdict(list)
    for r in runs:
        if r.get(key) is not None:
            c[(r["cond"], r["n"])].append(r[key])
    return {k: float(np.mean(v)) for k, v in c.items()}


def rbps_cmd(a):
    runs = [r for r in load(a.sess) if r["rc"] == 0 and r["n_err"] == 0]
    q = cell_mean(runs, "qps")
    xd = max(v for (c, n), v in q.items() if c == "D")
    b = {c: float(np.mean([r["b"] for r in runs if r["cond"] == c and r["b"]])) for c in ("D", "R")}
    t1 = {c: float(np.mean([r["total_mean"] for r in runs if r["cond"] == c and r["n"] == 1])) / 1e3 for c in ("D", "R")}
    def pred(rb):
        out = {}
        for c in ("D", "R"):
            x = rb / b[c] * t1[c]
            out[c] = (x, min(GRID, key=lambda g: abs(g - x)))
        return out
    rb = 0.5 * xd * b["D"]
    pr = pred(rb)
    redo = pr["D"][1] == pr["R"][1]
    if redo:
        rb *= 0.5
        pr = pred(rb)
    res = {"X_D": xd, "b": b, "T1_s": t1, "rbps": int(rb), "rbps_halved_once": redo,
           "pred_Nsat": {c: {"continuous": pr[c][0], "grid": pr[c][1]} for c in pr},
           "ref_qps_cells": {f"{c}{n}": v for (c, n), v in sorted(q.items())}}
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


def judge_cmd(a):
    rj = json.load(open(a.rbps, encoding="utf-8"))
    RB = rj["rbps"]
    runs = load(a.sess)
    p(f"# C3 C 실험 결과 (analyze_c3c.py) — {a.sess}\n")
    p(f"- rbps = {RB} B/s ({RB / 1e6:.2f} MB/s), 참고 측정 예측 N_sat {rj['pred_Nsat']}")
    for r in runs:
        ratio = (r["disk_bytes"] / r["app_bytes"]) if r["disk_bytes"] and r["app_bytes"] else None
        r["v"] = {"V1": r["rc"] == 0 and r["n_err"] == 0, "V2": ratio is not None and 0.95 <= ratio <= 1.05,
                  "V3": f"rbps={RB}" in r["io_max"], "V4": r["restarted"] is False}
        r["valid"] = all(r["v"].values())
        r["ratio"] = ratio
        r["rate"] = rec_rate(a.sess, r["label"], r["t0"] + WARM, r["t0"] + WARM + DUR) if r["t0"] else None
    bad = [r for r in runs if not r["valid"]]
    p(f"- 실행 {len(runs)}개, 유효 {len(runs) - len(bad)}개" + "".join(f"\n  - 무효 {r['label']} {r['v']} 비율 {r['ratio']}" for r in bad))
    for rep in sorted({r["rep"] for r in runs}):
        s = [r["search_p50"] for r in runs if r["rep"] == rep and r["n"] == 1 and r["search_p50"]]
        if s and max(s) / min(s) > 1.3:
            p(f"- 회차 {rep}: 흔들림 (동시 1 검색 p50 최대/최소 {max(s) / min(s):.2f})")
    ok = [r for r in runs if r["valid"]]
    cnt = defaultdict(int)
    for r in ok:
        cnt[(r["cond"], r["n"])] += 1
    use = [r for r in ok if cnt[(r["cond"], r["n"])] == 3]
    missing = [(c, n) for c in ("D", "R") for n in GRID if cnt[(c, n)] != 3]  # 11/29 수정: 규칙 '판정 불가(무효·칸 부족)'를 반영
    q, p95 = cell_mean(use, "qps"), cell_mean(use, "p95")
    p("\n## 칸별 (3회 평균)\n")
    p("| 조건 | 동시 | QPS | total p95 | search 평균 | fetch 평균 | 질의당 읽기 KB | 장치 읽기 MB/s | 유효 |")
    p("|---|---|---|---|---|---|---|---|---|")
    for c in ("D", "R"):
        for n in GRID:
            rs = [r for r in use if r["cond"] == c and r["n"] == n]
            f = lambda k: float(np.mean([r[k] for r in rs if r.get(k) is not None])) if rs else float("nan")
            p(f"| {c} | {n} | {f('qps'):.1f} | {f('p95'):.1f} | {f('search_mean'):.2f} | {f('fetch_mean'):.2f} | {f('b') / 1024:.1f} | "
              f"{f('rate') / 1e6:.2f} | {cnt[(c, n)]} |")
    p("\n## 판정\n")
    # J1 N_sat (회차·조건)
    nsat = {}
    for rep in sorted({r["rep"] for r in use}):
        for c in ("D", "R"):
            rs = {r["n"]: r["qps"] for r in use if r["rep"] == rep and r["cond"] == c}
            if rs:
                mx = max(rs.values())
                nsat[(rep, c)] = min(n for n, v in rs.items() if v >= 0.9 * mx)
    reps = sorted({k[0] for k in nsat})
    pairs = [(nsat.get((rep, "D")), nsat.get((rep, "R"))) for rep in reps]
    j1 = "판정 불가"
    if len(pairs) == 3 and all(None not in x for x in pairs):
        j1 = "다름" if all(d > r for d, r in pairs) or all(d < r for d, r in pairs) else "다름 아님"
    p(f"- J1 N_sat (회차별 D, R): {pairs} → {j1} (기술용)")
    # J0
    j0 = {}
    for c in ("D", "R"):
        rates = [r["rate"] for r in use if r["cond"] == c and nsat.get((r["rep"], c)) is not None and r["n"] >= nsat[(r["rep"], c)]]
        j0[c] = bool(rates) and all(x is not None and x >= 0.9 * RB for x in rates)
        p(f"- J0 {c}: 포화 구간 장치 읽기 {[None if x is None else round(x / 1e6, 2) for x in rates]} MB/s vs 0.9×rbps {0.9 * RB / 1e6:.2f} → {'성립' if j0[c] else '불성립'}")
    # J4
    def good(c):
        cells = {n: q[(c, n)] for n in GRID if (c, n) in q}
        if not cells:
            return set()
        mx = max(cells.values())
        hi = [n for n, v in cells.items() if v >= 0.9 * mx]
        pmin = min(p95[(c, n)] for n in hi)
        return {n for n in hi if p95[(c, n)] <= 1.2 * pmin}
    gD, gR = good("D"), good("R")
    p(f"- '좋음' 칸: D {sorted(gD)}, R {sorted(gR)}")
    fixed = sorted(gD & gR)
    bD = float(np.mean([r["b"] for r in use if r["cond"] == "D" and r["b"]])) if use else None
    bR = float(np.mean([r["b"] for r in use if r["cond"] == "R" and r["b"]])) if use else None
    beta_ok = []
    if bD and bR:
        for beta in np.geomspace(0.5 * min(bD, bR), 2 * 16 * max(bD, bR), 4000):
            kD = min(GRID, key=lambda g: abs(g - beta / bD))
            kR = min(GRID, key=lambda g: abs(g - beta / bR))
            if kD in gD and kR in gR:
                beta_ok.append((float(beta), kD, kR))
    if fixed:
        j4 = "(가) 고정 상한으로 충분"
    elif beta_ok:
        j4 = "(나) 바이트 예산 필요"
    else:
        j4 = "(다) 둘 다 안 됨"
    p(f"- J4: 두 조건 모두 '좋음'인 고정 k {fixed}; 바이트 예산 β로 되는 범위 "
      + (f"{beta_ok[0][0] / 1024:.0f}~{beta_ok[-1][0] / 1024:.0f}KB (k_D,k_R 예 {beta_ok[0][1:]})" if beta_ok else "없음") + f" → **{j4}**")
    p(f"  - 질의당 읽기: D {bD / 1024 if bD else None:.1f}KB, R {bR / 1024 if bR else None:.1f}KB")
    if missing:
        dec = f"판정 불가(칸 부족: 3회가 아닌 칸 {missing}) → 규칙상 12/1 밤까지 원인 고쳐 1회 재측정"
    elif not (j0["D"] and j0["R"]):
        dec = "J0 불성립 → rbps ×0.5로 한 번 다시 측정(규칙)"
    elif j4.startswith("(나)"):
        dec = "② 진행: 바이트 예산 기반 동시 실행 시제품"
    elif j4.startswith("(가)"):
        dec = "② 버림: 이 rbps 제한·격자에서는 고정 상한 하나로 두 조건 모두 충분"
    else:
        dec = "② 버림: 바이트 예산도 두 조건을 함께 맞추지 못함"
    p(f"\n## 결정: {dec}")
    if a.out:
        open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    x = sp.add_parser("rbps"); x.add_argument("--sess", required=True); x.add_argument("--out", required=True)
    y = sp.add_parser("judge"); y.add_argument("--sess", required=True); y.add_argument("--rbps", required=True); y.add_argument("--out")
    a = ap.parse_args()
    rbps_cmd(a) if a.cmd == "rbps" else judge_cmd(a)
