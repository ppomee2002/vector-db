"""C2 확인 실험 판정 (규칙: C3_C2확인실험_규칙.md). analyze_c3c.py(95068ffe)의 load·rec_rate를 그대로 씀.
사용: python judge_c3c2.py --sess <세션 폴더> --rbps 15207236 [--out 결과.md]
"""
import argparse, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_c3c as A

GRID = [1, 2, 3, 4, 8]
L = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); L.append(s)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sess", required=True); ap.add_argument("--rbps", type=int, required=True); ap.add_argument("--out")
    a = ap.parse_args(); RB = a.rbps
    runs = [r for r in A.load(a.sess) if r["n"] in GRID]
    p(f"# C2 확인 실험 판정 (judge_c3c2.py) — {a.sess}\n")
    for r in runs:
        ratio = (r["disk_bytes"] / r["app_bytes"]) if r["disk_bytes"] and r["app_bytes"] else None
        r["ratio"] = ratio
        r["rate"] = A.rec_rate(a.sess, r["label"], r["t0"] + A.WARM, r["t0"] + A.WARM + A.DUR) if r["t0"] else None
        r["v"] = {"V1": r["rc"] == 0 and r["n_err"] == 0, "V2": ratio is not None and 0.95 <= ratio <= 1.05,
                  "V3": f"7:1 rbps={RB}" in r["io_max"] or (f"rbps={RB}" in r["io_max"] and "7:1" in r["io_max"]),
                  "V4": r["restarted"] is False}
    # V5: 같은 칸(V1~V4 통과)에서 두 번째로 작은 검색 p50의 1.3배 초과면 무효
    med = {}
    for c in ("D", "R"):
        for n in GRID:
            s = [r["search_p50"] for r in runs if r["cond"] == c and r["n"] == n and r["search_p50"] and all(r["v"].values())]
            s = sorted(s); med[(c, n)] = float(s[1] if len(s) >= 2 else s[0]) if s else None
    for r in runs:
        m = med.get((r["cond"], r["n"]))
        r["v"]["V5"] = m is not None and r["search_p50"] is not None and r["search_p50"] <= 1.3 * m
        r["valid"] = all(r["v"].values())
    bad = [r for r in runs if not r["valid"]]
    p(f"- 실행 {len(runs)}개, 유효 {len(runs) - len(bad)}개" + "".join(
        f"\n  - 무효 {r['label']} " + ",".join(k for k, v in r["v"].items() if not v) +
        f" (검색 p50 {r['search_p50']}, 칸 기준(두 번째로 작은 값) {med.get((r['cond'], r['n']))})" for r in bad))
    ok = [r for r in runs if r["valid"]]
    cnt = defaultdict(int)
    for r in ok: cnt[(r["cond"], r["n"])] += 1
    missing = [(c, n) for c in ("D", "R") for n in GRID if cnt[(c, n)] < 3]
    q, p95, b = {}, {}, {}
    for c in ("D", "R"):
        for n in GRID:
            rs = [r for r in ok if r["cond"] == c and r["n"] == n]
            if rs:
                q[(c, n)] = float(np.median([r["qps"] for r in rs])); p95[(c, n)] = float(np.median([r["p95"] for r in rs]))
        bs = [r["b"] for r in ok if r["cond"] == c and r["b"]]
        b[c] = float(np.mean(bs)) if bs else None
    p("\n## 칸별 (유효 실행 중앙값)\n")
    p("| 조건 | 동시 | QPS | total p95 | 회차별 QPS | 회차별 p95 | 유효 수 |")
    p("|---|---|---|---|---|---|---|")
    for c in ("D", "R"):
        for n in GRID:
            rs = sorted([r for r in runs if r["cond"] == c and r["n"] == n], key=lambda r: r["rep"])
            p(f"| {c} | {n} | {q.get((c, n), float('nan')):.1f} | {p95.get((c, n), float('nan')):.1f} | "
              + " ".join(f"{r['qps']:.0f}{'' if r['valid'] else '*'}" for r in rs) + " | "
              + " ".join(f"{r['p95']:.1f}{'' if r['valid'] else '*'}" for r in rs if r['p95'] is not None) + f" | {cnt[(c, n)]} |")
    p("(* = 무효 실행, 중앙값에 안 씀)")
    p("\n## 판정\n")
    if missing:
        dec = f"판정 불가(유효 3개 미만 칸 {missing}) → 재측정하지 않음, 이번 주 ② 안 함"
        p(f"## 결정: {dec}"); return finish(a)
    j0 = {}
    for c in ("D", "R"):
        rates = [r["rate"] for r in ok if r["cond"] == c and r["n"] == 8]
        j0[c] = bool(rates) and all(x is not None and x >= 0.9 * RB for x in rates)
        p(f"- J0 {c} 동시 8 장치 읽기 {[None if x is None else round(x / 1e6, 2) for x in rates]} MB/s vs {0.9 * RB / 1e6:.2f} → {'성립' if j0[c] else '불성립'}")
    if not (j0["D"] and j0["R"]):
        p("## 결정: 판정 불가(J0 불성립) → 재측정하지 않음, 이번 주 ② 안 함"); return finish(a)
    def good(c):
        mx = max(q[(c, n)] for n in GRID); hi = [n for n in GRID if q[(c, n)] >= 0.9 * mx]
        pmin = min(p95[(c, n)] for n in hi)
        return {n for n in hi if p95[(c, n)] <= 1.2 * pmin}
    gD, gR = good("D"), good("R")
    p(f"- '좋음' 칸: D {sorted(gD)}, R {sorted(gR)}")
    fixed = sorted(gD & gR)
    beta_ok = []
    for beta in np.geomspace(0.5 * min(b.values()), 2 * 8 * max(b.values()), 4000):
        kD = min(GRID, key=lambda g: abs(g - beta / b["D"])); kR = min(GRID, key=lambda g: abs(g - beta / b["R"]))
        if kD in gD and kR in gR: beta_ok.append((float(beta), kD, kR))
    j = "(가) 고정 상한으로 충분" if fixed else ("(나) 바이트 예산 필요" if beta_ok else "(다) 둘 다 안 됨")
    p(f"- 공통 고정 k {fixed}; β 범위 " + (f"{beta_ok[0][0] / 1024:.0f}~{beta_ok[-1][0] / 1024:.0f}KB (k_D,k_R 예 {beta_ok[0][1:]})" if beta_ok else "없음")
      + f"; 질의당 읽기 D {b['D'] / 1024:.1f}KB R {b['R'] / 1024:.1f}KB → **{j}**")
    p("\n### 기술(판정 외): 회차별 '좋음' 집합 (그 회차 유효 실행만, 칸이 다 있을 때)")
    for rep in sorted({r["rep"] for r in ok}):
        out = []
        for c in ("D", "R"):
            rs = {r["n"]: r for r in ok if r["rep"] == rep and r["cond"] == c}
            if len(rs) < len(GRID): out.append(f"{c} 칸 부족"); continue
            mx = max(x["qps"] for x in rs.values()); hi = [n for n in GRID if rs[n]["qps"] >= 0.9 * mx]
            pm = min(rs[n]["p95"] for n in hi); out.append(f"{c} {[n for n in hi if rs[n]['p95'] <= 1.2 * pm]}")
        p(f"- 회차 {rep}: " + ", ".join(out))
    dec = {"(나)": "② 시제품 진행 제안", "(가)": "② 버림: 고정 상한 하나로 충분", "(다)": "② 버림: 바이트 예산으로도 못 맞춤"}[j[:3]]
    p(f"\n## 결정: {dec}")
    finish(a)

def finish(a):
    if a.out: open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")

if __name__ == "__main__":
    main()
