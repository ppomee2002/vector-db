"""PLAN_w14_e2 v3.0 판정 공용 모듈 (트랙 F, M).

- block_order: 블록 b의 조건 순서 = random.Random(20261128 + b).shuffle(조건 + [doc_A3])  (A/A = doc_A3 두 번)
- analyze: 블록별 차이 d_b, A/A 범위(블록별 |AA1−AA2| 최댓값, 예비 범위가 있으면 큰 값), "차이 있음" =
  5개(또는 주어진 블록 수) 모두 같은 부호 AND |median(d_b)| > A/A 범위. 상호작용은 2 × A/A 범위.
- 문서순 BC1 값은 AA1을 쓴다. 무효 run(failed 비어 있지 않음)은 같은 블록·조건의 _retry가 있으면 그것으로 바꾼다.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np

METRICS = {
    "F": ["qps", "fetch_p50", "fetch_p95", "fetch_p99", "dev_read_bytes_q", "dev_reads_q", "app_req_q", "app_bytes_q",
          "bytes_returned_q", "sda_read_bytes_q"],
    "M": ["qps", "fetch_p50", "fetch_p95", "fetch_p99", "loaded_bytes_q", "evicted_bytes_q", "miss_bytes_q", "loop1_bytes_q",
          "slow_frac", "slow_median_ms", "fast_median_ms", "bytes_returned_q"],
}
IO_METRIC = {"F": "dev_read_bytes_q", "M": "loaded_bytes_q"}
COMPARE = [("1_randA1_vs_docBC1", "rand_A1"), ("2_docA1_vs_docBC1", "doc_A1"), ("3_docA2_vs_docBC1", "doc_A2"),
           ("4_docA4_vs_docBC1", "doc_A4")]
LADDER = [("1 무작위 A1 (비열등 품질 기준)", "rand_A1"), ("2 무작위 A5 (읽기 예산·집합 변화)", "rand_A5"),
          ("3 문서순 A5 (같은 ANN 집합의 배치 효과)", "doc_A5"), ("4 문서순 A6 (같은 chunk 수에서 이웃 접근 효과)", "doc_A6"),
          ("5 문서순 BC1 (같은 chunk 수에서 BC1 선택 효과)", "doc_A3")]
PRED_BLOCKS = {"rand_A1": 21.86, "rand_A5": 20.25, "doc_A5": 15.02, "doc_A6": 9.38, "doc_A3": 9.29,
               "doc_A1": 16.62, "doc_A2": 9.67, "doc_A4": 9.98, "doc_A0": 8.79, "rand_A0": 10.94, "rand_A2": 23.87,
               "rand_A3": 20.28, "rand_A4": 28.26, "rand_A6": 20.27}
PRED_REQ = {"rand_A1": 20.00, "rand_A5": 18.52, "doc_A5": 11.26, "doc_A6": 6.83, "doc_A3": 6.80, "doc_A1": 12.66,
            "doc_A2": 6.83, "doc_A4": 6.80, "doc_A0": 6.90, "rand_A0": 10.00, "rand_A2": 21.80, "rand_A3": 18.52,
            "rand_A4": 25.81, "rand_A6": 18.52}


def block_order(conds, b):
    o = list(conds) + ["doc_A3"]
    random.Random(20261128 + b).shuffle(o)
    return o


def append_summary(path: Path, s: dict):
    flat = {k: v for k, v in s.items() if not isinstance(v, (dict, list)) or k == "failed"}
    flat["failed"] = json.dumps(s.get("failed", []), ensure_ascii=False)
    new = not path.exists()
    if new:
        hdr = list(flat)
    else:
        with open(path) as f:
            hdr = next(csv.reader(f))
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in flat.items()})


def load_rows(path: Path):
    rows = list(csv.DictReader(open(path)))
    return [r for r in rows if r.get("block") not in ("", "None", None)]


def table(rows, metrics):
    """{block: {key: {metric: value}}}, key = cond 또는 'AA2'."""
    by = {}
    for r in rows:
        b = int(r["block"])
        lab = r.get("label", "") or ""
        base = lab.replace("_retry", "")
        key = "AA2" if base == "AA2" else r["cond"]
        is_retry = lab.endswith("_retry")
        failed = r.get("failed", "[]") not in ("[]", "", None)
        cur = by.setdefault(b, {}).get(key)
        if cur is not None and not is_retry:
            continue
        if failed and not is_retry and cur is None:
            by[b][key] = {"_invalid": True}
            continue
        if failed and is_retry:
            by[b][key] = {"_invalid": True}
            continue
        by[b][key] = {m: float(r[m]) if r.get(m) not in ("", "None", None) else np.nan for m in metrics}
    return by


def analyze(path: Path, track: str, prelim_aa: dict | None = None, conds_required=None):
    rows = load_rows(path)
    mets = METRICS[track]
    T = table(rows, mets)
    blocks = sorted(T)
    val = lambda b, k, m: T[b].get(k, {}).get(m, np.nan)  # noqa: E731
    out = {"track": track, "blocks": blocks, "n_blocks": len(blocks), "aa": {}, "means": {}, "compare": {}, "ladder": {},
           "interaction": {}, "invalid": [(b, k) for b in blocks for k, v in T[b].items() if v.get("_invalid")]}
    conds = sorted({k for b in blocks for k in T[b] if k != "AA2"})
    for k in conds + ["AA2"]:
        out["means"][k] = {m: float(np.nanmean([val(b, k, m) for b in blocks])) for m in mets}
        out["means"][k]["per_block"] = {m: [val(b, k, m) for b in blocks] for m in mets}
    for m in mets:
        aa = [abs(val(b, "doc_A3", m) - val(b, "AA2", m)) for b in blocks]
        r_main = float(np.nanmax(aa)) if aa else np.nan
        r_pre = (prelim_aa or {}).get(m)
        out["aa"][m] = {"per_block_abs": aa, "range_main": r_main, "range_prelim": r_pre,
                        "delta": float(max(r_main, r_pre)) if r_pre is not None else r_main}

    def judge(d, thr):
        d = np.array(d, float)
        if np.isnan(d).any():
            return "판정 불가(빈 값)"
        med = float(np.median(d))
        if (d == 0).all():
            return "차이 없음(0)"
        same = (d > 0).all() or (d < 0).all()
        if same and abs(med) > thr:
            return "차이 있음"
        return "차이 없음(A/A 범위 안)" if same else "불일치(부호 섞임)"

    for name, other in COMPARE:
        if other not in conds:
            continue
        res = {}
        for m in mets:
            d = [val(b, "doc_A3", m) - val(b, other, m) for b in blocks]
            base = float(np.nanmedian([val(b, other, m) for b in blocks]))
            res[m] = {"d_per_block": d, "median_d": float(np.nanmedian(d)), "rel": float(np.nanmedian(d) / base) if base else None,
                      "docBC1_mean": out["means"]["doc_A3"][m], "other_mean": out["means"][other][m],
                      "delta": out["aa"][m]["delta"], "verdict": judge(d, out["aa"][m]["delta"])}
        out["compare"][name] = res
    # 목표 (①)
    c1 = out["compare"].get("1_randA1_vs_docBC1")
    if c1:
        io = IO_METRIC[track]
        out["goal_1"] = {"io_metric": io, "io_rel": c1[io]["rel"], "io_goal_le_-30pct": (c1[io]["rel"] or 0) <= -0.30,
                         "io_verdict": c1[io]["verdict"],
                         "qps_rel": c1["qps"]["rel"], "qps_goal_ge_+10pct": (c1["qps"]["rel"] or 0) >= 0.10, "qps_verdict": c1["qps"]["verdict"],
                         "p95_rel": c1["fetch_p95"]["rel"], "p95_goal_le_-10pct": (c1["fetch_p95"]["rel"] or 0) <= -0.10,
                         "p95_verdict": c1["fetch_p95"]["verdict"]}
    # 사다리
    if all(k in conds for _, k in LADDER):
        steps = []
        for i, (nm, k) in enumerate(LADDER):
            st = {"step": nm, "cond": k, "pred_blocks": PRED_BLOCKS.get(k), "pred_requests": PRED_REQ.get(k),
                  "mean": {m: out["means"][k][m] for m in mets}}
            if i > 0:
                prev = LADDER[i - 1][1]
                st["delta"] = {}
                for m in mets:
                    d = [val(b, k, m) - val(b, prev, m) for b in blocks]
                    st["delta"][m] = {"median_d": float(np.nanmedian(d)), "d_per_block": d, "verdict": judge(d, out["aa"][m]["delta"])}
            steps.append(st)
        out["ladder"] = steps
    # 상호작용
    if all(k in conds for k in ("doc_A3", "rand_A3", "doc_A5", "rand_A5", "doc_A6", "rand_A6")):
        for nm, x, y in (("E_BC1-E_A5", "A3", "A5"), ("E_A6-E_A5", "A6", "A5")):
            res = {}
            for m in mets:
                E = lambda c, b: val(b, f"rand_{c}", m) - val(b, f"doc_{c}", m)  # noqa: E731
                d = [E(x, b) - E(y, b) for b in blocks]
                res[m] = {"median": float(np.nanmedian(d)), "d_per_block": d, "threshold": 2 * out["aa"][m]["delta"],
                          "verdict": judge(d, 2 * out["aa"][m]["delta"])}
            out["interaction"][nm] = res
    return out


def fmt(v, m):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if m.endswith("bytes_q"):
        return f"{v / 1024:.1f}KB"
    if m in ("slow_frac",):
        return f"{v * 100:.2f}%"
    return f"{v:.2f}" if abs(v) < 1000 else f"{v:.0f}"


def render(res, track):
    mets = METRICS[track]
    L = [f"# 트랙 {track} 판정 (블록 {res['n_blocks']}개)", "", "## A/A 범위 (블록별 |AA1−AA2| 최댓값)", "| 지표 | 범위 | 예비 범위 | 사용 δ |", "|---|---|---|---|"]
    for m in mets:
        a = res["aa"][m]
        L.append(f"| {m} | {fmt(a['range_main'], m)} | {fmt(a['range_prelim'], m) if a['range_prelim'] is not None else '-'} | {fmt(a['delta'], m)} |")
    L += ["", "## 핵심 비교 (d = 문서순 BC1 − 비교 조건)"]
    for name, res_c in res["compare"].items():
        L += ["", f"### {name}", "| 지표 | 문서순 BC1 | 비교 | median d | 상대 | 블록별 d | 판정 |", "|---|---|---|---|---|---|---|"]
        for m in mets:
            c = res_c[m]
            L.append(f"| {m} | {fmt(c['docBC1_mean'], m)} | {fmt(c['other_mean'], m)} | {fmt(c['median_d'], m)} | "
                     f"{(c['rel'] or 0) * 100:+.1f}% | {', '.join(fmt(x, m) for x in c['d_per_block'])} | {c['verdict']} |")
    if res.get("goal_1"):
        g = res["goal_1"]
        L += ["", "## 목표 (①)", f"- I/O({g['io_metric']}) {g['io_rel'] * 100:+.1f}% (목표 ≤ −30%: {g['io_goal_le_-30pct']}, {g['io_verdict']})",
              f"- QPS {g['qps_rel'] * 100:+.1f}% (목표 ≥ +10%: {g['qps_goal_ge_+10pct']}, {g['qps_verdict']})",
              f"- p95 {g['p95_rel'] * 100:+.1f}% (목표 ≤ −10%: {g['p95_goal_le_-10pct']}, {g['p95_verdict']})"]
    if res.get("ladder"):
        io = IO_METRIC[track]
        L += ["", "## 사다리 (기여 분석용, 동일 품질 비교 아님)", f"| 단계 | 예측 블록 | 예측 요청 | {io} | 앱 요청/q | p95 | QPS | Δ{io} 판정 |", "|---|---|---|---|---|---|---|---|"]
        for st in res["ladder"]:
            mm = st["mean"]
            dv = st.get("delta", {}).get(io, {})
            L.append(f"| {st['step']} | {st['pred_blocks']} | {st['pred_requests']} | {fmt(mm[io], io)} | "
                     f"{fmt(mm.get('app_req_q', np.nan), 'x')} | {fmt(mm['fetch_p95'], 'x')} | {fmt(mm['qps'], 'x')} | "
                     f"{(fmt(dv.get('median_d'), io) + ' ' + dv.get('verdict', '')) if dv else ''} |")
    if res.get("interaction"):
        L += ["", "## 상호작용 (E_x = 무작위 − 문서순, 기준 2δ)", "| 지표 | E_BC1−E_A5 | 판정 | E_A6−E_A5 | 판정 |", "|---|---|---|---|---|"]
        for m in mets:
            a, b = res["interaction"]["E_BC1-E_A5"][m], res["interaction"]["E_A6-E_A5"][m]
            L.append(f"| {m} | {fmt(a['median'], m)} | {a['verdict']} | {fmt(b['median'], m)} | {b['verdict']} |")
    L += ["", f"무효 run: {res['invalid']}"]
    return "\n".join(L)
