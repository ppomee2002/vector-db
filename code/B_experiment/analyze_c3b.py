"""C3 B 실험 분석 (규칙: C3_B실험_규칙.md, 측정 전 고정). 결과 폴더를 읽기만 한다.
  python analyze_c3b.py fit-k --sess <예비 SESS> --calib calib.json --out k.json
  python analyze_c3b.py judge --sess <본 측정 SESS> --calib calib.json --k k.json --evict "0.106 0.104" --out 결과.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import OrderedDict

import numpy as np

R_BLOCK, N_BLOCK, BLK = 11750, 86, 4 * 1024 * 1024
MIB = 1024 * 1024
WARM, DUR = 15.0, 20.0
LAB = re.compile(r'(\w+)="([^"]*)"')
L: list[str] = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


def combo(key: str) -> str:
    """'name{data_type="x",location="y"}' → 'x/y' (팀 run_meta by_type_location과 같은 형식)."""
    lb = dict(LAB.findall(key))
    return f'{lb.get("data_type", "")}/{lb.get("location", "")}'


def text_combo(calib: dict) -> str:
    d = {k: v for k, v in calib["delta_text"].items() if k.split("{")[0].endswith("internal_cache_cell_access_miss_bytes_total")}
    if not d:
        raise SystemExit("보정 결과에 miss 메트릭 변화가 없음 → T를 정할 수 없음")
    return combo(max(d, key=d.get))


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x))
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, r) / cnt)[inv]


def spearman(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def load_run(sess, row):
    lab, rep, n, rc, out, when = row
    d = os.path.join(sess, "out", os.path.basename(out)) if out else None
    rj = lambda f: json.load(open(os.path.join(d, f), encoding="utf-8")) if d and os.path.exists(os.path.join(d, f)) else None
    tr = list(csv.DictReader(open(os.path.join(sess, "trace", lab + ".csv"), encoding="utf-8"))) \
        if os.path.exists(os.path.join(sess, "trace", lab + ".csv")) else []
    ids = [json.loads(l).get("fetched_ids") or [] for l in open(os.path.join(d, "results.jsonl"), encoding="utf-8")] \
        if d and os.path.exists(os.path.join(d, "results.jsonl")) else []
    q = []
    for r in tr:
        a = float(r["t_acq"])
        s = float(r["search_ms"] or 0) / 1e3
        c = float(r["c2_select_ms"] or 0) / 1e3
        f = float(r["fetch_ms"] or 0) / 1e3
        seq = int(r["seq"])
        q.append(dict(seq=seq, warm=r["is_warmup"] == "1", err=r["error"] == "1", t0=float(r["t0_epoch"]),
                      fs=a + s + c, fe=a + s + c + f, fetch_ms=f * 1e3,
                      blocks=set(i // R_BLOCK for i in (ids[seq] if seq < len(ids) else [])),
                      miss=json.loads(r["miss_json"]) if r.get("miss_json") else None))
    return dict(label=lab, rep=int(rep), n=int(n), rc=int(rc), summary=rj("summary.json"), meta=rj("run_meta.json"),
                q=q, ids_ok=len(ids) == len(tr))


def simulate(q, K):
    """Fetch 시작 순서대로 LRU(용량 K). 블록은 처음 읽는 질의의 Fetch가 끝날 때 캐시에 들어감. 결과: seq → (미스 블록 수, 대기 여부)."""
    lru: OrderedDict = OrderedDict()
    loading: dict = {}
    out = {}
    for x in sorted((x for x in q if not x["err"]), key=lambda z: z["fs"]):
        for b, te in sorted(((b, te) for b, te in loading.items() if te <= x["fs"]), key=lambda z: z[1]):
            del loading[b]
            lru[b] = 1
            lru.move_to_end(b)
            while len(lru) > K:
                lru.popitem(last=False)
        miss = wait = 0
        for b in x["blocks"]:
            if b in lru:
                lru.move_to_end(b)
            elif b in loading:
                wait += 1
            else:
                miss += 1
                loading[b] = x["fe"]
        out[x["seq"]] = (miss, wait > 0)
    return out


def ok_key(k):
    return not k.startswith("_") and k.split("{")[0].endswith("internal_cache_cell_access_miss_bytes_total")


def meas_miss(x, T):
    return sum(v for k, v in (x["miss"] or {}).items() if ok_key(k) and combo(k) == T)


def all_miss(x):
    return sum(v for k, v in (x["miss"] or {}).items() if ok_key(k))


def fit_k(a):
    calib = json.load(open(a.calib, encoding="utf-8"))
    T = text_combo(calib)
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(a.sess, "runs.tsv"), encoding="utf-8")]
    run = load_run(a.sess, rows[0])
    if any((x["miss"] or {}).get("_error") for x in run["q"]):
        raise SystemExit("예비 실행 miss_json에 _error 있음 → K를 정하지 않음")
    whole = ((run["meta"] or {}).get("milvus_metrics_delta") or {}).get("cache_cell_access_miss_bytes")
    pq = sum(all_miss(x) for x in run["q"])
    if not whole or abs(pq - whole) / whole > 0.10:
        raise SystemExit(f"예비 실행 질의별 합 {pq} vs 전체 {whole} 차이 10% 초과 → K를 정하지 않음")
    tot = sum(meas_miss(x, T) for x in run["q"])
    best = None
    for K in range(1, N_BLOCK + 1):
        sim = simulate(run["q"], K)
        pred = sum(m for m, _ in sim.values()) * BLK
        if best is None or abs(pred - tot) < best[1]:
            best = (K, abs(pred - tot), pred)
    K = best[0]
    sim = simulate(run["q"], K)
    meas = [x for x in run["q"] if not x["warm"] and not x["err"]]
    frac = np.mean([sim[x["seq"]][0] > 0 for x in meas]) if meas else None
    res = {"K": K, "T": T, "measured_T_miss_total": tot, "model_miss_total": best[2], "pilot": run["label"],
           "predicted_miss_fraction_at_K": frac, "n_queries": len(run["q"])}
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


def s0cmd(a):
    """보정 실행(교체 끔, 동시 1·4·8 한 번씩)의 실행기 검색 p50을 동시 수별로 저장."""
    out = {}
    for l in open(os.path.join(a.sess, "runs.tsv"), encoding="utf-8"):
        lab, rep, n, rc, o, when = l.rstrip("\n").split("\t")
        sj = json.load(open(os.path.join(a.sess, "out", os.path.basename(o), "summary.json"), encoding="utf-8"))
        out[n] = sj["stage_ms"]["search"]["p50"]
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(out)


def judge(a):
    calib = json.load(open(a.calib, encoding="utf-8"))
    kj = json.load(open(a.k, encoding="utf-8"))
    T, K = text_combo(calib), int(kj["K"])
    s0 = {int(k): float(v) for k, v in json.load(open(a.s0, encoding="utf-8")).items()}
    want = a.evict.split()
    p(f"# C3 B 실험 결과 (analyze_c3b.py) — {a.sess}\n")
    p(f"- 설정 evict {a.evict}, 본문 조합 T = {T}, K = {K} (예비 {kj['pilot']}, 예측 미스 비율 {kj['predicted_miss_fraction_at_K']}), s0(동시 수별 교체 끔 검색 p50) = {s0}")
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(a.sess, "runs.tsv"), encoding="utf-8")]
    runs = [load_run(a.sess, r) for r in rows]
    mm = []
    for f in ("mmap_start.txt", "mmap_end.txt"):
        t = open(os.path.join(a.sess, f), encoding="utf-8").read() if os.path.exists(os.path.join(a.sess, f)) else ""
        mm.append(bool(re.search(r"mmap\.enabled'?\s*[:=]\s*'?true", t, re.I)))
    p(f"- V7 인덱스 mmap=True (시작/끝): {mm}")
    for r in runs:
        s, m = r["summary"] or {}, r["meta"] or {}
        srd = m.get("storage_read_delta") or {}
        bt = srd.get("by_type_location") or {}
        ev = [open(os.path.join(a.sess, f"{r['label']}.evict_{w}.txt"), encoding="utf-8").read()
              if os.path.exists(os.path.join(a.sess, f"{r['label']}.evict_{w}.txt")) else "" for w in ("before", "after")]
        v = {"V1": r["rc"] == 0 and s.get("n_error", 1) == 0,
             "V2": srd.get("milvus_restarted") is False,
             "V3": bt.get(T, 0) > MIB,
             "V4": all(all(x in e for x in want) for e in ev),
             "V5": (s.get("stage_ms", {}).get("search", {}).get("p50") or 1e9) <= 1.5 * s0.get(r["n"], 0),
             "V6": sum(val for k, val in bt.items() if k != T) <= MIB,
             "V7": all(mm), "ids": r["ids_ok"]}
        r["valid"] = all(v.values())
        r["v"] = v
        whole = (m.get("milvus_metrics_delta") or {}).get("cache_cell_access_miss_bytes")
        r["whole_miss"] = whole
        if r["n"] == 1:
            pq = sum(all_miss(x) for x in r["q"])
            r["label_ok"] = whole is not None and whole > 0 and abs(pq - whole) / whole <= 0.10
            r["pq_sum"] = pq
        sim = simulate(r["q"], K)
        r["sim"] = sim
        pred_bytes = sum(mb for mb, _ in sim.values()) * BLK
        r["transfer_ok"] = whole is not None and whole > 0 and abs(pred_bytes - whole) / whole <= 0.25
        r["pred_bytes"] = pred_bytes
        p(f"- {r['label']}: 유효 {r['valid']} {v} | QPS {s.get('qps')} | 측정 구간 T miss {bt.get(T, 0) / 1e6:.1f}MB | 검색 p50 "
          f"{(s.get('stage_ms', {}).get('search', {}) or {}).get('p50')} | 전체 miss {None if whole is None else round(whole / 1e6, 1)}MB, "
          f"예측 {pred_bytes / 1e6:.1f}MB (전이 {r['transfer_ok']})" + (f" | 질의별 합 {r['pq_sum'] / 1e6:.1f}MB (라벨 {r['label_ok']})" if r["n"] == 1 else ""))

    gaps = []
    for r in runs:
        tr = list(csv.DictReader(open(os.path.join(a.sess, "trace", r["label"] + ".csv"), encoding="utf-8")))
        gaps += [(float(t["t_done"]) - float(t["t_acq"])) * 1e3 - sum(float(t[k] or 0) for k in ("search_ms", "c2_select_ms", "fetch_ms"))
                 for t in tr]
    if gaps:
        p(f"- Fetch 시작 근사 오차 (t_done − t_acq − 단계 합): p50 {np.percentile(gaps, 50):.2f}ms, p99 {np.percentile(gaps, 99):.2f}ms")
    p("- 동시 1 측정 구간 질의 수: " + ", ".join(f"{r['label']} {sum(1 for x in r['q'] if not x['warm'])}" for r in runs if r["n"] == 1))
    p("\n## 판정\n")
    c1 = [r for r in runs if r["n"] == 1 and r["valid"] and r["label_ok"]]
    one = "판정 불가"
    fr = []
    if len(c1) == 3:
        for r in c1:
            meas = [x for x in r["q"] if not x["warm"] and not x["err"]]
            fr.append(float(np.mean([meas_miss(x, T) >= MIB for x in meas])) if meas else float("nan"))
        one = "충족" if all(0.10 <= f <= 0.90 for f in fr) else "불충족"
    p(f"- ① 섞임: 측정 미스 비율 {[round(f, 3) for f in fr]} → **{one}**" + ("  (90% 초과 있음 → 규칙상 S2 실행 조건)" if any(f > 0.9 for f in fr) else ""))
    two = "판정 불가"
    det = []
    if len(c1) == 3:
        oks = []
        for r in c1:
            meas = [x for x in r["q"] if not x["warm"] and not x["err"]]
            act = np.array([meas_miss(x, T) >= MIB for x in meas])
            pm = np.array([r["sim"][x["seq"]][0] for x in meas])
            pred = pm > 0
            if len(meas) < 100 or act.sum() < 20 or (~act).sum() < 20:
                det.append(f"{r['label']}: 표본 부족 (n={len(meas)}, 미스 {int(act.sum())}, 적중 {int((~act).sum())})")
                oks.append(None)
                continue
            tpr = (pred & act).sum() / act.sum()
            tnr = (~pred & ~act).sum() / (~act).sum()
            bal = (tpr + tnr) / 2
            prec_hit = (~pred & ~act).sum() / max(1, (~pred).sum())
            sp = spearman(pm, [meas_miss(x, T) for x in meas])
            ok = bal >= 0.8 and prec_hit >= 0.9 and sp is not None and sp >= 0.5
            oks.append(ok)
            det.append(f"{r['label']}: 균형 정확도 {bal:.3f}, 예측 적중 중 실제 적중 {prec_hit:.3f} (예측 적중 {int((~pred).sum())}개), "
                       f"Spearman {None if sp is None else round(sp, 3)}, n={len(meas)}")
        two = "판정 불가" if any(o is None for o in oks) else ("충족" if all(oks) else "불충족")
    for d in det:
        p(f"  - {d}")
    p(f"- ② 예측(Fetch 직전, LRU K={K}): **{two}**")
    three = "판정 불가"
    det = []
    c8 = [r for r in runs if r["n"] == 8 and r["valid"] and r["transfer_ok"]]
    if two == "충족" and len(c8) == 3:
        oks = []
        for r in c8:
            q = [x for x in r["q"] if not x["err"]]
            t0 = q[0]["t0"] if q else 0
            lo, hi = t0 + WARM, t0 + WARM + DUR
            misses = [x for x in q if r["sim"][x["seq"]][0] > 0 or r["sim"][x["seq"]][1]]  # 대기(읽는 중 블록)도 '캐시에 없음' → 예측 미스
            hits = [x for x in q if r["sim"][x["seq"]][0] == 0 and not r["sim"][x["seq"]][1] and not x["warm"]]
            ms, ft = [], []
            for h in hits:
                m = sum(1 for y in misses if y["fs"] < h["fe"] and y["fe"] > h["fs"] and not (y["blocks"] & h["blocks"]))
                ms.append(m)
                ft.append(h["fetch_ms"])
            if len(hits) < 100:
                det.append(f"{r['label']}: 예측 적중 {len(hits)}개 < 100")
                oks.append(None)
                continue
            p33, p67 = np.percentile(ms, 100 / 3), np.percentile(ms, 200 / 3)
            if p33 == p67:
                det.append(f"{r['label']}: m 33·67백분위값이 같음({p33}) → 판정 불가")
                oks.append(None)
                continue
            lo_m = [f for m, f in zip(ms, ft) if m <= p33]
            hi_m = [f for m, f in zip(ms, ft) if m >= p67]
            ratio = np.median(hi_m) / np.median(lo_m)
            sp = spearman(ms, ft)
            ok = sp is not None and sp >= 0.3 and ratio >= 1.5
            oks.append(ok)
            det.append(f"{r['label']}: 예측 적중 {len(hits)}개, m 범위 {min(ms)}~{max(ms)}, Spearman {None if sp is None else round(sp, 3)}, "
                       f"상위/하위 1/3 중앙값 {np.median(hi_m):.1f}/{np.median(lo_m):.1f}ms = {ratio:.2f}")
        three = "판정 불가" if any(o is None for o in oks) else ("충족" if all(oks) else "불충족")
    elif two != "충족":
        det.append("② 충족이 아니라 ③은 판정하지 않음")
    else:
        det.append(f"유효·전이 통과 동시 8 실행 {len(c8)}개 (3개 필요)")
    for d in det:
        p(f"  - {d}")
    p("  - 백분위: np.percentile 기본(linear 보간), m은 정수")
    p(f"- ③ 방해: **{three}**")
    for r in [r for r in runs if r["n"] == 4]:
        p(f"  - (기록) {r['label']}: QPS {(r['summary'] or {}).get('qps')}, 유효 {r['valid']}")
    vals = (one, two, three)
    if all(x == "충족" for x in vals):
        dec = "진행 (이 설정에서 ①②③ 모두 충족)"
    elif any(x == "불충족" for x in vals):
        dec = "이 설정에서 불충족 항목 있음 → 실행한 모든 설정이 이렇다면 버림 (S2 조건이면 S2 결과까지 본 뒤 결정)"
    else:
        dec = "판정 불가 포함 → 규칙대로 11/30 밤까지 원인 고쳐 1회 재측정"
    p(f"\n## 결정 (이 설정): {dec}")
    if a.out:
        open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fit-k")
    f.add_argument("--sess", required=True); f.add_argument("--calib", required=True); f.add_argument("--out", required=True)
    j = sp.add_parser("judge")
    j.add_argument("--sess", required=True); j.add_argument("--calib", required=True); j.add_argument("--k", required=True)
    j.add_argument("--evict", required=True); j.add_argument("--s0", required=True); j.add_argument("--out")
    z = sp.add_parser("s0")
    z.add_argument("--sess", required=True); z.add_argument("--out", required=True)
    a = ap.parse_args()
    {"fit-k": fit_k, "judge": judge, "s0": s0cmd}[a.cmd](a)
