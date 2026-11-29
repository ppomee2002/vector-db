"""PLAN_w14_e2 v3.3 트랙 M: Milvus evict(tiered storage eviction) 환경 Fetch-only.

한 프로세스로 전체 흐름을 돈다 (중간에 멈추는 조건은 PLAN 그대로):
  0. check_busy → evict off 상태에서 두 본문 컬렉션 load → 기본 메모리(internal_cache_loaded_bytes 합) → release
  1. 예산 1(본문 10%): evict HIGH LOW (Milvus 재시작) → 두 컬렉션 load → watermark 확인
     예비: 문서순 BC1 3회 → 통과 기준·느린 질의 기준 → PLAN에 기록 → 본 실험 5블록 × 12 run → release
  2. 예산 2(본문 5%): (대기 시간 뒤) evict → load → 핵심 4조건 × 3회 → release
  3. 정리(항상): release → evict off(대기 시간이면 재시도) → status, evict show
    PY=/workspace/jaeeun/venv/bin/python
    $PY experiments/w14_e2_trackM.py --out results/w14_e2_M_<시각>          (--backend mock: 스위치·Milvus 없이 흐름 확인)
기존 modules/*는 수정하지 않는다. 측정은 C1LayoutJihyeon(milvus, batch, query_pk_in) + C3 m3 clients 16.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import w14_e2_fetch_only as F  # noqa: E402
import w14_e2_switch as SW  # noqa: E402
import w14_e2_verdict as V  # noqa: E402
from modules.c3_m7 import C3M7Junlim  # noqa: E402
from modules.run_meta import MilvusGuard, RunLock, now_kst, other_user_processes  # noqa: E402

TEXT_FIELD_BYTES = 401.9 * 2**20          # v2 cold 예비: 컬렉션 하나 본문 전체 로드량
GB_TOTAL = 17.18e9
BUDGETS = [("b10", 0.10), ("b05", 0.05)]
MAIN11 = [f"{L}_{c}" for L in ("doc", "rand") for c in ("A1", "A3", "A5", "A6")] + ["doc_A0", "doc_A2", "doc_A4"]
CORE4 = ["rand_A1", "doc_A1", "doc_A3", "doc_A2"]
STEP = 500
log = F.log
STOP = {"flag": False}


class Args:
    backend = "milvus"


def sf(d, loc=None):
    return sum(v for k, v in d.items() if k.startswith("scalar_field/") and (loc is None or k.endswith("/" + loc)))


def snap(env) -> dict:
    ms = env.sampler.scrape_fn()
    s = {"miss": {}, "hit": {}, "loaded": {}, "evicted": 0.0, "hiwm": 0.0, "lowm": 0.0, "cpu_s": None, "start_time": None, "req": {}}
    for name, lb, v in ms:
        k = f'{lb.get("data_type", "")}/{lb.get("location", "")}'
        if name == "internal_cache_cell_access_miss_bytes_total":
            s["miss"][k] = s["miss"].get(k, 0.0) + v
        elif name == "internal_cache_cell_access_hit_bytes_total":
            s["hit"][k] = s["hit"].get(k, 0.0) + v
        elif name == "internal_cache_loaded_bytes":
            s["loaded"][k] = s["loaded"].get(k, 0.0) + v
        elif name == "internal_cache_evicted_bytes_total":
            s["evicted"] += v
        elif name == "internal_cache_high_watermark_bytes" and lb.get("location") == "memory":
            s["hiwm"] = v
        elif name == "internal_cache_low_watermark_bytes" and lb.get("location") == "memory":
            s["lowm"] = v
        elif name == "process_cpu_seconds_total":
            s["cpu_s"] = v
        elif name == "process_start_time_seconds":
            s["start_time"] = v
        elif name == "milvus_proxy_req_count" and lb.get("status") == "total" and lb.get("function_name", "") in SW.DATA_FUNCS:
            kk = f'{lb.get("db_name", "")}/{lb.get("collection_name", "")}/{lb.get("function_name", "")}'
            s["req"][kk] = s["req"].get(kk, 0.0) + v
    s["disk"] = env.sampler.disk_fn()
    s["t"] = time.time()
    return s


def dsnap(a, b, n):
    d = {"sec": b["t"] - a["t"],
         "miss_sf": sf(b["miss"]) - sf(a["miss"]), "miss_all": sum(b["miss"].values()) - sum(a["miss"].values()),
         "hit_sf": sf(b["hit"]) - sf(a["hit"]), "evicted": b["evicted"] - a["evicted"],
         "loaded_sf_at": sf(b["loaded"]), "loaded_all_at": sum(b["loaded"].values()),
         "loop1_bytes": (b["disk"]["loop1"]["read_sectors"] - a["disk"]["loop1"]["read_sectors"]) * 512,
         "loop1_reads": b["disk"]["loop1"]["reads"] - a["disk"]["loop1"]["reads"],
         "sda_bytes": (b["disk"]["sda"]["read_sectors"] - a["disk"]["sda"]["read_sectors"]) * 512,
         "cpu_s": (b["cpu_s"] - a["cpu_s"]) if a["cpu_s"] is not None and b["cpu_s"] is not None else None,
         "restarted": a["start_time"] != b["start_time"],
         "req": {k: v - a["req"].get(k, 0.0) for k, v in b["req"].items() if v - a["req"].get(k, 0.0) > 0}}
    if n:
        d.update(miss_sf_q=d["miss_sf"] / n, evicted_q=d["evicted"] / n, loop1_bytes_q=d["loop1_bytes"] / n)
    return d


async def measured(env, cond_full, qs, marks: list):
    """질의 목록을 연속 처리. 500개 완료마다 스레드에서 메트릭 표본(질의는 멈추지 않음)."""
    layout, cond = cond_full.split("_")
    fn = F.make_fetch_one(env, layout, cond)
    comp, lock = [], threading.Lock()
    ths = []

    def take(tag, n):
        s = snap(env); s["tag"], s["done"] = tag, n
        with lock:
            marks.append(s)

    async def run_one(key):
        r = await fn(key)
        with lock:
            n = len(comp) + 1
            comp.append((n, time.perf_counter(), r.stage_ms.get("fetch", float("nan")), bool(r.error),
                         r.fetch_stats.bytes_returned if r.fetch_stats else 0, int(key[1])))
        if n % STEP == 0 and n < len(qs):
            th = threading.Thread(target=take, args=(f"done{n}", n), daemon=True); th.start(); ths.append(th)
        return r
    keys = [(env.cfg["run"]["query_set"], q) for q in qs]
    t0 = time.perf_counter()
    rr = await C3M7Junlim().run_many(keys, run_one, mode=F.MODE, clients=F.CLIENTS, cap=8, warmup_s=0, duration_s=0,
                                    max_queries=len(keys))
    wall = time.perf_counter() - t0
    for th in ths:
        th.join(timeout=10)
    return rr, comp, wall, t0


async def one_run(env, ctx, cond_full, run_id, *, block=None, slot=None, label="", budget=""):
    out = ctx["out"]
    rd = out / "runs" / run_id
    rd.mkdir(parents=True, exist_ok=True)
    o0 = [] if env.mock else other_user_processes(min_cpu=10.0)
    st0 = await asyncio.to_thread(env.sw.status)
    wm = []
    s_w0 = snap(env)
    await measured(env, cond_full, env.warm, wm)                       # 예열 500
    s_m0 = snap(env); s_m0["tag"], s_m0["done"] = "measure_start", 0
    marks = [s_m0]
    rr, comp, wall, t0 = await measured(env, cond_full, env.measure, marks)
    s_m1 = snap(env); s_m1["tag"], s_m1["done"] = "measure_end", len(rr)
    marks.append(s_m1)
    st1 = await asyncio.to_thread(env.sw.status)
    o1 = [] if env.mock else other_user_processes(min_cpu=10.0)
    marks.sort(key=lambda s: s["done"])
    n = len(rr)
    D = dsnap(s_m0, s_m1, n)
    segs = []
    for a, b in zip(marks[:-1], marks[1:]):
        k = b["done"] - a["done"]
        if k <= 0:
            continue
        seg = comp[a["done"]:b["done"]]
        fe = np.array([c[2] for c in seg if not c[3]])
        ts = t0 if a["done"] == 0 else comp[a["done"] - 1][1]
        dd = dsnap(a, b, k)
        segs.append({"interval": f"{a['done'] + 1}-{b['done']}", "n": k, "qps": k / max(seg[-1][1] - ts, 1e-9),
                     "fetch_p50": F.pct(fe, 50), "fetch_p95": F.pct(fe, 95), "fetch_p99": F.pct(fe, 99),
                     **{x: dd[x] for x in ("miss_sf", "evicted", "loaded_sf_at", "loop1_bytes", "hit_sf")}})
    fe = np.array([c[2] for c in comp if not c[3]])
    thr = ctx.get("slow_ms")
    errs = [r for r in rr if r.error]
    other_req = {k: v for k, v in D["req"].items() if tuple(k.split("/")[:2]) not in env.mine}
    fail = []
    if len(errs) > 0.01 * n:
        fail.append(f"오류율 {len(errs) / n:.2%} > 1%")
    if D["restarted"]:
        fail.append("측정 중 Milvus 재시작")
    if other_req:
        fail.append(f"다른 컬렉션 데이터 요청: {other_req}")
    if o0 or o1:
        fail.append(f"다른 사용자 프로세스: {o0 or o1}")
    if n != len(env.measure):
        fail.append(f"완료 {n}")
    s = {"run_id": run_id, "track": "M", "budget": budget, "cond": cond_full, "block": block, "slot": slot, "label": label,
         "start_kst": now_kst(), "high": ctx.get("high"), "low": ctx.get("low"), "base_mem_bytes": ctx.get("base_mem"),
         "n_done": n, "n_err": len(errs), "wall_s": wall, "qps": n / wall,
         "fetch_p50": F.pct(fe, 50), "fetch_p95": F.pct(fe, 95), "fetch_p99": F.pct(fe, 99),
         "loaded_bytes_q": D["miss_sf_q"], "evicted_bytes_q": D["evicted_q"], "miss_bytes_q": D["miss_all"] / n,
         "loop1_bytes_q": D["loop1_bytes_q"], "sda_bytes_q": D["sda_bytes"] / n,
         "milvus_cpu_cores": (D["cpu_s"] / D["sec"]) if D["cpu_s"] is not None else None,
         "bytes_returned_q": float(np.mean([c[4] for c in comp])),
         "slow_ms": thr,
         "slow_frac": float((fe > thr).mean()) if thr else None,
         "slow_median_ms": float(np.median(fe[fe > thr])) if thr and (fe > thr).any() else None,
         "fast_median_ms": float(np.median(fe[fe <= thr])) if thr and (fe <= thr).any() else None,
         "loaded_at_end": D["loaded_all_at"], "hiwm": s_m1["hiwm"], "lowm": s_m1["lowm"],
         "status_start": {k: st0.get(k) for k in ("memory_current_mb", "anon_mb", "file_mb", "memory_high_raw")},
         "status_end": {k: st1.get(k) for k in ("memory_current_mb", "anon_mb", "file_mb", "memory_high_raw")},
         "warm": dsnap(s_w0, s_m0, len(env.warm)), "segments": segs, "failed": fail}
    F.wjson(rd / "run.json", s)
    with open(rd / "per_query.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["done_order", "q_idx", "t_rel_s", "fetch_ms", "error", "bytes_returned"])
        for c in comp:
            w.writerow([c[0], c[5], f"{c[1] - t0:.4f}", f"{c[2]:.4f}", int(c[3]), c[4]])
    V.append_summary(out / f"runs_summary_{budget}.csv", s)
    log(f"  {run_id}: qps {s['qps']:.0f} p50 {s['fetch_p50']:.2f} p95 {s['fetch_p95']:.1f} p99 {s['fetch_p99']:.1f} "
        f"loaded/q {s['loaded_bytes_q'] / 1024:.0f}KB evicted/q {s['evicted_bytes_q'] / 1024:.0f}KB loop1/q {s['loop1_bytes_q'] / 1024:.1f}KB "
        f"segs miss>0 {[x['miss_sf'] > 0 for x in segs]} evict>0 {[x['evicted'] > 0 for x in segs]} fail {fail}")
    if fail and any("다른" in x for x in fail):
        raise RuntimeError(f"다른 사용자 감지 → 중단: {fail}")
    if STOP["flag"]:
        raise KeyboardInterrupt("signal")
    return s


# ---------------------------------------------------------------------------
def wait_healthy(env, timeout=300):
    if env.mock:
        return True
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen("http://localhost:9091/healthz", timeout=3) as r:
                if b"OK" in r.read():
                    return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    return False


def new_guard(env, targets):
    if env.mock:
        return F.MockGuard(targets)
    return MilvusGuard(env.cfg["milvus"]["uri"], env.cfg["run"]["metrics_url"], targets, allow_preloaded=False)


async def load_both(env, ctx, tag):
    """check_busy → preflight → 두 컬렉션 load → 상태 기록. guard 반환."""
    if not F.check_busy(ctx["out"], env.mock):
        raise RuntimeError(f"{tag}: check_busy 조용함 아님 → 멈춤")
    g = new_guard(env, [F.DOC, F.RAND])
    free, act = await asyncio.to_thread(g.preflight, [F.DOC, F.RAND], 10.0)
    ctx["rep"].setdefault("preflight", {})[tag] = {"ok": free, "reasons": act["busy_reasons"]}
    if not free:
        raise RuntimeError(f"{tag}: preflight 실패 {act['busy_reasons']}")
    t = time.perf_counter()
    await asyncio.to_thread(g.load_needed)
    ctx["guards"].append(g)
    F.wjson(F.STATE_FILE, {"loaded": [F.DOC, F.RAND], "at": now_kst(), "out": str(ctx["out"])})
    await env.aclose()
    env.adapters("A")
    await asyncio.sleep(0 if env.mock else 10)
    s = snap(env)
    st = await asyncio.to_thread(env.sw.status)
    info = {"load_s": time.perf_counter() - t, "loaded_all_bytes": sum(s["loaded"].values()), "loaded_by_type": s["loaded"],
            "hiwm": s["hiwm"], "lowm": s["lowm"], "status": {k: st.get(k) for k in ("memory_current_mb", "anon_mb", "file_mb")}}
    ctx["rep"].setdefault("load_info", {})[tag] = info
    log(f"{tag}: load {info['load_s']:.1f}s loaded {info['loaded_all_bytes'] / 2**20:.1f}MB hiwm {s['hiwm'] / 2**20:.1f}MB "
        f"lowm {s['lowm'] / 2**20:.1f}MB status {info['status']}")
    return g, info


async def release(env, ctx, g):
    rel = await asyncio.to_thread(g.release_safe, 10.0)
    ctx["rep"].setdefault("release", []).append(rel)
    if g in ctx["guards"]:
        ctx["guards"].remove(g)
    if all(r["action"] == "released" for r in rel):
        F.STATE_FILE.unlink(missing_ok=True)
    log("release", [(r["collection"], r["action"]) for r in rel])


def set_evict(env, ctx, high, low, tag):
    if env.mock:
        ctx["rep"].setdefault("evict", []).append({"tag": tag, "high": high, "low": low, "at": now_kst(), "mock": True}); return
    out = SW.evict(env.sw, [f"{high:.4f}", f"{low:.4f}"], log=log)
    ok = wait_healthy(env)
    ctx["rep"].setdefault("evict", []).append({"tag": tag, "high": high, "low": low, "at": now_kst(), "out": out[-300:],
                                               "healthy": ok, "show": SW.evict_show()})
    ctx["last_evict_t"] = time.time()
    if not ok:
        raise RuntimeError("evict 뒤 Milvus healthz 실패")


def ratio(base, frac):
    r = (base + TEXT_FIELD_BYTES * frac) / GB_TOTAL
    hi = round(r, 4)
    return hi, round(hi - 0.0002, 4), r


def slow_rule(prelim_runs, out):
    fes = []
    for rid in prelim_runs:
        fes += [float(r["fetch_ms"]) for r in csv.DictReader(open(out / "runs" / rid / "per_query.csv")) if r["error"] == "0"]
    p50 = float(np.median(fes))
    return int(round(max(5 * p50, 50.0) / 10.0) * 10), p50


def append_plan(text):
    with open(ROOT / "PLAN_w14_e2.md", "a") as f:
        f.write(text)


async def flow(env, ctx):
    rep, out = ctx["rep"], ctx["out"]
    # 0. 기본 메모리 (evict off)
    g, info = await load_both(env, ctx, "base_evict_off")
    base = info["loaded_all_bytes"]
    rep["base_mem_bytes"] = base
    await release(env, ctx, g)
    for bi, (bname, frac) in enumerate(BUDGETS):
        hi, lo, r = ratio(base, frac)
        ctx.update(high=hi, low=lo, base_mem=base)
        rep.setdefault("budgets", {})[bname] = {"frac": frac, "ratio_exact": r, "high": hi, "low": lo, "base_mem_bytes": base,
                                                "budget_bytes": TEXT_FIELD_BYTES * frac, "formula": "(기본 메모리 + 본문 × frac) / 17.18e9"}
        log(f"=== 예산 {bname}: 기본 {base / 2**20:.1f}MB + 본문 {frac:.0%} ({TEXT_FIELD_BYTES * frac / 2**20:.1f}MB) → HIGH {hi} LOW {lo}")
        set_evict(env, ctx, hi, lo, bname)
        g, info2 = await load_both(env, ctx, f"{bname}_after_evict")
        rep["budgets"][bname]["load_info"] = info2
        if not env.mock and info2["hiwm"] <= 0:
            raise RuntimeError(f"{bname}: internal_cache_high_watermark_bytes{{memory}} = 0 → evict 미적용")
        if bi == 0:
            # 예비: 문서순 BC1 3회
            pre = []
            for i in range(3):
                s = await one_run(env, ctx, "doc_A3", f"M_{bname}_pre{i + 1}_doc_A3", label=f"pre{i + 1}", budget=bname)
                pre.append(s)
            cont = all(all(x["miss_sf"] > 0 and x["evicted"] > 0 for x in s["segments"] if x["n"] == STEP) and
                       sum(1 for x in s["segments"] if x["n"] == STEP) == 4 for s in pre)
            aa = {m: float(max(s[m] for s in pre) - min(s[m] for s in pre)) for m in ("fetch_p95", "fetch_p99", "qps", "fetch_p50",
                                                                                     "loaded_bytes_q", "evicted_bytes_q")}
            thr, p50 = slow_rule([s["run_id"] for s in pre], out)
            ctx["slow_ms"] = thr
            rep["prelim"] = {"runs": [{k: s[k] for k in ("run_id", "qps", "fetch_p50", "fetch_p95", "fetch_p99", "loaded_bytes_q",
                                                         "evicted_bytes_q", "loop1_bytes_q", "segments", "failed", "warm")} for s in pre],
                             "continuous_load": cont, "aa_range": aa, "slow_ms": thr, "pooled_p50": p50,
                             "pass": cont and not any(s["failed"] for s in pre)}
            F.wjson(out / "report_M.json", rep)
            (lambda x: None if env.mock else append_plan(x))(f"\n### v3.3 예비 실험 결과로 고정한 값 ({now_kst()} 자동 기록, 본 실험 전)\n"
                        f"- 예산 1(본문 10%): HIGH {hi} / LOW {lo}, 기본 메모리 {base / 2**20:.1f}MB\n"
                        f"- 예비 문서순 BC1 3회: 지속 로드(500개 구간 4개 모두 loaded·evicted 증가) = {cont}\n"
                        f"- A/A 범위(예비 3회 최대−최소): p95 {aa['fetch_p95']:.2f}ms, p99 {aa['fetch_p99']:.2f}ms, QPS {aa['qps']:.1f}\n"
                        f"- **느린 질의 기준 = {thr} ms** (예비 3회 합친 fetch p50 {p50:.2f}ms × 5와 50ms 중 큰 값, 10ms 단위 반올림)\n"
                        f"- 통과 여부: {rep['prelim']['pass']}\n")
            log("prelim", json.dumps({k: rep["prelim"][k] for k in ("continuous_load", "aa_range", "slow_ms", "pass")}, ensure_ascii=False))
            if not rep["prelim"]["pass"]:
                rep["stop"] = "예비 통과 기준 불만족 → 본 실험 안 함"
                await release(env, ctx, g)
                return
            # 예비 run의 slow 지표 다시 계산은 분석 단계에서 per_query로 함
            rep["main"] = {}
            for b in range(1, 6):
                if not F.check_busy(out, env.mock):
                    raise RuntimeError(f"블록 {b} 시작 전 check_busy 조용함 아님 → 중단")
                order = V.block_order(MAIN11, b)
                seen, retry = 0, []
                for i, c in enumerate(order):
                    lab = ""
                    if c == "doc_A3":
                        seen += 1; lab = f"AA{seen}"
                    s = await one_run(env, ctx, c, f"M_{bname}_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}", block=b, slot=i,
                                      label=lab, budget=bname)
                    if s["failed"]:
                        retry.append((i, c, lab))
                for i, c, lab in retry:
                    await one_run(env, ctx, c, f"M_{bname}_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}_retry", block=b, slot=i,
                                  label=lab + "_retry", budget=bname)
                rep["main"][b] = {"order": order, "retried": retry}
                F.wjson(out / "report_M.json", rep)
        else:
            rep["second"] = {}
            for rp in range(1, 4):
                order = list(CORE4); random.Random(20261128 + 100 + rp).shuffle(order)
                for i, c in enumerate(order):
                    await one_run(env, ctx, c, f"M_{bname}_r{rp}_s{i}_{c}", block=rp, slot=i, budget=bname)
                rep["second"][rp] = order
                F.wjson(out / "report_M.json", rep)
        await release(env, ctx, g)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["milvus", "mock"], default="milvus")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def on_sig(signum, frame):
        STOP["flag"] = True
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, on_sig)
    args = Args(); args.backend = "mock" if a.backend == "mock" else "milvus"
    env = F.Env(args, out)
    if env.mock:
        F.asyncio_sleep_scale = 0.03
    rep = {"track": "M", "plan": "PLAN_w14_e2.md v3.3", "start_kst": now_kst(), "clients": F.CLIENTS, "scheduler": F.MODE}
    ctx = {"out": out, "rep": rep, "guards": []}
    lock = None if env.mock else RunLock(F.LOCK_FILE)
    rc = 0
    try:
        if lock:
            lock.acquire({"run": "w14_e2_trackM", "out": str(out)})
        rep["evict_show_start"] = "mock" if env.mock else SW.evict_show()
        env.mine = {("jihyeon", "w13c1_doc"), ("jihyeon", "w13c1_rand")}

        async def go():
            try:
                await flow(env, ctx)
            finally:
                for g in list(ctx["guards"]):
                    try:
                        await release(env, ctx, g)
                    except Exception as e:  # noqa: BLE001
                        rep.setdefault("release_errors", []).append(str(e))
                await env.aclose()
        asyncio.run(go())
    except BaseException as e:  # noqa: BLE001
        rep["exception"] = f"{type(e).__name__}: {e}"; rc = 1
        log("[error]", rep["exception"])
    finally:
        # 정리: (release는 위 finally) → evict off(대기 시간이면 재시도) → status
        if not env.mock:
            try:
                ev = rep.get("evict", [])
                if ev:
                    SW.evict(env.sw, ["off"], log=log)
                    wait_healthy(env)
                rep["evict_off"] = "ok" if ev else "evict 변경 없음"
            except Exception as e:  # noqa: BLE001
                rep["evict_off"] = f"실패: {e} → 수동: ssh capvdb@203.253.145.110 evict off"; rc = rc or 5
            try:
                env.sw.reset()
            except Exception:  # noqa: BLE001
                pass
            rep["evict_show_end"] = SW.evict_show()
            try:
                rep["status_end"] = env.sw.status()
            except Exception as e:  # noqa: BLE001
                rep["status_end"] = str(e)
        rep["switch_history"] = env.sw.history
        rep["end_kst"] = now_kst(); rep["rc"] = rc
        F.wjson(out / "report_M.json", rep)
        if lock:
            lock.release()
    log(f"done rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
