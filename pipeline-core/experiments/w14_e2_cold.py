"""PLAN_w14_e2 변경 기록 (2026-11-28 18:55): cold 시작 후 연속 처리 예비 실험 (모드 A, Fetch-only, BC1).

run 절차 (mem 상한 없음, reset 상태 유지):
  1. check_busy.sh 조용함(exit 0) 확인
  2. 측정할 본문 컬렉션 release(NotLoad 확인) → 스위치 reclaim → 기록 ①
  3. load → 기록 ②
  4. 측정 질의 2,000개를 예열 없이 연속 처리 (C3 m3, clients 16). 500개 완료마다 기록 ③~⑥ (질의를 멈추지 않고 스레드에서 찍음)
  5. 기록 ⑦ (처리 완료 후) → release
기록 항목: 스위치 status(memory.current/anon/file), miss/hit bytes(data_type/location별), internal_cache_loaded_bytes,
evicted_bytes, loop1·sda 읽기, 구간 완료 질의 수·QPS·fetch p50/p95.
기존 modules/*는 수정하지 않는다. Env·run_one은 w14_e2_fetch_only.py에서 가져온다.

    PY=/workspace/jaeeun/venv/bin/python
    SCRIPT=experiments/w14_e2_cold.py bash experiments/run_w14_e2.sh --out results/w14_e2_cold_<시각> [--backend mock]
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import w14_e2_fetch_only as F  # noqa: E402
import w14_e2_switch as SW  # noqa: E402
from modules.c3_m7 import C3M7Junlim  # noqa: E402
from modules.run_meta import MilvusGuard, RunLock, now_kst  # noqa: E402

RUNS = ["doc_A3", "rand_A3", "doc_A3", "rand_A3", "doc_A3"]       # 교대. 문서순 3회 = A/A
STEP = 500
COLL = {"doc": F.DOC, "rand": F.RAND}
log = F.log


def full_snapshot(ms, disk) -> dict:
    s = {"miss": {}, "hit": {}, "loaded": {}, "cells": {}, "evicted": {}, "cpu_s": None, "start_time": None}
    for name, lb, v in ms:
        k = f'{lb.get("data_type", "")}/{lb.get("location", "")}'
        if name == "internal_cache_cell_access_miss_bytes_total":
            s["miss"][k] = s["miss"].get(k, 0.0) + v
        elif name == "internal_cache_cell_access_hit_bytes_total":
            s["hit"][k] = s["hit"].get(k, 0.0) + v
        elif name == "internal_cache_loaded_bytes":
            s["loaded"][k] = s["loaded"].get(k, 0.0) + v
        elif name == "internal_cache_cell_loaded_count":
            s["cells"][k] = s["cells"].get(k, 0.0) + v
        elif name == "internal_cache_evicted_bytes_total":
            s["evicted"][lb.get("location", "")] = v
        elif name == "process_cpu_seconds_total":
            s["cpu_s"] = v
        elif name == "process_start_time_seconds":
            s["start_time"] = v
    s["disk"] = disk
    return s


def flat(tag, t, snap, st, done):
    sf = lambda d, loc=None: sum(v for k, v in d.items() if k.startswith("scalar_field/") and (loc is None or k.endswith("/" + loc)))  # noqa: E731
    return {"tag": tag, "t": t, "done": done,
            "mem_current_mb": st.get("memory_current_mb"), "anon_mb": st.get("anon_mb"), "file_mb": st.get("file_mb"),
            "miss_disk": sum(v for k, v in snap["miss"].items() if k.endswith("/disk")),
            "miss_sf_memory": sf(snap["miss"], "memory"), "miss_all": sum(snap["miss"].values()),
            "hit_sf": sf(snap["hit"]), "loaded_sf": sf(snap["loaded"]), "loaded_all": sum(snap["loaded"].values()),
            "cells_sf": sf(snap["cells"]), "evicted": sum(snap["evicted"].values()),
            "loop1_reads": snap["disk"].get("loop1", {}).get("reads", 0), "loop1_sect": snap["disk"].get("loop1", {}).get("read_sectors", 0),
            "sda_sect": snap["disk"].get("sda", {}).get("read_sectors", 0), "cpu_s": snap["cpu_s"], "start_time": snap["start_time"],
            "raw_miss": snap["miss"], "raw_loaded": snap["loaded"]}


class Recorder:
    def __init__(self, env: F.Env):
        self.env = env
        self.rows: list[dict] = []
        self.lock = threading.Lock()
        self.threads: list[threading.Thread] = []

    def record(self, tag, done):
        t = time.time()
        snap = full_snapshot(self.env.sampler.scrape_fn(), self.env.sampler.disk_fn())   # 메트릭·diskstats 먼저 (즉시)
        try:
            st = self.env.sw.status()
        except Exception as e:  # noqa: BLE001
            st = {"error": str(e)}
        r = flat(tag, t, snap, st, done)
        r["status_t"] = time.time()
        with self.lock:
            self.rows.append(r)
        return r

    def record_bg(self, tag, done):
        th = threading.Thread(target=self.record, args=(tag, done), daemon=True)
        th.start()
        self.threads.append(th)

    def join(self):
        for th in self.threads:
            th.join(timeout=30)


async def cold_run(env: F.Env, cond_full, run_id, guard_factory, out: Path, idx: int) -> dict:
    layout, cond = cond_full.split("_")
    coll = COLL[layout]
    rd = out / "runs" / run_id
    rd.mkdir(parents=True, exist_ok=True)
    res = {"run_id": run_id, "cond": cond_full, "collection": coll, "start_kst": now_kst()}
    # 1. check_busy
    if not F.check_busy(out, env.mock):
        res["aborted"] = "check_busy 조용함 아님"; return res
    guard = guard_factory([coll])
    free, act = guard.preflight([coll], sample_s=float(env.cfg["run"]["preflight_sample_s"]))
    res["preflight"] = {"ok": free, "reasons": act["busy_reasons"], "state": act["target_load_state"]}
    if not free:
        res["aborted"] = f"preflight: {act['busy_reasons']}"; return res
    rec = Recorder(env)
    try:
        # 2. release 상태 확인(NotLoad는 preflight가 확인) → reclaim → 기록 ①
        env.sw.reclaim()
        await asyncio.to_thread(rec.record, "1_after_release_reclaim", 0)
        # 3. load → 기록 ②
        t = time.perf_counter()
        await asyncio.to_thread(guard.load_needed)
        res["load_s"] = time.perf_counter() - t
        F.wjson(F.STATE_FILE, {"loaded": list(guard.loaded_by_me), "at": now_kst(), "out": str(out)})
        await asyncio.to_thread(rec.record, "2_after_load", 0)
        # 4. 연속 처리 2,000개, 500개마다 기록 (질의는 멈추지 않음)
        fn = F.make_fetch_one(env, layout, cond)
        comp = []                                            # (완료 순번, 시각, fetch ms, err)
        lock = threading.Lock()

        async def run_one(key):
            r = await fn(key)
            with lock:
                n = len(comp) + 1
                comp.append((n, time.perf_counter(), r.stage_ms.get("fetch", float("nan")), bool(r.error),
                             r.fetch_stats.bytes_returned if r.fetch_stats else 0))
            if n % STEP == 0:
                rec.record_bg(f"{2 + n // STEP}_done{n}", n)
            return r
        keys = [(env.cfg["run"]["query_set"], q) for q in env.measure]
        t0 = time.perf_counter()
        rr = await C3M7Junlim().run_many(keys, run_one, mode=F.MODE, clients=F.CLIENTS, cap=8, warmup_s=0, duration_s=0,
                                        max_queries=len(keys))
        wall = time.perf_counter() - t0
        rec.join()
        await asyncio.to_thread(rec.record, "7_after_complete", len(keys))
        res.update(wall_s=wall, n_done=len(rr), n_err=sum(bool(r.error) for r in rr),
                   errors=[r.error for r in rr if r.error][:3])
        # 구간별 QPS·fetch
        iv = []
        for k in range(len(keys) // STEP):
            seg = comp[k * STEP:(k + 1) * STEP]
            ts = t0 if k == 0 else comp[k * STEP - 1][1]
            fe = np.array([c[2] for c in seg if not c[3]])
            iv.append({"interval": f"{k * STEP + 1}-{(k + 1) * STEP}", "n": len(seg), "sec": seg[-1][1] - ts,
                       "qps": len(seg) / (seg[-1][1] - ts), "fetch_p50": F.pct(fe, 50), "fetch_p95": F.pct(fe, 95),
                       "bytes_returned": int(sum(c[4] for c in seg))})
        res["intervals_q"] = iv
        fe_all = np.array([c[2] for c in comp if not c[3]])
        res.update(qps=len(comp) / wall, fetch_p50=F.pct(fe_all, 50), fetch_p95=F.pct(fe_all, 95))
        with open(rd / "per_query.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["done_order", "t_rel_s", "fetch_ms", "error", "bytes_returned"])
            for c in comp:
                w.writerow([c[0], f"{c[1] - t0:.4f}", f"{c[2]:.3f}", int(c[3]), c[4]])
    except BaseException as e:  # noqa: BLE001
        res["exception"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        rel = await asyncio.to_thread(guard.release_safe, float(env.cfg["run"]["release_check_s"]))
        res["release_report"] = rel
        if all(r["action"] == "released" for r in rel):
            F.STATE_FILE.unlink(missing_ok=True)
        res["milvus_ops"] = guard.log
        rows = sorted(rec.rows, key=lambda r: r["t"])
        res["records"] = rows
        F.wjson(rd / "run.json", res)
    return res


def tables(res: dict) -> dict:
    """load 구간(①→②), fetch 구간(②→⑦), 500개 단위 누적·구간값."""
    R = {r["tag"].split("_")[0]: r for r in res["records"]}
    keys = ["mem_current_mb", "anon_mb", "file_mb", "miss_disk", "miss_sf_memory", "miss_all", "hit_sf", "loaded_sf",
            "cells_sf", "evicted", "loop1_reads", "loop1_sect", "sda_sect"]
    gauge = {"mem_current_mb", "anon_mb", "file_mb", "loaded_sf", "cells_sf"}

    def d(a, b):
        return {k: (R[b][k] - R[a][k]) if (R[a].get(k) is not None and R[b].get(k) is not None) else None for k in keys}
    out = {"load_1to2": d("1", "2"), "fetch_2to7": d("2", "7"), "cum": [], "seg": [],
           "restarted": len({r["start_time"] for r in res["records"]}) > 1}
    order = ["2", "3", "4", "5", "6", "7"]
    for i, k in enumerate(order[1:], 1):
        out["cum"].append({"point": R[k]["tag"], "done": R[k]["done"], **d("2", k)})
        out["seg"].append({"point": R[k]["tag"], "done": R[k]["done"], **d(order[i - 1], k)})
    for row in out["cum"] + out["seg"]:
        for g in gauge:                                     # 게이지는 차이 대신 그 시점 값도 같이
            row[f"{g}_at"] = R[[x for x in R if R[x]["tag"] == row["point"]][0]][g]
    return out


async def main_async(env, out, rep):
    gf = (lambda t: F.MockGuard(t)) if env.mock else \
        (lambda t: MilvusGuard(env.cfg["milvus"]["uri"], env.cfg["run"]["metrics_url"], t, allow_preloaded=False))
    env.adapters("A")
    try:
        for i, c in enumerate(RUNS):
            run_id = f"cold_{i + 1}_{c}"
            if env.mock:
                SW.MOCK.__init__()
            r = await cold_run(env, c, run_id, gf, out, i)
            if "aborted" in r:
                rep["stop"] = f"{run_id}: {r['aborted']}"; rep["runs"].append(r); return
            r["tables"] = tables(r)
            rep["runs"].append({k: v for k, v in r.items() if k not in ("records", "milvus_ops")})
            T = r["tables"]
            log(f"  {run_id}: load {r['load_s']:.1f}s | load구간 Δloaded_sf {T['load_1to2']['loaded_sf'] / 2**20:.1f}MB "
                f"| fetch구간 Δloaded_sf {T['fetch_2to7']['loaded_sf'] / 2**20:.1f}MB miss_all {T['fetch_2to7']['miss_all'] / 2**20:.1f}MB "
                f"miss_disk {T['fetch_2to7']['miss_disk'] / 2**20:.1f}MB loop1 sect {T['fetch_2to7']['loop1_sect']} "
                f"anon {T['fetch_2to7']['anon_mb']}MB | qps {r['qps']:.0f} p50 {r['fetch_p50']:.2f} p95 {r['fetch_p95']:.2f} err {r['n_err']}")
            F.wjson(out / "report_cold_pre.json", rep)
    finally:
        await env.aclose()


def evaluate(rep):
    runs = [r for r in rep["runs"] if "tables" in r]
    doc = [r for r in runs if r["cond"] == "doc_A3"]
    rnd = [r for r in runs if r["cond"] == "rand_A3"]
    if len(doc) < 3 or len(rnd) < 2:
        return {"ok": False, "reason": "run 부족"}
    L = lambda rs: np.array([r["tables"]["fetch_2to7"]["loaded_sf"] for r in rs], float)  # noqa: E731
    Q = lambda rs: np.array([r["qps"] for r in rs], float)  # noqa: E731
    ld, lr, qd, qr = L(doc), L(rnd), Q(doc), Q(rnd)
    ev = {"fetch_loaded_sf_MB": {"doc": (ld / 2**20).tolist(), "rand": (lr / 2**20).tolist()},
          "qps": {"doc": qd.tolist(), "rand": qr.tolist()},
          "aa_range_loaded_MB": float((ld.max() - ld.min()) / 2**20), "diff_loaded_MB": float((lr.mean() - ld.mean()) / 2**20),
          "aa_range_qps": float(qd.max() - qd.min()), "diff_qps": float(qr.mean() - qd.mean()),
          "ratio_loaded_rand_over_doc": float(lr.mean() / ld.mean()) if ld.mean() else None,
          "predicted_file_block_ratio_rand_over_doc_A3": 20.4565 / 9.3230,
          "min_fetch_loaded_MB": float(min(ld.min(), lr.min()) / 2**20)}
    ev["c1_fetch_loaded_gt_1MB"] = ev["min_fetch_loaded_MB"] > 1.0
    ev["c2_aa_lt_diff_loaded"] = ev["aa_range_loaded_MB"] < abs(ev["diff_loaded_MB"])
    ev["c2_aa_lt_diff_qps"] = ev["aa_range_qps"] < abs(ev["diff_qps"])
    ev["ok"] = ev["c1_fetch_loaded_gt_1MB"] and ev["c2_aa_lt_diff_loaded"] and ev["c2_aa_lt_diff_qps"]
    return ev


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["milvus", "mock"], default="milvus")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="pre")
    ap.add_argument("--mode", default="A")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def on_sig(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, on_sig)
    a.mem_offset_mb, a.n_blocks = None, 0
    rep = {"kind": "cold_start_continuous", "plan_change": "PLAN_w14_e2.md 변경 기록 2026-11-28 18:55", "start_kst": now_kst(),
           "runs_planned": RUNS, "step": STEP, "clients": F.CLIENTS, "scheduler": F.MODE, "mem_limit": "없음 (reset 상태)", "runs": []}
    env = F.Env(a, out)
    lock = RunLock(F.LOCK_FILE) if not env.mock else None
    rc = 0
    try:
        if lock:
            lock.acquire({"run": "w14_e2_cold_pre", "out": str(out)})
        env.sw.reset()
        rep["status_start"] = env.sw.status()
        asyncio.run(main_async(env, out, rep))
        rep["evaluation"] = evaluate(rep)
        log("evaluation", json.dumps(rep["evaluation"], ensure_ascii=False))
    except BaseException as e:  # noqa: BLE001
        rep["exception"] = f"{type(e).__name__}: {e}"; rc = 1
        log("[error]", rep["exception"])
    finally:
        try:
            env.sw.reset(); rep["switch_reset"] = "ok"
        except Exception as e:  # noqa: BLE001
            rep["switch_reset"] = f"실패: {e}"; rc = rc or 5
        try:
            rep["status_after"] = env.sw.status()
        except Exception as e:  # noqa: BLE001
            rep["status_after"] = str(e)
        rep["switch_history"] = env.sw.history
        rep["end_kst"] = now_kst(); rep["rc"] = rc
        F.wjson(out / "report_cold_pre.json", rep)
        if lock:
            lock.release()
    log(f"done rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
