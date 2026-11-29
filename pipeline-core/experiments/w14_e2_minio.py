"""PLAN_w14_e2 v5: MinIO page cache 제한 환경 재측정 (Fetch-only 예산 1·2, E2E 예산 1). 기존 modules는 수정하지 않는다.

    bash experiments/run_w14_e2_minio.sh --out results/w14_e2_minio_<시각>   [--backend mock --quick]
흐름: check_busy → (Fetch) 기본 메모리 → evict → load doc+rand → minio mem(anon+200) → 예비 3 run → 통과 시
      clients16 5블록 / clients4 3블록 / clients1 3블록 → minio mem(anon+100) 3반복 → release
      → (E2E) nq1m_sel mmap on → 기본 메모리 → evict(대기 시간 재시도) → load 3개 → minio mem(anon+200) → 예비 1 → 5블록
      → 품질 → release → mmap 원복 → 정리(reset minio, evict off, reset milvus)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import subprocess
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
import w14_e2_post as P  # noqa: E402
import w14_e2_switch as SW  # noqa: E402
import w14_e2_trackM as TM  # noqa: E402
import w14_e2_verdict as V  # noqa: E402
from modules.c3_m7 import C3M7Junlim  # noqa: E402
from modules.run_meta import RunLock, now_kst, other_user_processes  # noqa: E402

C5 = ["rand_A1", "doc_A1", "doc_A2", "doc_A3", "rand_A3"]
C3B2 = ["rand_A1", "doc_A1", "doc_A3"]
log = F.log
ABORT = {"flag": False, "reason": None}


class Abort(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# minio 스위치
# ---------------------------------------------------------------------------
def minio(env, *args):
    if env.mock:
        return "target=minio\nmemory.current 0.30GiB  memory.high max  memory.max max\n  anon 0.14GiB\n  file 0.10GiB\nfloor for mem: 0.21GiB\n"
    p = subprocess.run(SW.SW_CMD + list(args) + ["minio"], capture_output=True, text=True, timeout=90)
    env.sw.history.append({"cmd": " ".join(args) + " minio", "rc": p.returncode, "at": time.time(), "out": (p.stdout + p.stderr)[-300:]})
    if p.returncode != 0:
        raise RuntimeError(f"switch {' '.join(args)} minio 실패: {(p.stdout + p.stderr)[-300:]}")
    return p.stdout


def minio_status(env):
    return SW.parse_status(minio(env, "status"))


# ---------------------------------------------------------------------------
# 표본
# ---------------------------------------------------------------------------
def disk_all():
    out = {}
    for line in open("/proc/diskstats"):
        p = line.split()
        if len(p) >= 10 and (p[2].startswith(("sd", "loop", "nvme", "vd", "dm-"))):
            out[p[2]] = {"reads": int(p[3]), "bytes": int(p[5]) * 512}
    return out


def mstate(env):
    ms = env.sampler.scrape_fn()
    s = {"miss_sf": 0.0, "miss_all": 0.0, "evicted": 0.0, "loaded_mem": 0.0, "get_cnt": 0.0, "get_bytes": 0.0,
         "req_data": {}, "cpu": None, "start": None, "vi_miss": 0.0, "hiwm": 0.0}
    for name, lb, v in ms:
        dt, loc = lb.get("data_type", ""), lb.get("location", "")
        if name == "internal_cache_cell_access_miss_bytes_total":
            s["miss_all"] += v
            if dt == "scalar_field":
                s["miss_sf"] += v
            if dt == "vector_index":
                s["vi_miss"] += v
        elif name == "internal_cache_evicted_bytes_total":
            s["evicted"] += v
        elif name == "internal_cache_loaded_bytes" and loc == "memory":
            s["loaded_mem"] += v
        elif name == "internal_cache_high_watermark_bytes" and loc == "memory":
            s["hiwm"] = v
        elif name == "internal_storage_op_count" and lb.get("persistent_data_op_type") == "get" and lb.get("status") == "success":
            s["get_cnt"] += v
        elif name == "internal_storage_kv_size_sum" and lb.get("persistent_data_op_type") == "get":
            s["get_bytes"] += v
        elif name == "milvus_proxy_req_count" and lb.get("status") == "total" and lb.get("function_name", "") in SW.DATA_FUNCS:
            k = (lb.get("db_name", ""), lb.get("collection_name", ""))
            s["req_data"][k] = s["req_data"].get(k, 0.0) + v
        elif name == "process_cpu_seconds_total":
            s["cpu"] = v
        elif name == "process_start_time_seconds":
            s["start"] = v
    return s


def snap(env, tag, done, with_status=True):
    s = {"tag": tag, "done": done, "t": time.time(), "m": mstate(env), "d": disk_all() if not env.mock else
         {k: {"reads": v["reads"], "bytes": v["read_sectors"] * 512} for k, v in SW.mock_diskstats().items()}}
    if with_status:
        try:
            ms = minio_status(env)
            s["minio"] = {k: ms.get(k) for k in ("memory_current_mb", "anon_mb", "file_mb", "memory_high_mb")}
        except Exception as e:  # noqa: BLE001
            s["minio"] = {"error": str(e)}
        try:
            st = env.sw.status()
            s["milvus"] = {k: st.get(k) for k in ("memory_current_mb", "anon_mb", "file_mb")}
        except Exception as e:  # noqa: BLE001
            s["milvus"] = {"error": str(e)}
    return s


def dd(a, b):
    ma, mb = a["m"], b["m"]
    disk = {dev: {"reads": b["d"][dev]["reads"] - a["d"].get(dev, {}).get("reads", 0),
                  "bytes": b["d"][dev]["bytes"] - a["d"].get(dev, {}).get("bytes", 0)} for dev in b["d"]}
    return {"sec": b["t"] - a["t"], "miss_sf": mb["miss_sf"] - ma["miss_sf"], "miss_all": mb["miss_all"] - ma["miss_all"],
            "evicted": mb["evicted"] - ma["evicted"], "get_cnt": mb["get_cnt"] - ma["get_cnt"],
            "get_bytes": mb["get_bytes"] - ma["get_bytes"], "vi_miss": mb["vi_miss"] - ma["vi_miss"],
            "cpu": (mb["cpu"] - ma["cpu"]) if ma["cpu"] is not None and mb["cpu"] is not None else None,
            "restart": ma["start"] != mb["start"], "disk": disk}


def real_disk(d):
    """실제 장치(sd*·nvme*·vd*) 중 상위 장치(파티션 아님 우선)의 읽기."""
    devs = [k for k in d if k.startswith(("sd", "nvme", "vd"))]
    top = [k for k in devs if not any(ch.isdigit() for ch in k.replace("nvme", ""))] or devs
    if not top:
        return {"dev": None, "bytes": 0, "reads": 0}
    k = max(top, key=lambda x: d[x]["bytes"])
    return {"dev": k, "bytes": d[k]["bytes"], "reads": d[k]["reads"]}


# ---------------------------------------------------------------------------
# 감시 (10초)
# ---------------------------------------------------------------------------
class Watch:
    def __init__(self, env, mine):
        self.env, self.mine = env, mine
        self.my_req = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.viol = None
        self.log = []
        self.minio = []                     # (t, anon_mb, file_mb, high_mb)
        self.last_progress = time.time(); self.last_req = 0

    def add(self, n):
        with self.lock:
            self.my_req += n

    def _loop(self):
        a = mstate(self.env); my0 = self.my_req
        while not self.stop.wait(10):
            try:
                b = mstate(self.env)
                with self.lock:
                    my = self.my_req - my0
                dm = sum(v - a["req_data"].get(k, 0) for k, v in b["req_data"].items() if k in self.mine)
                do = {f"{k[0]}/{k[1]}": v - a["req_data"].get(k, 0) for k, v in b["req_data"].items()
                      if k not in self.mine and k[1] and v - a["req_data"].get(k, 0) > 0}
                procs = [] if self.env.mock else [p for p in other_user_processes(min_cpu=10.0) if "python" in p["comm"]]
                ok_h = TM.wait_healthy(self.env, timeout=5) if not self.env.mock else True
                if self.my_req > self.last_req:
                    self.last_req = self.my_req; self.last_progress = time.time()
                stall = time.time() - self.last_progress > 60
                rec = {"t": time.time(), "my_req": my, "mine_delta": dm, "other": do, "procs": procs, "healthz": ok_h,
                       "restart": a["start"] != b["start"], "stall": stall}
                self.log.append(rec)
                why = []
                if dm > 1.2 * my + 50:
                    why.append(f"내 컬렉션 요청 {dm:.0f} > 1.2×내 요청 {my}+50")
                if do:
                    why.append(f"다른 컬렉션 요청 {do}")
                if procs:
                    why.append(f"다른 사용자 python {procs}")
                if not ok_h:
                    why.append("healthz 실패")
                if rec["restart"]:
                    why.append("Milvus 재시작")
                if stall:
                    why.append("진행 정지(60초 동안 완료 질의 증가 없음)")
                if why:
                    self.viol = "; ".join(why); ABORT["flag"] = True; ABORT["reason"] = self.viol
                    log("[watch] 위반:", self.viol); return
                a = b; my0 = self.my_req
            except Exception as e:  # noqa: BLE001
                self.log.append({"t": time.time(), "error": str(e)})

    def start(self):
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    def end(self):
        self.stop.set(); self.th.join(timeout=15)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
async def runlist(env, mode, cond_full, qs, clients, watch, marks=None, comp=None, mark_fn=None):
    layout, cond = cond_full.split("_")
    fn = F.make_e2e_one(env, layout, cond) if mode == "B" else F.make_fetch_one(env, layout, cond)
    lock = threading.Lock()

    async def one(key):
        if ABORT["flag"]:
            from interfaces import QueryResult
            return QueryResult(query_set=key[0], q_idx=int(key[1]), hits=[], context_ids=[], neighbor_ids=[], fetched_ids=[],
                               error="aborted")
        r = await fn(key)
        watch.add((r.fetch_stats.n_requests if r.fetch_stats else 0) + (1 if mode == "B" else 0))
        if comp is not None:
            with lock:
                n = len(comp) + 1
                comp.append((n, time.perf_counter(), r))
            if mark_fn and n % 500 == 0:
                mark_fn(n)
        return r
    keys = [(env.cfg["run"]["query_set"], q) for q in qs]
    return await C3M7Junlim().run_many(keys, one, mode="m3", clients=clients, cap=8, warmup_s=0, duration_s=0, max_queries=len(keys))


async def one_run(env, ctx, mode, cond_full, run_id, *, clients=16, n_meas=2000, block=None, slot=None, label="", phase=""):
    out = ctx["out"]; rd = out / "runs" / run_id; rd.mkdir(parents=True, exist_ok=True)
    meas = env.measure[:n_meas]
    minio(env, "reclaim")
    ABORT["flag"] = False; ABORT["reason"] = None
    watch = Watch(env, ctx["mine"]); watch.start()
    try:
        await runlist(env, mode, cond_full, env.warm, clients, watch)
        st_pre = await asyncio.to_thread(snap, env, "pre_status", 0)
        marks = [snap(env, "measure_start", 0, with_status=False)]
        comp, ths = [], []

        def mark_fn(n):
            marks.append(snap(env, f"done{n}", n, with_status=False))      # 로컬 읽기만 (동기, 수 ms)
        t0 = time.perf_counter()
        res = await runlist(env, mode, cond_full, meas, clients, watch, comp=comp, mark_fn=mark_fn)
        wall = time.perf_counter() - t0
        for th in ths:
            th.join(timeout=20)
        marks.append(snap(env, "measure_end", len(res), with_status=False))
        st_post = await asyncio.to_thread(snap, env, "post_status", len(res))
    finally:
        watch.end()
    marks.sort(key=lambda s: (s["done"], s["t"]))
    n = len(res)
    D = dd(marks[0], marks[-1])
    rdk = real_disk(D["disk"])
    segs = []
    for a, b in zip(marks[:-1], marks[1:]):
        if b["done"] - a["done"] <= 0:
            continue
        x = dd(a, b); rx = real_disk(x["disk"])
        segs.append({"interval": f"{a['done'] + 1}-{b['done']}", "n": b["done"] - a["done"], "disk_dev": rx["dev"],
                     "disk_bytes": rx["bytes"], "disk_reads": rx["reads"], "loop1_bytes": x["disk"].get("loop1", {}).get("bytes", 0),
                     "loaded": x["miss_sf"], "evicted": x["evicted"], "get_cnt": x["get_cnt"], "get_bytes": x["get_bytes"],
                     "minio_after": b.get("minio"), "milvus_after": b.get("milvus"),
                     "all_dev_bytes": {k: v["bytes"] for k, v in x["disk"].items() if v["bytes"]}})
    ok_rs = [r for r in res if not r.error]
    key = "total" if mode == "B" else "fetch"
    lat = np.array([r.stage_ms.get(key, np.nan) for r in ok_rs], float)
    g = lambda k: np.array([r.stage_ms.get(k, np.nan) for r in ok_rs], float)  # noqa: E731
    fail = []
    errs = [r for r in res if r.error]
    if len(errs) > 0.01 * n:
        fail.append(f"오류율 {len(errs) / max(n, 1):.2%} > 1% ({errs[0].error if errs else ''})")
    if watch.viol:
        fail.append(f"감시 위반: {watch.viol}")
    if n != len(meas):
        fail.append(f"완료 {n} != {len(meas)}")
    if D["restart"]:
        fail.append("측정 중 Milvus 재시작")
    full = [x for x in segs if x["n"] == 500]
    a_ok = ((D["miss_sf"] > 0 and rdk["bytes"] / D["miss_sf"] >= 0.20) and len(full) == len(meas) // 500
            and all(x["disk_bytes"] > 0 for x in full))
    if ctx.get("check_a") and not a_ok:
        fail.append(f"(a) 불만족: 디스크/loaded {rdk['bytes'] / D['miss_sf'] if D['miss_sf'] else None}, 구간 디스크 {[x['disk_bytes'] for x in full]}")
    s = {"run_id": run_id, "phase": phase, "mode": mode, "cond": cond_full, "clients": clients, "block": block, "slot": slot,
         "label": label, "start_kst": now_kst(), "n_done": n, "n_err": len(errs), "wall_s": wall, "qps": n / wall,
         "lat_p50": F.pct(lat, 50), "lat_p95": F.pct(lat, 95), "lat_p99": F.pct(lat, 99),
         "fetch_p50": F.pct(g("fetch"), 50), "fetch_p95": F.pct(g("fetch"), 95), "fetch_p99": F.pct(g("fetch"), 99),
         "search_p50": F.pct(g("search"), 50) if mode == "B" else None, "c2_mean": float(np.nanmean(g("c2_select"))) if mode == "B" else None,
         "fetch_mean": float(np.nanmean(g("fetch"))), "total_mean": float(np.nanmean(g("total"))) if mode == "B" else None,
         "fetch_share": float(np.nanmean(g("fetch")) / np.nanmean(g("total"))) if mode == "B" else None,
         "disk_dev": rdk["dev"], "disk_bytes_q": rdk["bytes"] / n, "disk_reads_q": rdk["reads"] / n,
         "loop1_bytes_q": D["disk"].get("loop1", {}).get("bytes", 0) / n, "loaded_bytes_q": D["miss_sf"] / n,
         "evicted_bytes_q": D["evicted"] / n, "miss_bytes_q": D["miss_all"] / n, "get_q": D["get_cnt"] / n,
         "get_bytes_q": D["get_bytes"] / n, "disk_over_loaded": (rdk["bytes"] / D["miss_sf"]) if D["miss_sf"] else None,
         "vi_miss_bytes": D["vi_miss"], "milvus_cpu": (D["cpu"] / D["sec"]) if D["cpu"] is not None else None,
         "slow_frac": float((lat > 50).mean()) if len(lat) else None,
         "minio_end": st_post.get("minio"), "milvus_end": st_post.get("milvus"),
         "all_dev_bytes_q": {k: v["bytes"] / n for k, v in D["disk"].items() if v["bytes"]},
         "segments": segs, "watch_log_n": len(watch.log), "failed": fail, "a_ok": a_ok,
         "minio_samples_measure": [(mk["t"], mk["minio"].get("anon_mb"), mk["minio"].get("file_mb"), mk["minio"].get("memory_high_mb"))
                                   for mk in (st_pre, st_post) if isinstance(mk.get("minio"), dict) and "anon_mb" in mk["minio"]],
         "status_pre": {"minio": st_pre.get("minio"), "milvus": st_pre.get("milvus")},
         "status_post": {"minio": st_post.get("minio"), "milvus": st_post.get("milvus")},
         "minio_samples_all": watch.minio}
    F.wjson(rd / "run.json", s)
    with open(rd / "per_query.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["done_order", "q_idx", "lat_ms", "search_ms", "c2_ms", "fetch_ms", "n_chunks", "error"])
        for i, t, r in comp:
            w.writerow([i, r.q_idx, f"{r.stage_ms.get(key, float('nan')):.3f}", f"{r.stage_ms.get('search', float('nan')):.3f}",
                        f"{r.stage_ms.get('c2_select', float('nan')):.3f}", f"{r.stage_ms.get('fetch', float('nan')):.3f}",
                        len(r.fetched_ids), r.error or ""])
    if mode == "B":
        with open(rd / "contexts.jsonl", "w") as f:
            for i, t, r in comp:
                f.write(json.dumps({"q_idx": r.q_idx, "hits": [h.chunk_id for h in r.hits], "fetched": r.fetched_ids}) + "\n")
    V.append_summary(out / f"runs_summary_{phase}.csv", s)
    log(f"  {run_id}: qps {s['qps']:.0f} lat p50 {s['lat_p50']:.1f} p95 {s['lat_p95']:.1f} p99 {s['lat_p99']:.1f} "
        f"disk[{rdk['dev']}] {s['disk_bytes_q'] / 1024:.0f}KB/q ({s['disk_reads_q']:.1f}rd) loaded {s['loaded_bytes_q'] / 1024:.0f}KB/q "
        f"disk/loaded {s['disk_over_loaded'] if s['disk_over_loaded'] is None else round(s['disk_over_loaded'], 2)} "
        f"segs disk>0 {[x['disk_bytes'] > 0 for x in segs]} minio {s['minio_end']} fail {fail}")
    if watch.viol or ABORT["flag"]:
        raise Abort(f"{run_id}: {watch.viol or ABORT['reason']}")
    return s


async def blocks(env, ctx, mode, conds, phase, bset, clients, n_meas, aa=True):
    rep = ctx["rep"].setdefault(phase, {})
    for b in bset:
        if not F.check_busy(ctx["out"], env.mock):
            raise Abort(f"{phase} 블록 {b}: check_busy 조용함 아님")
        order = V.block_order(conds, b) if aa else (lambda o: (random.Random(20261128 + b).shuffle(o), o)[1])(list(conds))
        seen, retry = 0, []
        for i, c in enumerate(order):
            lab = ""
            if aa and c == "doc_A3":
                seen += 1; lab = f"AA{seen}"
            s = await one_run(env, ctx, mode, c, f"{phase}_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}", clients=clients,
                              n_meas=n_meas, block=b, slot=i, label=lab, phase=phase)
            if s["failed"]:
                retry.append((i, c, lab))
        for i, c, lab in retry:
            await one_run(env, ctx, mode, c, f"{phase}_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}_retry", clients=clients,
                          n_meas=n_meas, block=b, slot=i, label=lab + "_retry", phase=phase)
        rep[b] = {"order": order, "retried": retry}
        F.wjson(ctx["out"] / "report_minio.json", ctx["rep"])


def set_minio_budget(env, ctx, extra_mb, tag):
    st = minio_status(env)
    anon = st["anon_mb"]
    target = int(round(anon + extra_mb))
    minio(env, "mem", f"{target}M")
    st2 = minio_status(env)
    ctx["rep"].setdefault("minio_budget", []).append({"tag": tag, "anon_mb": anon, "extra_mb": extra_mb, "set_mb": target,
                                                      "status_after": {k: st2.get(k) for k in ("memory_current_mb", "anon_mb", "file_mb", "memory_high_mb")},
                                                      "at": now_kst()})
    log(f"minio {tag}: anon {anon}MB + {extra_mb} → mem {target}M (status {st2.get('memory_high_raw')}, file {st2.get('file_mb')})")


def set_minio_abs(env, ctx, target_mb, tag):
    minio(env, "mem", f"{int(target_mb)}M")
    st2 = minio_status(env)
    ctx["rep"].setdefault("minio_budget", []).append({"tag": tag, "set_mb": int(target_mb), "baseline_mb": ctx.get("baseline_mb"),
                                                      "status_after": {k: st2.get(k) for k in ("memory_current_mb", "anon_mb", "file_mb", "memory_high_mb")},
                                                      "at": now_kst()})
    log(f"minio {tag}: mem {int(target_mb)}M (기준값 {ctx.get('baseline_mb')}MB) status high {st2.get('memory_high_raw')} file {st2.get('file_mb')}")


def check_bc(s, cal_qps):
    sm = [x for x in s["minio_samples_measure"] if x[1] is not None]
    b_ok = bool(sm) and all((x[2] or 0) > 0 for x in sm) and all(x[3] is None or x[1] < 0.95 * x[3] for x in sm)
    c_ok = s["qps"] >= 0.30 * cal_qps
    return {"b_file_gt0_and_anon_le95pct": b_ok, "c_qps_ge_30pct_cal": c_ok, "qps": s["qps"], "cal_qps": cal_qps,
            "minio_min_file": min((x[2] or 0) for x in sm) if sm else None,
            "minio_max_anon_over_high": max((x[1] / x[3]) for x in sm if x[3]) if any(x[3] for x in sm) else None}


# ---------------------------------------------------------------------------
async def flow(env, ctx, quick):
    rep, out = ctx["rep"], ctx["out"]
    nb = 1 if quick else None
    if not F.check_busy(out, env.mock):
        raise Abort("시작 전 check_busy 조용함 아님")
    minio(env, "reset")
    # ---- Fetch-only ----
    tg = [F.DOC, F.RAND]
    ctx["mine"] = {("jihyeon", "w13c1_doc"), ("jihyeon", "w13c1_rand")}
    env.mine = ctx["mine"]
    if env.mock:
        env.adapters("A")
        g = None
    else:
        show = SW.evict_show()
        if "high=0.0057 low=0.0055" in show:
            ctx.update(high=0.0057, low=0.0055)
            rep["F_evict"] = {"high": 0.0057, "low": 0.0055, "note": "1차 시도에서 설정한 값 유지 (재설정 안 함)", "show": show}
            rep.setdefault("evict", []).append({"tag": "F_b10_kept", "high": 0.0057, "low": 0.0055})
        else:                                   # v5 3차: 트랙 M 예산 1 값을 그대로 설정 (대기 시간이면 SW.evict가 재시도)
            ctx.update(high=0.0057, low=0.0055)
            rep["F_evict"] = {"high": 0.0057, "low": 0.0055, "note": "v5 3차: 재계산 없이 설정"}
            TM.set_evict(env, ctx, 0.0057, 0.0055, "F_b10")
        g, info = await P.load_sets(env, ctx, tg, "F_after_evict")
        await env.aclose(); env.adapters("A"); env.mine = ctx["mine"]
        if info["hiwm"] <= 0:
            raise Abort("watermark 0")
    # v5 3차: 보정 run 생략. 2차 보정 run 값 사용 (anon 최댓값 399MB, QPS 836)
    ctx["baseline_mb"] = 399.0
    cal = {"qps": 836.4453360301643}
    rep["calibration"] = {"source": "v5 2차 보정 run (results/w14_e2_minio_20261129_162839)", "minio_anon_max_mb": 399.36,
                          "baseline_mb": 399.0, "qps": cal["qps"]}
    set_minio_abs(env, ctx, ctx["baseline_mb"] + 100, "budget1")
    # 예비는 v5 3차 1회째에 실행함 (results/w14_e2_minio3_20261129_165642, 디스크/loaded 44~63%, (b)(c) 통과). 본 측정부터 run마다 (a) 확인
    rep["prelim"] = {"source": "results/w14_e2_minio3_20261129_165642", "note": "변경 기록 2 (17:12 KST)"}
    ctx["check_a"] = True
    await blocks(env, ctx, "A", C5, "F16", range(1, (nb or 5) + 1), 16, 2000)
    await blocks(env, ctx, "A", C5, "F4", range(1, (nb or 3) + 1), 4, 2000, aa=False)
    await blocks(env, ctx, "A", C5, "F1", range(1, (nb or 3) + 1), 1, 1000, aa=False)
    set_minio_abs(env, ctx, ctx["baseline_mb"] + 64, "budget2")
    ok2 = True
    first = []
    order = list(C3B2); random.Random(20261128 + 1).shuffle(order)
    for i, c in enumerate(order):
        s_ = await one_run(env, ctx, "A", c, f"F16b2_b1_s{i:02d}_{c}", clients=16, block=1, slot=i, phase="F16b2")
        bc = check_bc(s_, rep["calibration"]["qps"])
        full = [x for x in s_["segments"] if x["n"] == 500]
        a2 = len(full) == 4 and all(x["disk_bytes"] > 0 for x in full) and (s_["disk_over_loaded"] or 0) >= 0.20
        first.append({"run": s_["run_id"], "a": a2, **bc})
        if not (a2 and bc["b_file_gt0_and_anon_le95pct"] and bc["c_qps_ge_30pct_cal"]):
            ok2 = False; break
    rep["budget2_check"] = {"first_rep": first, "pass": ok2}
    if ok2:
        await blocks(env, ctx, "A", C3B2, "F16b2", range(2, (nb or 3) + 1), 16, 2000, aa=False)
    else:
        rep["budget2_skipped"] = "예산 2에서 (b) 또는 (c) 불만족 → 나머지 건너뜀"
        log(rep["budget2_skipped"])
    if g:
        await P.release_g(env, ctx, g)
    # ---- E2E ----
    if env.mock:
        return
    minio(env, "reset")
    chk = await asyncio.to_thread(P.sel_check)
    rep["E_check"] = {k: chk.get(k) for k in ("exists", "same_index_params", "row_count", "index_mmap", "vec_field_mmap")}
    if not chk.get("exists") or not chk.get("same_index_params"):
        rep["E_skip"] = "nq1m_sel 조건 불일치"; return
    if not F.check_busy(out, False):
        raise Abort("E2E 시작 전 check_busy 조용함 아님")
    ctx["mmap_changed"] = True
    await asyncio.to_thread(P.set_sel_mmap, True, rep.setdefault("mmap_ops", []))
    tg = [P.SEL, F.DOC, F.RAND]
    ctx["mine"] = {("jaeeun", "nq1m_sel"), ("jihyeon", "w13c1_doc"), ("jihyeon", "w13c1_rand")}
    env.mine = ctx["mine"]
    g, info = await P.load_sets(env, ctx, tg, "E_base")
    base = info["loaded_mem_bytes"]; await P.release_g(env, ctx, g)
    hi, lo, r = TM.ratio(base, 0.10); ctx.update(high=hi, low=lo)
    rep["E_evict"] = {"base_mem_bytes": base, "high": hi, "low": lo, "ratio_exact": r}
    TM.set_evict(env, ctx, hi, lo, "E_b10")
    g, info = await P.load_sets(env, ctx, tg, "E_after_evict")
    await env.aclose(); env.adapters("B")
    env.search = P.SelSearch(env.meta, P.sel_cfg(env), queries=env.ql); env.mine = ctx["mine"]
    set_minio_abs(env, ctx, ctx["baseline_mb"] + 100, "E_budget1")
    pre = await one_run(env, ctx, "B", "doc_A3", "E_pre_doc_A3", phase="Epre", label="pre")
    rep["E_prelim"] = {"search_p50": pre["search_p50"], "vi_miss_bytes": pre["vi_miss_bytes"], "disk_bytes_q": pre["disk_bytes_q"]}
    if pre["search_p50"] > 100:
        rep["E_stop"] = f"search p50 {pre['search_p50']:.1f}ms > 100 → 본 측정 안 함"
    else:
        await blocks(env, ctx, "B", C5, "E16", range(1, 6), 16, 2000)
        b1 = [p.name for p in sorted((out / "runs").glob("E16_b1_*")) if "retry" not in p.name]
        rep["E_quality"] = await asyncio.to_thread(P.e2e_quality, env, out, b1)
    await P.release_g(env, ctx, g)
    await asyncio.to_thread(P.set_sel_mmap, False, rep["mmap_ops"]); ctx["mmap_changed"] = False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["milvus", "mock"], default="milvus")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    class A_:
        backend = "mock" if a.backend == "mock" else "milvus"
    env = F.Env(A_(), out)
    if env.mock:
        F.asyncio_sleep_scale = 0.02
    rep = {"plan": "PLAN_w14_e2.md v5", "start_kst": now_kst()}
    ctx = {"out": out, "rep": rep, "guards": [], "mine": set(), "mmap_changed": False}
    lock = None if env.mock else RunLock(F.LOCK_FILE)
    rc = 0
    try:
        if lock:
            lock.acquire({"run": "w14_e2_minio", "out": str(out)})
        rep["minio_status_start"] = minio_status(env)
        rep["evict_show_start"] = "mock" if env.mock else SW.evict_show()

        async def go():
            try:
                await flow(env, ctx, a.quick)
            finally:
                for g in list(ctx["guards"]):
                    try:
                        await P.release_g(env, ctx, g)
                    except Exception as e:  # noqa: BLE001
                        rep.setdefault("release_errors", []).append(str(e))
                await env.aclose()
        asyncio.run(go())
    except BaseException as e:  # noqa: BLE001
        rep["exception"] = f"{type(e).__name__}: {e}"; rc = 1
        log("[error]", rep["exception"])
    finally:
        try:
            minio(env, "reset"); rep["minio_reset"] = "ok"
        except Exception as e:  # noqa: BLE001
            rep["minio_reset"] = f"실패: {e}"; rc = rc or 5
        if not env.mock:
            if ctx.get("mmap_changed"):
                try:
                    from pymilvus import MilvusClient as M
                    c = M(uri="http://localhost:19530", db_name="jaeeun")
                    if "NotLoad" not in str(c.get_load_state("nq1m_sel")["state"]):
                        c.release_collection("nq1m_sel")
                    P.set_sel_mmap(False, rep.setdefault("mmap_ops", [])); rep["mmap_restored"] = True
                except Exception as e:  # noqa: BLE001
                    rep["mmap_restored"] = f"실패: {e}"; rc = rc or 5
            try:
                if rep.get("evict"):
                    SW.evict(env.sw, ["off"], log=log); TM.wait_healthy(env)
                rep["evict_off"] = "ok"
            except Exception as e:  # noqa: BLE001
                rep["evict_off"] = f"실패: {e}"; rc = rc or 5
            try:
                env.sw.reset()
            except Exception:  # noqa: BLE001
                pass
            rep["evict_show_end"] = SW.evict_show()
            try:
                rep["status_milvus_end"] = env.sw.status(); rep["status_minio_end"] = minio_status(env)
            except Exception as e:  # noqa: BLE001
                rep["status_end_err"] = str(e)
        rep["switch_history"] = env.sw.history
        rep["end_kst"] = now_kst(); rep["rc"] = rc
        F.wjson(out / "report_minio.json", rep)
        if lock:
            lock.release()
    log(f"done rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
