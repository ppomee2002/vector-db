"""원인 확인: cell 미스를 응답하는 층 (Milvus page cache / MinIO / 디스크). evict off 상태, 본 측정 아님.
    bash -c 'trap ... ' 없이 이 파일 자체가 finally에서 원복(release, reset minio)한다.
    /workspace/jaeeun/venv/bin/python experiments/w14_e2_layer.py --out results/w14_e2_layer_<시각>
A: load(doc+rand) → reclaim milvus → 무작위 A1 clients16 1,000개(예열 없음)
B: release → load → reclaim milvus + reclaim minio → 무작위 A1 clients16 500개
기록: 10초마다 + 100건마다 (status milvus/minio anon·file, storage get, Milvus loaded·miss, loop1·sda)
"""
import asyncio
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
import w14_e2_fetch_only as F  # noqa: E402
import w14_e2_minio as MN  # noqa: E402
import w14_e2_post as P  # noqa: E402
import w14_e2_switch as SW  # noqa: E402
from modules.c3_m7 import C3M7Junlim  # noqa: E402
from modules.run_meta import RunLock, now_kst  # noqa: E402

log = F.log


def flat(s, t0):
    m = s["m"]; d = s["d"]
    return {"tag": s["tag"], "done": s["done"], "t_rel": round(s["t"] - t0, 1),
            "milvus_anon": s.get("milvus", {}).get("anon_mb"), "milvus_file": s.get("milvus", {}).get("file_mb"),
            "minio_anon": s.get("minio", {}).get("anon_mb"), "minio_file": s.get("minio", {}).get("file_mb"),
            "get_cnt": m["get_cnt"], "get_bytes": m["get_bytes"], "loaded_mem": m["loaded_mem"], "miss_sf": m["miss_sf"],
            "loop1_bytes": d.get("loop1", {}).get("bytes"), "sda_bytes": d.get("sda", {}).get("bytes"),
            "loop1_reads": d.get("loop1", {}).get("reads"), "sda_reads": d.get("sda", {}).get("reads")}


async def phase(env, name, qs, recs):
    t0 = time.time()
    recs.append(flat(MN.snap(env, f"{name}_start", 0), t0))
    stop = threading.Event()

    def timer():
        while not stop.wait(10):
            recs.append(flat(MN.snap(env, f"{name}_10s", -1), t0))
    th = threading.Thread(target=timer, daemon=True); th.start()
    fn = F.make_fetch_one(env, "rand", "A1")
    comp, ths, lock = [], [], threading.Lock()

    async def one(key):
        r = await fn(key)
        with lock:
            comp.append(1); n = len(comp)
        if n % 100 == 0:
            t = threading.Thread(target=lambda n=n: recs.append(flat(MN.snap(env, f"{name}_done{n}", n), t0)), daemon=True)
            t.start(); ths.append(t)
        return r
    keys = [(env.cfg["run"]["query_set"], q) for q in qs]
    t1 = time.perf_counter()
    rr = await C3M7Junlim().run_many(keys, one, mode="m3", clients=16, cap=8, warmup_s=0, duration_s=0, max_queries=len(keys))
    wall = time.perf_counter() - t1
    for t in ths:
        t.join(timeout=20)
    recs.append(flat(MN.snap(env, f"{name}_end", len(rr)), t0))
    await asyncio.sleep(12)                                # 끝난 뒤 10초 더 관찰
    recs.append(flat(MN.snap(env, f"{name}_after12s", len(rr)), t0))
    stop.set(); th.join(timeout=15)
    errs = sum(bool(r.error) for r in rr)
    log(f"{name}: {len(rr)} q in {wall:.1f}s err {errs}")
    return {"n": len(rr), "wall_s": wall, "errors": errs}


async def main_async(env, ctx):
    rep = ctx["rep"]
    tg = [F.DOC, F.RAND]
    ctx["mine"] = env.mine = {("jihyeon", "w13c1_doc"), ("jihyeon", "w13c1_rand")}
    recs = []
    g, info = await P.load_sets(env, ctx, tg, "A_load")
    await env.aclose(); env.adapters("A"); env.mine = ctx["mine"]
    recs.append(flat(MN.snap(env, "A_after_load", 0), time.time()))
    env.sw.reclaim()                                       # reclaim milvus
    recs.append(flat(MN.snap(env, "A_after_reclaim_milvus", 0), time.time()))
    rep["A"] = await phase(env, "A", env.measure[:1000], recs)
    await P.release_g(env, ctx, g)
    g, info = await P.load_sets(env, ctx, tg, "B_load")
    await env.aclose(); env.adapters("A"); env.mine = ctx["mine"]
    recs.append(flat(MN.snap(env, "B_after_load", 0), time.time()))
    env.sw.reclaim(); MN.minio(env, "reclaim")
    recs.append(flat(MN.snap(env, "B_after_reclaim_both", 0), time.time()))
    rep["B"] = await phase(env, "B", env.measure[1000:1500], recs)
    await P.release_g(env, ctx, g)
    rep["records"] = sorted(recs, key=lambda r: (r["tag"][0], r["t_rel"] if r["done"] != 0 or "start" in r["tag"] else -1))
    rep["records_raw_order"] = recs


def main():
    out = Path(sys.argv[sys.argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)

    class A_:
        backend = "milvus"
    env = F.Env(A_(), out)
    rep = {"start_kst": now_kst(), "note": "evict off (사용자 선택), 본 측정 아님"}
    ctx = {"out": out, "rep": rep, "guards": [], "mine": set()}
    lock = RunLock(F.LOCK_FILE)
    try:
        lock.acquire({"run": "w14_e2_layer", "out": str(out)})
        if not F.check_busy(out, False):
            rep["stop"] = "check_busy 조용함 아님"; return
        a = MN.disk_all(); time.sleep(5); b = MN.disk_all()
        idle = {k: b[k]["bytes"] - a[k]["bytes"] for k in ("loop1", "sda")}
        rep["disk_idle_5s"] = idle
        if any(v > 5 * 2**20 for v in idle.values()):
            rep["stop"] = f"디스크 사용 중 {idle}"; return

        async def go():
            try:
                await main_async(env, ctx)
            finally:
                for g in list(ctx["guards"]):
                    try:
                        await P.release_g(env, ctx, g)
                    except Exception as e:  # noqa: BLE001
                        rep.setdefault("release_errors", []).append(str(e))
                await env.aclose()
        asyncio.run(go())
    except BaseException as e:  # noqa: BLE001
        rep["exception"] = f"{type(e).__name__}: {e}"; log("[error]", rep["exception"])
    finally:
        try:
            MN.minio(env, "reset"); env.sw.reset()
        except Exception as e:  # noqa: BLE001
            rep["reset_err"] = str(e)
        rep["evict_show_end"] = SW.evict_show()
        rep["status_milvus_end"] = env.sw.status(); rep["status_minio_end"] = MN.minio_status(env)
        a = MN.disk_all(); time.sleep(5); b = MN.disk_all()
        rep["disk_after_5s"] = {k: b[k]["bytes"] - a[k]["bytes"] for k in ("loop1", "sda")}
        rep["end_kst"] = now_kst()
        F.wjson(out / "report_layer.json", rep)
        lock.release()
        log("done", rep.get("stop"), rep.get("exception"), rep["disk_after_5s"])


if __name__ == "__main__":
    main()
