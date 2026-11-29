"""PLAN_w14_e2 v3.1 트랙 F: 파일 경로(O_DIRECT, 실제 디스크) Fetch-only. Milvus를 쓰지 않는다.

    PY=/workspace/jaeeun/venv/bin/python
    $PY experiments/w14_e2_trackF.py --stage verify --out results/w14_e2_F_<시각>
    $PY experiments/w14_e2_trackF.py --stage main   --out results/w14_e2_F_<시각>
    $PY experiments/w14_e2_trackF.py --stage analyze --out results/w14_e2_F_<시각>
    (--backend mock: 파일 대신 mock C1, check_busy 생략)
본문: /workspace/jihyeon/c1_w13/store/{doc,rand}.bin (읽기 전용, O_RDONLY|O_DIRECT). modules/c1_jihyeon backend=file 그대로.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import w14_e2_fetch_only as F  # noqa: E402
import w14_e2_switch as SW  # noqa: E402
import w14_e2_verdict as V  # noqa: E402
from modules.c1_jihyeon import C1LayoutJihyeon  # noqa: E402
from modules.run_meta import now_kst, other_user_processes  # noqa: E402

COND14 = [f"{L}_{c}" for L in ("doc", "rand") for c in ("A0", "A1", "A2", "A3", "A4", "A5", "A6")]
O_DIRECT = 0o40000
log = F.log


class Args:
    backend = "milvus"


def make_env(out, mock):
    a = Args(); a.backend = "mock" if mock else "milvus"
    env = F.Env(a, out)
    if mock:
        env.adapters("A")                                 # MockC1 (트랙 F mock은 지연을 줄임)
        for c1 in env.c1.values():
            orig = c1.fetch_text

            async def fast(ids, *, mode, batch_impl, _o=orig, _c=c1):
                out, st = await _o(ids, mode=mode, batch_impl=batch_impl)
                st.blocks = len(ids); st.device_bytes = len(ids) * 4096
                return out, st
            c1.fetch_text = fast
        F.asyncio_sleep_scale = 0.05
    else:
        def cfg_for(L):
            return {**env.cfg, "c1": {**env.cfg["c1"], "impl": "layout_jihyeon", "backend": "file", "layout": L,
                                      "file_threads": 16, "file_direct": True, "fetch_mode": "batch"}}
        env.c1 = {L: C1LayoutJihyeon(env.meta, cfg_for(L)) for L in ("doc", "rand")}
    return env


def ds():
    return SW.read_diskstats(("loop1", "sda"))


def ddelta(a, b):
    return {d: {k: b[d][k] - a[d][k] for k in b[d]} for d in b}


def busy_check(out, mock):
    if mock:
        return True, {}
    ok = F.check_busy(out, False)
    a = ds(); time.sleep(5); b = ds()
    base = ddelta(a, b)
    others = other_user_processes(min_cpu=10.0)
    return ok and not others, {"loop1_5s_reads": base["loop1"]["reads"], "loop1_5s_sect": base["loop1"]["read_sectors"],
                               "other_procs_ge10pct": others}


# ---------------------------------------------------------------------------
async def one_run(env, cond_full, run_id, out, block=None, slot=None, label=""):
    rd = out / "runs" / run_id
    rd.mkdir(parents=True, exist_ok=True)
    o0 = [] if env.mock else other_user_processes(min_cpu=10.0)
    await F.run_list(env, "A", cond_full, env.warm)
    a = SW.mock_diskstats() if env.mock else ds()
    t0 = time.perf_counter()
    res = await F.run_list(env, "A", cond_full, env.measure)
    wall = time.perf_counter() - t0
    b = SW.mock_diskstats() if env.mock else ds()
    o1 = [] if env.mock else other_user_processes(min_cpu=10.0)
    d = ddelta(a, b)
    n = len(res)
    errs = [r for r in res if r.error]
    fe = np.array([r.stage_ms["fetch"] for r in res if not r.error])
    st = [r.fetch_stats for r in res if r.fetch_stats]
    app_req = sum(s.n_requests for s in st)
    app_blocks = sum((s.blocks or 0) for s in st)
    fail = []
    if len(errs) > 0.01 * n:
        fail.append(f"오류율 {len(errs) / n:.3%} > 1%")
    if o0 or o1:
        fail.append(f"다른 사용자 프로세스: {o0 or o1}")
    if n != len(env.measure):
        fail.append(f"완료 {n}")
    s = {"run_id": run_id, "track": "F", "cond": cond_full, "block": block, "slot": slot, "label": label, "start_kst": now_kst(),
         "n_done": n, "n_err": len(errs), "wall_s": wall, "qps": n / wall,
         "fetch_p50": F.pct(fe, 50), "fetch_p95": F.pct(fe, 95), "fetch_p99": F.pct(fe, 99),
         "dev_read_bytes_q": d["loop1"]["read_sectors"] * 512 / n, "dev_reads_q": d["loop1"]["reads"] / n,
         "sda_read_bytes_q": d["sda"]["read_sectors"] * 512 / n, "sda_reads_q": d["sda"]["reads"] / n,
         "app_req_q": app_req / n, "app_bytes_q": app_blocks * 4096 / n,
         "ratio_dev_reads_over_app_req": (d["loop1"]["reads"] / app_req) if app_req else None,
         "ratio_dev_bytes_over_app_bytes": (d["loop1"]["read_sectors"] * 512 / (app_blocks * 4096)) if app_blocks else None,
         "bytes_returned_q": float(np.mean([x.bytes_returned for x in st])), "chunks_q": float(np.mean([len(r.fetched_ids) for r in res])),
         "failed": fail}
    F.wjson(rd / "run.json", s)
    with open(rd / "per_query.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["order", "q_idx", "fetch_ms", "total_ms", "n_requests", "blocks", "bytes_returned", "error"])
        for i, r in enumerate(res):
            w.writerow([i, r.q_idx, f"{r.stage_ms.get('fetch', float('nan')):.4f}", f"{r.stage_ms.get('total', float('nan')):.4f}",
                        r.fetch_stats.n_requests if r.fetch_stats else "", getattr(r.fetch_stats, "blocks", "") if r.fetch_stats else "",
                        r.fetch_stats.bytes_returned if r.fetch_stats else "", r.error or ""])
    V.append_summary(out / "runs_summary.csv", s)
    log(f"  {run_id}: qps {s['qps']:.0f} p50 {s['fetch_p50']:.2f} p95 {s['fetch_p95']:.2f} p99 {s['fetch_p99']:.2f} "
        f"dev KB/q {s['dev_read_bytes_q'] / 1024:.1f} dev reads/q {s['dev_reads_q']:.2f} app req/q {s['app_req_q']:.2f} "
        f"ratio {s['ratio_dev_reads_over_app_req']} fail {fail}")
    return s


# ---------------------------------------------------------------------------
async def stage_verify(env, out, rep):
    v = {}
    # (a) O_DIRECT 플래그와 정렬
    if not env.mock:
        for L, c1 in env.c1.items():
            fd = c1._fd
            flags = int(Path(f"/proc/self/fdinfo/{fd}").read_text().split("flags:")[1].split()[0], 8)
            off, ln = env.meta.offset[L], env.meta.length
            v[f"a_{L}"] = {"path": c1.path, "flags_octal": oct(flags), "o_direct": bool(flags & O_DIRECT),
                           "o_rdonly": (flags & 3) == 0, "block": 4096,
                           "read_offsets_aligned": "preadv 오프셋 = 블록번호×4096, 길이 = 블록수×4096 (c1_jihyeon._read_file)",
                           "buffer": "mmap.mmap(-1, n×4096) → 페이지(4096) 정렬"}
        # 실제 읽기로 확인: 정렬 안 된 pread는 O_DIRECT에서 EINVAL
        c1 = env.c1["doc"]
        try:
            os.pread(c1._fd, 100, 3)
            v["a_unaligned_pread"] = "성공 (O_DIRECT가 아니거나 커널이 허용)"
        except OSError as e:
            v["a_unaligned_pread"] = f"EINVAL 등 거부: {e.errno} {e.strerror} (O_DIRECT 적용 증거)"
    # (b) 병합 방식과 요청 크기 분포 (오프라인, 측정 질의)
    sz = {}
    for L in ("doc", "rand"):
        off, ln = env.meta.offset[L], env.meta.length
        for c in ("A0", "A1", "A3", "A4"):
            ext_sizes, nreq = [], []
            for q in env.measure:
                bs = sorted({b for x in env.sets[q][c] for b in range(int(off[x]) // 4096, (int(off[x]) + int(ln[x]) - 1) // 4096 + 1)})
                runs, cur = [], 1
                for i in range(1, len(bs)):
                    if bs[i] == bs[i - 1] + 1:
                        cur += 1
                    else:
                        runs.append(cur); cur = 1
                runs.append(cur)
                ext_sizes += runs; nreq.append(len(runs))
            e = np.array(ext_sizes)
            sz[f"{L}_{c}"] = {"req_q": float(np.mean(nreq)), "extent_blocks_mean": float(e.mean()),
                              "extent_blocks_p50": float(np.median(e)), "extent_blocks_p95": float(np.percentile(e, 95)),
                              "extent_blocks_max": int(e.max()), "frac_1block": float((e == 1).mean())}
    v["b_merge"] = {"method": "fetch_mode=batch: 질의의 고유 블록을 정렬해 번호가 이어진 묶음마다 preadv 1회 (c1_jihyeon._read_file)",
                    "extent_size_by_cond": sz}
    # (c)(d) 짧은 실측: 문서순·무작위 A3 각 1회 (본 실험과 별개)
    ok, bz = busy_check(out, env.mock)
    v["d_busy"] = {"ok": ok, **bz}
    if not ok:
        rep["verify"] = v; rep["stop"] = "check_busy/다른 사용자"; return
    for c in ("doc_A3", "rand_A3"):
        s = await one_run(env, c, f"verify_{c}", out, label="verify")
        v[f"c_{c}"] = {k: s[k] for k in ("dev_reads_q", "app_req_q", "ratio_dev_reads_over_app_req", "dev_read_bytes_q",
                                        "app_bytes_q", "ratio_dev_bytes_over_app_bytes", "sda_reads_q", "qps", "fetch_p95")}
    v["ok"] = (env.mock or (v["a_doc"]["o_direct"] and v["a_rand"]["o_direct"])) and ok
    rep["verify"] = v


async def stage_main(env, out, rep):
    rep["blocks"] = {}
    for b in range(1, 6):
        ok, bz = busy_check(out, env.mock)
        rep["blocks"][b] = {"busy": bz, "busy_ok": ok}
        if not ok:
            rep["stop"] = f"블록 {b} 시작 전 check_busy/다른 사용자 위반"; return
        order = V.block_order(COND14, b)
        seen, retry = 0, []
        for i, c in enumerate(order):
            lab = ""
            if c == "doc_A3":
                seen += 1; lab = f"AA{seen}"
            s = await one_run(env, c, f"F_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}", out, block=b, slot=i, label=lab)
            if s["failed"]:
                retry.append((i, c, lab))
        for i, c, lab in retry:
            await one_run(env, c, f"F_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}_retry", out, block=b, slot=i, label=lab + "_retry")
        rep["blocks"][b].update(order=order, retried=retry)
        F.wjson(out / "report_F.json", rep)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["verify", "main", "analyze"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["file", "mock"], default="file")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rp = out / "report_F.json"
    rep = json.loads(rp.read_text()) if rp.exists() else {"track": "F", "plan": "PLAN_w14_e2.md v3.1"}
    if a.stage == "analyze":
        res = V.analyze(out / "runs_summary.csv", track="F")
        F.wjson(out / "verdict_F.json", res)
        print(V.render(res, track="F"))
        return 0
    env = make_env(out, a.backend == "mock")

    async def go():
        try:
            if a.stage == "verify":
                await stage_verify(env, out, rep)
            else:
                await stage_main(env, out, rep)
        finally:
            await env.aclose()
    rep[f"{a.stage}_start_kst"] = now_kst()
    asyncio.run(go())
    rep[f"{a.stage}_end_kst"] = now_kst()
    F.wjson(rp, rep)
    log("done", a.stage, rep.get("stop", "ok"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
