"""PLAN_w14_e2 v4: 사후 추가 검증·진단 (결과를 본 뒤 추가). 기존 판정은 바꾸지 않는다.

    PY=/workspace/jaeeun/venv/bin/python
    $PY experiments/w14_e2_post.py --step F   --out results/w14_e2_post_<시각>    # v4.1 트랙 F 블록 6~8 (Milvus 없음)
    $PY experiments/w14_e2_post.py --step F_analyze --out ...
    (2~4는 Milvus 사용: experiments/run_w14_e2_post.sh 가 trap EXIT로 감싼다)
    $PY experiments/w14_e2_post.py --step milvus --out ...                        # v4.2 → v4.3 → v4.4 → 정리
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import shutil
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
import w14_e2_trackF as TF  # noqa: E402
import w14_e2_trackM as TM  # noqa: E402
import w14_e2_verdict as V  # noqa: E402
from interfaces import QueryResult  # noqa: E402
from modules.c3_m7 import C3M7Junlim  # noqa: E402
from modules.evaluate import answer_hit, read_chunks_jsonl  # noqa: E402
from modules.run_meta import MilvusGuard, RunLock, now_kst, other_user_processes  # noqa: E402
from modules.search_milvus import MilvusSearchAdapter  # noqa: E402

F_DIR = ROOT / "results" / "w14_e2_F_20261128_214354"
M_DIR = ROOT / "results" / "w14_e2_M_20261128_215253"
COND_F5 = ["rand_A1", "doc_A1", "doc_A2", "doc_A4", "doc_A3"]
COND_M4 = ["rand_A1", "doc_A1", "doc_A2", "doc_A3"]
COND_E5 = ["rand_A1", "doc_A1", "doc_A2", "doc_A3", "rand_A3"]
SEL = "jaeeun/nq1m_sel"
log = F.log


def merged_csv(orig: Path, extra: Path, dst: Path):
    rows = list(csv.DictReader(open(orig))) + list(csv.DictReader(open(extra)))
    keys = list(csv.DictReader(open(orig)).fieldnames)
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def report_compare(res, mets, names=("1_randA1_vs_docBC1", "2_docA1_vs_docBC1", "3_docA2_vs_docBC1", "4_docA4_vs_docBC1")):
    out = {}
    for n in names:
        if n in res["compare"]:
            out[n] = {m: {k: res["compare"][n][m][k] for k in ("docBC1_mean", "other_mean", "median_d", "rel", "d_per_block", "delta", "verdict")}
                      for m in mets}
    return {"aa": {m: res["aa"][m] for m in mets}, "compare": out, "goal_1": res.get("goal_1"), "blocks": res["blocks"]}


# ---------------------------------------------------------------------------
# v4.1 트랙 F
# ---------------------------------------------------------------------------
async def step_F(out: Path, rep):
    d = out / "F"; d.mkdir(parents=True, exist_ok=True)
    env = TF.make_env(d, False)
    try:
        rep["F"] = {"blocks": {}}
        for b in (6, 7, 8):
            ok, bz = TF.busy_check(d, False)
            rep["F"]["blocks"][b] = {"busy": bz, "busy_ok": ok}
            if not ok:
                rep["F"]["stop"] = f"블록 {b} 시작 전 check_busy/다른 사용자 위반"; return
            order = V.block_order(COND_F5, b)
            seen, retry = 0, []
            for i, c in enumerate(order):
                lab = ""
                if c == "doc_A3":
                    seen += 1; lab = f"AA{seen}"
                s = await TF.one_run(env, c, f"F_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}", d, block=b, slot=i, label=lab)
                if s["failed"]:
                    retry.append((i, c, lab))
            for i, c, lab in retry:
                await TF.one_run(env, c, f"F_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}_retry", d, block=b, slot=i, label=lab + "_retry")
            rep["F"]["blocks"][b].update(order=order, retried=retry)
    finally:
        await env.aclose()


def step_F_analyze(out: Path, rep):
    d = out / "F"
    mets = ["qps", "fetch_p95", "fetch_p99", "fetch_p50", "dev_read_bytes_q"]
    orig = V.analyze(F_DIR / "runs_summary.csv", "F")
    merged_csv(F_DIR / "runs_summary.csv", d / "runs_summary.csv", d / "runs_summary_merged8.csv")
    m8 = V.analyze(d / "runs_summary_merged8.csv", "F")
    rep["F_verdict"] = {"original_5blocks": report_compare(orig, mets, names=("1_randA1_vs_docBC1", "2_docA1_vs_docBC1", "3_docA2_vs_docBC1", "4_docA4_vs_docBC1")),
                        "posthoc_8blocks_reference": report_compare(m8, mets)}
    F.wjson(d / "verdict_F_post.json", rep["F_verdict"])
    return rep["F_verdict"]


# ---------------------------------------------------------------------------
# v4.2 E2E (nq1m_sel)
# ---------------------------------------------------------------------------
def sel_check():
    from pymilvus import MilvusClient as M
    c = M(uri="http://localhost:19530", db_name="jaeeun")
    if "nq1m_sel" not in c.list_collections():
        return {"exists": False}
    idx = c.describe_index("nq1m_sel", "vec") if "vec" in [f["name"] for f in c.describe_collection("nq1m_sel")["fields"]] else None
    desc = c.describe_collection("nq1m_sel")
    n = c.get_collection_stats("nq1m_sel")
    j = M(uri="http://localhost:19530", db_name="junlim").describe_index("nq_seq", "vec")
    same = idx is not None and all(str(idx.get(k)) == str(j.get(k)) for k in ("index_type", "M", "efConstruction", "metric_type"))
    return {"exists": True, "index": idx, "nq_seq_index": j, "fields": [(f["name"], f.get("params")) for f in desc["fields"]],
            "row_count": n.get("row_count"), "same_index_params": same,
            "vec_field_mmap": next((f.get("params", {}).get("mmap_enabled") for f in desc["fields"] if f["name"] == "vec"), None),
            "index_mmap": idx.get("mmap.enabled") if idx else None}


def set_sel_mmap(on: bool, log_list):
    """내 컬렉션 nq1m_sel의 인덱스·vec 필드 mmap. 컬렉션은 release 상태여야 한다(호출 전에 확인)."""
    from pymilvus import MilvusClient as M
    c = M(uri="http://localhost:19530", db_name="jaeeun")
    st = str(c.get_load_state("nq1m_sel")["state"])
    if "NotLoad" not in st:
        raise RuntimeError(f"nq1m_sel이 {st} → mmap 변경 전 release 필요")
    if on:
        F.wjson(ROOT / "locks" / "w14_e2_sel_mmap_on.json", {"at": now_kst(), "orig": "index·vec 필드 mmap 미설정"})
        c.alter_index_properties("nq1m_sel", "vec", properties={"mmap.enabled": True})
        c.alter_collection_field("nq1m_sel", field_name="vec", field_params={"mmap.enabled": True})
    else:   # 원래 = 미설정: 인덱스는 속성 삭제(정확히 원복), vec 필드는 삭제 API가 없어 False(기본 동작과 같음)
        c.drop_index_properties("nq1m_sel", "vec", property_keys=["mmap.enabled"])
        c.alter_collection_field("nq1m_sel", field_name="vec", field_params={"mmap.enabled": False})
        (ROOT / "locks" / "w14_e2_sel_mmap_on.json").unlink(missing_ok=True)
    after = {"index_mmap": c.describe_index("nq1m_sel", "vec").get("mmap.enabled"),
             "vec_field": next(f.get("params") for f in c.describe_collection("nq1m_sel")["fields"] if f["name"] == "vec")}
    log_list.append({"op": f"mmap {'on' if on else 'off'}", "at": now_kst(), "after": after})
    log(f"nq1m_sel mmap {'on' if on else 'off'} → {after}")
    return after


class SelSearch(MilvusSearchAdapter):
    """nq1m_sel 검색(pk == chunk_id, output_fields=[]). modules/search_milvus를 수정하지 않고 cfg만 바꿔 쓴다."""


def sel_cfg(env):
    cfg = json.loads(json.dumps(env.cfg))
    cfg["milvus"]["search"] = {**cfg["milvus"]["search"], "database": "jaeeun", "collection": "nq1m_sel"}
    cfg["run"]["verify_search_doc_idx"] = False
    return cfg


def sel_text_fields_ok(env):
    from pymilvus import MilvusClient as M
    names = [f["name"] for f in M(uri="http://localhost:19530", db_name="jaeeun").describe_collection("nq1m_sel")["fields"]]
    return names


async def e2e_run(env, ctx, cond_full, run_id, *, block=None, slot=None, label="", warm=None, measure=None, keep_ctx=True):
    """예열 → 측정 (E2E). 단계 시간, 메트릭, CDF, context ID 저장."""
    out = ctx["out"]
    rd = out / "runs" / run_id
    rd.mkdir(parents=True, exist_ok=True)
    warm = env.warm if warm is None else warm
    measure = env.measure if measure is None else measure
    o0 = other_user_processes(min_cpu=10.0)
    st0 = await asyncio.to_thread(env.sw.status)
    s_w0 = TM.snap(env)
    await F.run_list(env, "B", cond_full, warm)
    s_m0 = TM.snap(env)
    t0 = time.perf_counter()
    res = await F.run_list(env, "B", cond_full, measure)
    wall = time.perf_counter() - t0
    s_m1 = TM.snap(env)
    st1 = await asyncio.to_thread(env.sw.status)
    o1 = other_user_processes(min_cpu=10.0)
    n = len(res)
    D = TM.dsnap(s_m0, s_m1, n)
    vi_miss = sum(v for k, v in s_m1["miss"].items() if k.startswith("vector_index/")) - \
        sum(v for k, v in s_m0["miss"].items() if k.startswith("vector_index/"))
    g = lambda k: np.array([r.stage_ms.get(k, np.nan) for r in res if not r.error], float)  # noqa: E731
    to, se, c2, fe = g("total"), g("search"), g("c2_select"), g("fetch")
    errs = [r for r in res if r.error]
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
    thr = 50.0
    s = {"run_id": run_id, "track": "E", "cond": cond_full, "block": block, "slot": slot, "label": label, "start_kst": now_kst(),
         "high": ctx.get("high"), "low": ctx.get("low"), "n_done": n, "n_err": len(errs), "wall_s": wall, "qps": n / wall,
         "total_p50": F.pct(to, 50), "total_p95": F.pct(to, 95), "total_p99": F.pct(to, 99),
         "search_p50": F.pct(se, 50), "search_p95": F.pct(se, 95), "search_mean": float(np.nanmean(se)),
         "c2_mean": float(np.nanmean(c2)), "c2_p95": F.pct(c2, 95),
         "fetch_p50": F.pct(fe, 50), "fetch_p95": F.pct(fe, 95), "fetch_p99": F.pct(fe, 99), "fetch_mean": float(np.nanmean(fe)),
         "total_mean": float(np.nanmean(to)), "fetch_share_mean": float(np.nanmean(fe) / np.nanmean(to)),
         "loaded_bytes_q": D["miss_sf_q"], "evicted_bytes_q": D["evicted_q"], "vector_index_miss_bytes": vi_miss,
         "loop1_bytes_q": D["loop1_bytes_q"],
         "slow_frac": float((to > thr).mean()), "slow_median_ms": float(np.median(to[to > thr])) if (to > thr).any() else None,
         "status_end": {k: st1.get(k) for k in ("memory_current_mb", "anon_mb", "file_mb")},
         "warm": TM.dsnap(s_w0, s_m0, len(warm)), "failed": fail}
    F.wjson(rd / "run.json", s)
    with open(rd / "per_query.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["order", "q_idx", "total_ms", "search_ms", "c2_ms", "fetch_ms", "n_chunks", "error"])
        for i, r in enumerate(res):
            w.writerow([i, r.q_idx, *(f"{r.stage_ms.get(k, float('nan')):.3f}" for k in ("total", "search", "c2_select", "fetch")),
                        len(r.fetched_ids), r.error or ""])
    if keep_ctx:
        with open(rd / "contexts.jsonl", "w") as f:
            for r in res:
                f.write(json.dumps({"q_idx": r.q_idx, "hits": [h.chunk_id for h in r.hits], "fetched": r.fetched_ids}) + "\n")
    V.append_summary(out / "runs_summary_E.csv", s)
    log(f"  {run_id}: qps {s['qps']:.0f} total p50 {s['total_p50']:.1f} p95 {s['total_p95']:.1f} p99 {s['total_p99']:.1f} "
        f"search p50 {s['search_p50']:.1f} fetch p50 {s['fetch_p50']:.1f} share {s['fetch_share_mean']:.2f} "
        f"loaded/q {s['loaded_bytes_q'] / 1024:.0f}KB vi_miss {vi_miss / 2**20:.1f}MB fail {fail}")
    if fail and any("다른" in x for x in fail):
        raise RuntimeError(f"다른 사용자 감지 → 중단: {fail}")
    return s


async def load_sets(env, ctx, targets, tag):
    if not F.check_busy(ctx["out"], False):
        raise RuntimeError(f"{tag}: check_busy 조용함 아님 → 멈춤")
    g = MilvusGuard(env.cfg["milvus"]["uri"], env.cfg["run"]["metrics_url"], targets, allow_preloaded=False)
    free, act = await asyncio.to_thread(g.preflight, targets, 10.0)
    if not free:
        raise RuntimeError(f"{tag}: preflight 실패 {act['busy_reasons']}")
    t = time.perf_counter()
    await asyncio.to_thread(g.load_needed)
    ctx["guards"].append(g)
    F.wjson(F.STATE_FILE, {"loaded": targets, "at": now_kst(), "out": str(ctx["out"])})
    await asyncio.sleep(10)
    s = TM.snap(env)
    st = await asyncio.to_thread(env.sw.status)
    info = {"tag": tag, "load_s": time.perf_counter() - t, "loaded_all_bytes": sum(s["loaded"].values()),
            "loaded_mem_bytes": sum(v for k, v in s["loaded"].items() if k.endswith("/memory")), "loaded_by_type": s["loaded"],
            "hiwm": s["hiwm"], "lowm": s["lowm"], "status": {k: st.get(k) for k in ("memory_current_mb", "anon_mb", "file_mb")}}
    ctx["rep"].setdefault("load_info", []).append(info)
    log(f"{tag}: load {info['load_s']:.1f}s loaded {info['loaded_all_bytes'] / 2**20:.1f}MB hiwm {s['hiwm'] / 2**20:.1f}MB status {info['status']}")
    return g, info


async def release_g(env, ctx, g):
    rel = await asyncio.to_thread(g.release_safe, 10.0)
    ctx["rep"].setdefault("release", []).append(rel)
    if g in ctx["guards"]:
        ctx["guards"].remove(g)
    log("release", [(r["collection"], r["action"]) for r in rel])
    return rel


def e2e_quality(env, out, run_ids):
    """실제 반환 context ID 기준 정답 문자열 포함률 (보고용). 실험 1 값과 나란히."""
    need = set()
    ctxs = {}
    for rid in run_ids:
        c = rid.split("_")[-2] + "_" + rid.split("_")[-1] if "AA" not in rid else None
        rows = [json.loads(l) for l in open(out / "runs" / rid / "contexts.jsonl")]
        ctxs[rid] = rows
        for r in rows:
            need |= set(r["fetched"])
    tx = read_chunks_jsonl(env.cfg["dataset"]["files"]["chunks"]["path"], need)
    doc = np.asarray(env.meta.doc_idx)
    res = {}
    for rid, rows in ctxs.items():
        h = [float(answer_hit(r["fetched"], tx, doc, env.qd.answers[r["q_idx"]])) for r in rows]
        res[rid] = {"hit": float(np.mean(h)), "n": len(h), "chunks": float(np.mean([len(r["fetched"]) for r in rows]))}
    return res


async def step_E(env, ctx):
    rep, out = ctx["rep"], ctx["out"]
    chk = await asyncio.to_thread(sel_check)
    rep["E_check"] = chk
    log("nq1m_sel check", json.dumps({k: chk.get(k) for k in ("exists", "same_index_params", "row_count", "index_mmap", "vec_field_mmap")}, default=str))
    if not chk.get("exists") or not chk.get("same_index_params") or int(chk.get("row_count") or 0) != 1_000_000:
        rep["E_skip"] = "nq1m_sel 없음 또는 인덱스 조건 불일치"; return
    if not F.check_busy(out, False):
        raise RuntimeError("E: check_busy 조용함 아님")
    ctx["mmap_orig"] = {"index_mmap": chk["index_mmap"], "vec_field_mmap": chk["vec_field_mmap"]}
    ctx["mmap_changed"] = True
    await asyncio.to_thread(set_sel_mmap, True, rep.setdefault("mmap_ops", []))
    # 기본 메모리 (evict off, 세 컬렉션 load) → 비율
    targets = [SEL, F.DOC, F.RAND]
    env.mine = {("jaeeun", "nq1m_sel"), ("jihyeon", "w13c1_doc"), ("jihyeon", "w13c1_rand")}
    g, info = await load_sets(env, ctx, targets, "E_base_evict_off")
    base = info["loaded_mem_bytes"]          # 변경 기록 v4.2-1: memory 위치만 (mmap 인덱스는 location=disk라 메모리 예산 밖)
    rep["E_base_all_locations_bytes"] = info["loaded_all_bytes"]
    await release_g(env, ctx, g)
    hi, lo, r = TM.ratio(base, 0.10)
    ctx.update(high=hi, low=lo)
    rep["E_budget"] = {"base_mem_bytes": base, "text_budget_bytes": TM.TEXT_FIELD_BYTES * 0.10, "ratio_exact": r, "high": hi, "low": lo}
    log(f"E: 기본 {base / 2**20:.1f}MB + 본문 10% → HIGH {hi} LOW {lo}")
    TM.set_evict(env, ctx, hi, lo, "E_b10")
    g, info = await load_sets(env, ctx, targets, "E_after_evict")
    rep["E_budget"]["after_evict_load"] = info
    if info["hiwm"] <= 0:
        raise RuntimeError("E: watermark 0 → evict 미적용")
    cfg = sel_cfg(env)
    await env.aclose()
    env.adapters("B")
    env.search = SelSearch(env.meta, cfg, queries=env.ql)
    env.mine = {("jaeeun", "nq1m_sel"), ("jihyeon", "w13c1_doc"), ("jihyeon", "w13c1_rand")}
    # 검색 정합성 (측정 질의 2,000개, Top-10 / Top-20)
    so = {10: 0, 20: 0}; ss = {10: 0, 20: 0}
    for q in env.measure:
        for k in (10, 20):
            hs = await env.search.search((env.cfg["run"]["query_set"], q), topk=k, ef=F.EF)
            ids = [h.chunk_id for h in hs]
            so[k] += ids == env.e1_hits[q][:k]; ss[k] += set(ids) == set(env.e1_hits[q][:k])
    rep["E_search_consistency"] = {f"top{k}": {"n": len(env.measure), "same_order": so[k], "same_set": ss[k]} for k in (10, 20)}
    log("E search consistency", rep["E_search_consistency"])
    # 예비 1회
    pre = await e2e_run(env, ctx, "doc_A3", "E_pre_doc_A3", label="pre")
    rep["E_prelim"] = {"search_p50": pre["search_p50"], "vector_index_miss_bytes": pre["vector_index_miss_bytes"],
                       "total_p95": pre["total_p95"], "loaded_bytes_q": pre["loaded_bytes_q"]}
    if pre["search_p50"] > 100 or pre["vector_index_miss_bytes"] > 0:
        rep["E_stop"] = f"예비: search p50 {pre['search_p50']:.1f}ms, vector_index miss {pre['vector_index_miss_bytes']}B → 본 측정 안 함"
        log(rep["E_stop"])
        await release_g(env, ctx, g); return
    rep["E_blocks"] = {}
    for b in range(1, 6):
        if not F.check_busy(out, False):
            raise RuntimeError(f"E 블록 {b}: check_busy 조용함 아님")
        order = V.block_order(COND_E5, b)
        seen, retry = 0, []
        for i, c in enumerate(order):
            lab = ""
            if c == "doc_A3":
                seen += 1; lab = f"AA{seen}"
            s = await e2e_run(env, ctx, c, f"E_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}", block=b, slot=i, label=lab)
            if s["failed"]:
                retry.append((i, c, lab))
        for i, c, lab in retry:
            await e2e_run(env, ctx, c, f"E_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}_retry", block=b, slot=i, label=lab + "_retry")
        rep["E_blocks"][b] = {"order": order, "retried": retry}
        F.wjson(out / "report_post.json", rep)
    await release_g(env, ctx, g)
    # 실제 반환 context ID 기준 품질 (블록 1의 조건별 run + 예비)
    b1 = [p.name for p in sorted((out / "runs").glob("E_b1_*")) if "retry" not in p.name]
    rep["E_quality"] = await asyncio.to_thread(e2e_quality, env, out, b1)
    log("E quality", rep["E_quality"])
    # mmap 원복 (release 뒤)
    await asyncio.to_thread(set_sel_mmap, False, rep["mmap_ops"])
    ctx["mmap_changed"] = False


# ---------------------------------------------------------------------------
# v4.3 clients 1 진단, v4.4 트랙 M 반복 추가
# ---------------------------------------------------------------------------
async def diag_c1(env, ctx, cond_full, run_id):
    """clients 1, 예열 300 → 측정 1,000. 질의마다 직전·직후 메트릭 (메트릭 읽는 시간은 지연 밖)."""
    out = ctx["out"]
    rd = out / "runs" / run_id; rd.mkdir(parents=True, exist_ok=True)
    layout, cond = cond_full.split("_")
    fn = F.make_fetch_one(env, layout, cond)
    qset = env.cfg["run"]["query_set"]
    warm = env.warm[:300]
    meas = env.measure[:1000]
    for q in warm:
        await fn((qset, q))

    def m():
        ms = env.sampler.scrape_fn()
        o = {"miss_sf": 0.0, "evicted": 0.0, "cells_sf": 0.0, "loaded_sf": 0.0, "load_cnt": 0.0}
        for name, lb, v in ms:
            if name == "internal_cache_cell_access_miss_bytes_total" and lb.get("data_type") == "scalar_field":
                o["miss_sf"] += v
            elif name == "internal_cache_evicted_bytes_total":
                o["evicted"] += v
            elif name == "internal_cache_cell_loaded_count" and lb.get("data_type") == "scalar_field":
                o["cells_sf"] += v
            elif name == "internal_cache_loaded_bytes" and lb.get("data_type") == "scalar_field":
                o["loaded_sf"] += v
            elif name == "internal_cache_load_latency_microseconds_count" and lb.get("data_type") == "scalar_field":
                o["load_cnt"] += v
        return o
    rows = []
    for i, q in enumerate(meas):
        a = m()
        t = time.perf_counter()
        r = await fn((qset, q))
        ms_ = (time.perf_counter() - t) * 1e3
        b = m()
        rows.append({"order": i, "q_idx": q, "latency_ms": ms_, "fetch_ms": r.stage_ms.get("fetch", np.nan),
                     "miss_sf_bytes": b["miss_sf"] - a["miss_sf"], "evicted_bytes": b["evicted"] - a["evicted"],
                     "cell_loads": b["load_cnt"] - a["load_cnt"], "cells_after": b["cells_sf"], "loaded_sf_after": b["loaded_sf"],
                     "n_chunks": len(r.fetched_ids), "error": r.error or ""})
    with open(rd / "per_query.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lat = np.array([x["fetch_ms"] for x in rows]); ld = np.array([x["miss_sf_bytes"] for x in rows]) > 0
    cl = np.array([x["cell_loads"] for x in rows])
    slow = lat > 50
    s = {"run_id": run_id, "cond": cond_full, "n": len(rows), "p50": F.pct(lat, 50), "p95": F.pct(lat, 95), "p99": F.pct(lat, 99),
         "slow_frac": float(slow.mean()), "slow_median": float(np.median(lat[slow])) if slow.any() else None,
         "load_frac": float(ld.mean()), "slow_with_load": float((slow & ld).sum() / max(slow.sum(), 1)),
         "load_with_slow": float((slow & ld).sum() / max(ld.sum(), 1)),
         "median_lat_load": float(np.median(lat[ld])) if ld.any() else None, "median_lat_noload": float(np.median(lat[~ld])) if (~ld).any() else None,
         "cell_loads_dist": {str(k): int((cl == k).sum()) for k in sorted(set(cl.astype(int).tolist()))},
         "miss_bytes_q": float(np.mean([x["miss_sf_bytes"] for x in rows]))}
    F.wjson(rd / "run.json", s)
    log(f"  {run_id}: p50 {s['p50']:.1f} p95 {s['p95']:.1f} slow {s['slow_frac']:.3f} slow_med {s['slow_median']} "
        f"load_frac {s['load_frac']:.3f} slow∩load/slow {s['slow_with_load']:.3f} cells {s['cell_loads_dist']}")
    return s


async def step_M(env, ctx):
    rep, out = ctx["rep"], ctx["out"]
    hi, lo = 0.0057, 0.0055                               # 트랙 M 예산 1과 같은 값
    ctx.update(high=hi, low=lo, base_mem=56512208.0, slow_ms=50)
    TM.set_evict(env, ctx, hi, lo, "M_b10_post")
    await env.aclose()
    targets = [F.DOC, F.RAND]
    g, info = await load_sets(env, ctx, targets, "M_post_after_evict")
    env.adapters("A")
    env.mine = {("jihyeon", "w13c1_doc"), ("jihyeon", "w13c1_rand")}
    rep["M_post_load"] = info
    if info["hiwm"] <= 0:
        raise RuntimeError("M: watermark 0 → evict 미적용")
    # v4.3 clients 1
    rep["diag_c1"] = []
    for rp in (1, 2):
        order = ["rand_A1", "doc_A1", "doc_A3"]; random.Random(20261129 + rp).shuffle(order)
        for c in order:
            rep["diag_c1"].append(await diag_c1(env, ctx, c, f"D_c1_r{rp}_{c}"))
    F.wjson(out / "report_post.json", rep)
    # v4.4 블록 6~8
    mctx = {"out": out, "rep": rep, "guards": ctx["guards"], "high": hi, "low": lo, "base_mem": 56512208.0, "slow_ms": 50}
    rep["M_blocks"] = {}
    for b in (6, 7, 8):
        if not F.check_busy(out, False):
            raise RuntimeError(f"M 블록 {b}: check_busy 조용함 아님")
        order = V.block_order(COND_M4, b)
        seen, retry = 0, []
        for i, c in enumerate(order):
            lab = ""
            if c == "doc_A3":
                seen += 1; lab = f"AA{seen}"
            s = await TM.one_run(env, mctx, c, f"M_b10_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}", block=b, slot=i, label=lab, budget="b10post")
            if s["failed"]:
                retry.append((i, c, lab))
        for i, c, lab in retry:
            await TM.one_run(env, mctx, c, f"M_b10_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}_retry", block=b, slot=i,
                             label=lab + "_retry", budget="b10post")
        rep["M_blocks"][b] = {"order": order, "retried": retry}
        F.wjson(out / "report_post.json", rep)
    await release_g(env, ctx, g)


def step_milvus(out: Path):
    class A:
        backend = "milvus"
    env = F.Env(A(), out)
    rep = {"plan": "PLAN_w14_e2.md v4 (사후 추가)", "start_kst": now_kst()}
    ctx = {"out": out, "rep": rep, "guards": [], "mmap_changed": False}
    lock = RunLock(F.LOCK_FILE)
    rc = 0
    try:
        lock.acquire({"run": "w14_e2_post", "out": str(out)})
        rep["evict_show_start"] = SW.evict_show()

        async def go():
            try:
                await step_E(env, ctx)
                await step_M(env, ctx)
            finally:
                for g in list(ctx["guards"]):
                    try:
                        await release_g(env, ctx, g)
                    except Exception as e:  # noqa: BLE001
                        rep.setdefault("release_errors", []).append(str(e))
                await env.aclose()
        asyncio.run(go())
    except BaseException as e:  # noqa: BLE001
        rep["exception"] = f"{type(e).__name__}: {e}"; rc = 1
        log("[error]", rep["exception"])
    finally:
        if ctx.get("mmap_changed"):
            try:
                from pymilvus import MilvusClient as _M
                _c = _M(uri="http://localhost:19530", db_name="jaeeun")
                if "NotLoad" not in str(_c.get_load_state("nq1m_sel")["state"]):
                    _c.release_collection("nq1m_sel")
                set_sel_mmap(False, rep.setdefault("mmap_ops", []))
                rep["mmap_restored"] = True
            except Exception as e:  # noqa: BLE001
                rep["mmap_restored"] = f"실패: {e}"; rc = rc or 5
        try:
            if rep.get("evict"):
                SW.evict(env.sw, ["off"], log=log)
                TM.wait_healthy(env)
            rep["evict_off"] = "ok"
        except Exception as e:  # noqa: BLE001
            rep["evict_off"] = f"실패: {e}"; rc = rc or 5
        try:
            env.sw.reset()
        except Exception:  # noqa: BLE001
            pass
        rep["evict_show_end"] = SW.evict_show()
        try:
            rep["status_end"] = env.sw.status()
        except Exception as e:  # noqa: BLE001
            rep["status_end"] = str(e)
        try:
            rep["sel_check_end"] = sel_check()
        except Exception as e:  # noqa: BLE001
            rep["sel_check_end"] = str(e)
        rep["switch_history"] = env.sw.history
        rep["end_kst"] = now_kst(); rep["rc"] = rc
        F.wjson(out / "report_post.json", rep)
        lock.release()
    log(f"done rc={rc}")
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["F", "F_analyze", "milvus"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt(f"signal {s}")))
    rp = out / "report_post_F.json"
    if a.step == "F":
        rep = {}
        asyncio.run(step_F(out, rep)); F.wjson(rp, rep); return 0
    if a.step == "F_analyze":
        rep = json.loads(rp.read_text()) if rp.exists() else {}
        v = step_F_analyze(out, rep); F.wjson(rp, rep)
        print(json.dumps(v, ensure_ascii=False, indent=1, default=str)[:6000]); return 0
    return step_milvus(out)


if __name__ == "__main__":
    sys.exit(main())
