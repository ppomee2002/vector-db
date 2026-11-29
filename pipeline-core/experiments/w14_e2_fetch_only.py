"""PLAN_w14_e2 드라이버: 모드 A(Fetch-only)와 모드 B(E2E), 예비 실험(P0~P4)과 본 실험(블록).

실험 계층 코드다. modules/*, interfaces.py, config.yaml은 수정하지 않는다.
  - C1 본문 조회: modules/c1_jihyeon.C1LayoutJihyeon (backend milvus, batch, query_pk_in)
  - 검색: modules/search_milvus.MilvusSearchAdapter (junlim/nq_seq, ef 64, output_fields=[])
  - C2: modules/c2_bc1 (bc1_v1). A2(무작위 이웃)는 실험 1 seed 0과 같은 식으로 이 파일에서 만든다.
  - 스케줄러: modules/c3_m7.C3M7Junlim m3, clients 16, max_queries = 2,000 (고정 작업량)
  - 안전: check_busy.sh → RunLock → MilvusGuard(preflight, load) → ... → finally: switch reset + release_safe

    PY=/workspace/jaeeun/venv/bin/python
    # mock 검증 (Milvus·스위치 사용 안 함)
    $PY experiments/w14_e2_fetch_only.py --phase pre --mode A --backend mock --out results/w14_e2_mock
    # 예비 실험 (모드 A, 모드 B)
    $PY experiments/w14_e2_fetch_only.py --phase pre --mode A --out results/w14_e2_pre_<시각>
    $PY experiments/w14_e2_fetch_only.py --phase pre --mode B --out results/w14_e2_pre_<시각>
    # 본 실험 (사용자 확인 후)
    $PY experiments/w14_e2_fetch_only.py --phase main --mode A --mem-offset-mb <X> --out results/w14_e2_<시각>
    $PY experiments/w14_e2_fetch_only.py --phase main --mode B --mem-offset-mb <Y> --out results/w14_e2_<시각>
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import w14_e2_switch as SW  # noqa: E402
from interfaces import FetchStats, QueryResult, SearchHit  # noqa: E402
from modules import registry  # noqa: E402
from modules.c1_jihyeon import C1LayoutJihyeon  # noqa: E402
from modules.c3_m7 import C3M7Junlim  # noqa: E402
from modules.chunk_meta import FileChunkMetaLoader  # noqa: E402
from modules.config_loader import load_config  # noqa: E402
from modules.evaluate import answer_hit, read_chunks_jsonl  # noqa: E402
from modules.queries import QueryLoader  # noqa: E402
from modules.run_meta import MilvusGuard, RunLock, now_kst  # noqa: E402
from modules.search_milvus import MilvusSearchAdapter  # noqa: E402
import modules.c2_bc1  # noqa: E402,F401

PREP = ROOT / "results" / "w14_e2_prep"
E1 = ROOT / "results" / "w14_e1_20261128_142248"
CHECK_BUSY = "/workspace/junlim/check_busy.sh"
LOCK_FILE = ROOT / "locks" / "milvus_run.lock"
STATE_FILE = ROOT / "locks" / "w14_e2_loaded.json"
TOKENS = "/workspace/jaeeun/sel_fetch_c2x/results/chunk_tokens_gpt2.npy"
DOC, RAND, NQ = "jihyeon/w13c1_doc", "jihyeon/w13c1_rand", "junlim/nq_seq"
CLIENTS, MODE, EF = 16, "m3", 64
B_STAR = 12
OFFSETS = [200, 150, 100]
FETCH_CONDS = [f"{L}_{c}" for L in ("doc", "rand") for c in ("A0", "A1", "A2", "A3", "A4", "A5", "A6")]
E2E_CONDS = ["doc_A0", "doc_A1", "doc_A2", "doc_A3", "doc_A4", "rand_A0", "rand_A1", "rand_A3"]
N_BLOCKS = 5
STOP = {"flag": False}
asyncio_sleep_scale = 1.0   # mock 지연 배율 (트랙 F mock 검증에서만 줄임)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def wjson(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str))


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


# ---------------------------------------------------------------------------
# mock 어댑터
# ---------------------------------------------------------------------------
class MockC1:
    def __init__(self, layout, texts):
        self.layout, self.texts = layout, texts

    async def fetch_text(self, ids, *, mode, batch_impl):
        ids = list(dict.fromkeys(int(c) for c in ids))
        await asyncio.sleep((0.02 + 0.0005 * len(ids) * (2 if self.layout == "rand" else 1)) * asyncio_sleep_scale)
        out = {c: self.texts.get(c, "x" * 300) for c in ids}
        nb = sum(len(t.encode()) for t in out.values())
        SW.MOCK.add(nb if self.layout == "rand" else nb // 2, f"jihyeon/w13c1_{self.layout}/Query")
        return out, FetchStats(n_requests=1, n_pks=len(ids), bytes_returned=nb)

    async def aclose(self):
        pass


class MockSearch:
    def __init__(self, hits):
        self.hits = hits

    async def search(self, key, *, topk, ef):
        await asyncio.sleep(0.005)
        SW.MOCK.add(0, "junlim/nq_seq/Search")
        return [SearchHit(chunk_id=c, rank=i, score=1.0 - i * 0.01) for i, c in enumerate(self.hits[key[1]][:topk])]

    async def aclose(self):
        pass


class MockGuard:
    def __init__(self, targets):
        self.targets, self.log, self.loaded_by_me = targets, [], []

    def preflight(self, targets, sample_s=10):
        return True, {"busy_reasons": [], "target_load_state": {t: "NotLoad" for t in targets}}

    def load_needed(self):
        self.loaded_by_me = list(self.targets)
        return self.loaded_by_me

    def release_safe(self, sample_s=10):
        r = [{"collection": t, "action": "released", "reason": "mock", "manual_cmd": None} for t in self.loaded_by_me]
        self.loaded_by_me = []
        return r


# ---------------------------------------------------------------------------
# 실행 환경
# ---------------------------------------------------------------------------
class Env:
    def __init__(self, args, out: Path):
        self.args, self.out = args, out
        self.mock = args.backend == "mock"
        cfg, _ = load_config(ROOT / "runs" / "w14_e1.yaml")
        cfg["run"]["milvus_allowed_load"] = [NQ, DOC, RAND]
        cfg["run"]["allow_preloaded_targets"] = False
        cfg["run"]["verify_search_doc_idx"] = False      # 검색 단계에서 본문·필드를 받지 않는다 (output_fields=[])
        self.cfg = cfg
        self.meta = FileChunkMetaLoader(cfg, md5_mode="quick", cache_condition="warm").load(layouts=("seq", "doc", "rand"))
        self.ql = QueryLoader(cfg)
        self.qd = self.ql.load(cfg["run"]["query_set"])
        self.measure = [int(r["q_idx"]) for r in csv.DictReader(open(PREP / "measure_queries.csv"))]
        self.warm = [int(r["q_idx"]) for r in csv.DictReader(open(PREP / "warm_queries.csv"))]
        self.sets = {}
        for l in open(PREP / "sets_seed0.jsonl"):
            r = json.loads(l)
            self.sets[r["q_idx"]] = {k: v for k, v in r.items() if k != "q_idx"}
        self.e1_hits = {}
        for l in open(E1 / "hits.jsonl"):
            r = json.loads(l)
            self.e1_hits[r["q_idx"]] = r["chunk_ids"]
        self.ntok = np.load(TOKENS)
        self.c2 = registry.build("c2", "bc1_v1", self.meta, cfg)
        self.sw = SW.MockSwitch(log) if self.mock else SW.Switch(log)
        if self.mock:
            self.sampler = SW.Sampler(SW.mock_scrape, SW.mock_diskstats)
        else:
            self.sampler = SW.Sampler(SW.scrape_url(cfg["run"]["metrics_url"]), SW.read_diskstats)
        self.c1 = {}
        self.search = None
        self.mine = set()
        self.status_log = []
        self.mem_mb = None
        self.floor = None

    def adapters(self, mode):
        lay_cfg = lambda L: {**self.cfg, "c1": {**self.cfg["c1"], "impl": "layout_jihyeon", "backend": "milvus",  # noqa: E731
                                                "layout": L, "fetch_mode": "batch", "batch_impl": "query_pk_in"}}
        if self.mock:
            need = set()
            for s in self.sets.values():
                for v in s.values():
                    need |= set(v)
            tx = {c: f"text {c}" for c in need}
            self.c1 = {L: MockC1(L, tx) for L in ("doc", "rand")}
            self.search = MockSearch(self.e1_hits) if mode == "B" else None
        else:
            self.c1 = {L: C1LayoutJihyeon(self.meta, lay_cfg(L)) for L in ("doc", "rand")}
            self.search = MilvusSearchAdapter(self.meta, self.cfg, queries=self.ql) if mode == "B" else None
        self.mine = {("jihyeon", "w13c1_doc"), ("jihyeon", "w13c1_rand")} | ({("junlim", "nq_seq")} if mode == "B" else set())

    async def aclose(self):
        for c in self.c1.values():
            await c.aclose()
        if self.search is not None:
            await self.search.aclose()

    def status(self, tag):
        s = self.sw.status()
        s.pop("raw", None) if tag != "floor" else None
        s.update(tag=tag, at=time.time())
        self.status_log.append(s)
        return s


# ---------------------------------------------------------------------------
# run_one
# ---------------------------------------------------------------------------
def make_fetch_one(env: Env, layout, cond, keep_text=None):
    c1 = env.c1[layout]

    async def run_one(key):
        q = int(key[1])
        ids = env.sets[q][cond]
        r = QueryResult(query_set=key[0], q_idx=q, hits=[], context_ids=list(ids), neighbor_ids=[], fetched_ids=[])
        try:
            t = time.perf_counter()
            texts, st = await c1.fetch_text(ids, mode="batch", batch_impl="query_pk_in")
            r.stage_ms["fetch"] = (time.perf_counter() - t) * 1e3
            r.fetch_stats = st
            r.fetched_ids = sorted(int(k) for k in texts)
            miss = set(ids) - set(r.fetched_ids)
            if miss:
                r.error = f"missing {len(miss)}"
            if keep_text is not None:
                keep_text[q] = texts
        except Exception as e:  # noqa: BLE001
            r.error = f"fetch: {type(e).__name__}: {e}"
        return r
    return run_one


def e2e_select(env: Env, cond, q, hits):
    """(context_ids, neighbor_ids)."""
    if cond == "A1":
        return [h.chunk_id for h in hits[:20]], []
    t10 = [h.chunk_id for h in hits[:10]]
    if cond == "A0":
        return t10, []
    if cond == "A3":
        return t10, [int(x) for x in env.c2.select_neighbors(t10, policy="BC1")]
    allv = [int(x) for x in env.c2.select_neighbors(t10, policy="all")]
    if cond == "A4":
        return t10, allv
    if cond == "A2":                                   # 실험 1 seed 0과 같은 식: Random(0*1_000_003 + q)
        p = list(allv)
        random.Random(0 * 1_000_003 + q).shuffle(p)
        return t10, p[:B_STAR]
    raise ValueError(cond)


def make_e2e_one(env: Env, layout, cond, keep_text=None):
    c1 = env.c1[layout]
    topk = 20 if cond == "A1" else 10
    qset = env.cfg["run"]["query_set"]

    async def run_one(key):
        q = int(key[1])
        r = QueryResult(query_set=qset, q_idx=q, hits=[], context_ids=[], neighbor_ids=[], fetched_ids=[])
        stage = "search"
        try:
            t = time.perf_counter()
            hits = await env.search.search((qset, q), topk=topk, ef=EF)
            r.stage_ms["search"] = (time.perf_counter() - t) * 1e3
            r.hits = list(hits)
            stage = "c2_select"
            t = time.perf_counter()
            ctx, nb = e2e_select(env, cond, q, hits)
            r.stage_ms["c2_select"] = (time.perf_counter() - t) * 1e3
            r.context_ids, r.neighbor_ids = ctx, nb
            stage = "fetch"
            want = sorted(set(ctx) | set(nb))
            t = time.perf_counter()
            texts, st = await c1.fetch_text(want, mode="batch", batch_impl="query_pk_in")
            r.stage_ms["fetch"] = (time.perf_counter() - t) * 1e3
            r.fetch_stats = st
            r.fetched_ids = sorted(int(k) for k in texts if int(k) in set(want))
            miss = set(want) - set(r.fetched_ids)
            if miss:
                r.error = f"missing {len(miss)}"
            if keep_text is not None:
                keep_text[q] = texts
        except Exception as e:  # noqa: BLE001
            r.error = f"{stage}: {type(e).__name__}: {e}"
        return r
    return run_one


async def run_list(env, mode, cond_full, qs, keep_text=None):
    layout, cond = cond_full.split("_")
    fn = make_e2e_one(env, layout, cond, keep_text) if mode == "B" else make_fetch_one(env, layout, cond, keep_text)
    keys = [(env.cfg["run"]["query_set"], q) for q in qs]
    c3 = C3M7Junlim()
    return await c3.run_many(keys, fn, mode=MODE, clients=CLIENTS, cap=8, warmup_s=0, duration_s=0, max_queries=len(keys))


# ---------------------------------------------------------------------------
# 한 run (PLAN 4.3)
# ---------------------------------------------------------------------------
def bins_ok(samples, t0, t1, nq_bins=None):
    """측정 구간 5등분: 각 구간 miss_disk 증가량. 기준 = 5개 모두 > 0, 마지막 ≥ 첫 구간의 25%."""
    pts = [(s["t"], SW.miss_disk(s["m"])) for s in samples if "m" in s and t0 - 0.01 <= s["t"] <= t1 + 0.01]
    if len(pts) < 3:
        return {"ok": False, "reason": "표본 부족", "bins": []}
    ts = np.array([p[0] for p in pts]); vs = np.array([p[1] for p in pts])
    edges = np.linspace(t0, t1, 6)
    val = np.interp(edges, ts, vs)
    inc = np.diff(val).tolist()
    ok = all(x > 0 for x in inc) and inc[-1] >= 0.25 * inc[0] if inc[0] > 0 else False
    return {"ok": bool(ok), "bins": inc}


async def one_run(env: Env, mode, cond_full, run_id, *, block=None, slot=None, label=""):
    """reclaim → 예열 500 → status → 측정 2,000 (1초 표본) → status. 결과 dict."""
    rd = env.out / "runs" / run_id
    rd.mkdir(parents=True, exist_ok=True)
    st0 = env.status("pre")
    if env.mem_mb is not None and (st0["memory_high_mb"] is None or abs(st0["memory_high_mb"] - env.mem_mb) > 15):
        fail_mem = f"memory.high {st0['memory_high_raw']} != 설정 {env.mem_mb}MB"
    else:
        fail_mem = None if env.mem_mb is not None or st0["memory_high_raw"] == "max" else f"memory.high {st0['memory_high_raw']} != max"
    env.sw.reclaim()
    t = time.perf_counter()
    wres = await run_list(env, mode, cond_full, env.warm)
    warm_s = time.perf_counter() - t
    st1 = env.status("measure_start")
    env.sampler.start()
    a = env.sampler.snap("start")
    t0 = time.perf_counter()
    res = await run_list(env, mode, cond_full, env.measure)
    wall = time.perf_counter() - t0
    b = env.sampler.snap("end")
    env.sampler.stop()
    st2 = env.status("measure_end")
    d = SW.delta(a, b)
    n = len(res)
    errs = [r for r in res if r.error]
    other = {k: v for k, v in d["req"].items() if tuple(k.split("/")[:2]) not in env.mine}
    fail = []
    if len(errs) > 0.005 * n:
        fail.append(f"오류 질의 {len(errs)}개 > 0.5%")
    if d["restarted"]:
        fail.append("측정 중 Milvus 재시작")
    if fail_mem:
        fail.append(fail_mem)
    if env.mem_mb is not None and (st2["memory_high_mb"] is None or abs(st2["memory_high_mb"] - env.mem_mb) > 15):
        fail.append(f"끝 memory.high {st2['memory_high_raw']} != 설정")
    if st2["events"].get("oom_kill", 0) > st0["events"].get("oom_kill", 0):
        fail.append("oom_kill 증가")
    if other:
        fail.append(f"다른 컬렉션 데이터 요청: {other}")
    if n != len(env.measure):
        fail.append(f"완료 질의 {n} != {len(env.measure)}")
    g = lambda k: np.array([r.stage_ms.get(k, np.nan) for r in res if not r.error], float)  # noqa: E731
    fe, to, se, c2 = g("fetch"), g("total"), g("search"), g("c2_select")
    nbytes = [r.fetch_stats.bytes_returned for r in res if r.fetch_stats]
    nreq = [r.fetch_stats.n_requests for r in res if r.fetch_stats]
    nch = [len(r.fetched_ids) for r in res]
    tok = [int(env.ntok[r.fetched_ids].sum()) if r.fetched_ids else 0 for r in res]
    dl, ds = d["disk"].get("loop1", {}), d["disk"].get("sda", {})
    summ = {
        "run_id": run_id, "mode": mode, "cond": cond_full, "block": block, "slot": slot, "label": label,
        "start_kst": now_kst(), "n_done": n, "n_err": len(errs), "wall_s": wall, "warm_s": warm_s, "n_warm": len(wres),
        "qps": n / wall, "fetch_p50": pct(fe, 50), "fetch_p95": pct(fe, 95), "total_p50": pct(to, 50), "total_p95": pct(to, 95),
        "search_p50": pct(se[~np.isnan(se)], 50) if mode == "B" else None,
        "search_p95": pct(se[~np.isnan(se)], 95) if mode == "B" else None,
        "c2_mean": float(np.nanmean(c2)) if mode == "B" else None, "c2_p95": pct(c2[~np.isnan(c2)], 95) if mode == "B" else None,
        "bytes_q": float(np.mean(nbytes)) if nbytes else None, "req_q": float(np.mean(nreq)) if nreq else None,
        "chunks_q": float(np.mean(nch)), "tokens_q": float(np.mean(tok)),
        "milvus_cpu_cores": (d["cpu_s"] / d["sec"]) if d["cpu_s"] is not None else None,
        "miss_disk_q": d["miss_disk"] / n, "miss_by_type_q": {k: v / n for k, v in d["miss"].items() if v},
        "hit_by_type_q": {k: v / n for k, v in d["hit"].items() if v},
        "loop1_reads_q": dl.get("reads", 0) / n, "loop1_sect_q": dl.get("read_sectors", 0) / n,
        "sda_reads_q": ds.get("reads", 0) / n, "sda_sect_q": ds.get("read_sectors", 0) / n,
        "mem_set_mb": env.mem_mb, "floor_mb": env.floor,
        "status": {"pre": st0, "measure_start": st1, "measure_end": st2},
        "bins_miss": bins_ok(env.sampler.samples, a["t"], b["t"]),
        "other_requests": other, "failed": fail, "err_examples": [r.error for r in errs[:3]],
    }
    wjson(rd / "run.json", summ)
    with open(rd / "per_query.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["order", "q_idx", "fetch_ms", "total_ms", "search_ms", "c2_ms", "n_chunks", "bytes", "n_requests", "error"])
        for i, r in enumerate(res):
            w.writerow([i, r.q_idx, *(f"{r.stage_ms.get(k, float('nan')):.3f}" for k in ("fetch", "total", "search", "c2_select")),
                        len(r.fetched_ids), r.fetch_stats.bytes_returned if r.fetch_stats else "",
                        r.fetch_stats.n_requests if r.fetch_stats else "", r.error or ""])
    with open(rd / "samples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "tag", "miss_disk", "cpu_s", "loop1_reads", "loop1_sect", "sda_reads", "sda_sect"])
        for s in env.sampler.samples:
            if "m" not in s:
                continue
            w.writerow([f"{s['t']:.3f}", s["tag"], SW.miss_disk(s["m"]), s["m"]["cpu_s"],
                        s["d"].get("loop1", {}).get("reads"), s["d"].get("loop1", {}).get("read_sectors"),
                        s["d"].get("sda", {}).get("reads"), s["d"].get("sda", {}).get("read_sectors")])
    if mode == "B":
        with open(rd / "contexts.jsonl", "w") as f:
            for r in res:
                f.write(json.dumps({"q_idx": r.q_idx, "hits": [h.chunk_id for h in r.hits], "fetched": r.fetched_ids}) + "\n")
    with open(env.out / "runs_summary.csv", "a", newline="") as f:
        keys = ["run_id", "mode", "cond", "block", "slot", "label", "qps", "fetch_p50", "fetch_p95", "total_p50", "total_p95",
                "search_p50", "search_p95", "c2_mean", "bytes_q", "req_q", "chunks_q", "tokens_q", "milvus_cpu_cores",
                "miss_disk_q", "loop1_reads_q", "loop1_sect_q", "sda_sect_q", "mem_set_mb", "n_err", "failed"]
        new = f.tell() == 0
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: (f"{summ[k]:.4f}" if isinstance(summ[k], float) else summ[k]) for k in keys})
    log(f"  run {run_id} {cond_full}: qps {summ['qps']:.0f} fetch p50 {summ['fetch_p50']:.2f} total p95 {summ['total_p95']:.2f} "
        f"miss/q {summ['miss_disk_q']:.0f} loop1 sect/q {summ['loop1_sect_q']:.2f} mem.cur {st2['memory_current_mb']} "
        f"bins_ok {summ['bins_miss']['ok']} fail {fail}")
    if STOP["flag"]:
        raise KeyboardInterrupt("signal")
    return summ


# ---------------------------------------------------------------------------
# 예비 실험
# ---------------------------------------------------------------------------
async def p0_check(env: Env, mode):
    """정확성: 본문 == chunks.jsonl, rand PK 매핑(C1이 chunk_id 필드로 역확인), 검색 응답에 본문 없음, Top-10/20 일치."""
    qs = env.warm[:200]
    res = {}
    need = set()
    for q in qs:
        need |= set(env.sets[q]["A3"]) | set(env.e1_hits[q][:20])
    ref = read_chunks_jsonl(env.cfg["dataset"]["files"]["chunks"]["path"], need) if not env.mock else None
    for L in ("doc", "rand"):
        keep = {}
        rr = await run_list(env, mode, f"{L}_A3", qs, keep_text=keep)
        n_err = sum(bool(r.error) for r in rr)
        mism = 0
        if ref is not None:
            for q, tx in keep.items():
                for c, t in tx.items():
                    if c in ref and ref[c] != t:
                        mism += 1
        res[L] = {"n_q": len(rr), "n_err": n_err, "n_text": sum(len(v) for v in keep.values()), "text_mismatch": mism,
                  "errors": [r.error for r in rr if r.error][:3]}
    if mode == "B":
        top = {}
        for k in (10, 20):
            so = ss = 0
            for q in qs:
                hs = await env.search.search((env.cfg["run"]["query_set"], q), topk=k, ef=EF)
                ids = [h.chunk_id for h in hs]
                so += ids == env.e1_hits[q][:k]
                ss += set(ids) == set(env.e1_hits[q][:k])
            top[f"top{k}"] = {"n": len(qs), "same_order": so, "same_set": ss}
        res["search_vs_e1_top40_cut"] = top
        if not env.mock:
            from pymilvus import AsyncMilvusClient
            cli = AsyncMilvusClient(uri=env.cfg["milvus"]["uri"], db_name="junlim")
            try:
                vec = env.ql.load(env.cfg["run"]["query_set"]).vec(qs[0])
                raw = await cli.search(collection_name="nq_seq", data=[vec.astype("float32").tolist()], anns_field="vec",
                                       limit=10, output_fields=[], search_params={"metric_type": "IP", "params": {"ef": EF}})
                h0 = raw[0][0]
                keys = sorted(h0.keys()) if hasattr(h0, "keys") else str(h0)
                ent = h0.get("entity", {}) if hasattr(h0, "get") else {}
                res["search_raw_keys"] = {"hit_keys": keys, "entity_keys": sorted(ent.keys()) if ent else [],
                                          "text_returned": "text" in (ent or {}) or "text" in (keys if isinstance(keys, list) else [])}
            finally:
                await cli.close()
    ok = all(res[L]["n_err"] == 0 and res[L]["text_mismatch"] == 0 for L in ("doc", "rand"))
    if mode == "B" and not env.mock:
        ok = ok and not res["search_raw_keys"]["text_returned"]
    res["ok"] = ok
    return res


async def phase_pre(env: Env, mode, rep):
    rep["P0"] = await p0_check(env, mode)
    log("P0", json.dumps(rep["P0"], ensure_ascii=False, default=str)[:600])
    if not rep["P0"]["ok"]:
        rep["stop"] = "P0 정확성 확인 실패"; return
    tests = ["doc_A0", "rand_A4"] if mode == "A" else ["doc_A0", "rand_A1"]
    if mode == "B":                                     # P3 기준선: mem = max
        env.sw.mem(None); env.mem_mb = None
        rep["P3_base"] = await one_run(env, mode, "doc_A3", "B_P3_base_max", label="P3 mem=max")
    rep["P1"] = {}
    for off in OFFSETS:
        env.mem_mb = int(round(env.floor + off))
        env.sw.mem(env.mem_mb)
        rr = {}
        for c in tests:
            s = await one_run(env, mode, c, f"{mode}_P1_off{off}_{c}", label=f"P1 off{off}")
            rr[c] = {"bins_ok": s["bins_miss"]["ok"], "bins": s["bins_miss"]["bins"], "failed": s["failed"],
                     "miss_disk_q": s["miss_disk_q"], "loop1_sect_q": s["loop1_sect_q"], "qps": s["qps"],
                     "mem_cur_end": s["status"]["measure_end"]["memory_current_mb"],
                     "events_high_end": s["status"]["measure_end"]["events"].get("high"),
                     "oom_kill_end": s["status"]["measure_end"]["events"].get("oom_kill")}
        rep["P1"][off] = {"mem_mb": env.mem_mb, "conds": rr,
                          "ok": all(v["bins_ok"] and not any("oom" in f for f in v["failed"]) for v in rr.values())}
    ok_offs = [o for o in OFFSETS if rep["P1"][o]["ok"]]
    if not ok_offs:
        rep["stop"] = "P1: miss가 측정 구간 내내 증가하는 mem 후보 없음"; return
    off = max(ok_offs)
    rep["chosen_offset_mb"] = off
    env.mem_mb = int(round(env.floor + off))
    rep["chosen_mem_mb"] = env.mem_mb
    env.sw.mem(env.mem_mb)
    if mode == "A":
        rep["P2"] = {}
        for c in ["doc_A0", "doc_A1", "doc_A3", "rand_A1", "rand_A3", "rand_A4"]:
            s = await one_run(env, mode, c, f"A_P2_{c}", label="P2")
            rep["P2"][c] = {"miss_disk_q": s["miss_disk_q"], "loop1_sect_q": s["loop1_sect_q"], "loop1_reads_q": s["loop1_reads_q"],
                            "sda_sect_q": s["sda_sect_q"], "qps": s["qps"], "fetch_p50": s["fetch_p50"], "failed": s["failed"]}
        P = rep["P2"]
        pairs = [("rand_A1", "doc_A3"), ("doc_A1", "doc_A3"), ("rand_A3", "doc_A3")]
        sg = {}
        for x, y in pairs:
            dm = P[x]["miss_disk_q"] - P[y]["miss_disk_q"]
            dl = P[x]["loop1_sect_q"] - P[y]["loop1_sect_q"]
            sg[f"{x}-{y}"] = {"d_miss": dm, "d_loop1": dl, "same_sign": bool(np.sign(dm) == np.sign(dl) and dm != 0)}
        from scipy.stats import spearmanr
        cs = list(P)
        rho = spearmanr([P[c]["miss_disk_q"] for c in cs], [P[c]["loop1_sect_q"] for c in cs]).correlation
        rep["P2_direction"] = {"pairs": sg, "spearman_6": float(rho) if rho == rho else None,
                               "ok": all(v["same_sign"] for v in sg.values())}
        rep["real_io"] = {"rand_A4_loop1_sect_q_at_chosen": rep["P1"][off]["conds"]["rand_A4"]["loop1_sect_q"],
                          "ok": rep["P1"][off]["conds"]["rand_A4"]["loop1_sect_q"] > 0}
    rep["P4"] = []
    for i in range(5):
        s = await one_run(env, mode, "doc_A3", f"{mode}_P4_aa{i + 1}", label="P4 A/A")
        rep["P4"].append({k: s[k] for k in ("qps", "fetch_p50", "fetch_p95", "total_p50", "total_p95", "miss_disk_q",
                                            "loop1_sect_q", "loop1_reads_q", "search_p50", "search_p95", "failed")})
    M = {k: np.array([r[k] for r in rep["P4"]], float) for k in ("qps", "fetch_p50", "fetch_p95", "total_p50", "total_p95",
                                                                  "miss_disk_q", "loop1_sect_q")}
    rep["P4_range"] = {k: {"min": float(v.min()), "max": float(v.max()), "range": float(v.max() - v.min()),
                           "mean": float(v.mean()), "cv": float(v.std(ddof=1) / v.mean()) if v.mean() else None} for k, v in M.items()}
    rep["P4_stable"] = {"miss_cv_le_20pct": (rep["P4_range"]["miss_disk_q"]["cv"] or 0) <= 0.20,
                        "qps_range_le_20pct": rep["P4_range"]["qps"]["range"] / rep["P4_range"]["qps"]["mean"] <= 0.20}
    if mode == "B":
        base, lim = rep["P3_base"], rep["P4"][0]
        rep["P3"] = {"search_p50_max": base["search_p50"], "search_p50_lim": lim["search_p50"],
                     "search_p95_max": base["search_p95"], "search_p95_lim": lim["search_p95"],
                     "ratio_p50": lim["search_p50"] / base["search_p50"], "ratio_p95": lim["search_p95"] / base["search_p95"],
                     "vector_index_miss_q_base": base["miss_by_type_q"].get("vector_index/memory", 0.0) +
                     base["miss_by_type_q"].get("vector_index/disk", 0.0)}
        rep["P3"]["ok"] = rep["P3"]["ratio_p50"] <= 1.25 and rep["P3"]["ratio_p95"] <= 1.5


# ---------------------------------------------------------------------------
# 본 실험 (블록)
# ---------------------------------------------------------------------------
def block_order(mode, b):
    conds = (FETCH_CONDS if mode == "A" else E2E_CONDS) + ["doc_A3"]
    o = list(conds)
    random.Random(20261128 + b).shuffle(o)
    return o


async def phase_main(env: Env, mode, rep):
    env.mem_mb = int(round(env.floor + env.args.mem_offset_mb))
    env.sw.mem(env.mem_mb)
    rep["mem_mb"], rep["blocks"] = env.mem_mb, {}
    for b in range(1, env.args.n_blocks + 1):
        order = block_order(mode, b)
        seen, out, retry = 0, [], []
        for i, c in enumerate(order):
            lab = ""
            if c == "doc_A3":
                seen += 1
                lab = f"AA{seen}"
            s = await one_run(env, mode, c, f"{mode}_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}", block=b, slot=i, label=lab)
            out.append(s["run_id"])
            if s["failed"]:
                retry.append((i, c, lab))
        for i, c, lab in retry:
            await one_run(env, mode, c, f"{mode}_b{b}_s{i:02d}_{c}{'_' + lab if lab else ''}_retry", block=b, slot=i,
                          label=lab + "_retry")
        rep["blocks"][b] = {"order": order, "runs": out, "retried": retry}
        wjson(env.out / f"report_{mode}_{env.args.phase}.json", rep)


# ---------------------------------------------------------------------------
# 진입점: 안전 절차
# ---------------------------------------------------------------------------
def check_busy(out: Path, mock) -> bool:
    if mock:
        return True
    p = subprocess.run(["bash", CHECK_BUSY], cwd="/workspace/junlim", capture_output=True, text=True, timeout=120)
    with open(out / "check_busy.log", "a") as f:
        f.write(f"== {now_kst()} exit={p.returncode}\n{p.stdout}\n{p.stderr}\n")
    log(f"check_busy exit {p.returncode}: {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''}")
    return p.returncode == 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["pre", "main"], required=True)
    ap.add_argument("--mode", choices=["A", "B"], required=True)
    ap.add_argument("--backend", choices=["milvus", "mock"], default="milvus")
    ap.add_argument("--mem-offset-mb", type=float, default=None)
    ap.add_argument("--n-blocks", type=int, default=N_BLOCKS, help="본 실험 블록 수 (PLAN = 5. mock 검증에서만 줄임)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.phase == "main" and args.mem_offset_mb is None:
        ap.error("--phase main은 --mem-offset-mb 필수 (예비 실험에서 정한 값)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def on_sig(signum, frame):
        STOP["flag"] = True
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, on_sig)

    rep = {"phase": args.phase, "mode": args.mode, "backend": args.backend, "start_kst": now_kst(),
           "plan": "PLAN_w14_e2.md", "clients": CLIENTS, "scheduler": MODE, "ef": EF}
    rp = out / f"report_{args.mode}_{args.phase}.json"
    if not check_busy(out, args.backend == "mock"):
        rep["aborted"] = "check_busy 조용함 아님"; wjson(rp, rep); return 3
    env = Env(args, out)
    targets = [DOC, RAND] + ([NQ] if args.mode == "B" else [])
    lock = RunLock(LOCK_FILE) if args.backend == "milvus" else None
    if lock:
        try:
            lock.acquire({"run": f"w14_e2_{args.phase}_{args.mode}", "out": str(out)})
        except BlockingIOError as e:
            rep["aborted"] = str(e); wjson(rp, rep); return 7
    rc = 0
    guard = None
    try:
        run = env.cfg["run"]
        guard = MockGuard(targets) if env.mock else MilvusGuard(env.cfg["milvus"]["uri"], run["metrics_url"], targets,
                                                                  allow_preloaded=False)
        free, act = guard.preflight(targets, sample_s=float(run["preflight_sample_s"]))
        rep["preflight"] = {"ok": free, "reasons": act["busy_reasons"], "state": act["target_load_state"]}
        if not free:
            rep["aborted"] = "Milvus 사용 중"; return 3
        env.sw.reset()
        guard.load_needed()
        wjson(STATE_FILE, {"loaded": list(guard.loaded_by_me), "at": now_kst(), "out": str(out)})
        rep["loaded"] = list(guard.loaded_by_me)
        env.adapters(args.mode)
        time.sleep(0 if env.mock else 30)
        rep["status_after_load"] = env.status("after_load")
        # 변경 기록 2026-11-28 17:45: w13c1은 warmup.scalarField=disable이라 본문 cell이 첫 접근 때 anon으로 올라온다.
        # floor(= anon+512M)를 load 직후에 재면 과소 → 측정·예열 질의의 A4 집합(모든 조건 집합의 합집합)을
        # 두 배치에서 한 번 읽은 뒤 floor를 잰다 (모드 B는 검색도 함께).
        async def go():
            try:
                t = time.perf_counter()
                for L in ("doc", "rand"):
                    await run_list(env, args.mode, f"{L}_A4", env.warm + env.measure)
                rep["pretouch_s"] = time.perf_counter() - t
                await asyncio.sleep(0 if env.mock else 10)
                fl = env.status("floor")
                env.floor = fl["floor_mb"]
                rep["floor"] = {"floor_mb": env.floor, "source": "switch status 'floor for mem' (= anon + 512M), A4 집합 pretouch 뒤",
                                "status_raw": fl.get("raw"), "anon_mb": fl["anon_mb"], "file_mb": fl["file_mb"],
                                "memory_current_mb": fl["memory_current_mb"],
                                "after_load_floor_mb": rep["status_after_load"]["floor_mb"]}
                log(f"floor {env.floor} MB (anon {fl['anon_mb']}, file {fl['file_mb']}, current {fl['memory_current_mb']}; "
                    f"load 직후 floor {rep['status_after_load']['floor_mb']}) pretouch {rep['pretouch_s']:.1f}s")
                if args.phase == "pre":
                    await phase_pre(env, args.mode, rep)
                else:
                    await phase_main(env, args.mode, rep)
            finally:
                await env.aclose()
        asyncio.run(go())
    except BaseException as e:  # noqa: BLE001
        rep["exception"] = f"{type(e).__name__}: {e}"
        rc = 1
        log("[error]", rep["exception"])
    finally:
        try:
            env.sw.reset(); rep["switch_reset"] = "ok"
        except Exception as e:  # noqa: BLE001
            rep["switch_reset"] = f"실패: {e}"; rc = rc or 5
        if guard is not None:
            rel = guard.release_safe(sample_s=float(env.cfg["run"]["release_check_s"]))
            rep["release_report"] = rel
            for r in rel:
                log(f"  release: {r['collection']} → {r['action']} ({r['reason']})")
                if r["action"] != "released":
                    rc = rc or 6
            if all(r["action"] == "released" for r in rel):
                STATE_FILE.unlink(missing_ok=True)
            rep["milvus_ops"] = guard.log
        try:
            rep["status_after"] = env.sw.status()
        except Exception as e:  # noqa: BLE001
            rep["status_after"] = str(e)
        rep["status_log"] = env.status_log
        rep["switch_history"] = env.sw.history
        rep["end_kst"] = now_kst()
        rep["rc"] = rc
        wjson(rp, rep)
        if lock:
            lock.release()
    log(f"done rc={rc} → {rp}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
