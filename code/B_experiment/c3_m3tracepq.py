"""C3 측정용 어댑터 (임준, 2026-11-28, B 실험). c3_m3trace.py(f2f6460a)와 같은 실행 구조 + 질의별 Milvus 캐시 miss 기록.

등록 이름: c3.impl = m3tracepq_junlim. 팀 pipeline-core/modules/ 사본에 넣어서 쓴다(팀 저장소·기존 어댑터는 고치지 않음).
- 환경 변수 C3_TRACE: c3_m3trace와 같은 질의별 시각 기록 + 마지막 열 miss_json.
- 환경 변수 C3_PQ_METRICS(예: http://localhost:9091/metrics)가 있으면, 질의마다 run_one 앞뒤로 메트릭을 읽어
  cache_cell_access_miss_bytes의 라벨 조합별 차이를 miss_json에 남긴다. 메트릭 읽기는 t_enq 앞, t_done 뒤라 시간 기록에 안 들어간다.
  동시 실행(clients > 1)에서는 다른 질의의 miss가 섞이므로 쓰지 않는다(clients > 1이면 기록하지 않음).
"""
from __future__ import annotations

import asyncio
import csv
import json
import os
import re
import time
import urllib.request
from typing import Awaitable, Callable, Sequence

from interfaces import (STAGE_QUEUE_WAIT, STAGE_SERVICE, STAGE_TOTAL, ChunkMeta, QueryKey,
                        QueryResult, SchedulerMode)
from modules.registry import register

_RX = re.compile(r"^(\S*cache_cell_access_miss_bytes\S*?)(\{[^}]*\})?\s+([0-9.eE+-]+)$")


def _miss(url: str) -> dict:
    out = {}
    try:
        for line in urllib.request.urlopen(url, timeout=5).read().decode("utf-8", "replace").splitlines():
            m = _RX.match(line)
            if m and m.group(1).endswith("internal_cache_cell_access_miss_bytes_total"):  # 팀 run_meta.py와 같은 범위
                out[m.group(1) + (m.group(2) or "")] = float(m.group(3))
    except Exception as e:  # noqa: BLE001 - 기록 실패는 결과로 남기고 실행은 계속
        out["_error"] = str(e)
    return out


@register("c3", "m3tracepq_junlim")
class C3M3TracePQJunlim:
    def __init__(self, meta: ChunkMeta | None = None, cfg: dict | None = None):
        self.cfg = cfg or {}

    async def run_many(
        self,
        query_keys: Sequence[QueryKey],
        run_one: Callable[[QueryKey], Awaitable[QueryResult]],
        *,
        mode: SchedulerMode,
        clients: int,
        cap: int,
        warmup_s: float,
        duration_s: float,
        max_queries: int | None = None,
    ) -> list[QueryResult]:
        if mode not in ("m3", "m7"):
            raise ValueError(f"mode는 m3 또는 m7: {mode!r}")
        if clients < 1:
            raise ValueError("clients는 1 이상")
        if mode == "m7" and cap < 1:
            raise ValueError("m7은 cap 1 이상")
        count_based = max_queries is not None
        if count_based and max_queries < 0:
            raise ValueError("max_queries는 0 이상")
        if not query_keys or (count_based and max_queries == 0):
            return []

        keys = list(query_keys)
        pq_url = os.environ.get("C3_PQ_METRICS") if clients == 1 else None
        sem = asyncio.Semaphore(min(cap, clients)) if mode == "m7" else None
        results: list[QueryResult] = []
        trace: list[tuple] = []
        nxt = [0]
        t0 = time.perf_counter()
        e0 = time.time()                            # perf_counter → epoch 변환 기준
        t_end = t0 + warmup_s + duration_s

        def ep(t: float) -> float:
            return e0 + (t - t0)

        def can_start(now: float) -> bool:
            return nxt[0] < max_queries if count_based else now < t_end

        async def one_client():
            while True:
                m_before = await asyncio.to_thread(_miss, pq_url) if pq_url else None
                t_enq = time.perf_counter()
                if not can_start(t_enq):
                    return
                if sem is not None:
                    await sem.acquire()
                try:
                    t_acq = time.perf_counter()
                    if not can_start(t_acq):
                        return
                    key = keys[nxt[0] % len(keys)]
                    nxt[0] += 1
                    try:
                        r = await run_one(key)
                    except Exception as e:  # noqa: BLE001
                        r = QueryResult(query_set=key[0], q_idx=int(key[1]), hits=[], context_ids=[],
                                        neighbor_ids=[], fetched_ids=[],
                                        error=f"run_one raised {type(e).__name__}: {e}")
                    t_done = time.perf_counter()
                finally:
                    if sem is not None:
                        sem.release()
                miss_json = ""
                if pq_url:
                    m_after = await asyncio.to_thread(_miss, pq_url)
                    miss_json = json.dumps({k: m_after.get(k, 0) - m_before.get(k, 0) for k in set(m_before) | set(m_after)
                                            if not k.startswith("_") and m_after.get(k, 0) != m_before.get(k, 0)}
                                           | ({"_error": 1} if ("_error" in m_before or "_error" in m_after) else {}))
                qw = (t_acq - t_enq) * 1e3
                total = (t_done - t_enq) * 1e3
                r.stage_ms[STAGE_QUEUE_WAIT] = qw
                r.stage_ms[STAGE_TOTAL] = total
                r.stage_ms[STAGE_SERVICE] = total - qw
                r.is_warmup = False if count_based else (t_done - t0) < warmup_s
                st = r.stage_ms
                trace.append((len(results), int(r.q_idx), int(bool(r.is_warmup)), 1 if r.error else 0,
                              e0, ep(t_enq), ep(t_acq), ep(t_done),
                              st.get("search"), st.get("c2_select"), st.get("fetch"), len(r.fetched_ids or []), miss_json))
                results.append(r)

        await asyncio.gather(*[one_client() for _ in range(clients)])
        path = os.environ.get("C3_TRACE")
        if path:
            new = not os.path.exists(path)
            with open(path, "a", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["seq", "q_idx", "is_warmup", "error", "t0_epoch", "t_enq", "t_acq", "t_done",
                                "search_ms", "c2_select_ms", "fetch_ms", "n_fetched", "miss_json"])
                for row in trace:
                    w.writerow(["" if v is None else (f"{v:.6f}" if isinstance(v, float) else str(v)) for v in row])
        return results

    def describe(self) -> dict:
        return {"impl": "m3tracepq_junlim",
                "note": "m7_junlim과 같은 구조 + 환경 변수 C3_TRACE 파일에 질의별 epoch 시각·단계 시간 기록(run_many 끝에 한 번에)."}
