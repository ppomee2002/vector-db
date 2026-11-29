"""Milvus 캐시 제한에서 "본문 일부만 캐시에 남는 상태"인지 확인 (김지현, 14주차).
규칙: rules/C1_w14_Milvus_중간예산_규칙.md §3. 판정 기준은 이 파일의 상수로 고정(규칙과 같음).

    python experiments/c1_cache_probe.py --tag e50 --window "2026-11-29 13:30~2026-11-29 16:00" \
        --set "experiment.admin_cache_setting=tiered C, 16GiB, high 0.0155 low 0.0153 (본문 50%), nq_seq index mmap"

- 한 조건(기본 rand / BC1)을 main.py로 한 번 돌리면서 2초마다 Milvus 메트릭(캐시에 올라간 본문, 내보낸 양)을 기록
- 끝나면 P1(상한 유지) · P2(실제 읽기) · P3(검색 정상)를 판정해 화면과 logs/probe_<tag>.json에 남긴다
- 바꾸는 것 없음(메트릭은 읽기만). main.py가 load/release를 한다
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as stt
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS = "http://localhost:9091/metrics"
WARMUP_S = 15          # c1_milvus_cc.yaml 예열과 같음
P1_FACTOR = 1.10       # 중앙값 ≤ high × 1.10
P2_MIN_MB = 0.1        # 본문 읽기 > 질의당 0.1MB
P3_MAX_MS = 11.0       # search p50 ≤ 11ms
RE_LOADED = re.compile(r'^internal_cache_loaded_bytes\{data_type="scalar_field",location="memory"\}\s+(\S+)', re.M)
RE_EVICT = re.compile(r'^internal_cache_evicted_bytes_total\{location="memory"\}\s+(\S+)', re.M)
RE_HIGH = re.compile(r'^internal_cache_high_watermark_bytes\{location="memory"\}\s+(\S+)', re.M)


def scrape() -> dict:
    txt = urllib.request.urlopen(METRICS, timeout=5).read().decode()
    g = lambda rx: float(rx.search(txt).group(1)) if rx.search(txt) else 0.0  # noqa: E731
    return {"t": time.time(), "loaded": g(RE_LOADED), "evicted": g(RE_EVICT), "high": g(RE_HIGH)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="e50 / e75")
    ap.add_argument("--window", required=True)
    ap.add_argument("--layout", default="rand")
    ap.add_argument("--policy", default="BC1")
    ap.add_argument("--run", default="runs/c1_milvus_cc.yaml")
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()

    first = scrape()
    high = first["high"]
    if high <= 0:
        print("[멈춤] high watermark가 0 → 캐시 제한이 꺼져 있음 (evict 확인)")
        return 2
    print(f"high watermark {high / 1e6:.1f}MB, 조건 {a.layout}/{a.policy}")

    samples, stop = [], threading.Event()

    def loop():
        while not stop.is_set():
            try:
                samples.append(scrape())
            except Exception as e:  # noqa: BLE001
                samples.append({"t": time.time(), "error": str(e)})
            stop.wait(2.0)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    name = f"probe_{a.tag}_{a.layout}_{a.policy}"
    cmd = [a.py, "main.py", "--run", a.run, "--set", f"run.name={name}", "--set", f"c1.layout={a.layout}",
           "--set", f"c2.policy={a.policy}", "--set", f"run.reserved_window={a.window}"]
    for s in a.set:
        cmd += ["--set", s]
    log = ROOT / "logs" / f"{name}.log"
    log.parent.mkdir(exist_ok=True)
    with open(log, "w") as f:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    time.sleep(2)
    stop.set()
    th.join()
    txt = log.read_text()
    print("\n".join(l for l in txt.splitlines() if any(k in l for k in ("abort", "preflight", "n_results", "release:"))))
    if rc != 0:
        print(f"[멈춤] main.py 종료 코드 {rc} → 판정 안 함")
        return rc
    out = Path(re.search(r"out=(\S+)", txt).group(1))
    summ = json.loads((out / "summary.json").read_text())
    meta = json.loads((out / "run_meta.json").read_text())

    ok = [s for s in samples if "loaded" in s]
    on = [s for s in ok if s["loaded"] > 0]
    if not on:
        print("[판정 불가] 측정 중 본문 캐시가 0 → 메트릭 이름 확인 필요")
        return 3
    t0 = on[0]["t"] + WARMUP_S
    last = max(s["t"] for s in on)
    win = [s for s in on if t0 <= s["t"] <= last]
    med = stt.median(s["loaded"] for s in win) if win else None
    ev_rate = ((win[-1]["evicted"] - win[0]["evicted"]) / (win[-1]["t"] - win[0]["t"])) if len(win) > 1 else None
    btl = (meta.get("storage_read_delta") or {}).get("by_type_location") or {}
    text_b = sum(v for k, v in btl.items() if k.startswith("scalar_field/"))
    n_q = summ.get("n_strict") or summ.get("n_measured") or 0
    text_mb_q = text_b / n_q / 1e6 if n_q else None
    s_p50 = (summ.get("stage_ms") or {}).get("search", {}).get("p50")

    p1 = med is not None and med <= high * P1_FACTOR
    p2 = text_mb_q is not None and text_mb_q > P2_MIN_MB
    p3 = s_p50 is not None and s_p50 <= P3_MAX_MS
    res = {
        "tag": a.tag, "condition": f"{a.layout}/{a.policy}", "out": str(out), "high_bytes": high,
        "window_samples": len(win),
        "P1_loaded_median_mb": round(med / 1e6, 1) if med else None, "P1_limit_mb": round(high * P1_FACTOR / 1e6, 1), "P1": p1,
        "P2_text_read_mb_per_query": round(text_mb_q, 3) if text_mb_q is not None else None, "P2": p2,
        "P3_search_p50_ms": s_p50, "P3": p3,
        "evicted_mb_per_s": round(ev_rate / 1e6, 1) if ev_rate is not None else None,
        "qps": summ.get("qps"),
        "verdict": "일부만 남음 (본 측정 진행)" if (p1 and p2 and p3) else "만들어지지 않음 (본 측정 안 함)",
    }
    (ROOT / "logs" / f"probe_{a.tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    with open(ROOT / "logs" / f"probe_{a.tag}_samples.csv", "w") as f:
        f.write("t,loaded_scalar_memory,evicted_total,in_window\n")
        for s in ok:
            f.write(f"{s['t']:.1f},{s['loaded']:.0f},{s['evicted']:.0f},{int(t0 <= s['t'] <= last)}\n")
    print()
    print(f"P1 상한 유지: 캐시 본문 중앙값 {res['P1_loaded_median_mb']}MB ≤ {res['P1_limit_mb']}MB → {'만족' if p1 else '불만족'}")
    print(f"P2 실제 읽기: 본문 읽기 질의당 {res['P2_text_read_mb_per_query']}MB > {P2_MIN_MB}MB → {'만족' if p2 else '불만족'}")
    print(f"P3 검색 정상: search p50 {s_p50}ms ≤ {P3_MAX_MS}ms → {'만족' if p3 else '불만족'}")
    print(f"(참고) 내보낸 양 {res['evicted_mb_per_s']}MB/s, QPS {res['qps']}")
    print(f"판정: {res['verdict']}  → logs/probe_{a.tag}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
