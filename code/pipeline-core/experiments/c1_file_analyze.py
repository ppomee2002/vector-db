"""C1 파일 경로 경향 확인 집계 (김지현, 14주차).

    python experiments/c1_file_analyze.py [--manifest logs/c1_file_manifest.json]

출력: logs/c1_file_summary.csv (실행별), logs/c1_file_summary.md (조건별 평균 + doc/rand 비율)

지표
- QPS, total p50/p95/p99, fetch p50/p95, search p50 (summary.json, 예열 제외)
- fetch 비중 = 질문별 fetch / total의 평균 (예열·오류 제외). QPS가 움직일 여지가 있는지 보는 값
- 질문당 블록 수, device_bytes(= 앱이 O_DIRECT로 읽은 바이트), 요청(pread) 수, 반환 바이트 (results.jsonl)
- diskstats 비율 = 장치 읽기 바이트(드라이버, main.py 전체 구간) / 앱 device_bytes(전체 질문, 예열 포함)
  1.0 근처면 앱 읽기가 그대로 디스크 읽기로 갔고 다른 사용자 읽기는 거의 없었다는 뜻(W13 check_store와 같은 방법).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as stt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def per_run(rec: dict) -> dict:
    out = Path(rec["out"])
    s = json.loads((out / "summary.json").read_text())
    st = s.get("stage_ms", {})
    rows = [json.loads(l) for l in (out / "results.jsonl").open()]
    meas = [r for r in rows if not r["is_warmup"] and not r["error"]]
    fs = [r["fetch_stats"] for r in meas if r.get("fetch_stats")]
    all_dev = sum((r["fetch_stats"] or {}).get("device_bytes") or 0 for r in rows if r.get("fetch_stats"))
    share = [r["stage_ms"]["fetch"] / r["stage_ms"]["total"] for r in meas
             if r["stage_ms"].get("total") and "fetch" in r["stage_ms"]]
    mean = lambda xs: (sum(xs) / len(xs)) if xs else None  # noqa: E731
    ds = rec.get("diskstats", {})
    # Milvus 경로: 측정 구간 저장소 읽기(서버 전체 값) / 측정 구간 질문 수. scalar_field = 본문, vector_index = 검색 인덱스
    rm = json.loads((out / "run_meta.json").read_text())
    srd = rm.get("storage_read_delta") or {}
    btl = srd.get("by_type_location") or {}
    n_q = s.get("n_strict") or s.get("n_measured") or 0
    per_q = lambda b: (b / n_q / 1e6) if (n_q and b is not None) else None  # noqa: E731
    text_b = sum(v for k, v in btl.items() if k.startswith("scalar_field/"))
    idx_b = sum(v for k, v in btl.items() if k.startswith("vector_index/"))
    ev = rm.get("cache_condition_evidence") or {}
    return {
        "rep": rec["rep"], "layout": rec["layout"], "policy": rec["policy"],
        "qps": s.get("qps"), "strict_qps": s.get("strict_qps"), "error_rate": s.get("error_rate"),
        "total_p50": st.get("total", {}).get("p50"), "total_p95": st.get("total", {}).get("p95"),
        "total_p99": st.get("total", {}).get("p99"),
        "fetch_p50": st.get("fetch", {}).get("p50"), "fetch_p95": st.get("fetch", {}).get("p95"),
        "search_p50": st.get("search", {}).get("p50"),
        "fetch_share": mean(share),
        "chunks_q": mean([len(r["fetched_ids"]) for r in meas]),
        "blocks_q": mean([f["blocks"] for f in fs if f.get("blocks") is not None]),
        "device_kb_q": (mean([f["device_bytes"] for f in fs if f.get("device_bytes") is not None]) or 0) / 1024,
        "preads_q": mean([f["n_requests"] for f in fs]),
        "returned_kb_q": (mean([f["bytes_returned"] for f in fs]) or 0) / 1024,
        "app_device_mb_all": all_dev / 1e6,
        "disk_mb_all": ds.get("read_bytes", 0) / 1e6,
        "diskstats_ratio": (ds.get("read_bytes", 0) / all_dev) if all_dev else None,
        "busy_before_mbps": rec.get("busy_before_mbps"),
        "storage_text_mb_q": per_q(text_b) if btl else None,
        "storage_index_mb_q": per_q(idx_b) if btl else None,
        "storage_all_mb_q": per_q(srd.get("cache_cell_access_miss_bytes")),
        "io_valid": ev.get("valid"),
        "milvus_restarted": srd.get("milvus_restarted"),
        "out": rec["out"],
    }


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="file", help="드라이버 --tag와 같게 (file, m5, m20 ...)")
    ap.add_argument("--manifest", default=None, help="기본: logs/c1_<tag>_manifest.json")
    a = ap.parse_args()
    man = a.manifest or str(ROOT / "logs" / f"c1_{a.tag}_manifest.json")
    recs = [r for r in json.loads(Path(man).read_text()) if r["rc"] == 0 and r.get("out")]
    if not recs:
        print("성공한 실행이 없음")
        return 1
    runs = [per_run(r) for r in recs]
    milvus = all(r["diskstats_ratio"] is None for r in runs)
    csv_path = ROOT / "logs" / f"c1_{a.tag}_summary.csv"
    csv_path.parent.mkdir(exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0]))
        w.writeheader()
        w.writerows(runs)

    keys = ["qps", "total_p50", "total_p95", "total_p99", "fetch_p50", "fetch_p95", "search_p50", "fetch_share",
            "chunks_q", "blocks_q", "device_kb_q", "preads_q", "diskstats_ratio",
            "storage_text_mb_q", "storage_index_mb_q", "storage_all_mb_q"]
    agg = {}
    lays = [l for l in ("doc", "log", "rand") if any(r["layout"] == l for r in runs)]
    lays += sorted({r["layout"] for r in runs} - set(lays))
    for lay in lays:
        for pol in ("none", "BC1", "all"):
            rs = [r for r in runs if r["layout"] == lay and r["policy"] == pol]
            if not rs:
                continue
            d = {"n": len(rs)}
            for k in keys:
                v = [r[k] for r in rs if r[k] is not None]
                d[k] = stt.mean(v) if v else None
                d[k + "_range"] = (max(v) - min(v)) if len(v) > 1 else None
            agg[(lay, pol)] = d

    ratio = lambda a, b: (a / b) if (a is not None and b) else None  # noqa: E731
    head = (f"# C1 배치 비교 [{a.tag}] (통합 파이프라인, " +
            ("본문 Milvus, 저장소 읽기 = 측정 구간 cache miss bytes)" if milvus else "본문 O_DIRECT)"))
    L = [head, "", f"실행 {len(runs)}개. 값은 회차 평균, 괄호는 회차 범위(최대-최소). 시간 단위 ms.", ""]
    if milvus:
        bad = [r for r in runs if r["io_valid"] is False or r["milvus_restarted"]]
        L += [f"유효 판정(실제 저장소 읽기 > 1 MiB, 재시작 없음): {len(runs) - len(bad)}/{len(runs)}"
              + (f"  ← 무효: {[(r['rep'], r['layout'], r['policy']) for r in bad]}" if bad else ""), "",
              "| 배치 | C2 | 회차 | QPS | total p50 / p95 / p99 | fetch p50 / p95 | search p50 | fetch 비중 | chunk/질의 | 본문 읽기 MB/질의 | 인덱스 읽기 MB/질의 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    else:
        L += ["| 배치 | C2 | 회차 | QPS | total p50 / p95 / p99 | fetch p50 / p95 | search p50 | fetch 비중 | chunk/질의 | 블록/질의 | 읽은 KB/질의 | pread/질의 | diskstats 비율 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (lay, pol), d in agg.items():
        qr = f" (±{fmt(d['qps_range'])})" if d["qps_range"] is not None else ""
        row = (f"| {lay} | {pol} | {d['n']} | {fmt(d['qps'])}{qr} | {fmt(d['total_p50'])} / {fmt(d['total_p95'])} / "
               f"{fmt(d['total_p99'])} | {fmt(d['fetch_p50'], 2)} / {fmt(d['fetch_p95'], 2)} | {fmt(d['search_p50'], 2)} | "
               f"{fmt((d['fetch_share'] or 0) * 100)}% | {fmt(d['chunks_q'])} | ")
        row += (f"{fmt(d['storage_text_mb_q'], 2)} | {fmt(d['storage_index_mb_q'], 2)} |" if milvus else
                f"{fmt(d['blocks_q'])} | {fmt(d['device_kb_q'])} | {fmt(d['preads_q'], 2)} | {fmt(d['diskstats_ratio'], 3)} |")
        L.append(row)
    io_key = "storage_text_mb_q" if milvus else "device_kb_q"
    pairs = [(x, y) for x, y in (("doc", "rand"), ("doc", "log"), ("log", "rand")) if x in lays and y in lays]
    for x, y in pairs:
        L += ["", f"## {x} ÷ {y} (같은 C2 정책, 회차 평균)", "",
              "| C2 | 읽은 양 비율 | " + ("" if milvus else "pread 비율 | ") + "fetch p50 비율 | total p95 비율 | QPS 비율 |",
              "|---|---|---|---|---|" + ("" if milvus else "---|")]
        for pol in ("none", "BC1", "all"):
            d, r = agg.get((x, pol)), agg.get((y, pol))
            if not d or not r:
                continue
            L.append(f"| {pol} | {fmt(ratio(d[io_key], r[io_key]), 2)} | "
                     + ("" if milvus else f"{fmt(ratio(d['preads_q'], r['preads_q']), 2)} | ")
                     + f"{fmt(ratio(d['fetch_p50'], r['fetch_p50']), 2)} | {fmt(ratio(d['total_p95'], r['total_p95']), 2)} | "
                     f"{fmt(ratio(d['qps'], r['qps']), 2)} |")
        # 같은 회차끼리 짝지은 비율 (서버 상태 흔들림을 줄여 방향만 본다)
        L += ["", f"회차별 {x} ÷ {y} (같은 회차끼리). 괄호 = {x}가 유리한 회차 수 / 전체",
              "", "| C2 | QPS | fetch p50 | total p95 |", "|---|---|---|---|"]
        for pol in ("none", "BC1", "all"):
            cols = []
            for k, better_high in (("qps", True), ("fetch_p50", False), ("total_p95", False)):
                rs = []
                for rep in sorted({r["rep"] for r in runs}):
                    g = {r["layout"]: r for r in runs if r["policy"] == pol and r["rep"] == rep}
                    if x in g and y in g and g[x][k] and g[y][k]:
                        rs.append(g[x][k] / g[y][k])
                if not rs:
                    cols.append("-")
                    continue
                win = sum((v > 1) if better_high else (v < 1) for v in rs)
                cols.append(" / ".join(f"{v:.2f}" for v in rs) + f" ({win}/{len(rs)})")
            if any(c != "-" for c in cols):
                L.append(f"| {pol} | " + " | ".join(cols) + " |")
    L += ["", "읽는 법",
          "- 읽은 양 비율 ≤ 0.70이면 목표(물리 I/O 30% 이상 감소) 달성.",
          "- 회차별 표에서 (n/n)이면 모든 회차에서 같은 방향(팀 판정 규칙: 3회 모두 같은 부호).",
          "- Milvus 저장소 읽기는 서버 전체 값이라 다른 사람이 같은 시간에 쓰면 섞인다(측정 전 사용 중 검사로 막음).",
          "- QPS·p95가 같이 움직이지 않으면 fetch 비중을 본다. 비중이 작으면 검색이 병목이라 I/O 감소가 처리량으로 안 이어진다.",
          "- diskstats 비율이 1.0에서 크게 벗어나면 다른 사용자 읽기가 섞였거나 O_DIRECT가 안 된 것이다. 그 실행은 다시 잰다.",
          "- 회차가 2 이상이면 차이가 회차 범위보다 클 때만 차이로 본다(RESULTS_integ와 같은 규칙)."]
    md = ROOT / "logs" / f"c1_{a.tag}_summary.md"
    md.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n→ {csv_path}\n→ {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
