"""B 실험 보정 단계 (측정 전, 판정에 쓰지 않음). 캐시 교체를 끈 상태에서
nq_seq(검색) + jihyeon/w13c1_doc(본문)을 load → 검색 300번(교체 끔 상태 검색 p50 기준값) → 본문 전체를 한 번씩 읽음
→ Milvus 메트릭의 캐시 관련 값(라벨별)을 앞뒤로 기록 → 내가 load한 것만 release.
    python calib_c3b.py --out calib.json
- 두 컬렉션이 모두 NotLoad일 때만 진행(아니면 아무것도 안 함). w13c1_doc은 지현 소유: load·release만 하고 설정은 안 바꿈.
- 출력: 라벨별 cache 메트릭 차이(본문 텍스트 필드 읽기가 어느 data_type/location 조합으로 찍히는지), 셀 수, 검색 p50.
"""
import argparse
import json
import re
import time
import urllib.request

import numpy as np
from pymilvus import MilvusClient

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--metrics", default="http://localhost:9091/metrics")
ap.add_argument("--qvecs", default="/workspace/junlim/data_nq/query_vecs.npy")
a = ap.parse_args()
URI = "http://localhost:19530"
S = MilvusClient(uri=URI, db_name="junlim")
D = MilvusClient(uri=URI, db_name="jihyeon")
RX = re.compile(r"^(\S*cache\S*?)(\{[^}]*\})?\s+([0-9.eE+-]+)$")


def scrape():
    out = {}
    for line in urllib.request.urlopen(a.metrics, timeout=10).read().decode("utf-8", "replace").splitlines():
        if line.startswith("#"):
            continue
        m = RX.match(line)
        if m:
            out[(m.group(1) + (m.group(2) or ""))] = float(m.group(3))
    return out


for cl, col in ((S, "nq_seq"), (D, "w13c1_doc")):
    if "NotLoad" not in str(cl.get_load_state(col)):
        raise SystemExit(f"{col}이 NotLoad가 아님 → 아무것도 하지 않음")
res = {"t_kst": time.strftime("%F %T")}
m0 = scrape()
t = time.time(); S.load_collection("nq_seq"); D.load_collection("w13c1_doc"); res["load_s"] = time.time() - t
try:
    m1 = scrape()
    vf = S.describe_index("nq_seq", S.list_indexes("nq_seq")[0])["field_name"]  # 11/29: describe_collection의 type 문자열로는 못 찾아서 인덱스 field_name 사용
    q = np.load(a.qvecs, mmap_mode="r")[:300]
    lat = []
    for v in q:
        t = time.perf_counter()
        S.search("nq_seq", data=[v.tolist()], anns_field=vf, limit=10, search_params={"params": {"ef": 64}})
        lat.append((time.perf_counter() - t) * 1e3)
    res["search_p50_ms"] = float(np.median(lat[50:]))
    res["search_p95_ms"] = float(np.percentile(lat[50:], 95))
    m2 = scrape()
    t = time.time(); n = 0
    for lo in range(0, 1_000_000, 20000):
        r = D.query("w13c1_doc", filter=f"pk >= {lo} and pk < {lo + 20000}", output_fields=["text"])
        n += len(r)
    res["text_rows_read"] = n; res["text_read_s"] = time.time() - t
    m3 = scrape()
    keys = sorted(set(m0) | set(m3))
    res["delta_load"] = {k: m1.get(k, 0) - m0.get(k, 0) for k in keys if m1.get(k, 0) != m0.get(k, 0)}
    res["delta_search"] = {k: m2.get(k, 0) - m1.get(k, 0) for k in keys if m2.get(k, 0) != m1.get(k, 0)}
    res["delta_text"] = {k: m3.get(k, 0) - m2.get(k, 0) for k in keys if m3.get(k, 0) != m2.get(k, 0)}
    res["after_all"] = {k: v for k, v in m3.items() if "loaded" in k or "watermark" in k or "used" in k or "count" in k}
finally:
    S.release_collection("nq_seq"); D.release_collection("w13c1_doc")
    res["after_release"] = {"nq_seq": str(S.get_load_state("nq_seq")), "w13c1_doc": str(D.get_load_state("w13c1_doc"))}
json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ("load_s", "search_p50_ms", "search_p95_ms", "text_rows_read", "text_read_s", "after_release")}, ensure_ascii=False))
print("delta_text (본문 전체 읽기 때 바뀐 캐시 메트릭):")
for k, v in sorted(res["delta_text"].items()):
    print(f"  {v:>16.0f}  {k}")
