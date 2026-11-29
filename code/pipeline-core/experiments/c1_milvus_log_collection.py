"""ConStore 방식(log) 배치의 Milvus 비교 컬렉션 jihyeon/w14c1_log 만들기 (김지현, 14주차).

    python experiments/c1_milvus_log_collection.py           # 만들기 (약 5~15분)
    python experiments/c1_milvus_log_collection.py --check   # 만들지 않고 상태만 확인

W13 c1_milvus.py의 w13c1_doc / w13c1_rand와 **같은 스키마·속성·방법**으로 만든다. 다른 점은 pk 순서뿐:
- pk = pk_log.npy (c1_build_log_layout.py 결과, chunk_id → ConStore 배치 위치)
- pk 순서대로 넣음(Milvus가 pk 순으로 저장, W12 확인) → 저장 순서 = ConStore 배치
- 필드 pk, chunk_id, doc_idx, chunk_idx, text(VARCHAR 65535), vec(8차원 가짜 벡터, seed 0, chunk_id 기준 = W13과 같은 값)
- 속성 warmup.scalarField=disable, 인덱스 FLAT L2 (가짜 벡터라 검색 금지, 본문 조회 전용)

지키는 것: 입력(chunks.jsonl, pk_log.npy)은 읽기만. jihyeon DB의 w14c1_ 이름만 만든다. 이미 있으면 멈춘다(덮어쓰지 않음).
만든 뒤 load하지 않는다(파이프라인 실행이 load/release).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from modules.config_loader import load_config  # noqa: E402

KST = timezone(timedelta(hours=9))
URI = "http://localhost:19530"
DIM = 8
PREFIX = "w14c1_"


def log(*a):
    print(f"[{datetime.now(KST):%H:%M:%S}]", *a, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    cfg, _ = load_config(ROOT / "config.yaml", [])
    cc = cfg["milvus"]["c1_compare"]
    db, name, pk_path = cc["database"], cc["log"]["collection"], cc["log"]["pk_map"]
    chunks = cfg["dataset"]["files"]["chunks"]["path"]
    n = int(cfg["dataset"]["chunks"])
    if db != "jihyeon" or not name.startswith(PREFIX):
        sys.exit(f"[멈춤] 내 DB/이름이 아님: {db}/{name}")

    from pymilvus import DataType, MilvusClient
    c = MilvusClient(uri=URI, db_name=db, timeout=1800)
    exists = c.has_collection(name)
    log(f"{db}/{name} 있음: {exists}")
    if a.check:
        if exists:
            log("rows:", c.get_collection_stats(name).get("row_count"), "load:", c.get_load_state(collection_name=name)["state"])
            log("index:", c.describe_index(name, "vec"))
        return 0
    if exists:
        sys.exit(f"[멈춤] {name}이 이미 있음. 덮어쓰지 않음")

    pk = np.load(pk_path).astype(np.int64)
    if len(pk) != n or not np.array_equal(np.sort(pk), np.arange(n)):
        sys.exit("[멈춤] pk_log가 0..n-1 순열이 아님")
    texts, doc, cix = [], [], []
    with open(chunks, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            texts.append(r["text"]); doc.append(r["doc_idx"]); cix.append(r["chunk_idx"])
    if len(texts) != n:
        sys.exit(f"[멈춤] chunks {len(texts)} != {n}")
    vec = np.random.default_rng(0).standard_normal((n, DIM)).astype(np.float32)   # W13과 같은 가짜 벡터
    order = np.argsort(pk)                                                         # pk 순서대로 넣기
    log(f"chunks {n:,}, pk_log 확인, pk 순서로 넣음")

    s = c.create_schema(auto_id=False, enable_dynamic_field=False)
    s.add_field("pk", DataType.INT64, is_primary=True)
    s.add_field("chunk_id", DataType.INT64)
    s.add_field("doc_idx", DataType.INT64)
    s.add_field("chunk_idx", DataType.INT32)
    s.add_field("text", DataType.VARCHAR, max_length=65535)
    s.add_field("vec", DataType.FLOAT_VECTOR, dim=DIM)
    c.create_collection(name, schema=s, properties={"warmup.scalarField": "disable"})
    t0, buf, done = time.time(), [], 0
    for i in order.tolist():
        buf.append({"pk": int(pk[i]), "chunk_id": i, "doc_idx": int(doc[i]), "chunk_idx": int(cix[i]),
                    "text": texts[i], "vec": vec[i].tolist()})
        if len(buf) >= 5000:
            c.insert(name, buf); done += len(buf); buf = []
            if done % 100000 == 0:
                log(f"inserted {done:,}/{n:,} ({done / (time.time() - t0):.0f} rows/s)")
    if buf:
        c.insert(name, buf); done += len(buf)
    c.flush(name)
    ip = c.prepare_index_params()
    ip.add_index(field_name="vec", index_type="FLAT", metric_type="L2")
    c.create_index(name, ip)
    for _ in range(360):
        d = c.describe_index(name, "vec")
        if d.get("state") == "Finished" or (int(d.get("pending_index_rows", 1) or 0) == 0 and int(d.get("indexed_rows", 0) or 0) >= n):
            break
        time.sleep(5)
    log(f"{name}: {done:,} rows, index {d.get('state')}, {time.time() - t0:.0f}s")

    # 검증: 무작위 200개를 pk로 읽어 본문이 chunks.jsonl과 같은지 (load → 확인 → release)
    c.load_collection(name)
    rng = np.random.default_rng(7)
    ids = rng.choice(n, 200, replace=False)
    got = c.query(name, filter=f"pk in {[int(pk[i]) for i in ids]}", output_fields=["chunk_id", "text"])
    bad = sum(texts[r["chunk_id"]] != r["text"] or int(pk[r["chunk_id"]]) != r["pk"] for r in got)
    c.release_collection(name)
    log(f"검증: {len(got)}/200 읽음, 불일치 {bad}, release 완료")
    meta = {"created_at_kst": datetime.now(KST).isoformat(timespec="seconds"), "db": db, "collection": name, "n": done,
            "pk_map": pk_path, "index": "FLAT L2 (dummy 8-dim, seed 0)", "properties": {"warmup.scalarField": "disable"},
            "same_as": "W13 c1_milvus.py w13c1_doc/rand (pk 순서만 다름)", "verify": {"read": len(got), "mismatch": bad}}
    out = Path(pk_path).parent / "milvus_meta.json"
    out.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"메타 → {out}")
    return 1 if (bad or len(got) != 200) else 0


if __name__ == "__main__":
    sys.exit(main())
