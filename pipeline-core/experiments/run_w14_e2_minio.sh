#!/bin/bash
# PLAN v5 (MinIO 제한) 래퍼. 드라이버가 어떻게 끝나든 trap EXIT로:
#   1) 남은 load 컬렉션 release (locks/w14_e2_loaded.json)  2) nq1m_sel mmap을 원래(미설정)로 (locks/w14_e2_sel_mmap_on.json이 남아 있으면)
#   3) evict off (대기 시간이면 1분 간격 재시도, 최대 40분)  4) reset, status·evict show
ROOT=/workspace/jaeeun/pipeline-core
PY=/workspace/jaeeun/venv/bin/python
SW="timeout 180 ssh -o BatchMode=yes -o ConnectTimeout=10 capvdb@203.253.145.110"
cd "$ROOT" || exit 1
MOCK=0; for a in "$@"; do [ "$a" = "mock" ] && MOCK=1; done
cleanup() {
  rc=$?
  [ "$MOCK" = 1 ] && exit $rc
  echo "[wrapper] $(date '+%H:%M:%S') cleanup"
  $PY - <<'PYEOF' || echo "[wrapper] release/mmap 정리 실패 → 수동 확인 필요"
import json, os
from pymilvus import MilvusClient as M
st = "locks/w14_e2_loaded.json"
if os.path.exists(st):
    for full in json.load(open(st)).get("loaded", []):
        db, coll = full.split("/"); c = M(uri="http://localhost:19530", db_name=db)
        s = str(c.get_load_state(coll).get("state", ""))
        if "Loaded" in s or "Loading" in s: c.release_collection(coll); print("[wrapper] released", full)
    os.remove(st)
if os.path.exists("locks/w14_e2_sel_mmap_on.json"):
    c = M(uri="http://localhost:19530", db_name="jaeeun")
    if "NotLoad" not in str(c.get_load_state("nq1m_sel")["state"]): c.release_collection("nq1m_sel")
    c.drop_index_properties("nq1m_sel", "vec", property_keys=["mmap.enabled"])
    c.alter_collection_field("nq1m_sel", field_name="vec", field_params={"mmap.enabled": False})
    os.remove("locks/w14_e2_sel_mmap_on.json"); print("[wrapper] nq1m_sel mmap 원복")
PYEOF
  $SW reset minio || echo "[wrapper] reset minio 실패"
  if ! $SW evict show | grep -q "evict: off"; then
    for i in $(seq 1 40); do $SW evict off && break; echo "[wrapper] evict off 재시도 $i"; sleep 60; done
  fi
  $SW reset milvus >/dev/null 2>&1
  $SW evict show; $SW status milvus | head -3; $SW status minio | head -3
  exit $rc
}
trap cleanup EXIT
trap 'exit 130' INT TERM
$PY experiments/w14_e2_minio.py "$@"
