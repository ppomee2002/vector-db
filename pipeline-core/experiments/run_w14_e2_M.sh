#!/bin/bash
# 트랙 M 래퍼 (PLAN v3.3). 드라이버가 어떻게 끝나든 trap EXIT로 마지막에:
#   1) locks/w14_e2_loaded.json에 남은 컬렉션 release  2) evict off (대기 시간이면 1분 간격 재시도, 최대 40분)
#   3) reset, status·evict show 출력.  드라이버 finally도 같은 일을 하므로 안전망이다.
ROOT=/workspace/jaeeun/pipeline-core
PY=/workspace/jaeeun/venv/bin/python
SW="timeout 180 ssh -o BatchMode=yes -o ConnectTimeout=10 capvdb@203.253.145.110"
STATE=$ROOT/locks/w14_e2_loaded.json
MOCK=0; for a in "$@"; do [ "$a" = "mock" ] && MOCK=1; done
cd "$ROOT" || exit 1
cleanup() {
  rc=$?
  [ "$MOCK" = 1 ] && exit $rc
  echo "[wrapper] $(date '+%H:%M:%S') cleanup"
  if [ -f "$STATE" ]; then
    $PY - "$STATE" <<'PYEOF' || echo "[wrapper] release 실패"
import json, sys
from pymilvus import MilvusClient as M
for full in json.load(open(sys.argv[1])).get("loaded", []):
    db, coll = full.split("/"); c = M(uri="http://localhost:19530", db_name=db)
    s = str(c.get_load_state(coll).get("state", ""))
    if "Loaded" in s or "Loading" in s: c.release_collection(coll); print("[wrapper] released", full)
PYEOF
    rm -f "$STATE"
  fi
  if ! $SW evict show | grep -q "evict: off"; then
    for i in $(seq 1 40); do $SW evict off && break; echo "[wrapper] evict off 재시도 $i"; sleep 60; done
  fi
  $SW reset milvus >/dev/null 2>&1
  $SW evict show; $SW status milvus | head -3
  exit $rc
}
trap cleanup EXIT
trap 'exit 130' INT TERM
$PY experiments/w14_e2_trackM.py "$@"
