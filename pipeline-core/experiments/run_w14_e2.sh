#!/bin/bash
# PLAN_w14_e2 셸 래퍼. 드라이버가 어떻게 끝나든(정상, 오류, Ctrl-C, kill) 마지막에 항상
#   1) 관리자 스위치 reset (memory.high=max, io.max off)
#   2) 드라이버가 load하고 release하지 못한 컬렉션(locks/w14_e2_loaded.json)을 release
# 를 한다 (trap EXIT). 드라이버 자체도 finally에서 같은 일을 하므로 여기서는 안전망이다.
#
# usage:
#   bash experiments/run_w14_e2.sh --phase pre  --mode A --out results/w14_e2_pre_<시각>
#   bash experiments/run_w14_e2.sh --phase pre  --mode B --out results/w14_e2_pre_<시각>
#   bash experiments/run_w14_e2.sh --phase main --mode A --mem-offset-mb <X> --out results/w14_e2_<시각>
#   bash experiments/run_w14_e2.sh --phase main --mode B --mem-offset-mb <Y> --out results/w14_e2_<시각>
#   (--backend mock 이면 스위치·Milvus 정리를 건너뜀)
ROOT=/workspace/jaeeun/pipeline-core
PY=/workspace/jaeeun/venv/bin/python
SW_CMD="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 capvdb@203.253.145.110"
STATE=$ROOT/locks/w14_e2_loaded.json
MOCK=0; for a in "$@"; do [ "$a" = "mock" ] && MOCK=1; done
cd "$ROOT" || exit 1

cleanup() {
  rc=$?
  [ "$MOCK" = 1 ] && { echo "[wrapper] mock: 정리 생략 (rc=$rc)"; exit $rc; }
  echo "[wrapper] $(date '+%H:%M:%S') cleanup: switch reset"
  $SW_CMD reset milvus || echo "[wrapper] reset 실패 → 수동: ssh capvdb@203.253.145.110 reset milvus"
  if [ -f "$STATE" ]; then
    echo "[wrapper] 남은 load 기록 발견: $(cat "$STATE")"
    $PY - "$STATE" <<'PYEOF' || echo "[wrapper] release 실패 → 수동 release 필요"
import json, sys
from pymilvus import MilvusClient as M
st = json.load(open(sys.argv[1]))
for full in st.get("loaded", []):
    db, coll = full.split("/")
    c = M(uri="http://localhost:19530", db_name=db)
    s = str(c.get_load_state(coll).get("state", ""))
    if "Loaded" in s or "Loading" in s:
        c.release_collection(coll); print("[wrapper] released", full)
    else:
        print("[wrapper] already", s, full)
PYEOF
    rm -f "$STATE"
  fi
  $SW_CMD status milvus | head -3
  exit $rc
}
trap cleanup EXIT
trap 'exit 130' INT TERM

SCRIPT=${SCRIPT:-experiments/w14_e2_fetch_only.py}
$PY "$SCRIPT" "$@"
