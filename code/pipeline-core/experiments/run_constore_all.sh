#!/bin/bash
# ConStore 비교 전체 실행 (김지현, 14주차). 사용: bash experiments/run_constore_all.sh "YYYY-MM-DD HH:MM~YYYY-MM-DD HH:MM"
set -uo pipefail
cd /workspace/jihyeon/vector-db/pipeline-core
PY=/workspace/jihyeon/venv/bin/python
W="$1"
mkdir -p logs
exec > >(tee -a "logs/constore_all_$(date +%Y%m%d_%H%M).log") 2>&1
step() { echo; echo "===== [$(date +%H:%M:%S)] $*"; }
drive() {  # Milvus 사용 중(3)이면 2분 기다렸다 이어서, 그 밖의 오류는 멈춤
  for t in $(seq 1 10); do
    $PY experiments/c1_file_driver.py --layouts doc,rand,log --window "$W" "$@"; rc=$?
    [ $rc -eq 0 ] && return 0
    [ $rc -ne 3 ] && { echo "[멈춤] 종료 코드 $rc"; exit $rc; }
    echo "[대기] Milvus 사용 중 → 2분 뒤 이어서 ($t/10)"; sleep 120
  done
  echo "[멈춤] 10번 기다려도 사용 중"; exit 3
}
step "1. ConStore 배치 만들기"
if [ -f /workspace/jihyeon/c1_w14/log/meta.json ]; then echo "이미 있음 → 건너뜀"
else CUDA_VISIBLE_DEVICES=0 $PY experiments/c1_build_log_layout.py || { echo "[멈춤] 배치 만들기 실패"; exit 1; }; fi
step "2. 본 쿼리(c2x_test) 3회";        drive --tag fseen   --reps 3 --set run.query_set=c2x_test
step "3. 처음 보는 질문(nq_test_real) 3회"; drive --tag funseen --reps 3
step "4. BC1 4·5회차";                  drive --tag fseen   --reps 5 --policies BC1 --set run.query_set=c2x_test
                                        drive --tag funseen --reps 5 --policies BC1
step "5. 집계"
$PY experiments/c1_file_analyze.py --tag fseen
$PY experiments/c1_file_analyze.py --tag funseen
step "끝"
