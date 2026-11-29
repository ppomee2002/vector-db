#!/bin/bash
# C3 14주차 B 실험 실행 (규칙: C3_B실험_규칙.md, 측정 전 고정). 보정·evict 변경·mmap 변경·복구는 이 스크립트가 하지 않는다(사람이 확인 후 따로).
#   MODE=pilot : 예비 실행 1회(동시 1, 질의별 miss 기록) → fit_k.py로 K 고정
#   MODE=main  : 본 측정 9회. 회차 1 = 1 4 8, 회차 2 = 4 8 1, 회차 3 = 8 1 4
#   MODE=calib : 교체 끔 상태 보정 실행 3회(동시 1, 4, 8 한 번씩) → analyze_c3b.py s0로 동시 수별 검색 p50 기준값(V5용)
# 필수: WINDOW="YYYY-MM-DD HH:MM~YYYY-MM-DD HH:MM", EVICT="0.106 0.104"(의도한 값, evict show 기록과 비교용)
# 선택: ROOT=/workspace/junlim PC=$ROOT/c3a2/pipeline-core(A 실험과 같은 팀 e36f40d 사본 + c3_m3tracepq.py 추가) PY=$ROOT/venv/bin/python
#       SESS=$ROOT/c3b_runs/<MODE>_<시각> DRY=1
# 주의: cache_constrained 실행은 md5 캐시가 24시간 안이어야 한다(main.py가 다시 계산하지 않고 중단). 측정 전에 verify_md5.py를 미리 돌린다(직전은 피함).
# 멈추기: pkill -TERM -f run_c3b.sh  (지금 main.py는 끝까지 돌고 release한 뒤 멈춤. tmux C-c 쓰지 말 것)
ROOT=${ROOT:-/workspace/junlim}
PC=${PC:-$ROOT/c3a2/pipeline-core}
PY=${PY:-$ROOT/venv/bin/python}
MODE=${MODE:-main}
SESS=${SESS:-$ROOT/c3b_runs/${MODE}_$(date +%m%d_%H%M)}
DRY=${DRY:-0}
SW_CMD=${SW_CMD:-"timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 <switch-user>@<switch-host>"}
HERE=$(cd "$(dirname "$0")" && pwd)
COND=cache_constrained; [ "$MODE" = "calib" ] && COND=warm

[ -n "$WINDOW" ] || { echo "WINDOW 없음"; exit 2; }
[ -n "$EVICT" ] || { echo "EVICT(의도한 evict 값) 없음"; exit 2; }
[ -f "$PC/modules/c3_m3tracepq.py" ] || { echo "$PC/modules/c3_m3tracepq.py 없음"; exit 2; }
[ -e "$SESS" ] && { echo "$SESS 가 이미 있음"; exit 2; }
mkdir -p "$SESS/out" "$SESS/trace"
LOG=$SESS/run.log
exec > >(trap '' INT TERM HUP; exec tee -a "$LOG") 2>&1
ts() { date '+%H:%M:%S'; }
dry() { [ "$DRY" = "1" ]; }
sw() { dry && { echo "(dry) $*" > "$2"; return 0; }; $SW_CMD $1 > "$2" 2>&1; }
health() { dry && return 0; curl -s -m 3 localhost:9091/healthz | grep -q OK; }
stop() { echo "$(ts) STOP: $1"; exit 1; }
REC_PID=""
cleanup() {
  trap '' INT TERM HUP PIPE
  [ -n "$REC_PID" ] && kill "$REC_PID" 2>/dev/null
  sw "evict show" "$SESS/evict_end.txt"; sw "status" "$SESS/status_end.txt"
  dry || (cd "$HERE" && "$PY" alter_mmap.py show > "$SESS/mmap_end.txt" 2>&1)
  tgz="$ROOT/c3b_${MODE}_$(date +%m%d_%H%M).tgz"
  dry || { tar czf "$tgz" -C "$(dirname "$SESS")" "$(basename "$SESS")" && echo "$(ts) 결과 묶음: $tgz ($(du -h "$tgz" | cut -f1))"; }
}

run1() {  # run1 <rep> <clients>
  local rep=$1 n=$2 label="${MODE}_r$1_c$2"
  health || stop "실행 전 healthz 실패 ($label)"
  echo "$label" > "$SESS/label"
  sw "evict show" "$SESS/$label.evict_before.txt"
  local args=(--set "run.name=$label" --set "run.out_dir=$SESS/out" --set "run.reserved_window=\"$WINDOW\""
              --set run.purpose=measure --set run.query_set=nq_test_real --set run.n_queries=null --set run.max_queries=null
              --set run.evaluate=false --set run.warmup_s=15 --set "experiment.cache_condition=$COND"
              --set "experiment.admin_cache_setting=evict $EVICT, nq_seq index mmap true"
              --set "run.milvus_allowed_load=[junlim/nq_seq, jihyeon/w13c1_doc]"
              --set c1.impl=layout_jihyeon --set c1.backend=milvus --set c1.layout=doc
              --set c1.fetch_mode=batch --set c1.batch_impl=query_pk_in
              --set c2.impl=bc1_v1 --set c2.policy=BC1
              --set c3.impl=m3tracepq_junlim --set c3.mode=m3 --set "c3.clients=$n")
  echo "$(ts) ===== $label"
  local rc=0
  if dry; then echo "(dry) main.py ${args[*]}"; echo "out=$SESS/out/${label}_dry" > "$SESS/$label.log"
  else (cd "$PC" && C3_TRACE="$SESS/trace/$label.csv" C3_PQ_METRICS=http://localhost:9091/metrics "$PY" -B main.py "${args[@]}") > "$SESS/$label.log" 2>&1; rc=$?; fi
  sw "evict show" "$SESS/$label.evict_after.txt"
  local out; out=$(grep -m1 -o 'out=[^ ]*' "$SESS/$label.log" | cut -d= -f2)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$rep" "$n" "$rc" "$out" "$(date '+%F %T')" >> "$SESS/runs.tsv"
  echo "$(ts) $label 종료 코드 $rc"
  [ "$rc" = "0" ] || stop "$label 종료 코드 $rc ($SESS/$label.log 확인. 6이면 수동 release)"
  health || stop "실행 뒤 healthz 실패 ($label) → 그날 측정 끝. 복구: restart → evict off → mmap off"
}

if ! dry; then (cd "$ROOT" && bash check_busy.sh) || { echo "STOP: 사용 중이거나 확인 못 함"; exit 1; }; fi
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
echo "$(ts) start run_c3b mode=$MODE sess=$SESS window=$WINDOW evict=$EVICT dry=$DRY"
md5sum "$HERE/run_c3b.sh" "$HERE/c3_m3tracepq.py" "$PC/modules/c3_m3tracepq.py" "$PC/main.py" "$HERE/../c3a2/rec_c3a2.py" 2>/dev/null | cut -c1-8,33-
health || stop "시작 전 healthz 실패"
sw "evict show" "$SESS/evict_start.txt"; cat "$SESS/evict_start.txt"
if [ "$MODE" != "calib" ] && ! dry; then
  for v in $EVICT; do grep -q -- "$v" "$SESS/evict_start.txt" || stop "evict show에 $v 없음 → 설정이 의도와 다름, 실행 안 함"; done
fi
sw "status" "$SESS/status_start.txt"
dry || (cd "$HERE" && "$PY" alter_mmap.py show > "$SESS/mmap_start.txt" 2>&1; cat "$SESS/mmap_start.txt")
if ! dry; then "$PY" "$HERE/../c3a2/rec_c3a2.py" --out "$SESS/rec.csv" --label-file "$SESS/label" --interval 2 & REC_PID=$!; fi

if [ "$MODE" = "pilot" ]; then
  run1 0 1
elif [ "$MODE" = "calib" ]; then
  for n in 1 4 8; do run1 0 "$n"; done
else
  for cell in 1:1 1:4 1:8 2:4 2:8 2:1 3:8 3:1 3:4; do run1 "${cell%%:*}" "${cell##*:}"; done
fi
echo "$(ts) 전체 끝"
