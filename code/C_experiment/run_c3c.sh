#!/bin/bash
# C3 14주차 C 실험 (규칙: C3_C실험_규칙.md, 측정 전 고정). 파일 경로 O_DIRECT, D=doc+BC1 / R=rand+BC1, C3 끔(m3).
#   MODE=ref  : 제한 없음 참고 1회 (격자 8 × D·R = 16실행)
#   MODE=main : 제한 켬 3회 (48실행). 시작 때 /sys/fs/cgroup/io.max에 RBPS 값이 7:1에 걸려 있어야 함
# 필수: WINDOW="YYYY-MM-DD HH:MM~YYYY-MM-DD HH:MM"   main이면 RBPS=<바이트/초 정수>
# 선택: ROOT=/workspace/junlim PC=$ROOT/c3c/pipeline-core PY=$ROOT/venv/bin/python REPS DRY=1
# 실행: tmux new -d -s c3c 'MODE=ref WINDOW="..." bash /workspace/junlim/c3c/run_c3c.sh' ; 멈추기: pkill -TERM -f run_c3c.sh
ROOT=${ROOT:-/workspace/junlim}
PC=${PC:-$ROOT/c3c/pipeline-core}
PY=${PY:-$ROOT/venv/bin/python}
MODE=${MODE:-ref}
REPS=${REPS:-$([ "$MODE" = "main" ] && echo 3 || echo 1)}
SESS=${SESS:-$ROOT/c3c_runs/${MODE}_$(date +%m%d_%H%M)}
DRY=${DRY:-0}
DEV=${DEV:-loop1}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -n "$WINDOW" ] || { echo "WINDOW 없음"; exit 2; }
[ -f "$PC/modules/c3_m3trace.py" ] || { echo "$PC/modules/c3_m3trace.py 없음"; exit 2; }
[ -e "$SESS" ] && { echo "$SESS 이미 있음"; exit 2; }
mkdir -p "$SESS/out" "$SESS/trace"
exec > >(trap '' INT TERM HUP; exec tee -a "$SESS/run.log") 2>&1
ts() { date '+%H:%M:%S'; }
dry() { [ "$DRY" = "1" ]; }
health() { dry && return 0; curl -s -m 3 localhost:9091/healthz | grep -q OK; }
stop() { echo "$(ts) STOP: $1"; exit 1; }
sect() { awk -v d="$DEV" '$3==d{print $6}' /proc/diskstats; }
REC_PID=""
cleanup() {
  trap '' INT TERM HUP PIPE
  [ -n "$REC_PID" ] && kill "$REC_PID" 2>/dev/null
  cat /sys/fs/cgroup/io.max > "$SESS/io_max_end.txt" 2>&1
  tgz="$ROOT/c3c_${MODE}_$(date +%m%d_%H%M).tgz"
  dry || { tar czf "$tgz" -C "$(dirname "$SESS")" "$(basename "$SESS")" && echo "$(ts) 결과 묶음: $tgz ($(du -h "$tgz" | cut -f1))"; }
}
run1() {  # run1 <rep> <cond D|R> <clients>
  local rep=$1 cond=$2 n=$3 lay label="${MODE}_r$1_$2_c$3"
  lay=$([ "$cond" = "D" ] && echo doc || echo rand)
  health || stop "실행 전 healthz 실패 ($label)"
  echo "$label" > "$SESS/label"
  cat /sys/fs/cgroup/io.max > "$SESS/$label.io_max.txt" 2>&1
  local args=(--run runs/c1_file_cc.yaml --set "run.name=$label" --set "run.out_dir=$SESS/out"
              --set "run.reserved_window=\"$WINDOW\"" --set run.warmup_s=5 --set run.duration_s=20
              --set "c1.layout=$lay" --set c1.file_threads=16 --set c2.policy=BC1
              --set c3.impl=m3trace_junlim --set c3.mode=m3 --set "c3.clients=$n")
  echo "$(ts) ===== $label"
  local rc=0 s0 s1
  s0=$(sect)
  if dry; then echo "(dry) main.py ${args[*]}"; echo "out=$SESS/out/${label}_dry" > "$SESS/$label.log"
  else (cd "$PC" && C3_TRACE="$SESS/trace/$label.csv" "$PY" -B main.py "${args[@]}") > "$SESS/$label.log" 2>&1; rc=$?; fi
  s1=$(sect)
  local out; out=$(grep -m1 -o 'out=[^ ]*' "$SESS/$label.log" | cut -d= -f2)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$rep" "$cond" "$n" "$rc" "$out" "$s0" "$s1" >> "$SESS/runs.tsv"
  echo "$(ts) $label 종료 코드 $rc"
  [ "$rc" = "0" ] || stop "$label 종료 코드 $rc ($SESS/$label.log)"
}
if ! dry; then (cd "$ROOT" && bash check_busy.sh | tail -1 | grep -q "조용함") || stop "사용 중이거나 확인 못 함"; fi
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
echo "$(ts) start run_c3c mode=$MODE reps=$REPS sess=$SESS window=$WINDOW rbps=${RBPS:-none}"
md5sum "$HERE/run_c3c.sh" "$PC/modules/c3_m3trace.py" "$PC/modules/c1_jihyeon.py" "$PC/main.py" "$PC/runs/c1_file_cc.yaml" 2>/dev/null | cut -c1-8,33-
cat /sys/fs/cgroup/io.max > "$SESS/io_max_start.txt" 2>&1; echo "io.max: $(cat "$SESS/io_max_start.txt")"
if [ "$MODE" = "main" ] && ! dry; then
  [ -n "$RBPS" ] || stop "main은 RBPS 필요"
  grep -q "7:1 .*rbps=$RBPS" "$SESS/io_max_start.txt" || stop "io.max에 7:1 rbps=$RBPS 가 없음"
fi
if [ "$MODE" = "ref" ] && ! dry; then
  grep -q "rbps=[0-9]" "$SESS/io_max_start.txt" && stop "ref인데 io.max에 rbps 제한이 걸려 있음"
fi
dry || "$PY" "$HERE/../c3a2/rec_c3a2.py" --out "$SESS/rec.csv" --label-file "$SESS/label" --interval 2 & REC_PID=$!
for rep in $(seq 1 "$REPS"); do
  ORDER=$("${PY_ORDER:-$PY}" -c "
import random
r=random.Random($rep); ns=[1,2,3,4,6,8,12,16]; r.shuffle(ns)
print(' '.join(f'{n}:'+''.join(r.sample(['D','R'],2)) for n in ns))")
  echo "$(ts) 회차 $rep 순서: $ORDER"
  for cell in $ORDER; do
    n=${cell%%:*}; pair=${cell##*:}
    run1 "$rep" "${pair:0:1}" "$n"; run1 "$rep" "${pair:1:1}" "$n"
  done
done
echo "$(ts) 전체 끝"
