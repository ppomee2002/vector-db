#!/bin/bash
# B 실험 S1 나머지 (evict 0.0057 0.0055는 2026-11-28 18:02:43 UTC에 사람이 설정, pilot도 끝난 뒤): fit-k → main → judge → [항상] evict 뒤 31분 기다려 evict off → mmap off
# run_c3b_all.sh(26cb84ce)에서 mmap on·evict·pilot 단계를 뺀 판
# 실행: tmux new -d -s c3brest 'bash /workspace/junlim/c3b/run_c3b_rest.sh' ; 로그: tail -F /workspace/junlim/c3b_all.log
# S2는 자동으로 하지 않는다(① 결과를 보고 사람이 정함).
ROOT=/workspace/junlim
PY=$ROOT/venv/bin/python
C=$ROOT/c3b
SW="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 <switch-user>@<switch-host>"
EV="0.0057 0.0055"
WIN="2026-11-29 02:10~2026-11-29 05:30"
LOG=$ROOT/c3b_all.log
exec > >(trap '' INT TERM HUP; exec tee -a "$LOG") 2>&1
ts() { date '+%F %T'; }
health_wait() { for i in $(seq 1 60); do curl -s -m 3 localhost:9091/healthz | grep -q OK && return 0; sleep 5; done; return 1; }
EV_AT=""
final() {
  trap '' INT TERM HUP PIPE
  echo "$(ts) [정리] 시작"
  if [ -n "$EV_AT" ]; then
    left=$(( EV_AT + 31*60 - $(date +%s) ))
    [ "$left" -gt 0 ] && { echo "$(ts) [정리] evict 쿨다운 ${left}초 기다림"; sleep "$left"; }
    $SW evict off; echo "$(ts) [정리] evict off 요청"
    health_wait && echo "$(ts) [정리] healthz OK" || echo "$(ts) [정리] healthz 실패 — 사람이 확인 필요"
    $SW evict show
  fi
  for i in 1 2 3; do
    "$PY" "$C/alter_mmap.py" off && break
    echo "$(ts) [정리] mmap off 실패(NotLoad 아님?) 20초 뒤 다시"; sleep 20
  done
  "$PY" -c "from pymilvus import MilvusClient as M; [print(d, c, M(uri='http://localhost:19530', db_name=d).get_load_state(c)) for d, c in [('junlim','nq_seq'), ('jihyeon','w13c1_doc'), ('jihyeon','w13c1_rand')]]"
  echo "$(ts) [정리] 끝"
}
trap final EXIT
trap 'exit 130' INT TERM HUP

echo "$(ts) start run_c3b_rest evict=$EV (설정 시각 18:02:43 UTC)"
EV_AT=1795888963
md5sum "$C"/*.py "$C"/*.sh | cut -c1-8,34-
PS=$(ls -dt $ROOT/c3b_runs/pilot_*/ | head -1)
"$PY" "$C/analyze_c3b.py" fit-k --sess "$PS" --calib "$C/calib.json" --out "$C/k.json" || { echo "STOP: K를 정하지 못함"; exit 1; }
echo "$(ts) K 고정: $(cat "$C/k.json" | tr -d '\n')"

WINDOW="$WIN" EVICT="$EV" MODE=main bash "$C/run_c3b.sh"; rc=$?
MS=$(ls -dt $ROOT/c3b_runs/main_*/ | head -1)
echo "$(ts) main 종료 코드 $rc, $MS"
"$PY" "$C/analyze_c3b.py" judge --sess "$MS" --calib "$C/calib.json" --k "$C/k.json" --s0 "$C/s0.json" --evict "$EV" --out "$C/결과_B_S1.md"
echo "$(ts) 판정 끝"
