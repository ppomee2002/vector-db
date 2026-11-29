#!/bin/bash
# B 실험 S2 전체 (규칙 v1.2의 S2 = evict 0.0090 0.0088, S1 ①이 미스 90% 초과로 불충족 → 규칙상 실행). run_c3b_all.sh(26cb84ce) 복사본:
# mmap on → evict S1 → 예비(pilot) → fit-k(K 고정) → 본 측정(main) → judge → [항상] evict 뒤 31분 기다려 evict off → mmap off → 상태 기록
# 실행: tmux new -d -s c3bs2 'bash /workspace/junlim/c3b/run_c3b_s2.sh' ; 로그: tail -F /workspace/junlim/c3b_s2.log
# 시작 전 S1 evict off(18:33:57 UTC) 뒤 31분(19:04:57 UTC)까지 스스로 기다린다.
# S2는 자동으로 하지 않는다(① 결과를 보고 사람이 정함).
ROOT=/workspace/junlim
PY=$ROOT/venv/bin/python
C=$ROOT/c3b
SW="timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 <switch-user>@<switch-host>"
EV="0.0090 0.0088"
WIN="2026-11-29 09:00~2026-11-29 11:00"
LOG=$ROOT/c3b_s2.log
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

echo "$(ts) start run_c3b_s2 evict=$EV"
WAIT_UNTIL=1795892697
left=$(( WAIT_UNTIL - $(date +%s) )); [ "$left" -gt 0 ] && { echo "$(ts) S1 evict off 쿨다운 ${left}초 기다림"; sleep "$left"; }
md5sum "$C"/*.py "$C"/*.sh | cut -c1-8,34-
(cd "$ROOT" && bash check_busy.sh | tail -1 | grep -q "조용함") || { echo "STOP: 조용하지 않음"; EV_AT=""; exit 1; }
"$PY" "$C/alter_mmap.py" on || { echo "STOP: mmap on 실패"; exit 1; }
EV_AT=$(date +%s)
$SW evict $EV; echo "$(ts) evict $EV 요청"
health_wait || { echo "STOP: evict 뒤 healthz 실패"; exit 1; }
$SW evict show
sleep 10

WINDOW="$WIN" EVICT="$EV" MODE=pilot bash "$C/run_c3b.sh" || { echo "STOP: pilot 실패"; exit 1; }
PS=$(ls -dt $ROOT/c3b_runs/pilot_*/ | head -1)
"$PY" "$C/analyze_c3b.py" fit-k --sess "$PS" --calib "$C/calib.json" --out "$C/k_s2.json" || { echo "STOP: K를 정하지 못함"; exit 1; }
echo "$(ts) K 고정: $(cat "$C/k_s2.json" | tr -d '\n')"

WINDOW="$WIN" EVICT="$EV" MODE=main bash "$C/run_c3b.sh"; rc=$?
MS=$(ls -dt $ROOT/c3b_runs/main_*/ | head -1)
echo "$(ts) main 종료 코드 $rc, $MS"
"$PY" "$C/analyze_c3b.py" judge --sess "$MS" --calib "$C/calib.json" --k "$C/k_s2.json" --s0 "$C/s0.json" --evict "$EV" --out "$C/결과_B_S2.md"
echo "$(ts) 판정 끝"
