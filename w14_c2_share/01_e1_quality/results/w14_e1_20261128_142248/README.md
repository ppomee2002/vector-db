# w14_e1 — 재현 방법과 설정값

계획: `PLAN_w14_e1.md` (루트, 결과 폴더에 사본). 보고서: `REPORT_w14_e1.md`.

## 재현 명령어 (/workspace/jaeeun/pipeline-core 에서)
```bash
PY=/workspace/jaeeun/venv/bin/python
OUT=results/w14_e1_20261128_142248
$PY experiments/w14_e1_quality_cost.py --run runs/w14_e1.yaml --stage build   --out $OUT   # 질의 집합 (2초)
$PY experiments/w14_e1_quality_cost.py --run runs/w14_e1.yaml --stage search  --out $OUT   # Milvus (~90초, check_busy 조용함 필수)
$PY experiments/w14_e1_quality_cost.py --run runs/w14_e1.yaml --stage eval    --out $OUT   # 품질 (~6분, 48 프로세스)
$PY experiments/w14_e1_quality_cost.py --run runs/w14_e1.yaml --stage offline --out $OUT   # 블록 계산 (~30초)
$PY experiments/w14_e1_sensitivity.py --run runs/w14_e1.yaml --out $OUT                  # 민감도 분석 (~6분, Milvus 안 씀) → $OUT/sensitivity/
```
search 단계는 `/workspace/junlim/check_busy.sh`가 exit 0일 때만 진행한다. 그다음 RunLock(`locks/milvus_run.lock`) →
MilvusGuard.preflight(allow_preloaded=false) → NotLoad일 때만 load → 검색 → release_safe 순서. 관리자 스위치와 mmap·load 설정은 쓰지 않는다.

## 추가·변경한 파일
- 새 파일: `experiments/w14_e1_sensitivity.py` (결과 확인 후 추가한 민감도 분석), `experiments/w14_e1_quality_cost.py` (b1_c2_controls.py를 복사해 작성), `runs/w14_e1.yaml`, `PLAN_w14_e1.md`, `data/w14_indep_queries.jsonl`
- `modules/queries.py`: `w14_indep` 분기와 `_load_w14` 추가 (기존 분기는 수정 없음). config.yaml, interfaces.py, 다른 modules/*는 수정 없음.

## 설정값
| 항목 | 값 |
|---|---|
| 질의 | w14_indep: NQ train(q_train_minilm_meta) ∩ nq_open train 정답, nq_test·c2x_test·중복·정답 없음 제외, 검색 결과로 거르지 않음 |
| seed / 분할 | 20261128, q_idx 0~999 calibration, 1000~7999 test (`query_manifest.csv`, 질의 파일 md5 54a2bec933ddaf00e0c7b50d2a361b69) |
| 벡터 | /workspace/jaeeun/sel_fetch/data/q_train_minilm.npy [train_row] |
| 검색 | junlim/nq_seq, HNSW IP, ef 64, search_topk 40, context_topk 10, Rerank 없음 |
| Top-10 확인 | 표본 200개 (seed 20261128), search_topk 10 |
| A1 b | 0,2,4,6,8,10,12,14,16,18,20,24,30 |
| A2 b | 0,2,…,20. 순열 = random.Random(s*1_000_003+q_idx).shuffle(all 이웃 오름차순), 앞 b개, seed 0~19 |
| A3 | modules/c2_bc1.py bc1_v1 policy BC1 (입력 Top-10 순위 순) |
| A5 / A6 | Top-(10+k_q) / A2 순열의 앞 k_q개, k_q = BC1 추가 개수 |
| 정답 판정 | modules/evaluate.answer_hit. 본문 = /workspace/junlim/data_nq/chunks.jsonl |
| 토큰 | /workspace/jaeeun/sel_fetch_c2x/results/chunk_tokens_gpt2.npy (GPT-2 BPE) |
| 짧은 답 | 별칭 중 하나라도 2단어 이하 또는 숫자 (b1 is_short와 같음) |
| bootstrap | 질의 단위 paired, 10,000회, seed 12345, percentile 95% |
| k*, b* 규칙 | calibration 평균 hit ≥ A3 평균 hit인 최소 b → k*=10, b*=12 |
| 블록 | 4,096B. nbytes = chunk_meta.npz. 문서순 = chunk_id 순 누적. 무작위 = 위치 p에 chunk pk_rand[p] (= jihyeon rand_off.npy) |

## 산출물
query_manifest.csv, query_build.json, hits.jsonl, top10_consistency.json, run_meta_search.json, check_busy.log,
per_query_quality.csv, quality_summary.csv, matched_configs.json, verdict.json, eval_meta.json,
answer_hit_vs_chunks.png, answer_hit_vs_tokens.png,
io_offline_per_query.csv, io_offline_summary.csv, io_offline.json, ladder.png (pkinv_* = 처음 무작위 배치 정의 결과, 참고용)
sensitivity/ (grid_refine.csv, corpus_coverage.csv, corpus_subset_verdict.json, c1_then_c2.csv, sensitivity.json), sensitivity_run.log
