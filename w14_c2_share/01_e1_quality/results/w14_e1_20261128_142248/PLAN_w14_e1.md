# PLAN_w14_e1 — 14주차 C2 실험 1 (품질·비용 비교) + 실험 3 사전 계산 (오프라인 블록 수)

작성 2026-11-28 14:23 KST. **결과를 보기 전에 고정한다.** 결과 폴더: `results/w14_e1_20261128_142248/`.
이 문서의 판정 기준·파라미터는 결과를 본 뒤 바꾸지 않는다. 바꿀 일이 생기면 아래 "변경 기록"에 시각·이유를 남기고, 원래 기준 결과도 함께 보고한다.

## 0. 질의 집합 `w14_indep` (새로 만듦)
- 원천: `q_train_minilm_meta.jsonl` (NQ train 132,803개, `/workspace/jaeeun/sel_fetch/data/`) + nq_open train 정답
  (`/workspace/jaeeun/hf/datasets/google-research-datasets___nq_open/.../nq_open-train.arrow`).
  질문 매칭은 c2x_prep.py와 같은 `norm_q` (소문자 `\w+` 토큰 공백 연결). 같은 norm_q가 여러 개면 nq_open 첫 항목의 정답(c2x와 같음).
  벡터 = `q_train_minilm.npy[train_row]` (config `query_sets.c2x_test.vectors`와 같은 파일).
- 제외 (순서대로 적용하고 각 단계 개수를 기록):
  1. nq_open train 정답이 없는 질문, 정규화 후 비어 있지 않은 정답 문자열(`modules/evaluate.norm_answers`)이 없는 질문
  2. nq_test 3,452개(queries.jsonl real 0~3451)와 norm_q가 같은 질문
  3. c2x_test 2,000개와 train_row가 같거나 norm_q가 같은 질문
  4. 중복 질문: norm_q가 같은 행이 여러 개면 train_row가 가장 작은 하나만 남김
- **검색 결과로 거르지 않는다.** 남은 후보를 `np.random.default_rng(20261128).permutation`으로 섞고 앞 8,000개를 쓴다.
  q_idx 0~999 = calibration, 1000~7999 = test. `query_manifest.csv` (q_idx, split, train_row, seed).
- 등록: `modules/queries.py`에 `w14_indep` 분기 추가 (기존 분기 수정 없음). 경로는 `runs/w14_e1.yaml` overlay의
  `query_sets.w14_indep` (config.yaml은 "계약, 수정 금지"라 건드리지 않음). 질문 파일은 `data/w14_indep_queries.jsonl`.

## 1. 검색
- junlim/nq_seq, HNSW IP, ef 64, search_topk 40, Rerank 없음 (B1 `runs/b1_c2_compare.yaml`과 같은 설정). 질의마다 hits 40개 저장.
- 표본 200개 (8,000개 중 seed 20261128로 추출)를 search_topk 10으로 재검색 → 상위 10개 순서 일치·집합 일치 수 기록.
- Milvus 절차: `/workspace/junlim/check_busy.sh` 종료 코드 0(조용함)일 때만 진행 → RunLock → MilvusGuard.preflight
  (allow_preloaded=false) → load_needed → 검색 → release_safe. 관리자 스위치·mmap·load 설정 변경 없음.

## 2. Context 조건 (Top-10 = hits 1~10위, 이웃 = 같은 문서 ±1)
| 조건 | 정의 |
|---|---|
| A0 | Top-10 |
| A1(b) | ANN Top-(10+b), b ∈ {0,2,4,6,8,10,12,14,16,18,20,24,30} |
| A2(b) | Top-10 + 무작위 ±1 이웃 b개. 후보 = Top-10 chunk의 ±1 이웃(같은 문서) 중 Top-10에 없는 것 (= all 규칙 이웃). b ∈ {0,2,…,20} (후보 최대치 20). 후보가 b보다 적으면 후보 전부(실제 개수 기록). seed 0~19: 질의마다 `random.Random(s*1_000_003 + q_idx).shuffle(후보 오름차순)` 순열의 앞 b개 (b에 대해 중첩) |
| A3 | BC1: `modules/c2_bc1.py` (registry `bc1_v1`, policy BC1) 그대로, 입력 = Top-10 순위 순, 개수 제한 없음 |
| A4 | all 이웃 (Top-10 ∪ 후보 전부) |
| A5 | Top-10 + 질의별 k_q(=BC1 추가 개수)만큼 ANN 확대 = Top-(10+k_q) (B1 ANN 대조군과 같은 방식) |
| A6 | Top-10 + k_q개 무작위 ±1 이웃 = A2와 같은 순열의 앞 k_q개, seed 20개 평균 (B1 R3와 같은 후보) |

## 3. 평가
- 본문: `/workspace/junlim/data_nq/chunks.jsonl` (config dataset.files.chunks)에서 읽음. 이 읽기는 비용으로 쓰지 않는다.
- hit: `modules/evaluate.answer_hit` (정답 문자열 포함률, 같은 문서 연속 chunk 이어 붙이기). A2·A6는 질의별 seed 20개 평균.
- 비용: chunk 수, GPT-2 토큰 수 (`/workspace/jaeeun/sel_fetch_c2x/results/chunk_tokens_gpt2.npy`, B1과 같음), 본문 UTF-8 바이트.
- 민감도: 짧은 답 제외 (정답 별칭 중 하나라도 2단어 이하 또는 숫자, B1 `is_short`와 같음). 주 판정에는 쓰지 않음.
- `per_query_quality.csv` (q_idx, split, short, cond, b, n_chunks, tokens, bytes, hit), `quality_summary.csv`
  (split × subset × 조건 평균 + 질의 단위 paired bootstrap 10,000회, seed 12345, percentile 95% CI).

## 4. 동일 품질 조건 결정 (calibration → test)
- k* = calibration(전체)에서 A1(b)의 평균 hit ≥ A3 평균 hit이 되는 **가장 작은 b** (위 격자 안). 격자 안에 없으면 k* = "미도달"로 기록하고
  ②는 A1(30)과 비교하되 "k* 미도달"로 표시한다.
- b* = 같은 규칙으로 A2(b) (A2 격자 안).
- test에 k*, b*를 그대로 적용. 결과를 보고 바꾸지 않는다. `matched_configs.json`에 calibration 곡선 값과 함께 저장.
- 판정 (test 전체, n=7,000):
  - ① 같은 chunk 수: BC1 − A5의 CI 하한 > 0 → "선택 규칙 효과 있음 (vs ANN 확대)", BC1 − A6의 CI 하한 > 0 → "선택 규칙 효과 있음 (vs 무작위 이웃)". 각각 따로 판정. CI가 0을 포함하면 "불명확", 상한 < 0이면 "반대 방향".
  - ② 동일 품질: BC1 − A1(k*)의 CI 하한 > −1%p → "BC1 비열등". 이때 chunk·토큰 절감률 = 1 − mean(BC1)/mean(A1(k*)) 보고.
    하한 ≤ −1%p면 "비열등 아님". 같은 계산을 A2(b*)에 대해서도 보조로 보고.
- 그래프: `answer_hit_vs_chunks.png`, `answer_hit_vs_tokens.png` (test, A1·A2 곡선, BC1·all·A0·A5·A6 점).

## 5. 실험 3 사전 계산: 오프라인 블록 수 (파일 배치 기준 계산, Milvus 실측 아님)
- chunk 크기 = `chunk_meta.npz` nbytes (= 본문 UTF-8 길이인지 읽은 chunk 전부에 대해 확인·기록). 블록 4,096B.
- 문서 순 배치: chunk_id(= chunks.jsonl 줄) 순서로 nbytes 누적 → off_doc[c].
- 무작위 배치: `pk_rand.npy` 순서로 재배치 = 위치 p에 chunk pk_rand[p] (jihyeon `store/rand_off.npy`와 같은 배치, 변경 기록 참고), 위치 순서로 nbytes 누적 → off_rand[c].
- chunk c의 블록 = [off//4096, (off+nbytes−1)//4096]. 질의별 지표:
  - 고유 블록 수 (Context 전체 chunk의 블록 합집합)
  - 요청 수 = 정렬한 고유 블록 중 번호가 이어진 묶음 수 (붙은 블록 한 번에 읽기)
  - 이웃 겹침 비율 = 추가 chunk(Context − Top-10) 중 모든 블록이 Top-10 블록 집합 안에 있는 비율 (추가 chunk 없으면 빈 값),
    추가 블록 수 = 고유 블록 − Top-10 고유 블록
- 조건: test 질의, A0·A1(k*)·A2(b*)·A3·A4·A5·A6 × 배치 2종 (A2·A6는 seed 20개 평균).
- 사다리 (test 평균 고유 블록 수, 요청 수도 같이):
  ① 무작위+A1(k*) → ② 무작위+A5 : "적게 읽기" (같은 ANN 확대, chunk 수만 BC1에 맞춤)
  ② → ③ 문서순+A5 : "C1 단독" (배치만 바뀜, 추가 chunk는 ANN)
  ③ → ④ 문서순+A6 : "지역성(이웃×C1)" (추가 chunk를 이웃으로)
  ④ → ⑤ 문서순+A3 : "규칙" (무작위 이웃 → BC1 이웃)
  단계 차이는 질의 단위 paired bootstrap 95% CI 함께 보고.
- 상호작용 = (무작위 − 문서순)_BC1 − (무작위 − 문서순)_A5, 그리고 A6으로도 (블록 수·요청 수, CI 포함).
- `io_offline_per_query.csv`, `io_offline_summary.csv`, `ladder.png`.

## 6. 보고
- `REPORT_w14_e1.md` (결과 폴더와 루트): 결론 표(①②, k*, b*, 토큰·블록 절감률, 사다리), 지난주 B1(nq_test_ans) 비교, 한계.
- 결과 폴더 `README.md`: 재현 명령어와 설정값.

## 미리 적어 두는 한계
- w14_indep는 NQ train 질문이라 nq_test_ans(B1)와 분포가 다를 수 있다. 정답 문자열 판정은 우연 일치를 포함한다(짧은 답 민감도로 확인).
- 블록 수는 파일 배치 기준 계산이며 Milvus segment·mmap·캐시 동작과 다르다.
- pipeline-core 폴더는 git 저장소가 아니어서 pipeline-design 브랜치 여부를 확인하지 못했다.

## 변경 기록
| 시각 | 변경 | 이유 |
|---|---|---|
| 2026-11-28 14:36 KST | 무작위 배치 정의: 위치 = pk_rand[c] (역순열) → 위치 p의 chunk = pk_rand[p] | 오프라인 계산 후 대조에서 jihyeon `store/rand_off.npy`(실험 3에서 실측할 파일)와 처음 정의가 다름을 발견(문서 순은 일치). 둘 다 균일 무작위 순열이라 판정 기준은 그대로 두고 실측 파일과 같은 배치로 맞춤. 처음 정의 결과는 `pkinv_io_offline_*`, `pkinv_ladder.png`로 보존 |

## 결과 확인 후 추가한 민감도 분석 (2026-11-28 14:45 KST 추가, 민감도 결과 보기 전 정의 고정)
**원래 판정(①②)과 k*=10, b*=12는 바꾸지 않는다.** 아래는 모두 보조 분석이며 결과는 `sensitivity/`에 둔다.
1. 격자 세분화: A1 b ∈ {7,8,9,11} (Top-17·18·19·21)을 calibration·test 모두 평가. 각 b에 대해 BC1 − A1(b) paired bootstrap
   (10,000회, seed 12345). 비열등 = CI 하한 > −1%p (원래 기준과 같음). 비열등이면 chunk·토큰·바이트 절감률과
   블록·요청 절감률(파일 배치 기준, 문서순끼리·무작위끼리, 문서순 BC1 vs 무작위 A1(b))을 보고.
2. corpus 범위: 질의의 정답 문자열(별칭 포함, evaluate.norm_answers)이 corpus의 **어느 문서 전체 본문**에도 없는 질의를 제외.
   문서 본문 = 그 문서 chunk를 chunk_id 순으로 evaluate.toks 해서 공백으로 이어 붙인 것(앞뒤 공백 패딩) = 어떤 Context로도
   도달할 수 있는 최대 범위(evaluate.segments와 같은 이어 붙이기). 검색 결과는 쓰지 않는다. 제외 비율을 split별로 보고.
   부분집합에서 k*·b*를 같은 규칙(calibration 부분집합 평균 hit ≥ A3)으로 다시 정하고 test 부분집합에서 ①②를 다시 판정.
   원래 k*=10을 그대로 적용한 ②도 함께 보고.
3. C1 적용 후 C2 추가 효과: test, 파일 배치 기준 블록·요청 수 표. 문서순·무작위 각각 A0 / A5 / A1(k*) / A6 / BC1 / all.
   감소율 = 1 − BC1/X (X = 문서순 A1(k*), 문서순 A5)를 따로 적는다.
