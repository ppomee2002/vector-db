# PLAN_w14_e2: 14주차 C2 실험 2·3 (Milvus 실측: Fetch-only + E2E)

작성 2026-11-28 17:40 KST. **결과(예비 실험 포함)를 보기 전에 고정한다.**
- 예비 실험의 통과 기준과 mem 선택 규칙도 예비 실험 전에 고정한다.
- 본 실험은 사용자가 예비 실험 결과를 확인한 뒤에만 시작한다.
- 판정 기준·조건·파라미터는 결과를 본 뒤 바꾸지 않는다. 바꿀 일이 생기면 "변경 기록"에 시각·이유를 남기고, 원래 기준의 결과도 함께 보고한다.
- 목표 수치(물리 I/O −30%, QPS +10%, p95 −10~15%)에 맞추려고 사후에 조건을 바꾸는 것은 금지한다.

선행: 실험 1 `PLAN_w14_e1.md` / `REPORT_w14_e1.md` (결과 `results/w14_e1_20261128_142248/`, k* = 10, b* = 12, 판정 완료).

## 0. 무엇을 재나
- **실험 2 (모드 A, Fetch-only):** 실험 1이 정한 질의별 chunk ID 집합을 Milvus의 두 배치 컬렉션에서 그대로 읽는다. 배치와 Context 구성만 바뀐 상태에서 Fetch 비용(지연, 처리량, 캐시 miss, 장치 읽기)이 어떻게 달라지는지 본다. 검색은 하지 않는다.
- **실험 3 (모드 B, E2E):** nq_seq 검색 → C2 선택 → w13c1_doc/rand 본문 조회의 전체 경로에서 같은 비교를 한다.

## 1. 조건 정의 (실험 1과 같음)

| 기호 | 정의 | 실험 1 출처 |
|---|---|---|
| A0 | Top-10 | `cond_sets` A0 |
| A1 | ANN Top-20 (k* = 10) | A1_kstar = Top-(10+10) |
| A2 | Top-10 + 무작위 ±1 이웃 b* = 12 | A2_bstar. **seed 0 하나만** (아래 3.3) |
| A3 | BC1 (`modules/c2_bc1.py`, bc1_v1, policy BC1) | A3 |
| A4 | all 이웃 | A4 |
| A5 | Top-10 + 질의별 k_q(= BC1 추가 개수)만큼 ANN 확대 = Top-(10+k_q) | A5 |
| A6 | Top-10 + k_q개 무작위 ±1 이웃. A2와 같은 순열의 앞 k_q개, **seed 0** | A6 (seed 0) |

배치:
- `jihyeon/w13c1_doc`: 문서 순, pk = chunk_id
- `jihyeon/w13c1_rand`: 무작위, pk = `pk_rand.npy[chunk_id]`

두 컬렉션은 본문(같은 chunks.jsonl, md5 `aca9a920…`), 스키마, 속성(`warmup.scalarField=disable`), 가짜 8차원 FLAT 인덱스가 같고 배치만 다르다(CHECK.md). 무작위 배치의 Milvus 내부 행 순서(삽입 순서)는 코드를 읽을 권한이 없어 직접 확인하지 못했다. 이것은 한계로 둔다.

### 1.1 모드 A: Fetch-only (14개 조건)
- 2개 배치 × A0~A6 = 14개 조건.
- 질의별 chunk ID 집합은 실험 1의 `hits.jsonl` (Top-40)에서 실험 1 코드(`build_sets`, `cond_sets`)로 다시 만든다. 두 배치에서 **똑같은 집합**을 읽는다.
- 읽기 방식: C1 어댑터 `layout_jihyeon` (backend milvus, fetch_mode batch, batch_impl `query_pk_in`, 요청당 PK 최대 512개). 기존 B0·B2와 같은 방식이다.
- 검색·C2 계산은 하지 않는다. 미리 만든 집합을 그대로 읽는다.
- load: `w13c1_doc` + `w13c1_rand` 두 개를 함께 load한 상태로 모드 A 전체를 진행한다.

### 1.2 모드 B: E2E (8개 조건)
- 구조: `junlim/nq_seq` 검색(HNSW IP, ef 64) → C2 선택(ID만) → `w13c1_doc` 또는 `w13c1_rand`에서 본문 조회. **검색과 본문 조회가 나뉜 구조**이고, 검색 단계에서는 본문을 반환하지 않는다(`output_fields=[]`).
- 조건: 문서순 A0 / A1 / A2 / A3 / A4, 무작위 A0 / A1 / A3.

| 조건 | search_topk | Context | 이웃 |
|---|---|---|---|
| A0 | 10 | Top-10 | 없음 |
| A1 | 20 | Top-20 | 없음 |
| A2 | 10 | Top-10 | all 이웃 후보를 `random.Random(0*1_000_003 + q_idx)`로 섞은 앞 12개 (실험 1 seed 0과 같은 식) |
| A3 | 10 | Top-10 | BC1 |
| A4 | 10 | Top-10 | all |

- load: `nq_seq` + `w13c1_doc` + `w13c1_rand` 세 개를 함께 load한 상태로 모드 B 전체를 진행한다.
- k*, b*와 실험 1 판정 기준은 바꾸지 않는다.

### 1.3 고정 설정 (두 모드 공통)
- 스케줄러 `m7_junlim` 모드 **m3**, clients **16**, ef **64**, C3 최적화 없음.
- 고정 작업량: run마다 측정 질의 2,000개를 정확히 한 번씩 실행한다(`max_queries` = 2000, 질의 수 기준).
- 반복: 조건당 5회. 반복 블록(1~5)마다 조건 순서를 바꾼다(아래 5.2).
- A/A: 문서순 A3(BC1)를 블록마다 2번 넣는다(AA1, AA2). 모드 A 블록 = 15 run, 모드 B 블록 = 9 run.
- 측정 중에는 캐시를 지우지 않는다. 조건마다 run 시작 전에 `reclaim` → 같은 예열 절차 → 측정 순서로 진행한다(4.3).

## 2. 실험 1 파일 배치 사전 계산 = 예측값 (Milvus 실측 아님)
실험 1 test 7,000개, 4KB 블록, 파일 배치 기준 (`REPORT_w14_e1.md` 1·2장). 측정 질의 2,000개 부분집합과 seed 0 기준 값은 `prep` 단계가 측정 전에 `prep/predicted_io.csv`로 계산한다.

| 조건 | chunk | 블록 문서순 | 블록 무작위 | 요청 문서순 | 요청 무작위 |
|---|---|---|---|---|---|
| A0 | 10.00 | 8.79 | 10.94 | 6.90 | 10.00 |
| A1 (Top-20) | 20.00 | 16.62 | 21.86 | 12.66 | 20.00 |
| A2 (b* = 12, seed 20개 평균) | 21.81 | 9.67 | 23.87 | 6.83 | 21.80 |
| A3 BC1 | 18.52 | 9.29 | 20.28 | 6.80 | 18.52 |
| A4 all | 25.82 | 9.98 | 28.26 | 6.80 | 25.81 |
| A5 | 18.52 | 15.02 | 20.25 | 11.26 | 18.52 |
| A6 (seed 20개 평균) | 18.52 | 9.38 | 20.27 | 6.83 | 18.52 |

예측 (블록 기준):
- ① 무작위 A1 → 문서순 BC1: −57.5%
- ② 문서순 A1 → 문서순 BC1: −44.1%
- ③ 문서순 A2 → 문서순 BC1: −3.9%
- ④ 문서순 BC1 → 문서순 A4: +7.4%
- 사다리 상호작용 E_BC1 − E_A5 = +5.77 블록, E_A6 − E_A5 = +5.67 블록

**해석 주의:** Milvus는 segment·chunk 단위 캐시와 mmap을 쓰므로 4KB 파일 블록 수가 Milvus 읽기량과 같다고 보지 않는다. 이 값은 방향 예측일 뿐이고, 측정값과 같은지는 결과로 보고한다.

## 3. 질의와 품질 (결과를 보기 전에 고정)
### 3.1 질의
- 측정 질의: 실험 1 test 7,000개(q_idx 1000~7999) 중 `np.random.default_rng(20261130).choice(test, 2000, replace=False)`로 뽑은 2,000개를 **뽑힌 순서 그대로** 쓴다. 결과와 무관하게 정하고, 모든 조건·반복에서 같은 질의를 같은 순서로 쓴다.
- 예열 질의: 나머지 5,000개 중 `default_rng(20261131)`로 뽑은 500개를 고정 순서로 쓴다. 측정 질의와 겹치지 않는다(코드에서 검사).
- 파일: `prep/measure_queries.csv`, `prep/warm_queries.csv` (md5 기록).

### 3.2 품질 판정
- **품질 판정은 실험 1의 7,000개 결과(사전 등록)를 그대로 쓴다.** 이번 실험에서는 재판정하지 않는다.
- 2,000개 부분집합은 대표성 확인용이다. BC1 − A1(k*), BC1 − A5, BC1 − A6의 점추정과 95% CI(질의 단위 paired bootstrap 10,000회, seed 12345, 실험 1과 같은 방식)를 **보고만** 한다.

### 3.3 무작위 이웃 (A2, A6)
- 미리 seed 0 하나로 만든다. 두 배치에서 똑같은 집합을 읽는다.
- seed 0의 품질(7,000개와 2,000개)과 20개 seed 평균 품질을 함께 기록한다(`prep/random_seed_quality.json`).

### 3.4 E2E 품질 (모드 B)
- 실제 검색 Top-10·Top-20을 실험 1 Top-40에서 자른 결과와 비교한다. 질의별 순서 일치·집합 일치 수를 기록한다.
- 실제 반환된 Context ID(`fetched_ids`)를 run마다 저장한다. 측정 후 `modules/evaluate.answer_hit`으로 품질을 평가한다.
- k*, b*와 기존 판정 기준은 바꾸지 않는다. E2E 품질은 보고용이다.

## 4. 메모리·I/O
### 4.1 스위치와 안전 절차
- 스위치: `ssh capvdb@203.253.145.110 {status|mem <SIZE>|reclaim|reset} milvus`. `mem`은 memory.high(soft limit)이고, status가 floor = anon + 512M을 알려 준다.
- 실행 전에 `/workspace/junlim/check_busy.sh`를 돌려 종료 코드 0(조용함)일 때만 진행한다. 이어서 RunLock → MilvusGuard.preflight(allow_preloaded=false) → load 순서로 진행한다.
- 끝나거나 실패하면 **항상 `reset` + 내가 load한 컬렉션 release**를 한다. 드라이버는 try/finally와 SIGINT/SIGTERM으로 처리하고, 셸 래퍼 `experiments/run_w14_e2.sh`는 trap EXIT로 처리한다.
- 관리자 iops 스위치와 restart는 쓰지 않는다. 남의 컬렉션의 mmap·인덱스 설정도 바꾸지 않는다.

### 4.2 floor와 mem
- 모드마다 대상 컬렉션을 모두 load한 뒤(A: doc + rand, B: nq_seq + doc + rand) 30초 안정화하고, status의 `floor for mem`을 **한 번** 잰다.
- mem 절대값 = floor + 오프셋(예비 실험에서 선택, 5장). 이 값을 그 모드 내내 고정한다.
- run마다 다음을 기록한다:
  - floor 출처(status 원문)
  - 설정값(memory.high)
  - run 시작·끝의 memory.current / anon / file / events.high / events.oom_kill

### 4.3 run 절차 (조건마다 같음)
1. 검사: memory.high가 설정값인지 확인한다.
2. `reclaim`: 그 컨테이너의 page cache를 비운다.
3. 예열: 예열 질의 500개를 **같은 조건**으로 실행한다. 모드 B는 검색까지 포함한다.
4. status를 기록한다.
5. 측정: 측정 질의 2,000개를 실행한다. 측정 중에는 1초 간격으로 메트릭과 /proc/diskstats 표본을 남긴다.
6. status를 기록한다.

측정 중에는 reclaim도 release도 하지 않는다.

### 4.4 I/O 지표 (서로 다른 지표로 따로 기록, 섞어 해석하지 않음)
| 지표 | 출처 | 비고 |
|---|---|---|
| Milvus cache miss | `internal_cache_cell_access_miss_bytes_total{location="disk"}` (data_type별로도 기록) | Milvus 내부 캐시 지표. **곧바로 물리 SSD I/O로 해석하지 않는다** |
| loop1 읽기 | `/proc/diskstats` loop1 읽기 횟수·섹터 | loop1은 가상 장치(`/var/lib/capstone-quota/capvdb.img`)라 SSD 읽기와 같다고 보지 않는다. `/workspace`도 loop1에 있어서 다른 활동이 섞일 수 있다 |
| (대조) sda 읽기 | `/proc/diskstats` sda | 컨테이너에서 보이는 하위 실제 장치. 호스트 전체(loop0 포함) 활동이 섞이므로 대조용으로만 쓴다 |

- 질의당 값 = 측정 구간 증가량 ÷ 완료 질의 수.

### 4.5 기타 지표 (run마다)
- QPS = 완료 질의 수 ÷ 측정 구간 벽시계 시간
- fetch p50/p95, total p50/p95 (C3가 잰 total, ms)
- search 시간 p50/p95 (모드 B), C2 선택 시간 평균·p95 (모드 B)
- 반환 바이트(FetchStats.bytes_returned), chunk 수, GPT-2 토큰 수(질의당 평균)
- Milvus CPU(코어) = process_cpu_seconds_total 증가량 ÷ 측정 시간
- 요청 수(n_requests)

## 5. 예비 실험 (본 실험 전, 이 절의 기준도 결과를 보기 전에 고정)
예비 실험의 목적은 아래 네 가지다. 하나라도 통과하지 못하면 **본 실험 계획을 진행하지 않고 원인을 먼저 보고한다.**

### P0. 정확성 확인 (측정 없이, 예열 질의로)
- 모드 A: 두 배치에서 예열 질의 200개 × A3 집합을 읽는다. 반환 본문이 chunks.jsonl 원문과 같은지, rand의 PK 매핑이 맞는지(C1 어댑터의 chunk_id 필드 역확인) 본다.
- 모드 B:
  - 검색 결과에 본문 필드가 없는지 확인한다(raw 응답의 entity 키).
  - 실제 Top-10/Top-20과 실험 1 Top-40 자르기의 일치를 본다.
  - doc/rand 반환 본문이 원문과 같은지 본다(예열 질의 200개).
- **기준:** 불일치 0. 검색 Top-10 순서 일치는 실험 1 표본(200/200)과 비교해서 보고만 한다.

### P1. mem 선택 (모드마다)
- 후보 오프셋: floor + 200 / 150 / 100 MB. 이 순서로 모두 측정한다.
- 시험 조건:
  - 모드 A: 문서순 A0(가장 가벼움), 무작위 A4(가장 무거움)
  - 모드 B: 문서순 A0, 무작위 A1
- 각 시험은 4.3 절차를 그대로 따른다.
- "측정 구간 내내 miss 증가"의 정의: 측정 구간을 시간으로 5등분했을 때 **5개 구간 모두에서 miss_bytes{disk}가 증가하고**, 마지막 구간의 질의당 증가량이 첫 구간의 25% 이상이다.
- **선택 규칙:** 두 시험 조건 모두 위 정의를 만족하는 후보 중 **가장 큰 오프셋**(가장 덜 인위적인 제한). 만족하는 후보가 없으면 진행하지 않고 보고한다.
- 함께 기록: memory.current, events.high, events.oom_kill, swap. oom_kill이 증가하면 그 후보는 탈락이다.

### P2. miss와 loop1의 방향 (모드 A, 선택한 mem)
- 조건 6개를 1회씩 잰다: 문서순 A0 / A1 / A3, 무작위 A1 / A3 / A4.
- **기준:** 핵심 비교 세 쌍에서 질의당 miss_bytes{disk}와 질의당 loop1 읽기 섹터의 차이 부호가 같아야 한다.
  - 무작위 A1 vs 문서순 A3
  - 문서순 A1 vs 문서순 A3
  - 무작위 A3 vs 문서순 A3
- 6개 조건의 Spearman 순위상관도 보고한다(판정에는 쓰지 않음).
- 부호가 다르면 "두 지표가 같은 것을 재지 않는다"로 보고하고 멈춘다.

### P3. 인덱스가 밀려나지 않는지 (모드 B)
- 같은 조건(문서순 A3)으로 비교한다: mem = max(제한 없음, 예열 후)에서 1회, 선택한 mem에서 1회.
- **기준:** search 시간 p50 비율 ≤ 1.25, p95 비율 ≤ 1.5. miss_bytes{vector_index}도 기록한다.
- 넘으면 "인덱스가 밀려남"으로 보고하고 멈춘다.

### P4. A/A 변동폭
- 선택한 mem에서 문서순 A3를 모드마다 5회 잰다(run마다 4.3 절차).
- 지표별 범위 R_pre = 최대 − 최소: QPS, fetch p50/p95, total p50/p95, 질의당 miss, 질의당 loop1 섹터.
- **안정성 기준:** 질의당 miss_bytes{disk}의 변동계수 ≤ 20%. QPS 범위 ÷ 평균 ≤ 20%. 넘으면 "측정이 안정적이지 않음"으로 보고한다.

### 실제 I/O 발생 확인
- 모드 A 선택 mem에서 무작위 A4의 질의당 loop1 읽기 섹터가 0이면 "실제 I/O가 발생하지 않음"으로 보고하고 멈춘다.
- 예비 실험 결과는 `results/w14_e2_pre_<시각>/`에 두고, `/workspace/jaeeun/backup/`에 tgz로 백업한다(sha256 기록).

## 6. 본 실험 순서
### 6.1 모드 A
- check_busy → load(doc, rand) → floor → mem 설정 → 블록 1~5 → reset → release

### 6.2 블록 안 조건 순서 (교차)
- 블록 b의 순서는 `random.Random(20261128 + b).shuffle(조건 목록)`으로 정한다. 조건 목록 = 14개 + A/A 1개(문서순 A3를 한 번 더).
- A/A 두 번은 각각 AA1, AA2로 표시한다. 블록 안에서 먼저 나온 문서순 A3가 AA1이다. 판정에서 "문서순 BC1"의 값은 AA1을 쓴다.
- 모드 B는 8개 + A/A 1개 = 9 run.

### 6.3 모드 B
- 모드 A가 끝나면 reset + release를 한다. 이어서 check_busy → load(nq_seq, doc, rand) → floor → mem 설정 → 블록 1~5 → reset → release.

### 6.4 측정 실패와 제외 (미리 정의)
run을 "실패"로 표시하는 경우:
- (a) 오류가 난 질의가 0.5% 초과
- (b) 측정 중 Milvus 재시작(process_start_time 변화)
- (c) run 시작이나 끝에 memory.high가 설정값과 다름
- (d) events.oom_kill 증가
- (e) 측정 중 내 컬렉션이 아닌 컬렉션으로 데이터 요청이 들어옴(다른 사용자)
- (f) 완료 질의가 2,000개가 아님

실패한 run은 해당 블록이 끝난 뒤 같은 조건으로 **한 번** 다시 잰다. 두 번 실패하면 그 조건·블록은 빈 값으로 두고 보고한다.

다른 사용자 활동이 감지되면 그 자리에서 멈추고(reset + release), 이미 끝난 블록만 보고한다.

## 7. 판정과 보고 (결과를 보기 전에 고정)
### 7.1 "차이 있음" 판정
- 같은 블록 안에서 조건 X와 Y의 차이 d_b = M(X) − M(Y)를 블록 5개에 대해 구한다.
- A/A 범위 δ = max(R_pre, 본 실험 블록별 |AA1 − AA2|의 최댓값). 지표마다 따로 정한다.
- **"차이 있음" = 5개 블록 모두 같은 부호 AND |median(d_b)| > δ.** 그 밖에는 "차이 없음(A/A 범위 안)" 또는 "불일치(부호가 섞임)"이다.
- 보고 항목: 블록별 d_b, 절대값(각 조건 평균), 상대 개선율 = median(d_b) / median(M(Y)), A/A 변동폭, 반복별 원값.

### 7.2 핵심 비교 (X = 문서순 BC1)
| 번호 | 비교 | 뜻 |
|---|---|---|
| ① | 무작위 A1 vs 문서순 BC1 | 전체 효과. 목표: 물리 I/O −30%, QPS +10%, p95 −10~15% (목표 달성 여부는 보고만 하고 조건을 바꾸지 않음) |
| ② | 문서순 A1 vs 문서순 BC1 | C1 이후 C2의 몫 |
| ③ | 문서순 A2 vs 문서순 BC1 | BC1 규칙의 가치 |
| ④ | 문서순 BC1 vs 문서순 A4 | 이웃을 다 읽는 것 대비 |

- 모드 A와 모드 B에서 각각 보고한다. 모드 B는 A5·A6가 없으므로 ①~④만 본다.
- "물리 I/O"는 loop1 읽기 섹터/질의로 쓰고, miss_bytes{disk}는 따로 쓴다. loop1이 SSD가 아니라는 한계를 같이 적는다.

### 7.3 사다리 (모드 A, 기여 분석용)
**동일 품질 비교가 아니다.** 중간 단계는 무엇이 바뀌었는지를 나누어 보는 기여 분석이다.
- ① 무작위 A1 (비열등 품질 기준)
- ② 무작위 A5 (읽기 예산·집합 변화)
- ③ 문서순 A5 (같은 ANN 집합의 배치 효과)
- ④ 문서순 A6 (같은 chunk 수에서 이웃 접근 효과)
- ⑤ 문서순 BC1 (같은 chunk 수에서 BC1 선택 효과)

단계 차이는 7.1과 같은 블록 단위 판정으로 낸다.

**순수 상호작용**은 다음 두 값으로만 판단한다(E_x = I(무작위, x) − I(문서순, x), I = 지표):
- E_BC1 − E_A5
- E_A6 − E_A5

블록마다 계산하고 7.1 기준을 적용한다. 이때 δ는 A/A 범위의 2배다(차이의 차이이므로).

### 7.4 해석 원칙
개선 폭이 작아도 원인을 미리 단정하지 않는다. 가능한 원인 후보는 다음과 같다:
- (i) Milvus가 4KB 블록이 아니라 더 큰 단위(chunk/segment)로 읽어 배치 이득이 희석됨
- (ii) memory.high에서도 working set 대부분이 캐시에 남음
- (iii) Fetch가 경로에서 차지하는 비중이 작음(모드 B)
- (iv) 요청 오버헤드(gRPC, PK 필터)가 읽기량보다 지배적임
- (v) loop1 아래 호스트 캐시가 읽기를 흡수함

판단 근거는 단계별 시간(search / c2_select / fetch / total), 캐시 miss, loop1·sda 읽기, Milvus CPU, 반환 바이트다.

## 8. ConStore (로그 기반 배치)
- **제외한다.** 지현 님의 Milvus DB(`jihyeon`)에는 `w13c1_doc`, `w13c1_rand`만 있다(2026-11-28 17:23 KST 조회).
- `/workspace/jihyeon/layouts/`의 로그 기반 배치 파일(`off_L.npy`, `qset_log.npy` 등)은 268만 chunk(`len.npy` 2,681,468) 데이터용이다. 이번 NQ 100만 chunk와 맞지 않고, Milvus 컬렉션으로 적재되어 있지도 않다.
- 로그 질의와 평가 질의의 독립성은 확인할 대상이 없다.

## 9. 코드와 산출물
코드:
- `experiments/w14_e2_prep.py`: 측정·예열 질의, 조건별 chunk ID 집합(seed 0), 실험 1 대조, 예측값, 2,000개 품질, seed 품질
- `experiments/w14_e2_fetch_only.py`: 드라이버. 모드 A(Fetch-only)와 모드 B(E2E) 모두 담당하고, 예비 실험 단계(P0~P4)와 본 실험(블록)을 실행한다
- `experiments/w14_e2_switch.py`: 스위치·status 파싱, 메트릭·diskstats 표본, mock 백엔드
- `experiments/run_w14_e2.sh`: 셸 래퍼 (trap EXIT로 reset + release)

기존 modules·interfaces.py·config.yaml은 수정하지 않는다.

산출물:
- 결과 폴더: `results/w14_e2_pre_<시각>/` (예비), `results/w14_e2_<시각>/` (본)
- run마다 `runs/<id>/{run.json, per_query.csv, samples.csv, contexts.jsonl(모드 B)}`
- 요약: `runs_summary.csv`, `verdict.json`, `REPORT_w14_e2.md`

## 미리 적어 두는 한계
- loop1은 가상 장치이고 `/workspace`와 같은 장치다. sda는 호스트 전체 활동이 섞인다. 물리 SSD I/O를 직접 재지 못한다.
- memory.high는 soft limit라서 실제 사용량이 잠시 넘을 수 있다. 실제 memory.current를 run마다 기록한다.
- Milvus 캐시 miss 메트릭의 의미(cell 단위, location=disk)는 Milvus 내부 정의를 따른다. 물리 읽기 바이트와 같지 않다.
- w13c1_rand의 Milvus 내부 행 순서는 직접 확인하지 못했다(삽입 코드 열람 권한 없음).
- 단일 서버, 단일 데이터셋(NQ), clients 16 하나.

## 변경 기록
| 시각 | 변경 | 이유 |
|---|---|---|
| 2026-11-28 17:45 KST | 4.2 floor를 재는 시점: "load 후 30초" → "load 후 30초 + 측정·예열 질의 2,500개의 A4 집합(모든 조건 집합의 합집합)을 두 배치에서 한 번 읽은 뒤 10초". mem 후보·선택 규칙·판정 기준은 그대로 | 첫 예비 실행(`results/w14_e2_pre_20261128_173824/report_A_pre.json`)에서 load 직후 floor 1,321MB였으나, P0(본문 3,805개 읽기) 뒤 anon이 늘어 스위치가 `mem 1521M`을 거부함(floor 2.73GiB). w13c1은 `warmup.scalarField=disable`이라 본문 cell이 첫 접근 때 anon으로 올라오고, Milvus 내부 캐시 capacity·watermark = 0(eviction 없음)으로 내려가지 않는다. 측정값(P1~P4)은 하나도 나오기 전이다. 정리(reset + release)는 정상 완료 |
| 2026-11-28 18:55 KST | **캐시 조건 변경: 지속적인 캐시 부족(mem 상한) → cold 시작 후 연속 처리.** mem 상한을 걸지 않는다(reset 상태 유지). run 절차는 다음과 같다. ① check_busy 조용함 확인 → 측정할 본문 컬렉션 release → 스위치 reclaim → 기록 ① → ② load → 기록 ② → 측정 질의 2,000개를 예열 없이 연속 처리(중간에 캐시를 비우지 않음, 500개 완료마다 기록 ③~⑥) → 기록 ⑦ → release. load 비용(①→②)과 fetch 구간(②→⑦)을 분리해서 본다. 예비 확인은 문서순 BC1 3회와 무작위 BC1 2회(교대)로 한다. 통과 기준은 fetch 구간 로드 바이트 > 1MB이고 A/A 변동폭 < |무작위 BC1 − 문서순 BC1| 차이다. 판정 기준(7장)은 바꾸지 않는다 | 지난 예비(`results/w14_e2_pre_20261128_173824/`)에서 mem 상한 방식은 실제 I/O를 만들지 못했다. w13c1 본문 필드는 mmap이 꺼져 있어 첫 접근 때 anon으로 올라간 뒤 내려오지 않는다(Milvus 내부 캐시 capacity·watermark = 0, eviction 없음). 스위치는 anon + 512MB 미만의 mem을 거부한다. 결과적으로 6개 run 모두 miss{disk} = 0이었고, page cache(file)는 10MB, memory.current는 한도보다 낮았다 |

### 캐시 조건 변경에 따른 한계 (2026-11-28 18:55 KST 추가)
- 이번 측정 대상은 **"cold 시작부터 같은 작업량(측정 질의 2,000개)을 처리하는 동안 올라온 양과 그동안의 지연·처리량"**이다.
- **"지속적인 메모리 부족 환경의 성능"이나 "장시간 서비스 환경(정상 상태)의 성능"은 검증하지 않는다.** 처음 올라온 뒤에는 eviction이 없으므로, 작업량이 커질수록 배치 간 차이는 0으로 수렴할 수 있다.
- 첫 접근 비용은 Milvus의 cell(chunk) 단위 적재 비용이다. 4KB 파일 블록 예측(2장)과 단위가 다르다. 예측과의 방향 비교는 참고로만 쓴다.
- 이번 단계는 예비 실험만 한다. 본 실험은 사용자 확인 뒤에 한다.

---

# v3 (2026-11-28 21:45 KST): 트랙 F(파일 경로, 물리 I/O) + 트랙 M(Milvus evict, Fetch-only) + 트랙 E(E2E, 후속)

**결과를 보기 전에 고정한다.** 변경 기록: "v3: 트랙 F + 트랙 M + 트랙 E". v1의 mem 상한 방식과 v2의 cold 시작 방식은 예비 실험에서 실제 I/O 또는 배치 차이를 만들지 못해 중단했다(`results/w14_e2_pre_20261128_173824/`, `results/w14_e2_cold_20261128_175443/`).

배경:
- C1 담당(지현) 14주차 실험이 끝났다. Milvus는 원래대로 복구됐다(evict off, load된 컬렉션 없음, nq_seq 인덱스 mmap False). 컨테이너 memory.max 16GiB는 그대로 둔다.
- 지현 님 결과는 재현·보조 근거로만 쓴다. 조건(질의 집합, 시간 기반 측정, C3 m7 등)이 다르면 수치를 직접 비교하지 않는다.
- BC1 규칙, 판정 기준, 기존 modules는 바꾸지 않는다.

## v3.0 공통
- 조건(1장과 같음):
  - A0 Top-10
  - A1 ANN Top-20 (k* = 10)
  - A2 Top-10 + 무작위 ±1 이웃 b* = 12 (seed 0)
  - A3 BC1
  - A4 all
  - A5 질의별 k_q만큼 ANN 확대
  - A6 질의별 k_q개 무작위 ±1 이웃 (seed 0 하나로 고정)
  - 질의별 chunk ID 집합은 `results/w14_e2_prep/sets_seed0.jsonl`을 쓴다(실험 1과 불일치 0으로 확인됨).
- 질의: 측정 2,000개(고정 순서), 예열 500개(겹치지 않음). 품질 판정은 실험 1의 7,000개 결과를 그대로 쓰고, 2,000개 부분집합은 보고만 한다(3장).
- 스케줄러: m7_junlim m3, 동시 요청(clients) N = 16, 고정 작업량 2,000개.
- **"차이 있음" 판정:** 같은 블록 안의 차이 d_b가 5개 블록 모두 같은 부호이고, |median(d_b)| > A/A 범위일 때만 "차이 있음"으로 본다.
  - A/A 범위 = 블록별 |AA1 − AA2|의 최댓값. 예비 실험이 있는 트랙은 예비 A/A 범위와 비교해 큰 값을 쓴다. 지표마다 따로 정한다.
  - 상호작용(차이의 차이)은 A/A 범위의 2배를 쓴다.
  - 보고 항목: 절대값, 상대 개선율 = median(d_b) / median(기준), 반복별 값.
- **run 무효 기준:**
  - 오류율 > 1%
  - check_busy 위반(조용함이 아님. 블록 시작 전에 확인)
  - 측정 중 다른 사용자 활동 감지(다른 계정의 CPU 10% 이상 프로세스, 내 것이 아닌 Milvus 데이터 요청)
  - 측정 중 Milvus 재시작 감지. 단, 우리가 evict 변경으로 일으킨 재시작은 측정 구간 밖이므로 제외한다.
  - 무효 run은 블록이 끝난 뒤 한 번 다시 잰다.
- 핵심 비교:
  - ① 무작위 A1 vs 문서순 BC1 (전체 효과)
  - ② 문서순 A1 vs 문서순 BC1 (C1 이후 C2의 몫)
  - ③ 문서순 A2 vs 문서순 BC1 (같은 품질에서 BC1 규칙의 가치)
  - ④ 문서순 BC1 vs 문서순 A4
- 목표(①에서): 물리 I/O −30% 이상, QPS +10% 이상, p95 −10~15%. 트랙마다 따로 달성 여부를 보고한다.
- **트랙 F 결과를 Milvus의 물리 I/O나 처리량 개선으로 해석하지 않는다.**
- 원인은 미리 단정하지 않고 단계별 데이터로 분석한다(7.4의 후보).

## v3.1 트랙 F: 파일 경로, 실제 디스크
- 저장:
  - 지현 님 파일 저장소 `/workspace/jihyeon/c1_w13/store/{doc,rand}.bin` (각 397,406,208B), 오프셋 `doc_off.npy` / `rand_off.npy`, 길이 `len.npy`. 읽기 전용이다.
  - `/workspace`는 loop1에 있고, loop1은 dio=1(호스트 page cache를 거치지 않음)이며 그 아래는 sda다.
- 읽기: `modules/c1_jihyeon` backend=file, `file_direct=true`(O_DIRECT), `fetch_mode=batch`(붙은 4KB 블록을 preadv 한 번으로), `file_threads=16`.
- 조건: 2개 배치 × A0~A6 = 14개 + A/A(문서순 A3를 블록당 2번) = 블록당 15 run × 5블록. 순서는 `random.Random(20261128 + b)`로 섞는다(6.2와 같음).
- run 절차: 예열 500개 → 측정 2,000개(N = 16). O_DIRECT라 page cache 예열 효과는 없고, 예열은 스레드·파일 핸들 준비용이다.
- 지표(질의당):
  - 장치 읽기 바이트·횟수: `/proc/diskstats` loop1, 대조로 sda. 측정 구간 증가량 ÷ 2,000
  - 앱 요청 수: FetchStats.n_requests = preadv 호출 수
  - 앱 읽기 바이트: FetchStats.device_bytes = 블록 × 4096
  - 반환 바이트, QPS, fetch p50/p95/p99
- 본 실험 전 검증(짧게):
  - (a) O_DIRECT 적용: `/proc/self/fdinfo`의 flags에 O_DIRECT(0o40000)가 있는지, 버퍼(mmap, 페이지 정렬)·오프셋·길이가 4096의 배수인지
  - (b) 병합 방식과 요청 크기 분포: 질의별 extent 크기를 오프라인으로 계산
  - (c) 장치 읽기 / 앱 요청 비율. 지난주 a1io는 1.000이었다
  - (d) 다른 작업 없음: check_busy, 다른 사용자 프로세스, 측정 전 5초 동안 loop1 읽기
- 사다리(기여 분석용, 동일 품질 비교 아님): ① 무작위 A1 → ② 무작위 A5 → ③ 문서순 A5 → ④ 문서순 A6 → ⑤ 문서순 BC1.
  - 상호작용: E_BC1 − E_A5, E_A6 − E_A5 (E_x = I(무작위, x) − I(문서순, x))
  - 실험 1 예측 블록(21.9 / 20.2 / 15.0 / 9.4 / 9.3)과 실측을 나란히 둔다.

## v3.2 ConStore 확인
- 지현 님 결과·문서·저장소(`/workspace/jihyeon/` 아래, `vector-db` git)에서 로그 기반 배치 비교가 있는지 확인한다.
- 있으면: 측정 조건과, 로그 질의와 w14_indep의 독립성을 정리한다. NQ 100만 chunk용 배치 파일이 있으면 트랙 F 방식으로 로그+A1, 로그+BC1을 5회 잰다.
- 없으면: 부족한 조건과 그것을 만드는 데 필요한 것만 정리하고, 직접 만들지는 않는다.

## v3.3 트랙 M: Milvus evict, Fetch-only
- 시작 조건: check_busy가 조용함일 때만 시작한다. 아니면 멈추고 보고한다.
- 캐시 예산 통제:
  - 두 본문 컬렉션(`w13c1_doc`, `w13c1_rand`)을 **항상 함께 load**한다. nq_seq는 load하지 않는다(Fetch-only).
  - evict 비율 = (실제 기본 메모리 + 본문 예산) ÷ 17.18GB.
    - 실제 기본 메모리: evict off 상태에서 두 컬렉션을 load한 직후(질의 전)의 `internal_cache_loaded_bytes` 합(memory)
    - 본문 예산: 지현 님 마지막 단계 "본문 10%" (c1m10b: HIGH 0.0090 / LOW 0.0088 = 작은 필드 117MB + 본문 10%) = 본문 필드 크기 × 10%
    - 본문 필드 크기: v2 cold 예비에서 잰 fetch 구간 로드량 401.9MB (컬렉션 하나의 본문 전체)
    - HIGH = 비율(소수 넷째 자리 반올림), LOW = HIGH − 0.0002 (지현 님과 같은 간격). 첫 예산 동안 이 값을 고정한다.
  - 두 번째 예산: 본문 **5%** (지현 님이 시험한 5% 단계와 같은 비율). 같은 식으로 계산한다.
  - evict를 바꾸면 Milvus가 재시작된다. 재시작 뒤 두 컬렉션을 다시 load하고, status와 `internal_cache_high_watermark_bytes{memory}` > 0을 확인한 뒤 잰다.
  - 스위치 대기 시간(30분, restart와 공유) 때문에 예산 변경과 evict off는 직전 변경 30분 뒤에만 할 수 있다.
- run마다 기록: HIGH/LOW, 기본 메모리, status(memory.current/anon/file), loaded·evicted 바이트(구간 증가량, 500개마다), miss·hit, loop1·sda 읽기, Milvus CPU.
- run 절차: (두 컬렉션 load 상태 유지) 예열 500개 → 측정 2,000개 연속 처리(중간에 캐시를 비우지 않음, 500개마다 기록).
- 예비 실험: 문서순 BC1 3회.
  - **통과 기준:**
    - (i) 예열 뒤 측정 구간의 500개 구간 4개 모두에서 loaded 증가량 > 0이고 evicted 증가량 > 0(지속적인 로드)
    - (ii) p95·p99·QPS의 A/A 범위를 기록함
  - **느린 질의 기준(ms):** 예비 3회의 질의별 fetch 지연 분포에서 정한다. 규칙은 미리 고정한다: 예비 3회를 합친 분포에서 p50의 5배와 50ms 중 큰 값을 10ms 단위로 반올림한다. 정한 값은 본 실험 전에 이 문서에 적는다.
  - 통과하면 본 실험으로 이어가고, 통과하지 못하면 멈추고 원인을 보고한다.
- 본 실험 조건(11개): {문서순, 무작위} × {A1, A3, A5, A6} + 문서순 {A0, A2, A4}, A/A는 문서순 A3를 블록당 2번 = 블록당 12 run × 5블록. 순서는 `random.Random(20261128 + b)`로 섞는다.
- 주 지표: fetch p95/p99. 보조: QPS, 질의당 loaded 바이트, loop1 읽기(**둘 다 물리 SSD I/O로 해석하지 않음**). 목표 달성 여부도 보고한다.
- CDF와 분해: 질의별 지연을 저장한다. p95가 좋아지면 다음 둘을 나눈다.
  - 느린 질의 비율(기준 초과 비율)의 변화
  - 느린 질의 자체의 지연(기준 초과 질의의 중앙값) 변화
- 두 번째 예산(5%) 재검증: 무작위 A1, 문서순 A1, 문서순 BC1, 문서순 A2를 3회(순서 교차). 판정은 3회 모두 같은 부호이고 첫 예산의 A/A 범위보다 클 때로 한다(보고용).
- 다른 사용자가 감지되면 그 run은 무효로 하고 중단한다.
- 정리(trap EXIT): 컬렉션 모두 release → evict off(대기 시간이면 끝날 때까지 1분 간격으로 다시 시도) → status·evict show로 확인.

## v3.4 트랙 E: E2E (후속, 이번에는 읽기 전용 가능성 확인만)
- nq_seq 인덱스 mmap 상태에서 evict 환경의 검색 속도를 판단할 근거를 정리한다: 인덱스 크기, 16GiB 대비 여유, 현재 설정, 지현 님이 관찰한 1초 지연의 원인.
- 설정은 바꾸지 않는다(소유자 junlim 동의 필요). 필요한 변경과 되돌리는 방법만 적는다.
- 진행한다면 조건: 무작위 A1, 문서순 A1, 문서순 BC1, 무작위 BC1, 3~5회.

### v3.3 예비 실험 결과로 고정한 값 (2026-11-28T21:55:11+09:00 자동 기록, 본 실험 전)
- 예산 1(본문 10%): HIGH 0.0057 / LOW 0.0055, 기본 메모리 53.9MB
- 예비 문서순 BC1 3회: 지속 로드(500개 구간 4개 모두 loaded·evicted 증가) = True
- A/A 범위(예비 3회 최대−최소): p95 90.11ms, p99 36.04ms, QPS 64.2
- **느린 질의 기준 = 50 ms** (예비 3회 합친 fetch p50 9.06ms × 5와 50ms 중 큰 값, 10ms 단위 반올림)
- 통과 여부: True

---

# v4 (2026-11-29 KST): 사후 추가 검증·진단 (결과를 본 뒤 추가)
**이 절의 모든 작업은 트랙 F·M 본 실험 결과를 본 뒤에 추가한 사후 검증·진단이다.**
- 기존 판정(트랙 F `VERDICT_F.md`, 트랙 M `VERDICT_M_b10.md`, `verdict_M_b05.json`)은 바꾸지 않는다.
- 추가 결과는 "원래 판정"과 "사후 추가 포함 참고 판정"으로 나눠 보고한다.
- BC1 규칙, k* = 10, b* = 12, 측정 질의 2,000개, 판정 규칙(같은 부호 + A/A 범위 초과)은 그대로 둔다.
- 기존 modules는 수정하지 않는다.
- Milvus 단계는 check_busy가 조용함일 때만 한다. 끝나거나 실패하면 evict off, 내가 켠 mmap 원복, 컬렉션 모두 release를 한다.

## v4.1 트랙 F A/A 보강 (Milvus 불필요)
- 블록 2 AA1(QPS 2,126)이 낮았던 이유를 로그와 기록으로 관찰한다. 원인은 단정하지 않는다.
- 추가 블록 6~8:
  - 조건: 무작위 A1, 문서순 A1, 문서순 A2, 문서순 A4, 문서순 BC1, A/A(문서순 BC1 한 번 더) = 블록당 6 run
  - 순서: `random.Random(20261128 + b)`, b = 6~8
- 참고 판정: 8블록에 같은 규칙을 적용한다. A/A 범위는 8블록의 |AA1 − AA2| 최댓값이다.

## v4.2 E2E: jaeeun/nq1m_sel 검색 (nq_seq는 건드리지 않음)
- 사전 확인: nq1m_sel의 존재, 인덱스(HNSW M, efConstruction, metric)가 nq_seq와 같은지, mmap 설정. 맞지 않으면 건너뛴다.
- nq1m_sel 인덱스·벡터 필드 mmap 켜기(내 컬렉션) → 끝나면 원래 값으로 되돌린다.
- 검색 정합성: 측정 질의 2,000개의 Top-10·Top-20을 실험 1(nq_seq Top-40에서 자른 결과)과 비교한다. 다르면 실제 반환 context ID로 품질을 다시 계산해 보고한다(판정은 실험 1 그대로, k*는 그대로).
- 구조: nq1m_sel 검색(output_fields = []) → C2 → w13c1_doc/rand 본문 조회. 세 컬렉션을 함께 load한다.
- 캐시:
  - evict 비율 = (세 컬렉션 load 직후의 실제 기본 메모리 + 본문 10%(40.2MB)) ÷ 17.18e9
  - HIGH = 반올림한 값, LOW = HIGH − 0.0002
- 예비 1회(문서순 BC1): search p50 > 100ms이거나 측정 구간 vector_index miss > 0이면 본 측정을 하지 않는다.
- 조건(5개): 무작위 A1, 문서순 A1, 문서순 A2, 문서순 BC1, 무작위 BC1. 블록당 A/A 포함 6 run × 5블록, 순서 `random.Random(20261128 + b)`.
- run 절차: 예열 500 → 측정 2,000. m3, clients 16.
- 지표: total p50/p95/p99, QPS, search/c2_select/fetch 시간, loaded·evicted, loop1, CDF, 실제 반환 ID 기준 품질.
- 핵심 비교: ①②③과 목표 달성 여부.

## v4.3 트랙 M 진단: clients 1 (탐색용, 판정 대상 아님)
- 설정: evict 본문 10%(트랙 M과 같은 HIGH 0.0057 / LOW 0.0055), doc + rand load.
- 조건: 무작위 A1, 문서순 A1, 문서순 BC1. clients 1, 예열 300 → 측정 1,000, 각 2회.
- 질의마다 직전·직후 메트릭(miss·loaded·evicted, cell 수)을 읽는다. 질의 지연에는 메트릭을 읽는 시간을 넣지 않는다.
- 분석: 느린 질의(> 50ms)와 cell 로드가 있었던 질의의 겹침, 질의당 로드된 cell 수 분포, "느린 질의 비율은 높고 느린 질의 자체는 빠른" 패턴이 나타나는지. 관찰만 한다.

## v4.4 트랙 M 핵심 조건 반복 추가
- 설정: evict 본문 10%(HIGH 0.0057 / LOW 0.0055), 트랙 M과 같은 절차(clients 16, 예열 500 → 측정 2,000).
- 조건: 무작위 A1, 문서순 A1, 문서순 A2, 문서순 BC1 + A/A = 블록당 5 run, 블록 6~8.
- 참고 판정: 원래 5블록 + 3블록 = 8블록(p95, p99, QPS, loaded/질의).
- 한계: 추가 블록은 Milvus를 재시작한 뒤 다시 load한 상태에서 잰다. 원래 블록과 캐시 이력이 다르다.

### v4.2 변경 기록 (2026-11-28 23:47 KST)
- **기본 메모리 정의:** "세 컬렉션 load 직후 loaded_bytes 합(모든 location)" → **"memory location의 loaded_bytes 합"**.
  - 이유: 첫 실행(23:43)에서 mmap 인덱스(vector_index, location=disk, 1,680MB)가 합에 들어가 비율이 0.1059가 됐다. 이 값이면 memory watermark가 1.82GB가 되어 본문이 내보내지지 않으므로 "본문 10% 예산"이 성립하지 않는다.
  - 처리: 측정 전에 발견해 중단했다(예비 run 없음, 측정값 없음).
  - 트랙 M은 인덱스를 load하지 않아서 두 정의의 값이 같다(53.9MB, 모두 memory).
- **재실행 조건:** 첫 실행이 evict 0.1059로 설정한 상태에서 기본 메모리를 다시 잰다. memory 위치의 작은 필드 load량은 evict 설정과 무관하다. 고친 비율로 evict를 다시 설정하는 것은 스위치 대기 시간(30분)이 지난 뒤다.

---

# v5 (2026-11-29 15:55 KST): MinIO page cache 제한 환경 재측정
변경 기록: "v5: MinIO page cache 제한 환경 재측정". **결과를 보기 전에 고정한다.** BC1 규칙, k* = 10, b* = 12, 측정 질의 2,000개, 판정 규칙은 그대로이고, 기존 modules는 수정하지 않는다.
- 배경:
  - 트랙 M·E2E에서 cell 미스는 MinIO(`mv-minio`) page cache에서 응답돼 디스크 읽기가 0이었다(읽기 전용 진단, 2026-11-29).
  - 관리자가 스위치에 minio 대상을 추가했다(`status|mem|iops|reclaim|reset`, mem 하한 = anon + 64MB).
  - 측정 전 MinIO 상태: anon 0.14GiB, file 1.98GiB.

## v5.0 공통
- 캐시 설정:
  - MinIO: 측정 직전 `status minio`의 anon으로 정한다. **예산 1 = mem (anon + 200MB) minio, 예산 2 = mem (anon + 100MB) minio.** 실제 값을 기록한다.
  - Milvus evict: 본문 10% 예산. 비율 = (이번 load 상태의 memory 위치 기본 메모리 + 40.2MB) ÷ 17.18e9, LOW = HIGH − 0.0002. Fetch-only와 E2E는 load하는 컬렉션이 달라서 각각 다시 계산한다.
- run 절차: `reclaim minio` → 예열 500개 → 측정 2,000개(clients 1은 1,000개). 중간에 캐시를 비우지 않는다.
- 측정 지표(500개 구간마다와 run 전체):
  - `/proc/diskstats` 모든 장치(sda·sda1·sda2·loop0~7·nvme* 등)의 읽기 바이트·횟수
  - Milvus loaded(= scalar_field miss 바이트)·evicted·miss 바이트
  - `internal_storage_op_count{get}`·`kv_size`
  - `status minio`·`status milvus`
  - QPS, fetch(E2E는 total) p50/p95/p99, 질의별 지연(CDF)
- **"디스크 읽기"** = 예비에서 읽기가 가장 많이 난 실제 장치(sda 계열)의 질의당 읽기 바이트·횟수. loop 장치는 따로 기록한다.
- 판정: 같은 블록 안의 차이가 반복 모두 같은 부호이고 |중앙값| > A/A 범위(블록별 |AA1 − AA2| 최댓값, 예비 A/A 범위와 비교해 큰 값)일 때만 "차이 있음". 절대값, 상대 개선율, 반복별 값을 보고한다.
- 핵심 비교:
  - ① 무작위 A1 → 문서순 BC1
  - ② 문서순 A1 → 문서순 BC1
  - ③ 문서순 A2 → 문서순 BC1
  - 배치 효과만: 무작위 BC1 → 문서순 BC1
- 목표(①): 물리 I/O(디스크 읽기 바이트) −30%, QPS +10%, p95 −10~15%. 트랙(Fetch-only / E2E)과 예산마다 따로 보고한다.
- 안전:
  - 시작 전과 각 단계 전에 check_busy가 조용함인지 확인한다.
  - run 중 10초마다 감시한다. 다음 중 하나라도 걸리면 그 run을 즉시 멈추고 무효로 기록한 뒤 전체를 멈추고 보고한다.
    - (a) Milvus 데이터 요청 증가량이 내가 보낸 요청보다 확실히 많음: 내 컬렉션 요청 > 1.2 × 내 요청 + 50, 또는 내 것이 아닌 컬렉션 요청 > 0
    - (b) 다른 사용자의 python 프로세스(CPU 10% 이상)
    - (c) healthz 실패
    - (d) Milvus 재시작
- 정리(trap EXIT): reset minio → 컬렉션 모두 release → nq1m_sel mmap 원복 → evict off(대기 시간이면 재시도) → reset milvus → status milvus·status minio 확인.
- run 무효: 오류율 > 1%, 감시 위반, 완료 질의 수 불일치.

## v5.1 예비 (예산 1, Fetch-only, w13c1_doc + rand load)
- run: 문서순 BC1 clients 16 × 2, 무작위 A1 clients 16 × 1
- **통과 기준:**
  - (i) 예열 이후 측정 구간의 500개 구간 4개 모두에서 실제 장치(sda 계열) 읽기 바이트 > 0
  - (ii) 측정 구간 전체의 실제 장치 읽기 바이트 ≥ Milvus loaded 바이트의 30%
  - 세 run 모두 만족해야 한다
- 통과하지 못하면 본 측정을 하지 않고 원인을 보고한다. A/A 범위는 문서순 BC1 2회의 차이로 기록한다.

## v5.2 Fetch-only (예산 1)
- 조건 5개: 무작위 A1, 문서순 A1, 문서순 A2, 문서순 BC1, 무작위 BC1
- clients 16: 블록당 6 run(A/A 포함) × 5블록, 순서 `random.Random(20261128 + b)`
- clients 4: 조건당 3회(블록 3개, 같은 방식으로 섞고 A/A 없음)
- clients 1: 조건당 3회(측정 1,000개)
- clients 4·1은 A/A가 없으므로 판정 대상이 아니다. "반복 모두 같은 부호"와 "clients 16의 A/A 범위"를 참고로 함께 적는다.
- 동시 요청 수(1 / 4 / 16)에 따라 문서순과 무작위의 디스크 읽기 차이가 어떻게 변하는지 따로 정리한다.

## v5.3 Fetch-only (예산 2)
- mem (anon + 100MB) minio. 무작위 A1, 문서순 A1, 문서순 BC1을 clients 16으로 3회(순서 교차). 예산 1과 같은 경향인지 본다(보고용).

## v5.4 E2E (예산 1)
- jaeeun/nq1m_sel 인덱스·vec 필드 mmap을 켜고(끝나면 원복: 인덱스 속성 삭제, vec 필드 False) 검색한다. 본문은 w13c1_doc/rand. 세 컬렉션을 함께 load한다.
- 예비 1회(문서순 BC1): search p50 > 100ms이면 본 측정을 하지 않는다.
- 조건 5개, clients 16, 블록당 6 run × 5블록.
- 지표: total p50/p95/p99, QPS, search·c2_select·fetch, 질의당 디스크 읽기, 실제 반환 ID 기준 품질(블록 1).

### v5 변경 기록 (2026-11-29 16:28 KST)
- **v5 1차 시도 중단:** MinIO 예산을 측정 직전 anon(164MB) 기준으로 잡았다(mem 364M). 그런데 부하 중 anon이 343MB로 늘어 page cache 예산이 0MB가 됐다. 그 결과 loop1을 약 200MB/s로 반복해서 읽었고, 25분 동안 110건만 처리됐다(예비 첫 run의 예열 단계에서 정지). 측정값이 나오기 전의 중단이라 판정 기준은 바꾸지 않는다.
  - 1차 시도 로그: `results/w14_e2_minio_20261129_155606/` (백업 `w14_e2_minio_20261129_155606_attempt1.tgz`)
  - 중단 처리: 드라이버를 강제 종료(evict 설정 유지를 위해) → reset minio → 컬렉션 release → loop1 읽기 정지 확인(0MB/5s)
- **MinIO 예산 재정의 (보정 run으로 정함):**
  - 보정: evict는 지금 설정(HIGH 0.0057 / LOW 0.0055) 그대로, MinIO는 제한 없음(reset). 문서순 BC1, clients 16, 예열 500 + 측정 2,000을 1회 돌리며 10초마다 `status minio`의 anon·file을 기록한다.
  - "부하 중 anon" = 측정 구간 anon의 최댓값. **기준값 = 최댓값 + 30MB.**
  - **예산 1 = 기준값 + 200MB, 예산 2 = 기준값 + 100MB** (캐시 예산 = working set 약 402MB의 50%·25%).
- **예비 통과 기준 (모두 만족, 기존 (i)(ii)를 (a)로 묶고 (b)(c) 추가):**
  - (a) 예열 이후 500개 구간 4개 모두에서 디스크(실제 장치) 읽기가 있고, 측정 구간 디스크 읽기 바이트 ≥ Milvus loaded 바이트의 30%
  - (b) 측정 중 10초 표본 모두에서 MinIO file > 0이고 anon ≤ memory.high의 95%(넘으면 throttle 상태로 보고 실패)
  - (c) QPS ≥ 보정 run QPS의 30%
- **예산 2:** 바꾼 뒤 첫 반복의 run마다 (b)(c)를 다시 확인한다. 하나라도 만족하지 못하면 예산 2의 나머지는 건너뛰고 기록만 남긴다.
- **진행 정지 감지 (안전, 추가):** run 중 60초 동안 완료 질의가 늘지 않으면 감시 위반으로 보고 그 run을 즉시 멈추고 무효로 한다.
- 나머지 조건·지표·판정·감시·원복 규칙은 v5 그대로다.

### v5 3차 변경 기록 (2026-11-29 16:57 KST, 측정 전)
- **v5 3차: MinIO 예산 기준을 본문 402MB(Milvus cell)에서 MinIO working set 약 200MB로 바꾼다.**
  - 2차 실패 원인: 예산(약 226MB)이 MinIO working set보다 커서 미스가 생기지 않았다.
  - 근거: `results/w14_e2_layer_20261129_164208` 확인 B. MinIO page cache를 비우자 cell 402MB를 올리는 동안 sda를 196MB 읽었고, MinIO page cache가 0에서 205MB로 다시 찼다.
- 판정 기준은 그대로다.
- **예산 1 = 부하 중 MinIO anon 최댓값 + 100MB(약 50%), 예산 2 = + 64MB(약 30%, 스위치 하한).** anon 최댓값은 2차 보정 run 값 399MB를 쓴다(예산 1 = 499MB, 예산 2 = 463MB). 예비에서 측정 중 anon을 다시 확인한다.
- evict: HIGH 0.0057 / LOW 0.0055를 그대로 설정한다(트랙 M 예산 1과 같은 값, 재계산하지 않음). E2E는 v5.4대로 세 컬렉션 기준으로 다시 계산한다.
- **예비 통과 기준 (모두):**
  - (a) 예열 이후 500개 구간 4개 모두에서 디스크(sda) 읽기가 있고, 측정 구간 디스크 읽기 바이트 ≥ Milvus loaded 바이트의 **20%**
  - (b) MinIO file > 0이고 anon < memory.high의 95%
  - (c) QPS ≥ 2차 보정 run QPS(836)의 30%
  - (d) 60초 이상 진행이 멈추지 않음
- 예산 2로 바꿀 때 첫 반복에서 (a)~(d)를 다시 확인한다. 실패하면 나머지를 건너뛰고 기록한다.
- 나머지 조건(Fetch-only 예산 1: clients 16 × 5 + A/A, clients 4 × 3, clients 1 × 3 / 예산 2: 3조건 × 3 / E2E 5조건 × 5 + A/A, search p50 > 100ms이면 중단), 지표, 감시, 원복은 v5 그대로다. 다른 팀원과의 시간 조율은 하지 않는다(사용자 지시).

### v5 3차 변경 기록 2 (2026-11-29 17:12 KST, 본 측정 데이터를 보기 전)
- **예비 판정 (a)는 구간 기록 방식 문제로 실패했다.** run이 약 2.5초인데 ssh 상태 조회에 1초 이상 걸려 구간 표본이 어긋났다. 같은 구간에서 디스크와 loaded가 함께 0이고 다음 구간에 몰려 있었다.
- run 전체 디스크 / loaded = 44~63%이고 (b)(c)는 통과했으므로, 디스크 읽기 발생은 확인된 것으로 본다. 본 측정 데이터를 보기 전의 변경이다.
- evict(HIGH 0.0057 / LOW 0.0055)는 그대로 유지한다. 원복 대기 중이던 드라이버를 강제 종료해 evict off를 막았다. MinIO는 reset 상태에서 다시 예산 1로 건다.
- **기록 방식 수정 (본 측정부터):**
  - `/proc/diskstats`와 Milvus metrics(로컬 읽기)는 500개 단위로 계속 기록한다(ssh 안 씀).
  - status milvus·minio(ssh)는 run 시작 전과 끝난 뒤에만 기록한다. 10초 감시의 MinIO ssh 조회는 뺀다(요청 수·프로세스·healthz·재시작·진행 정지 감시는 유지).
  - **(a) 판정 (run마다):** run 전체 디스크 / loaded ≥ 20% AND 로컬 500개 구간 중 디스크 읽기 0인 구간이 없을 것. 실패한 run은 무효로 기록한다(블록 끝에 한 번 다시 잼).
  - 예산 2의 (b)는 run 시작·끝 status minio로 확인한다.
- 나머지 본 측정 계획(Fetch-only 예산 1·2, E2E, 조건·판정·원복)은 그대로다.
