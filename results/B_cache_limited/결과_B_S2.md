# C3 B 실험 결과 (analyze_c3b.py) — /workspace/junlim/c3b_runs/main_1129_0042/

- 설정 evict 0.0090 0.0088, 본문 조합 T = scalar_field/memory, K = 12 (예비 pilot_r0_c1, 예측 미스 비율 0.9322033898305084), s0(동시 수별 교체 끔 검색 p50) = {1: 8.454286493360996, 4: 6.123389583081007, 8: 7.708357647061348}
- V7 인덱스 mmap=True (시작/끝): [True, True]
- main_r1_c1: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 5.9 | 측정 구간 T miss 2001.3MB | 검색 p50 9.592627640813589 | 전체 miss 3561.1MB, 예측 3544.2MB (전이 True) | 질의별 합 3561.1MB (라벨 True)
- main_r1_c4: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 98.5 | 측정 구간 T miss 6528.3MB | 검색 p50 7.332496345043182 | 전체 miss 11591.7MB, 예측 51040.5MB (전이 False)
- main_r1_c8: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 162.5 | 측정 구간 T miss 6612.6MB | 검색 p50 7.595681585371494 | 전체 miss 11661.6MB, 예측 75354.9MB (전이 False)
- main_r2_c4: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 101.6 | 측정 구간 T miss 6636.4MB | 검색 p50 7.026245817542076 | 전체 miss 11672.2MB, 예측 51673.8MB (전이 False)
- main_r2_c8: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 165.35 | 측정 구간 T miss 6616.4MB | 검색 p50 7.647239603102207 | 전체 miss 11770.3MB, 예측 75610.7MB (전이 False)
- main_r2_c1: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 5.9 | 측정 구간 T miss 2040.9MB | 검색 p50 9.036176837980747 | 전체 miss 3647.6MB, 예측 3514.8MB (전이 True) | 질의별 합 3647.6MB (라벨 True)
- main_r3_c8: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 154.65 | 측정 구간 T miss 6585.5MB | 검색 p50 7.9795727506279945 | 전체 miss 11731.6MB, 예측 70841.8MB (전이 False)
- main_r3_c1: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 5.85 | 측정 구간 T miss 2033.1MB | 검색 p50 9.315399453043938 | 전체 miss 3554.1MB, 예측 3590.3MB (전이 True) | 질의별 합 3554.1MB (라벨 True)
- main_r3_c4: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 152.85 | 측정 구간 T miss 6652.8MB | 검색 p50 5.828825756907463 | 전체 miss 11767.2MB, 예측 68648.2MB (전이 False)
- Fetch 시작 근사 오차 (t_done − t_acq − 단계 합): p50 0.05ms, p99 0.13ms
- 동시 1 측정 구간 질의 수: main_r1_c1 118, main_r2_c1 118, main_r3_c1 117

## 판정

- ① 섞임: 측정 미스 비율 [0.949, 0.932, 0.949] → **불충족**  (90% 초과 있음 → 규칙상 S2 실행 조건)
  - main_r1_c1: 표본 부족 (n=118, 미스 112, 적중 6)
  - main_r2_c1: 표본 부족 (n=118, 미스 110, 적중 8)
  - main_r3_c1: 표본 부족 (n=117, 미스 111, 적중 6)
- ② 예측(Fetch 직전, LRU K=12): **판정 불가**
  - ② 충족이 아니라 ③은 판정하지 않음
  - 백분위: np.percentile 기본(linear 보간), m은 정수
- ③ 방해: **판정 불가**
  - (기록) main_r1_c4: QPS 98.5, 유효 True
  - (기록) main_r2_c4: QPS 101.6, 유효 True
  - (기록) main_r3_c4: QPS 152.85, 유효 True

## 결정 (이 설정): 이 설정에서 불충족 항목 있음 → 실행한 모든 설정이 이렇다면 버림 (S2 조건이면 S2 결과까지 본 뒤 결정)
