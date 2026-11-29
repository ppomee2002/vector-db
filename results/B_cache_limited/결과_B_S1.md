# C3 B 실험 결과 (analyze_c3b.py) — /workspace/junlim/c3b_runs/main_1128_1807/

- 설정 evict 0.0057 0.0055, 본문 조합 T = scalar_field/memory, K = 1 (예비 pilot_r0_c1, 예측 미스 비율 0.9903846153846154), s0(동시 수별 교체 끔 검색 p50) = {1: 8.454286493360996, 4: 6.123389583081007, 8: 7.708357647061348}
- V7 인덱스 mmap=True (시작/끝): [True, True]
- main_r1_c1: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 5.1 | 측정 구간 T miss 2366.3MB | 검색 p50 10.002268943935633 | 전체 miss 4274.2MB, 예측 3602.9MB (전이 True) | 질의별 합 4274.2MB (라벨 True)
- main_r1_c4: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 90.65 | 측정 구간 T miss 7504.6MB | 검색 p50 7.013452239334583 | 전체 miss 13223.2MB, 예측 52869.2MB (전이 False)
- main_r1_c8: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 129.25 | 측정 구간 T miss 7608.9MB | 검색 p50 8.01022443920374 | 전체 miss 13439.6MB, 예측 69021.5MB (전이 False)
- main_r2_c4: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 154.2 | 측정 구간 T miss 7931.6MB | 검색 p50 5.6519415229558945 | 전체 miss 13618.2MB, 예측 82669.7MB (전이 False)
- main_r2_c8: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 130.7 | 측정 구간 T miss 7630.4MB | 검색 p50 7.847030647099018 | 전체 miss 13363.2MB, 예측 68774.0MB (전이 False)
- main_r2_c1: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 5.1 | 측정 구간 T miss 2374.8MB | 검색 p50 9.753543883562088 | 전체 miss 4258.5MB, 예측 3581.9MB (전이 True) | 질의별 합 4258.5MB (라벨 True)
- main_r3_c8: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 128.1 | 측정 구간 T miss 7485.4MB | 검색 p50 7.930950727313757 | 전체 miss 13206.2MB, 예측 69122.1MB (전이 False)
- main_r3_c1: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 4.9 | 측정 구간 T miss 2405.6MB | 검색 p50 9.833610150963068 | 전체 miss 4223.5MB, 예측 3548.4MB (전이 True) | 질의별 합 4223.5MB (라벨 True)
- main_r3_c4: 유효 True {'V1': True, 'V2': True, 'V3': True, 'V4': True, 'V5': True, 'V6': True, 'V7': True, 'ids': True} | QPS 99.1 | 측정 구간 T miss 7618.3MB | 검색 p50 6.319158710539341 | 전체 miss 13277.8MB, 예측 54752.4MB (전이 False)
- Fetch 시작 근사 오차 (t_done − t_acq − 단계 합): p50 0.05ms, p99 0.13ms
- 동시 1 측정 구간 질의 수: main_r1_c1 102, main_r2_c1 102, main_r3_c1 98

## 판정

- ① 섞임: 측정 미스 비율 [0.922, 0.941, 0.98] → **불충족**  (90% 초과 있음 → 규칙상 S2 실행 조건)
  - main_r1_c1: 표본 부족 (n=102, 미스 94, 적중 8)
  - main_r2_c1: 표본 부족 (n=102, 미스 96, 적중 6)
  - main_r3_c1: 표본 부족 (n=98, 미스 96, 적중 2)
- ② 예측(Fetch 직전, LRU K=1): **판정 불가**
  - ② 충족이 아니라 ③은 판정하지 않음
  - 백분위: np.percentile 기본(linear 보간), m은 정수
- ③ 방해: **판정 불가**
  - (기록) main_r1_c4: QPS 90.65, 유효 True
  - (기록) main_r2_c4: QPS 154.2, 유효 True
  - (기록) main_r3_c4: QPS 99.1, 유효 True

## 결정 (이 설정): 이 설정에서 불충족 항목 있음 → 실행한 모든 설정이 이렇다면 버림 (S2 조건이면 S2 결과까지 본 뒤 결정)
