# 05 Milvus 경로 실제 디스크 측정: MinIO page cache 제한 (v5 3차, w14_e2_minio3m) + 원인 확인 (w14_e2_layer)

- 원본: `backup/w14_e2_minio3m_20261129_171226.tgz` (sha256 `a55c8961d9eda778…`), `backup/w14_e2_layer_20261129_164208.tgz` (sha256 `73fcb85939bd2bf3…`).
  v5 3차 예비 실행 `results/w14_e2_minio3_20261129_165642/`은 백업 tgz가 없어 `pipeline-core/results/`에서 복사해 `results.tgz`에 넣었다.
- 계획: `results/w14_e2_minio3m_20261129_171226/PLAN_w14_e2.md`의 v5절과 변경 기록 3건(16:28, 16:57, 17:12 KST). 모두 본 측정 데이터를 보기 전에 기록했다.
- 이 실행에는 Markdown 보고서가 없다. 아래 수치는 `results.tgz` 안 `verdict_v5.json`의 값을 옮긴 것이다(%는 `rel` 값을 백분율로 적음).
- `results.tgz`: `verdict_v5.json`, `report_minio.json`, `runs_summary_{F16,F16b2,F4,F1,E16,Epre}.csv`, `ref_F16_no_segment_rule.csv`, run별 `run.json`, `report_layer.json`, v5 3차 예비 결과, 스크립트(`w14_e2_minio.py`, `w14_e2_layer.py`, `run_w14_e2_minio.sh`).

## 원인 확인 (w14_e2_layer, evict off, 본 측정 아님)
- 트랙 M·E2E에서는 Milvus cell 미스가 MinIO(`mv-minio`) page cache에서 응답돼 디스크 읽기가 0이었다.
- MinIO page cache를 비운 뒤 cell 402MB를 올리는 동안 sda 읽기는 196MB였다. MinIO page cache는 0에서 205MB로 다시 찼다(PLAN v5 3차 변경 기록). 그래서 MinIO 예산을 working set 약 200MB 기준으로 정했다. 예산 1 = 부하 중 anon 최댓값 399MB + 100MB = 499MB.

## Fetch-only, 예산 1, clients 16, 블록 5개 (디스크 = sda 읽기/질의)
- **원래 판정(`F16_original`)은 판정 불가다.** 17:12 변경 기록의 run 유효 조건 "500개 구간 중 디스크 읽기 0인 구간이 없을 것"에 20개 run이 걸려 빈 값이 됐다. 다시 잰 run도 마찬가지였다. 점추정은 ① 디스크 −37.9%, QPS +16.9%, p95 +11.9%다.
- **참고 판정(`F16_ref`, 구간 조건을 뺀 결과. run 전체 디스크/loaded ≥ 20%는 유지):**

| 비교 | 디스크 바이트/질의 | QPS | fetch p95 | fetch p99 |
|---|---|---|---|---|
| ① 무작위 A1 → 문서순 BC1 | **−29.9% 차이 있음** | +14.4% 불일치 | +6.7% 차이 없음(A/A 범위 안) | −33.8% 차이 있음 |
| ② 문서순 A1 → 문서순 BC1 (C2의 몫) | +4.8% 불일치 | −6.1% 불일치 | +8.3% 차이 없음 | −18.7% 차이 없음 |
| ③ 문서순 A2 → 문서순 BC1 | +13.0% 불일치 | −1.4% 불일치 | −5.5% 불일치 | +6.5% 차이 없음 |

- 이 결과에서 ①의 이득은 배치(C1)에서 오고, **C1 이후 C2의 몫(②)은 보이지 않는다.** 파일 경로(02)의 −43.9%와 다르다. Milvus는 cell(약 4MB, 약 1만 행) 단위로 올리고 MinIO는 그 아래에서 객체 단위로 읽는다. 그래서 같은 문서 ±1 이웃을 읽느냐 ANN 확대를 읽느냐가 읽는 cell 수를 거의 바꾸지 않는다(04의 clients 1 진단과 같은 방향).
- 예산 2(+64MB)는 첫 반복에서 통과 조건 (a)를 만족하지 못해 나머지를 건너뛰었다(`report_minio.json` `budget2_check`).
- clients 4·1(`runs_summary_F4.csv`, `F1.csv`)은 A/A가 없어서 판정 대상이 아니다.

## E2E, 예산 1, clients 16, 블록 5개 (`E16`)
- ① total p99 −24.4% 차이 있음. 디스크 −12.3% 차이 없음(A/A 범위 안). QPS −1.4% 불일치. fetch p95 +73.7%(차이 있음, 나빠짐). total p95 +5.5% 불일치.
- ② total p99 −13.5% 차이 있음. 디스크 +10.2% 차이 없음.
- 실제 반환 ID 기준 품질(블록 1)은 04와 같다(A1 55.35%, BC1 56.05%, A2 56.15%).
