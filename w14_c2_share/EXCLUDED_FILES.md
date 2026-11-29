# 공유본에서 뺀 파일

규칙: npy·npz·pkl, 로그(*.log), 5MB가 넘는 파일, 원시 측정 파일(질의·run 단위 `per_query.csv`, `samples.csv`, `contexts.jsonl`, `*_per_query.csv`, `hits.jsonl`, `per_query_quality.csv`)은 공유본에 넣지 않았다.
아래 "원본 위치"는 서버 기준이다. `backup/` = `/workspace/jaeeun/backup/`, `pipeline-core/` = `/workspace/jaeeun/pipeline-core/`. 공유 폴더 안 경로(`results/...`)는 pipeline-core 기준 경로와 같다.
run별 원시 파일은 개수가 많아서 폴더·파일 종류별로 묶어 적었다. 각 run의 요약값은 공유본 `results.tgz` 안의 `runs/*/run.json`과 `runs_summary*.csv`에 남아 있다.

## npy·npz·pkl (2개, 합계 85.09MB)

| 공유 폴더 | 파일 (공유본 기준 경로) | 크기 | 원본 위치 |
|---|---|---|---|
| 07_rule_compare | `results/w14_rule_20261129_143913/queries_hits.pkl` | 7.36MB | `pipeline-core/results/w14_rule_20261129_143913/queries_hits.pkl (백업 tgz에 없음)` |
| 07_rule_compare | `results/w14_rule_20261129_143913/texts_toks.pkl` | 77.73MB | `pipeline-core/results/w14_rule_20261129_143913/texts_toks.pkl (백업 tgz에 없음)` |

## 5MB 초과 (1개, 합계 6.01MB)

| 공유 폴더 | 파일 (공유본 기준 경로) | 크기 | 원본 위치 |
|---|---|---|---|
| 07_rule_compare | `results/w14_rule_20261129_143913/dev_neighbors.csv` | 6.01MB | `backup/w14_rule_20261129_143913.tgz : w14_rule_20261129_143913/dev_neighbors.csv` |

## 원시 측정(질의·run별) (432개, 합계 92.60MB)

| 공유 폴더 | 파일 (공유본 기준 경로) | 크기 | 원본 위치 |
|---|---|---|---|
| 01_e1_quality | `results/w14_e1_20261128_142248/hits.jsonl` | 6.02MB | `backup/w14_e1_20261128_145102_v2.tgz : results/w14_e1_20261128_142248/hits.jsonl` |
| 01_e1_quality | `results/w14_e1_20261128_142248/io_offline_per_query.csv` | 5.11MB | `backup/w14_e1_20261128_145102_v2.tgz : results/w14_e1_20261128_142248/io_offline_per_query.csv` |
| 01_e1_quality | `results/w14_e1_20261128_142248/per_query_quality.csv` | 12.89MB | `backup/w14_e1_20261128_145102_v2.tgz : results/w14_e1_20261128_142248/per_query_quality.csv` |
| 01_e1_quality | `results/w14_e1_20261128_142248/pkinv_io_offline_per_query.csv` | 5.11MB | `backup/w14_e1_20261128_145102_v2.tgz : results/w14_e1_20261128_142248/pkinv_io_offline_per_query.csv` |
| 03_e2_milvus_trackM | `results/w14_e2_M_20261128_215253/cdf_b10_per_query.csv` | 1.62MB | `backup/w14_e2_M_20261128_215253.tgz : w14_e2_M_20261128_215253/cdf_b10_per_query.csv` |
| 02_e2_file_trackF | `results/w14_e2_F_20261128_214354/runs/*/per_query.csv` (77개) | 5.56MB | `backup/w14_e2_F_20261128_214354.tgz` (같은 경로) |
| 03_e2_milvus_trackM | `results/w14_e2_M_20261128_215253/runs/*/per_query.csv` (75개) | 4.79MB | `backup/w14_e2_M_20261128_215253.tgz` (같은 경로) |
| 04_e2_post | `results/w14_e2_post_20261128_233916/F/runs/*/per_query.csv` (18개) | 1.30MB | `backup/w14_e2_post_20261128_233916.tgz` (같은 경로) |
| 04_e2_post | `results/w14_e2_post_20261128_233916/runs/*/per_query.csv` (52개) | 4.01MB | `backup/w14_e2_post_20261128_233916.tgz` (같은 경로) |
| 04_e2_post | `results/w14_e2_post_20261128_233916/runs/*/contexts.jsonl` (31개) | 18.42MB | `backup/w14_e2_post_20261128_233916.tgz` (같은 경로) |
| 05_e2_milvus_disk | `results/w14_e2_minio3_20261129_165642/runs/*/per_query.csv` (3개) | 0.21MB | `pipeline-core/results/w14_e2_minio3_20261129_165642/runs/ (백업 tgz 없음)` (같은 경로) |
| 05_e2_milvus_disk | `results/w14_e2_minio3m_20261129_171226/runs/*/contexts.jsonl` (31개) | 18.42MB | `backup/w14_e2_minio3m_20261129_171226.tgz` (같은 경로) |
| 05_e2_milvus_disk | `results/w14_e2_minio3m_20261129_171226/runs/*/per_query.csv` (119개) | 8.09MB | `backup/w14_e2_minio3m_20261129_171226.tgz` (같은 경로) |
| 06_failed_attempts | `results/w14_e2_cold_20261128_175443/runs/*/per_query.csv` (5개) | 0.26MB | `backup/w14_e2_cold_20261128_175443.tgz` (같은 경로) |
| 06_failed_attempts | `results/w14_e2_minio_20261129_162839/runs/*/per_query.csv` (4개) | 0.28MB | `backup/w14_e2_minio_20261129_162839.tgz` (같은 경로) |
| 06_failed_attempts | `results/w14_e2_pre_20261128_173824/runs/*/per_query.csv` (6개) | 0.51MB | `backup/w14_e2_pre_20261128_173824.tgz` (같은 경로) |
| 06_failed_attempts | `results/w14_e2_pre_20261128_173824/runs/*/samples.csv` (6개) | 1.8KB | `backup/w14_e2_pre_20261128_173824.tgz` (같은 경로) |

## 로그 (24개, 합계 0.21MB)

| 공유 폴더 | 파일 (공유본 기준 경로) | 크기 | 원본 위치 |
|---|---|---|---|
| 01_e1_quality | `results/w14_e1_20261128_142248/check_busy.log` | 0.7KB | `backup/w14_e1_20261128_145102_v2.tgz : results/w14_e1_20261128_142248/check_busy.log` |
| 01_e1_quality | `results/w14_e1_20261128_142248/sensitivity_run.log` | 0.2KB | `backup/w14_e1_20261128_145102_v2.tgz : results/w14_e1_20261128_142248/sensitivity_run.log` |
| 02_e2_file_trackF | `results/w14_e2_F_20261128_214354/check_busy.log` | 8.1KB | `backup/w14_e2_F_20261128_214354.tgz : w14_e2_F_20261128_214354/check_busy.log` |
| 02_e2_file_trackF | `results/w14_e2_F_20261128_214354/main.log` | 11.5KB | `backup/w14_e2_F_20261128_214354.tgz : w14_e2_F_20261128_214354/main.log` |
| 03_e2_milvus_trackM | `results/w14_e2_M_20261128_215253/check_busy.log` | 11.2KB | `backup/w14_e2_M_20261128_215253.tgz : w14_e2_M_20261128_215253/check_busy.log` |
| 03_e2_milvus_trackM | `results/w14_e2_M_20261128_215253/run.log` | 22.3KB | `backup/w14_e2_M_20261128_215253.tgz : w14_e2_M_20261128_215253/run.log` |
| 04_e2_post | `results/w14_e2_post_20261128_233916/F/check_busy.log` | 3.8KB | `backup/w14_e2_post_20261128_233916.tgz : w14_e2_post_20261128_233916/F/check_busy.log` |
| 04_e2_post | `results/w14_e2_post_20261128_233916/check_busy.log` | 20.2KB | `backup/w14_e2_post_20261128_233916.tgz : w14_e2_post_20261128_233916/check_busy.log` |
| 04_e2_post | `results/w14_e2_post_20261128_233916/run_milvus.log` | 17.5KB | `backup/w14_e2_post_20261128_233916.tgz : w14_e2_post_20261128_233916/run_milvus.log` |
| 04_e2_post | `results/w14_e2_post_20261128_233916/run_milvus_attempt1_base_all_locations.log` | 3.2KB | `backup/w14_e2_post_20261128_233916.tgz : w14_e2_post_20261128_233916/run_milvus_attempt1_base_all_locations.log` |
| 05_e2_milvus_disk | `results/w14_e2_layer_20261129_164208/check_busy.log` | 4.2KB | `backup/w14_e2_layer_20261129_164208.tgz : w14_e2_layer_20261129_164208/check_busy.log` |
| 05_e2_milvus_disk | `results/w14_e2_minio3_20261129_165642/check_busy.log` | 2.9KB | `pipeline-core/results/w14_e2_minio3_20261129_165642/check_busy.log (백업 tgz 없음, results/에서 복사)` |
| 05_e2_milvus_disk | `results/w14_e2_minio3_20261129_165642/run.log` | 3.9KB | `pipeline-core/results/w14_e2_minio3_20261129_165642/run.log (백업 tgz 없음, results/에서 복사)` |
| 05_e2_milvus_disk | `results/w14_e2_minio3m_20261129_171226/check_busy.log` | 31.2KB | `backup/w14_e2_minio3m_20261129_171226.tgz : w14_e2_minio3m_20261129_171226/check_busy.log` |
| 05_e2_milvus_disk | `results/w14_e2_minio3m_20261129_171226/run.log` | 43.5KB | `backup/w14_e2_minio3m_20261129_171226.tgz : w14_e2_minio3m_20261129_171226/run.log` |
| 06_failed_attempts | `results/w14_e2_cold_20261128_175443/check_busy.log` | 6.7KB | `backup/w14_e2_cold_20261128_175443.tgz : w14_e2_cold_20261128_175443/check_busy.log` |
| 06_failed_attempts | `results/w14_e2_cold_20261128_175443/run.log` | 2.3KB | `backup/w14_e2_cold_20261128_175443.tgz : w14_e2_cold_20261128_175443/run.log` |
| 06_failed_attempts | `results/w14_e2_minio_20261129_155606/check_busy.log` | 4.3KB | `backup/w14_e2_minio_20261129_155606_attempt1.tgz : w14_e2_minio_20261129_155606/check_busy.log` |
| 06_failed_attempts | `results/w14_e2_minio_20261129_155606/run.log` | 0.8KB | `backup/w14_e2_minio_20261129_155606_attempt1.tgz : w14_e2_minio_20261129_155606/run.log` |
| 06_failed_attempts | `results/w14_e2_minio_20261129_162839/check_busy.log` | 2.9KB | `backup/w14_e2_minio_20261129_162839.tgz : w14_e2_minio_20261129_162839/check_busy.log` |
| 06_failed_attempts | `results/w14_e2_minio_20261129_162839/run.log` | 3.1KB | `backup/w14_e2_minio_20261129_162839.tgz : w14_e2_minio_20261129_162839/run.log` |
| 06_failed_attempts | `results/w14_e2_pre_20261128_173824/check_busy.log` | 2.7KB | `backup/w14_e2_pre_20261128_173824.tgz : w14_e2_pre_20261128_173824/check_busy.log` |
| 06_failed_attempts | `results/w14_e2_pre_20261128_173824/run_A.log` | 1.8KB | `backup/w14_e2_pre_20261128_173824.tgz : w14_e2_pre_20261128_173824/run_A.log` |
| 06_failed_attempts | `results/w14_e2_pre_20261128_173824/run_A_attempt1.log` | 0.9KB | `backup/w14_e2_pre_20261128_173824.tgz : w14_e2_pre_20261128_173824/run_A_attempt1.log` |

## 중복(결과 폴더 사본과 같음) (2개, 합계 23.3KB)

| 공유 폴더 | 파일 (공유본 기준 경로) | 크기 | 원본 위치 |
|---|---|---|---|
| 01_e1_quality | `PLAN_w14_e1.md` | 10.1KB | `backup/w14_e1_20261128_145102_v2.tgz : PLAN_w14_e1.md` |
| 01_e1_quality | `REPORT_w14_e1.md` | 13.2KB | `backup/w14_e1_20261128_145102_v2.tgz : REPORT_w14_e1.md` |

## 참고: 공유본에 넣지 않은 다른 원본

- `results/w14_e2_mock*`, `results/w14_e2_*_mock*`: 실제 측정 전 mock 백엔드 점검 결과다. 측정값이 아니라서 넣지 않았다(원본 `pipeline-core/results/`).
- `backup/w14_e1_20261128_144305.tgz`: 실험 1 첫 백업이다. 민감도 분석 추가 전 판이라 v2(`w14_e1_20261128_145102_v2.tgz`)로 대체했다.
- `results/w14_rule_20261129_143913/texts_toks.pkl`, `queries_hits.pkl`: 백업 tgz에도 없는 중간 캐시다(위 npy·npz·pkl 표).
