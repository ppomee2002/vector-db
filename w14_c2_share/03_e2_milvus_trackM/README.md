# 03 실험 2 트랙 M: Milvus evict, Fetch-only (w14_e2_M)

- 원본: `backup/w14_e2_M_20261128_215253.tgz` (sha256 `b0382c7e0779273c…`).
- 계획: `results/w14_e2_M_20261128_215253/PLAN_w14_e2.md`의 v3.3. 예비 실험으로 고정한 값(본문 10% 예산 HIGH 0.0057 / LOW 0.0055, 느린 질의 기준 50ms)이 끝에 자동 기록돼 있다.
- 판정: `VERDICT_M_b10.md` (본문 10% 예산, 블록 5개). 본문 5% 예산 재검증은 `results.tgz`의 `verdict_M_b05.json`에 있다(보고용).
- 트랙 E(E2E) 가능성 검토: `TRACK_E_feasibility.md` (읽기 전용, 설정 변경 없음). 실제 E2E는 `04_e2_post`에서 했다.
- 그림: `cdf_b10.png` (질의별 fetch 지연 CDF).
- `results.tgz`: `report_M.json`, `verdict_M_b10.json`, `verdict_M_b05.json`, `runs_summary_b{05,10}.csv`, `cdf_b10_quantiles.csv`, run별 `run.json`, 스크립트.

## 핵심 결과 (VERDICT_M_b10.md, 블록 5개)
| 비교 | fetch p99 | fetch p95 | QPS | loaded 바이트/질의 |
|---|---|---|---|---|
| ① 무작위 A1 → 문서순 BC1 | 754 → 536ms, **−25.6% 차이 있음** | 86 → 157ms, +44.3% 차이 없음(A/A 범위 안) | +19.1% 불일치 | −24.1% 불일치 |
| ② 문서순 A1 → 문서순 BC1 | −17.9% 차이 있음 | +29.4% 차이 없음 | +3.9% 불일치 | −0.0% 불일치 |
| ③ 문서순 A2 → 문서순 BC1 | −6.6% 불일치 | −0.3% 불일치 | −3.8% 불일치 | −0.2% 불일치 |

- 느린 질의(>50ms) 분해(①): 느린 질의 비율은 11.74% vs 6.82%(BC1 쪽이 높음, A/A 범위 안)이고, 느린 질의의 중앙값은 115.96 vs 432.01ms(−73.2%, 차이 있음)다. p99는 좋아지고 p95는 나빠지는 이유가 여기에 있다.
- loop1 읽기는 모든 조건에서 0KB였다. cell 미스는 디스크가 아니라 MinIO page cache에서 응답됐다(이후 진단, `05_e2_milvus_disk`). 그래서 loaded 바이트를 물리 I/O로 해석하지 않는다.
- 목표 대비(①): I/O −24.1%(목표 미달, 불일치), QPS +19.1%(불일치), p95 +44.3%(미달).
