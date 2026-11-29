# 07 BC1 규칙 분석과 47개 후보 규칙 비교 (w14_rule, 오프라인)

- 원본: `backup/w14_rule_20261129_143913.tgz` (sha256 `d0cf34a4ea642370…`). Milvus를 쓰지 않았다.
- 계획: `results/w14_rule_20261129_143913/PLAN_w14_rule.md` (결과 보기 전에 고정, 변경 없음).
  - dev 5,000개(실험 1 calibration 1,000개 + NQ train 새 질의 4,000개 정확 검색)로 분석·선정했다.
  - test 7,000개(실험 1 test)는 선정된 후보에만 **한 번** 쓰기로 했다.
- 이 실행에는 Markdown 보고서가 없다. 아래 수치는 `results.tgz` 안 `dev_rules.json`, `test_verdict.json`, `dev_error_analysis.json`의 값을 옮긴 것이다.
- 그림: `dev_pareto.png` (토큰 대비 품질의 효율 경계), `dev_error_analysis.png` (오류 분석).
- `results.tgz`: `dev_rules.{csv,json}`, `dev_error_analysis.json`, `test_verdict.json`, `dev_query_flags.csv`, `dev_new_queries.jsonl`, `exact_vs_hnsw_calibration.json` 등과 `experiments/w14_rule.py`. `dev_neighbors.csv`(6.0MB)는 제외했다.

## 결과
- **선정 기준을 만족한 규칙: 0개** (`candidates_meeting_criteria` = [], `selected` = []).
  - 선정 기준 (a): 품질 ≥ BC1 − 1%p이면서 토큰 ≤ BC1 × 0.9
  - 선정 기준 (b): 토큰 ≤ BC1이면서 품질 ≥ BC1 + 1%p
- 그래서 test 판정은 하지 않았다. BC1은 dev 효율 경계 위에 있다(`bc1_on_pareto` = true).
- dev 값(품질 / 추가 chunk / GPT-2 토큰 / 문서순 블록 / 선택 시간 µs). 효율 경계에는 32개 규칙이 있다. BC1 주변 규칙은 아래와 같다(S4는 경계 밖이고, 나머지는 경계 위).

| 규칙 | 정의 | hit | 추가 | 토큰 | 블록 | µs |
|---|---|---|---|---|---|---|
| none | Top-10 | 49.48% | 0 | 858 | 8.85 | 5.1 |
| C5 | 1~5위 이웃 | 55.68% | 7.68 | 1,516 | 9.40 | 6.7 |
| **BC1** | 같은 문서 2개 이상 + 1위 이웃 | **56.24%** | 8.38 | 1,574 | 9.33 | 22.7 |
| BC1\|IB | BC1 중 Top-10 블록 안 이웃만 | 55.98% | 7.89 | 1,532 | 8.85 | 29.2 |
| S4 | 점수 ≥ τ·s₁(k=6 중앙값) 이웃 | 56.24% | 9.17 | 1,641 | 9.53 | 7.6 |
| BC2 | B ∪ 1~2위 이웃 | 56.64% | 9.05 | 1,632 | 9.39 | 28.2 |
| BC3 | B ∪ 1~3위 이웃 | 56.92% | 9.77 | 1,693 | 9.46 | 17.7 |
| all | ±1 이웃 전부 | 58.30% | 15.91 | 2,221 | 10.04 | 15.4 |

- test에서 BC1의 같은 품질 대비 토큰 절감: A1(k*) 대비 7.5%, A2(b*) 대비 15.1% (`test_verdict.json` `vs_same_quality`).
- 오류 분석(dev):
  - 이웃의 정답 포함률은 부모 순위가 높을수록 높다(1위 7.0% → 10위 3.7%). 같은 문서의 Top-10 chunk 수가 많을수록 높다(1개 3.3%, 2개 5.5%, 3개 이상 6.7%).
  - BC1은 같은 문서 2개 이상인 이웃을 모두 담는다(`in_bc1` = 1.0).
  - 이웃의 7.3%만 Top-10 블록 밖의 추가 블록이 필요하다.
- 한계: dev ②는 정확 검색이고 ①·test는 HNSW다. HNSW와 정확 검색의 Top-10이 일치한 질의는 886/1,000이다.
