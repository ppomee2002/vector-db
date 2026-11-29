# 01 실험 1: 품질·비용 비교 + 오프라인 블록 계산 (w14_e1)

- 원본: `backup/w14_e1_20261128_145102_v2.tgz` (sha256 `365d489de841bf7f…`). 민감도 분석 이전 판인 첫 백업 `w14_e1_20261128_144305.tgz`는 쓰지 않았다.
- 실행: 2026-11-28 14:22~14:37 KST. 민감도 분석은 결과를 확인한 뒤 추가했다(PLAN 마지막 절).
- **볼 파일**
  - `results/w14_e1_20261128_142248/PLAN_w14_e1.md`: 결과 보기 전에 고정한 계획과 판정 기준. 변경 1건 있음
  - `results/w14_e1_20261128_142248/REPORT_w14_e1.md`: 보고서. 모든 수치의 출처
  - `results/w14_e1_20261128_142248/README.md`: 재현 명령과 설정값
  - 그림: `answer_hit_vs_tokens.png`, `answer_hit_vs_chunks.png` (test의 품질-비용 곡선), `ladder.png` (오프라인 블록 사다리)
- `results.tgz`: 요약 CSV·JSON(`quality_summary.csv`, `matched_configs.json`, `verdict.json`, `io_offline*.{csv,json}`, `sensitivity/`, `query_manifest.csv` 등), `pkinv_*`(처음 무작위 배치 정의로 계산한 결과, 참고용), 스크립트(`experiments/w14_e1_*.py`), `runs/w14_e1.yaml`, 수정한 `modules/queries.py`, 질의 파일 `data/w14_indep_queries.jsonl`. 이 폴더에서 `tar xzf results.tgz`를 실행하면 pipeline-core 기준 경로로 풀린다.

## 핵심 결과 (REPORT 1장, test n = 7,000, paired bootstrap 95% CI)
| 판정 | 차이 (%p) | 결과 |
|---|---|---|
| ① BC1 − A5 (ANN 확대, 같은 개수) | +0.94 [+0.30, +1.59] | 선택 규칙 효과 있음 |
| ① BC1 − A6 (무작위 ±1 이웃, 같은 개수) | +1.15 [+0.87, +1.43] | 선택 규칙 효과 있음 |
| ② BC1 − A1(k*=10) = ANN Top-20 | +0.30 [−0.36, +0.96] | BC1 비열등 (chunk −7.4%, 토큰 −7.5%) |
| ② 보조 BC1 − A2(b*=12) | −0.16 [−0.44, +0.11] | BC1 비열등 (토큰 −15.1%) |

- 블록(파일 배치 기준 계산, Milvus 실측 아님): 문서순 BC1 vs 무작위 A1(k*) −57.5%, 같은 문서순끼리 −44.1%.
- 사다리 기여: 지역성(이웃×C1) 45%, C1 단독 42%, 적게 읽기 13%, 규칙 0.7%.
- 민감도 분석: 짧은 답을 빼거나 corpus에 정답이 없는 질의를 빼도 판정은 같았다. 격자를 세분화하면 같은 품질 기준 토큰 절감은 약 3~8%(Top-19~20)이고, 블록 절감은 문서순에서 38~47%다.
