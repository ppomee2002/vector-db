# 08 C2 개선 가능성 관문 분석 (w14_gate, 오프라인, 알고리즘 설계 없음)

- 원본: `backup/w14_gate_20261129_153048.tgz` (sha256 `d49c1f64ab50f8f7…`). w14_rule의 dev 5,000개만 썼다. test는 쓰지 않았다.
- 계획: `results/w14_gate_20261129_153048/PLAN_w14_gate.md` (결과 보기 전에 고정).
- 요약: `results/w14_gate_20261129_153048/SUMMARY_gate.md`.
- 그림: `signal_distribution.png` (정답/비정답 후보의 신호 분포).
- `results.tgz`: `gate_results.json` (풀별 Oracle 상한, 신호 AUC, 확장 필요 예측, 비용 추정)과 `experiments/w14_gate.py`.

## 결과 (SUMMARY_gate.md)
| 관문 | 질문 | 결과 |
|---|---|---|
| B (관련성 신호) | 이웃 자신의 질의 유사도로 고르면 부모 기반 신호보다 나은가 | **실패.** H1 self AUC 0.541 < 부모 기반 0.580. H3 self AUC 0.595(< 0.65), 실현 가능 비율 −10% |
| W (넓은 이웃) | ±3 이웃까지 보면 블록 증가가 작은 채로 품질이 오르나 | **실패.** W3 전체 품질은 all(±1)보다 +3.9%p지만 블록이 BC1의 1.31배이고, 최고 실현 가능 비율이 0.7% |
| A (확장 필요 예측) | 본문 조회 전 특징으로 "이웃이 필요한 질의"를 맞힐 수 있나 | **실패.** L1 AUC 0.60(HNSW 부분집합 0.56), 이득 90% 유지 시 토큰 절감 3.6% |

- 참고(`gate_results.json` `subsets.all.pools.N1`): ±1 이웃 풀 안에서 Oracle은 BC1과 같은 품질을 토큰 45% 적게(`cost_room_tok_saving` 0.452) 낼 수 있고, BC1 토큰 예산으로 +2.06%p를 더 낼 수 있다. **고칠 여지는 있지만, 본문 조회 전 신호로 그 여지를 찾지 못했다**는 결론이다.
