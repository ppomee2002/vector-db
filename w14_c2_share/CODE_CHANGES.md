# W14 코드 변경 정리 (pipeline-core)

- 기준: `pipeline-design` 브랜치 체크아웃 `/workspace/jaeeun/_gh_pipeline_design/pipeline-core` (HEAD `f05b78d`, 2026-11-24, `Merge pull request #4 … feature/c2`). 이번 주에 바뀐 파일은 수정 시각 2026-11-25 이후인 파일로 골랐다(results·cache·logs·locks 제외).
- 실제 코드 파일 묶음: `/workspace/jaeeun/backup/w14_code_20261129_183710.tgz`. 아래 1·2절의 26개 파일이 pipeline-core 기준 경로로 들어 있다. sha256 `55911705be1f355df084a0c999ab80e0dc8aab863f94854b2710067f11d05100`(같은 이름의 `.sha256` 파일에도 있음).
- git 커밋·push는 하지 않았다. `pipeline-core` 작업 폴더는 git 저장소가 아니다.

## 1. 새로 만든 파일

| 파일 | 크기 | 수정 시각 (UTC) | 용도 |
|---|---|---|---|
| `PLAN_w14_e1.md` | 10,098 | 11-28 05:43 | 실험 1 계획 (결과 전 고정) |
| `REPORT_w14_e1.md` | 13,199 | 11-28 05:51 | 실험 1 보고서 |
| `PLAN_w14_e2.md` | 47,991 | 11-29 08:11 | 실험 2 계획 v1~v5와 변경 기록 (각 결과 폴더에 그 시점 사본) |
| `PLAN_w14_rule.md` | 6,375 | 11-29 05:37 | 규칙 비교 계획 |
| `PLAN_w14_gate.md` | 5,295 | 11-29 06:29 | 관문 분석 계획 |
| `runs/w14_e1.yaml` | 987 | 11-28 05:25 | 실험 1 run overlay (`query_sets.w14_indep` 등록, config.yaml은 수정하지 않음) |
| `data/w14_indep_queries.jsonl` | 1,345,704 | 11-28 05:25 | w14_indep 질의 8,000개 (md5 `54a2bec933ddaf00e0c7b50d2a361b69`) |
| `experiments/w14_e1_quality_cost.py` | 32,087 | 11-28 05:35 | 실험 1: build / search / eval / offline 단계 (`b1_c2_controls.py`를 복사해 작성) |
| `experiments/w14_e1_sensitivity.py` | 11,975 | 11-28 05:44 | 실험 1 민감도 분석 (격자 세분화, corpus 범위, C1 이후 C2) |
| `experiments/w14_e2_prep.py` | 11,141 | 11-28 08:29 | 실험 2 측정·예열 질의, 조건별 chunk ID 집합(seed 0), 예측값 |
| `experiments/w14_e2_fetch_only.py` | 35,043 | 11-28 12:43 | 실험 2 v1 드라이버 (모드 A/B, 예비 P0~P4) — mem 상한 방식(실패) |
| `experiments/w14_e2_switch.py` | 10,996 | 11-28 12:52 | 스위치·status 파싱, 메트릭·diskstats 표본, mock 백엔드 |
| `experiments/w14_e2_cold.py` | 14,959 | 11-28 08:54 | v2 cold 시작 예비 (실패) |
| `experiments/w14_e2_trackF.py` | 11,383 | 11-28 12:43 | 트랙 F (파일 경로 O_DIRECT) |
| `experiments/w14_e2_trackM.py` | 22,205 | 11-28 12:52 | 트랙 M (Milvus evict, Fetch-only) |
| `experiments/w14_e2_verdict.py` | 11,054 | 11-28 12:43 | 블록 단위 판정(같은 부호 + A/A 범위), 사다리, 상호작용 |
| `experiments/w14_e2_post.py` | 27,954 | 11-28 14:45 | v4 사후: 트랙 F 블록 6~8, E2E, clients 1 진단, 트랙 M 블록 6~8 |
| `experiments/w14_e2_layer.py` | 6,540 | 11-29 07:41 | MinIO page cache ↔ 디스크 읽기 원인 확인 |
| `experiments/w14_e2_minio.py` | 29,209 | 11-29 08:11 | v5 MinIO 제한 측정 (Fetch-only 예산 1·2, E2E) |
| `experiments/w14_rule.py` | 25,268 | 11-29 05:40 | 규칙 47개 비교·오류 분석 |
| `experiments/w14_gate.py` | 18,325 | 11-29 06:30 | 관문 지표 (Oracle, 신호 AUC, 확장 필요 예측) |
| `experiments/run_w14_e2.sh` | 2,224 | 11-28 08:54 | v1·v2 셸 래퍼 (trap EXIT: reset + release) |
| `experiments/run_w14_e2_M.sh` | 1,528 | 11-28 12:52 | 트랙 M 래퍼 (trap EXIT: release + evict off) |
| `experiments/run_w14_e2_post.sh` | 1,958 | 11-28 14:41 | 사후 래퍼 |
| `experiments/run_w14_e2_minio.sh` | 2,117 | 11-29 06:55 | v5 래퍼 (trap EXIT: reset minio, release, mmap 원복, evict off) |

- 셸 래퍼는 루트가 아니라 `experiments/` 아래에 있다.
- `run_w14_e2.sh`는 이번 주에 새로 만든 파일이다. 첫 예비(mem 상한, 17:38 KST) 뒤 cold 예비용으로 고쳐 썼지만 이전 판은 남아 있지 않아 diff를 낼 수 없다. 현재 판만 코드 tgz에 있다.

## 2. 수정한 기존 파일

이번 주에 수정한 기존 파일은 **`modules/queries.py` 하나**다. `config.yaml`, `interfaces.py`, `modules/c2_bc1.py`를 비롯한 다른 `modules/*`는 기준(pipeline-design)과 같다.
(`CHANGES.md`도 기준과 다르지만 11-25 이전 변경이라 이번 주 범위가 아니다. `experiments/b1_*`, `b2_*`, `runs/b1_*`, `runs/b2_*`, `PLAN_integ.md`, `RESULTS_integ.md`도 지난주 파일이다.)

### `modules/queries.py` — `w14_indep` 질의 집합 분기 추가 (기존 분기는 그대로)
```diff
--- _gh_pipeline_design/pipeline-core/modules/queries.py	2026-11-24 07:39:30 +0000
+++ pipeline-core/modules/queries.py	2026-11-28 05:25:47 +0000
@@ -54,6 +54,8 @@
             d = self._load_nq(name, qs)
         elif name == "c2x_test":
             d = self._load_c2x(qs)
+        elif name == "w14_indep":       # 14주차 C2 실험 1 (PLAN_w14_e1.md). 기존 분기는 그대로
+            d = self._load_w14(qs)
         else:
             raise KeyError(f"알 수 없는 query_set: {name}")
         self._cache[name] = d
@@ -113,6 +115,21 @@
         return QuerySetData("c2x_test", q_idx, vecs, rows, answers, texts,
                             {"vectors_shape": list(vecs.shape)})
 
+    def _load_w14(self, qs: dict) -> QuerySetData:
+        """w14_indep: experiments/w14_e1_quality_cost.py --stage build가 만든 jsonl. 벡터 = q_train_minilm[train_row]."""
+        rows, answers, texts, q_idx, split = {}, {}, {}, [], {}
+        with open(qs["queries"], encoding="utf-8") as f:
+            for line in f:
+                r = json.loads(line)
+                q = int(r["q_idx"])
+                q_idx.append(q)
+                rows[q], answers[q], texts[q], split[q] = int(r["train_row"]), r.get("ans"), r["text"], r["split"]
+        if len(q_idx) != qs["count"]:
+            raise RuntimeError(f"w14_indep 개수 {len(q_idx)} != {qs['count']}")
+        vecs = np.load(qs["vectors"], mmap_mode="r")
+        return QuerySetData("w14_indep", q_idx, vecs, rows, answers, texts,
+                            {"vectors_shape": list(vecs.shape), "split": split})
+
     def ordered_keys(self, name: str, seed: int, n: int | None = None) -> list[QueryKey]:
         d = self.load(name)
         perm = np.random.default_rng(seed).permutation(len(d.q_idx))
```
- `interfaces.QuerySet` Literal에는 `w14_indep`를 넣지 않았다(계약 파일 수정 금지). 실험 스크립트만 이 이름을 쓴다.
- 이 파일 하나만 바꿨으므로 같은 기준(`pipeline-core_1123b.tgz`의 `queries.py`도 pipeline-design과 같음) 대비 diff는 위와 같다.
