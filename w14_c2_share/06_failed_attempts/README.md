# 06 실패하거나 중단한 시도 (측정 방식 탐색 기록)

판정에 쓰지 않았다. 실패 원인이 다음 설계(v3 트랙 F/M, v5 MinIO 제한)의 근거가 됐으므로 남긴다. 계획은 각 폴더의 `PLAN_w14_e2.md` 사본(`results.tgz` 안, 그 시점 판)과 루트 PLAN의 변경 기록에 있다.

| 시도 | 원본 | 실패 이유 |
|---|---|---|
| v1 mem 상한 예비 (`w14_e2_pre_20261128_173824`) | `backup/w14_e2_pre_20261128_173824.tgz` (`d1d2ad96…`) | Milvus memory.high(soft limit)로 캐시를 줄이려 했다. 그런데 w13c1 본문은 mmap이 꺼져 있어 anon으로 올라간 뒤 내려오지 않고(내부 캐시 eviction 없음), 스위치는 anon + 512MB 미만을 거부했다. 6개 run 모두 miss{disk} = 0으로, 실제 I/O가 생기지 않았다. 첫 시도는 floor 증가로 mem 설정이 거부됐다(`report_A_pre_attempt1_floor_refused.json`) |
| v2 cold 시작 (`w14_e2_cold_20261128_175443`) | `backup/w14_e2_cold_20261128_175443.tgz` (`9791ec51…`) | 처음 500개 질의 안에 두 배치 모두 본문 cell 101개(401.9MB) 전체가 올라왔다. 그 뒤 로드는 0이었다. A/A 변동이 배치 차이보다 컸다(QPS A/A 43.5 vs 차이 6.9). 자세한 내용: `results/w14_e2_cold_20261128_175443/SUMMARY_cold_pre.md` |
| v5 MinIO 1차 (`w14_e2_minio_20261129_155606`) | `backup/w14_e2_minio_20261129_155606_attempt1.tgz` (`ab9cc92d…`) | MinIO 예산을 측정 직전 anon(164MB) + 200MB로 잡았다. 그런데 부하 중 anon이 343MB로 늘어 page cache 예산이 0이 됐다. loop1을 약 200MB/s로 반복해서 읽었고, 25분 동안 110건만 처리해 중단했다(측정값 없음). 남은 파일은 PLAN뿐이다(로그는 제외 목록) |
| v5 MinIO 2차 (`w14_e2_minio_20261129_162839`) | `backup/w14_e2_minio_20261129_162839.tgz` (`b8a14eef…`) | 보정 run으로 예산을 다시 정했다(anon 최댓값 399MB + 30 + 200 = 629MB). 이 예산이 MinIO working set(약 200MB)보다 커서 미스가 생기지 않았다. 디스크/loaded = 0.06~0.2%라 예비 기준 (a)를 통과하지 못했다. 이 run의 보정값(anon 최댓값 399MB, QPS 836)은 3차(05)에서 그대로 썼다 |

- `results.tgz`: 각 시도의 PLAN 사본, `report_*.json`, `runs_summary*.csv`, run별 `run.json`, pre의 `prep/`(실험 2 공통 준비 파일 사본), 스크립트(`w14_e2_fetch_only.py`, `w14_e2_cold.py`). MinIO 1·2차 스크립트는 `05_e2_milvus_disk`의 `w14_e2_minio.py`와 같은 파일이다.
