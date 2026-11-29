# 트랙 E (E2E, 후속) 가능성 확인: 읽기 전용, 설정 변경 없음

## 근거
| 항목 | 값 | 출처 |
|---|---|---|
| nq_seq 현재 설정 | HNSW M=16, efC=200, IP. 인덱스 `mmap.enabled=False`, vec 필드 `mmap_enabled=False`, text 필드 mmap True | describe_index / describe_collection (2026-11-28 22:57 KST) |
| 인덱스 크기 (추정) | 원본 벡터 1M × 384 × 4B = 1.54GB + HNSW 링크(레벨 0 2M = 32개 × 4B × 1M ≈ 0.13GB) ≈ **1.7GB** | 계산 |
| 16GiB 대비 여유 | 인덱스 1.7GB + 본문 컬렉션 두 개 기본 54MB + 이번 evict 예산(약 94MB) → 여유 약 14GB | 이번 트랙 M 측정과 계산 |
| 인덱스가 캐시 안에 있을 때 (mmap 끔) | 측정 구간 20초에 vector_index/memory miss 9.1~10.1GB → 인덱스가 계속 내보내졌다 다시 올라옴. search p50 1,392~1,554ms, p95 1,984~2,168ms, QPS 4.8~5.2 | 지현 c1m5, c1m113 run_meta·summary |
| 인덱스 mmap 켬 | vector_index miss 0. search p50 7.5ms, p95 28~43ms. 본문 10% 예산(c1m10b)에서 QPS 166 | 지현 c1mm_base, c1m10b |
| 1초 지연의 원인 | evict 예산 비율이 인덱스까지 포함한 같은 tiered 캐시에 적용되어, 인덱스(1.7GB)가 예산(수백 MB 이하)보다 커서 질의마다 통째로 밀려남(vector_index/memory miss가 수 GB) | 위 두 줄 비교 |

## 판단
- 인덱스를 mmap으로 두면 인덱스가 tiered 캐시 예산 밖(page cache)으로 나가므로, evict 환경에서도 검색이 정상 속도(p50 약 7.5ms)로 돈다고 볼 근거가 있다. 다만 이것은 지현 님 조건(질의 집합, C3 m7, 시간 기반)에서 본 값이다.
- 남는 위험: (i) mmap 인덱스는 컨테이너 page cache를 쓰므로 `mem` 상한을 걸면 다시 밀릴 수 있다(이번 계획은 mem=max라 해당 없음). (ii) 첫 질의들은 page fault로 느리므로 예열이 필요하다.

## 필요한 변경과 되돌리는 방법 (소유자 junlim 동의 필요, 실행하지 않음)
- 변경: `cd /workspace/junlim && python set_mmap.py on`
  - 동작: nq_seq release → `alter_index_properties(nq_seq, vec, mmap.enabled=True)` → `alter_collection_field(vec, mmap.enabled=True)` → load
- 되돌리기: `python set_mmap.py off` (같은 순서로 False). 끝나면 release.
- 확인: `describe_index("nq_seq","vec")["mmap.enabled"]`, 측정 구간 `vector_index/*` miss = 0, search p50.

## 진행한다면
- 조건: 무작위 A1, 문서순 A1, 문서순 BC1, 무작위 BC1, 3~5회
- 구성: nq_seq + w13c1_doc + w13c1_rand를 함께 load, 트랙 M과 같은 evict 예산 계산(기본 메모리에 nq_seq 작은 필드 포함)
