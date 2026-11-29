"""junlim/nq_seq 검색 인덱스의 mmap 설정을 바꾸거나 보기만 한다 (B 실험용, 임준 소유 컬렉션만).
    python alter_mmap.py show
    python alter_mmap.py on     # mmap.enabled=True  (nq_seq가 NotLoad일 때만)
    python alter_mmap.py off    # mmap.enabled=False (원래 값)
다른 컬렉션·다른 database는 건드리지 않는다. NotLoad가 아니면 아무것도 바꾸지 않고 끝낸다.
"""
import sys

from pymilvus import MilvusClient

DB, COL = "junlim", "nq_seq"
c = MilvusClient(uri="http://localhost:19530", db_name=DB)
mode = sys.argv[1] if len(sys.argv) > 1 else "show"
names = c.list_indexes(COL)
st = c.get_load_state(COL)
print(f"{DB}/{COL} load_state={st} indexes={names}")
for n in names:
    print(" ", n, c.describe_index(COL, n))
if mode == "show":
    sys.exit(0)
if mode not in ("on", "off"):
    sys.exit("on / off / show 중 하나")
if "NotLoad" not in str(st):
    sys.exit("NotLoad가 아니라서 바꾸지 않음")
val = "true" if mode == "on" else "false"
vec_idx = [n for n in names if "pk" not in n.lower()]
for n in vec_idx:
    d = c.describe_index(COL, n)
    if str(d.get("index_type", "")).upper() not in ("HNSW", "IVF_FLAT", "IVF_SQ8", "IVF_PQ", "DISKANN", "FLAT"):
        print("  건너뜀(벡터 인덱스 아님):", n, d.get("index_type"))
        continue
    c.alter_index_properties(COL, n, properties={"mmap.enabled": val})
    print("  바꿈:", n, "mmap.enabled =", val)
for n in names:
    print(" 뒤:", n, c.describe_index(COL, n))
