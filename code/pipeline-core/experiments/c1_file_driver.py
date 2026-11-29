"""C1 배치 비교 드라이버 (김지현, 14주차). 파일 경로와 Milvus 경로 둘 다.

    파일:   python experiments/c1_file_driver.py --window "2026-11-28 14:00~2026-11-28 16:00" [--reps 1] [--dry-run]
    Milvus: python experiments/c1_file_driver.py --run runs/c1_milvus_cc.yaml --tag m5 \
                --set "experiment.admin_cache_setting=tiered C, watermark 0.xx" --window "..."

    ConStore(로그 기반) 비교:
            python experiments/c1_file_driver.py --layouts doc,rand,log --tag fseen --reps 3 \
                --set run.query_set=c2x_test --window "..."     # 로그에 있는 질문(본 쿼리)

- 조건: layout(--layouts, 기본 doc,rand) × C2 policy(--policies, 기본 none,BC1,all). --run 설정 위에 --set으로 바꾼다.
- 회차마다 조건 순서를 바꾼다(1회차 정순, 2회차 역순, 3회차 섞기 seed 고정).
- 파일 경로(c1.backend=file)면 실행마다 main.py 전후로 저장소 장치의 /proc/diskstats를 찍어 읽은 바이트를 기록한다.
  (W13 check_store와 같은 방법). Milvus 경로는 Milvus가 원격 컨테이너라 diskstats를 쓰지 않고,
  main.py가 기록하는 storage_read_delta(측정 구간 저장소 읽기)를 집계에서 쓴다.
- --tag: 실행 이름과 manifest를 구분(예: 예산별 m5, m20). 기본은 파일 경로 "file".
- main.py 종료 코드가 0이 아니면(Milvus 사용 중 3, 시간대 밖 7 등) 그 자리에서 멈춘다.
- 예약 시간대 끝까지 --max-run-s가 남지 않으면 새 실행을 시작하지 않는다.
- 결과 목록: logs/c1_<tag>_manifest.json  →  집계: experiments/c1_file_analyze.py --tag <tag>
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from modules.config_loader import load_config  # noqa: E402
from modules.run_meta import KST, parse_window  # noqa: E402

RUN = "runs/c1_file_cc.yaml"
LAYOUTS = ("doc", "rand")
POLICIES = ("none", "BC1", "all")
SECTOR = 512  # /proc/diskstats 섹터 단위


def device_of(path: str) -> str:
    """파일이 있는 블록 장치 이름(/proc/diskstats 기준). loop 장치면 loopN."""
    st = os.stat(path)
    maj, mnr = os.major(st.st_dev), os.minor(st.st_dev)
    for line in Path("/proc/diskstats").read_text().splitlines():
        f = line.split()
        if int(f[0]) == maj and int(f[1]) == mnr:
            return f[2]
    raise RuntimeError(f"{path}의 장치({maj}:{mnr})를 /proc/diskstats에서 찾지 못함")


def diskstats(dev: str) -> dict:
    for line in Path("/proc/diskstats").read_text().splitlines():
        f = line.split()
        if f[2] == dev:
            return {"t": time.time(), "reads": int(f[3]), "read_bytes": int(f[5]) * SECTOR}
    raise RuntimeError(f"/proc/diskstats에 {dev} 없음")


def device_busy(dev: str, sec: float = 5.0) -> float:
    """다른 사람이 같은 장치를 읽는 속도(MB/s). 바꾸는 것 없음."""
    a = diskstats(dev)
    time.sleep(sec)
    b = diskstats(dev)
    return (b["read_bytes"] - a["read_bytes"]) / (b["t"] - a["t"]) / 1e6


def orders(reps: int, layouts=LAYOUTS, policies=POLICIES) -> list[list[tuple[str, str]]]:
    conds = [(l, p) for l in layouts for p in policies]
    out = []
    for r in range(reps):
        if r % 3 == 0:
            out.append(list(conds))
        elif r % 3 == 1:
            out.append(list(reversed(conds)))
        else:
            c = list(conds)
            random.Random(1000 + r).shuffle(c)
            out.append(c)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", required=True, help='단톡방에 공지한 시간대(KST), 예 "2026-11-28 14:00~2026-11-28 16:00"')
    ap.add_argument("--run", default=RUN, help="실행 설정 (기본 runs/c1_file_cc.yaml, Milvus는 runs/c1_milvus_cc.yaml)")
    ap.add_argument("--tag", default="file", help="실행 이름·manifest 구분 (예: m5, m20)")
    ap.add_argument("--layouts", default="doc,rand", help="비교할 배치 (예: doc,rand,log)")
    ap.add_argument("--policies", default="none,BC1,all", help="C2 정책 (예: BC1)")
    ap.add_argument("--reps", type=int, default=1, help="반복 횟수 (경향 확인 1, 본 실험 3)")
    ap.add_argument("--py", default=sys.executable, help="main.py를 돌릴 파이썬 (기본: 지금 파이썬)")
    ap.add_argument("--max-run-s", type=int, default=180, help="실행 하나 최대 예상 시간(초)")
    ap.add_argument("--busy-mbps", type=float, default=5.0, help="측정 전 장치 읽기가 이보다 크면 기다림")
    ap.add_argument("--set", action="append", default=[], help="모든 실행에 추가로 넣을 --set (예: c3.clients=8)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cfg, _ = load_config(ROOT / a.run, a.set)
    layouts = tuple(x for x in a.layouts.split(",") if x)
    policies = tuple(x for x in a.policies.split(",") if x)
    is_file = cfg["c1"].get("backend", "milvus") == "file"
    if is_file:
        store = cfg["dataset"]["file_store"]
        paths = {l: store[l]["data"] for l in layouts}
        devs = {l: device_of(p) for l, p in paths.items()} if not a.dry_run else {l: "?" for l in layouts}
        if len(set(devs.values())) != 1:
            print(f"[warn] doc/rand가 다른 장치에 있음: {devs}")
        dev = devs[layouts[0]]
    else:
        cc = cfg["milvus"]["c1_compare"]
        paths = {l: f'{cc["database"]}/{cc[l]["collection"]}' for l in layouts}
        dev = None
        print(f"cache_condition={cfg['experiment']['cache_condition']} "
              f"admin_cache_setting={cfg['experiment'].get('admin_cache_setting')!r}")
    _, end = parse_window(a.window, datetime.now(KST))
    print(f"layouts={layouts} policies={policies}")
    print(f"run={a.run} tag={a.tag} source={paths} device={dev} window={a.window} reps={a.reps}")

    man_path = ROOT / "logs" / f"c1_{a.tag}_manifest.json"
    man_path.parent.mkdir(exist_ok=True)
    done = json.loads(man_path.read_text()) if man_path.exists() and not a.dry_run else []
    finished = {(d["rep"], d["layout"], d["policy"]) for d in done if d["rc"] == 0}

    for rep, order in enumerate(orders(a.reps, layouts, policies), 1):
        for layout, policy in order:
            if (rep, layout, policy) in finished:
                continue
            now = datetime.now(KST)
            if now + timedelta(seconds=a.max_run_s) > end:
                print(f"[stop] 시간대 끝({end:%H:%M})까지 {a.max_run_s}s 남지 않음 → rep{rep} {layout}/{policy}부터 안 함")
                return 7
            name = f"c1{a.tag}_r{rep}_{layout}_{policy}" if a.tag != "file" else f"c1f_r{rep}_{layout}_{policy}"
            cmd = [a.py, "main.py", "--run", a.run, "--set", f"run.name={name}",
                   "--set", f"c1.layout={layout}", "--set", f"c2.policy={policy}",
                   "--set", f"run.reserved_window={a.window}"]
            for s in a.set:
                cmd += ["--set", s]
            print(f"[{now:%H:%M:%S}] rep{rep} {layout}/{policy}", flush=True)
            if a.dry_run:
                print("   ", " ".join(cmd[1:]))
                continue
            busy = None
            if is_file:
                for _ in range(30):  # 최대 약 3분 기다림
                    busy = device_busy(dev)
                    if busy < a.busy_mbps:
                        break
                    print(f"   장치 {dev} 읽기 {busy:.1f} MB/s (다른 사용자) → 기다림", flush=True)
                    time.sleep(1)
            log = ROOT / "logs" / f"{name}.log"
            d0 = diskstats(dev) if is_file else None
            with open(log, "w") as f:
                rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            d1 = diskstats(dev) if is_file else None
            txt = log.read_text()
            m = re.search(r"out=(\S+)", txt)
            rec = {"rep": rep, "layout": layout, "policy": policy, "rc": rc, "tag": a.tag, "run": a.run,
                   "out": m.group(1) if m else None, "log": str(log), "device": dev,
                   "busy_before_mbps": round(busy, 2) if busy is not None else None}
            if is_file:
                rec["diskstats"] = {"read_bytes": d1["read_bytes"] - d0["read_bytes"],
                                    "reads": d1["reads"] - d0["reads"], "wall_s": round(d1["t"] - d0["t"], 1),
                                    "note": "main.py 전체 구간(ChunkMeta 로드·예열 포함). 다른 사용자 읽기도 섞일 수 있음"}
            done.append(rec)
            man_path.write_text(json.dumps(done, ensure_ascii=False, indent=1))
            for line in txt.splitlines():
                if any(k in line for k in ("abort", "preflight", "n_results", "error", "release:")):
                    print("   ", line[:300], flush=True)
            if rc != 0:
                print(f"[stop] rep{rep} {layout}/{policy} 종료 코드 {rc} → 남은 조건 실행 안 함")
                return rc
    print(f"[done] manifest={man_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
