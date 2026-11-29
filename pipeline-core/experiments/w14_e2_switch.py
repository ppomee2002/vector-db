"""PLAN_w14_e2 보조 모듈: 관리자 스위치, status 파싱, Milvus 메트릭·diskstats 표본, mock 백엔드.

실험 계층 코드다 (modules/*, interfaces.py는 수정하지 않음).
- Switch: ssh capvdb@203.253.145.110 {status|mem|reclaim|reset} milvus. 실패하면 예외.
- parse_status: memory.current / memory.high / anon / file / events.* / floor (MB 단위).
- Sampler: 1초 간격 백그라운드 표본 (메트릭: miss_bytes data_type/location별, CPU, 요청 수, 시작 시각 / diskstats: loop1, sda).
- MockSwitch, mock_scrape, mock_diskstats: Milvus·스위치 없이 끝까지 돌려 보는 검증용.
"""
from __future__ import annotations

import re
import subprocess
import threading
import time

from modules.run_meta import DATA_FUNCS, scrape

SW_CMD = ["timeout", "60", "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "capvdb@203.253.145.110"]
TARGET = "milvus"
_SIZE = re.compile(r"([0-9.]+)\s*(GiB|MiB|KiB|B|G|M|K)?")
_UNIT_MB = {"GiB": 1024.0, "G": 1024.0, "MiB": 1.0, "M": 1.0, "KiB": 1 / 1024, "K": 1 / 1024, "B": 1 / 2**20, None: 1 / 2**20}


def size_mb(tok: str):
    if tok is None or tok.strip() in ("max", ""):
        return None
    m = _SIZE.match(tok.strip())
    if not m:
        return None
    return float(m.group(1)) * _UNIT_MB[m.group(2)]


def parse_status(text: str) -> dict:
    s = {"raw": text, "memory_current_mb": None, "memory_high_mb": None, "memory_high_raw": None,
         "anon_mb": None, "file_mb": None, "events": {}, "floor_mb": None, "io_max": None}
    for line in text.splitlines():
        t = line.strip()
        m = re.match(r"memory\.current\s+(\S+)\s+memory\.high\s+(\S+)", t)
        if m:
            s["memory_current_mb"] = size_mb(m.group(1))
            s["memory_high_raw"] = m.group(2)
            s["memory_high_mb"] = size_mb(m.group(2))
            continue
        m = re.match(r"(anon|file)\s+(\S+)$", t)
        if m:
            s[f"{m.group(1)}_mb"] = size_mb(m.group(2))
            continue
        for k, v in re.findall(r"events\.(\w+)=(\d+)", t):
            s["events"][k] = int(v)
        m = re.match(r"floor for mem:\s*(\S+)", t)
        if m:
            s["floor_mb"] = size_mb(m.group(1))
        m = re.match(r"io\.max:\s*(.*)$", t)
        if m:
            s["io_max"] = m.group(1).strip()
    return s


class Switch:
    def __init__(self, log=print):
        self.log = log
        self.history: list[dict] = []

    def _run(self, *args) -> str:
        t = time.time()
        p = subprocess.run(SW_CMD + list(args) + [TARGET], capture_output=True, text=True, timeout=90)
        self.history.append({"cmd": " ".join(args), "rc": p.returncode, "at": t, "sec": round(time.time() - t, 2),
                             "out": (p.stdout + p.stderr)[-500:]})
        if p.returncode != 0:
            raise RuntimeError(f"switch {' '.join(args)} 실패 rc={p.returncode}: {(p.stdout + p.stderr)[-300:]}")
        return p.stdout

    def status(self) -> dict:
        return parse_status(self._run("status"))

    def mem(self, mb: int | None):
        return self._run("mem", "max" if mb is None else f"{int(mb)}M")

    def reclaim(self):
        return self._run("reclaim")

    def reset(self):
        return self._run("reset")


# ---------------------------------------------------------------------------
# 메트릭·diskstats
# ---------------------------------------------------------------------------
def read_diskstats(devs=("loop1", "sda")) -> dict:
    out = {}
    with open("/proc/diskstats") as f:
        for line in f:
            p = line.split()
            if len(p) >= 10 and p[2] in devs:
                out[p[2]] = {"reads": int(p[3]), "read_sectors": int(p[5]), "read_ms": int(p[6])}
    return out


def metric_snapshot(ms) -> dict:
    s = {"miss": {}, "hit": {}, "cpu_s": None, "start_time": None, "req": {}}
    for name, lb, v in ms:
        if name == "internal_cache_cell_access_miss_bytes_total":
            k = f'{lb.get("data_type", "")}/{lb.get("location", "")}'
            s["miss"][k] = s["miss"].get(k, 0.0) + v
        elif name == "internal_cache_cell_access_hit_bytes_total":
            k = f'{lb.get("data_type", "")}/{lb.get("location", "")}'
            s["hit"][k] = s["hit"].get(k, 0.0) + v
        elif name == "process_cpu_seconds_total":
            s["cpu_s"] = v
        elif name == "process_start_time_seconds":
            s["start_time"] = v
        elif name == "milvus_proxy_req_count" and lb.get("status") == "total":
            if lb.get("function_name", "") in DATA_FUNCS:
                k = f'{lb.get("db_name", "")}/{lb.get("collection_name", "")}/{lb.get("function_name", "")}'
                s["req"][k] = s["req"].get(k, 0.0) + v
    return s


def miss_disk(snap) -> float:
    return sum(v for k, v in snap["miss"].items() if k.endswith("/disk"))


class Sampler:
    """1초 간격 표본. snap()은 동기 표본 하나를 바로 찍는다(측정 시작·끝 경계용)."""

    def __init__(self, scrape_fn, disk_fn, interval=1.0):
        self.scrape_fn, self.disk_fn, self.interval = scrape_fn, disk_fn, interval
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._th = None

    def snap(self, tag="") -> dict:
        t = time.time()
        m = metric_snapshot(self.scrape_fn())
        d = self.disk_fn()
        s = {"t": t, "tag": tag, "m": m, "d": d}
        self.samples.append(s)
        return s

    def _loop(self):
        while not self._stop.wait(self.interval):
            try:
                self.snap("tick")
            except Exception as e:  # noqa: BLE001
                self.samples.append({"t": time.time(), "tag": f"error {e}"})

    def start(self):
        self._stop.clear()
        self.samples = []
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=5)


def delta(a: dict, b: dict) -> dict:
    """두 표본 사이 증가량."""
    dm = {k: b["m"]["miss"].get(k, 0.0) - a["m"]["miss"].get(k, 0.0) for k in set(a["m"]["miss"]) | set(b["m"]["miss"])}
    dh = {k: b["m"]["hit"].get(k, 0.0) - a["m"]["hit"].get(k, 0.0) for k in set(a["m"]["hit"]) | set(b["m"]["hit"])}
    dr = {k: b["m"]["req"].get(k, 0.0) - a["m"]["req"].get(k, 0.0) for k in b["m"]["req"]}
    dd = {dev: {f: b["d"][dev][f] - a["d"].get(dev, {}).get(f, 0) for f in b["d"][dev]} for dev in b["d"]}
    return {"sec": b["t"] - a["t"], "miss": dm, "hit": dh, "miss_disk": sum(v for k, v in dm.items() if k.endswith("/disk")),
            "cpu_s": (b["m"]["cpu_s"] - a["m"]["cpu_s"]) if a["m"]["cpu_s"] is not None else None,
            "restarted": a["m"]["start_time"] != b["m"]["start_time"],
            "req": {k: v for k, v in dr.items() if v > 0}, "disk": dd}


# ---------------------------------------------------------------------------
# mock (Milvus·스위치 없이 끝까지 실행해 보는 검증용)
# ---------------------------------------------------------------------------
class MockState:
    def __init__(self):
        self.lock = threading.Lock()
        self.miss = 0.0
        self.cpu = 0.0
        self.loop_reads = 0
        self.loop_sect = 0
        self.high = None
        self.req = {}

    def add(self, nbytes, key):
        with self.lock:
            self.miss += nbytes * 3
            self.cpu += 0.0005
            self.loop_reads += 1
            self.loop_sect += max(1, nbytes // 512)
            self.req[key] = self.req.get(key, 0) + 1


MOCK = MockState()


def mock_scrape():
    with MOCK.lock:
        out = [("internal_cache_cell_access_miss_bytes_total", {"data_type": "scalar_field", "location": "disk"}, MOCK.miss),
               ("internal_cache_cell_access_miss_bytes_total", {"data_type": "vector_index", "location": "memory"}, 0.0),
               ("internal_cache_loaded_bytes", {"data_type": "scalar_field", "location": "memory"}, MOCK.miss),
               ("internal_cache_evicted_bytes_total", {"location": "memory"}, MOCK.miss * 0.5),
               ("internal_cache_high_watermark_bytes", {"location": "memory"}, 1e8),
               ("process_cpu_seconds_total", {}, MOCK.cpu), ("process_start_time_seconds", {}, 1.0)]
        for k, v in MOCK.req.items():
            db, coll, fn = k.split("/")
            out.append(("milvus_proxy_req_count", {"status": "total", "db_name": db, "collection_name": coll,
                                                   "function_name": fn}, float(v)))
    return out


def mock_diskstats(devs=("loop1", "sda")):
    with MOCK.lock:
        return {"loop1": {"reads": MOCK.loop_reads, "read_sectors": MOCK.loop_sect, "read_ms": 0},
                "sda": {"reads": MOCK.loop_reads, "read_sectors": MOCK.loop_sect, "read_ms": 0}}


class MockSwitch(Switch):
    def __init__(self, log=print):
        super().__init__(log)
        self.high = None

    def _run(self, *args) -> str:
        self.history.append({"cmd": " ".join(args), "rc": 0, "at": time.time(), "sec": 0.0, "out": "mock"})
        if args[0] == "mem":
            self.high = None if args[1] == "max" else float(args[1][:-1]) / 1024
        elif args[0] == "reset":
            self.high = None
        hi = "max" if self.high is None else f"{self.high:.2f}GiB"
        return (f"target=milvus (mv-milvus)\nmemory.current 1.40GiB  memory.high {hi}  memory.max max\n"
                f"  anon           0.90GiB\n  file           0.45GiB\n  events.high=0\n  events.oom_kill=0\n"
                f"io.max: \nfloor for mem: 1.40GiB\n")


def scrape_url(url):
    return lambda: scrape(url)


# ---------------------------------------------------------------------------
# evict (PLAN v3.3). 스위치 대기 시간(30분, restart와 공유) 동안은 거부되므로 재시도한다.
# ---------------------------------------------------------------------------
def evict(sw: Switch, args: list[str], *, retry_s: float = 2400, every_s: float = 60, log=print):
    """args = [HIGH, LOW] 또는 ["off"]. evict는 target 인자를 받지 않으므로 SW_CMD로 직접 부른다."""
    t0 = time.time()
    while True:
        p = subprocess.run(SW_CMD + ["evict", *args], capture_output=True, text=True, timeout=180)
        out = (p.stdout + p.stderr).strip()
        sw.history.append({"cmd": "evict " + " ".join(args), "rc": p.returncode, "at": t0, "out": out[-500:]})
        if p.returncode == 0:
            log(f"evict {' '.join(args)}: ok ({out[-160:]})")
            return out
        if time.time() - t0 > retry_s:
            raise RuntimeError(f"evict {' '.join(args)} 실패 (재시도 {retry_s:.0f}s 초과): {out[-300:]}")
        log(f"evict {' '.join(args)} 거부 rc={p.returncode}: {out[-200:]} → {every_s:.0f}s 뒤 재시도")
        time.sleep(every_s)


def evict_show() -> str:
    p = subprocess.run(SW_CMD + ["evict", "show"], capture_output=True, text=True, timeout=60)
    return (p.stdout + p.stderr).strip()
