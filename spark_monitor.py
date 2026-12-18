#!/usr/bin/env python3
"""
Spark Monitor - a single-file web dashboard for NVIDIA DGX Spark (GB10).

Charts GPU utilization, temperatures, GPU power, clocks, CPU usage and unified
memory, and detects which models / inference servers are running (vLLM,
SGLang, llama.cpp, Ollama, TensorRT-LLM, LMDeploy, TGI, Hibana or any
OpenAI-compatible server). Every chart is shaded with the model that was busy
at that moment, and a comparison table shows GPU load, heat, power, energy
and tokens per model.

Standard library only (Python 3.8+). Run:
    python3 spark_monitor.py --port 9000
then open http://<spark-ip>:9000
"""

import argparse
import collections
import datetime
import ctypes
import glob
import json
import os
import queue
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

VERSION = "1.0.0"
PALETTE_SIZE = 8
WINDOWS = {"5m": 300, "15m": 900, "1h": 3600, "6h": 21600, "24h": 86400, "7d": 604800}


def log(*parts):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *parts, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def read_text(path, default=None):
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError:
        return default


def num(value):
    """Parse a number from nvidia-smi / sysfs text. None for N/A."""
    if value is None:
        return None
    try:
        value = str(value).strip()
        if not value or value.startswith("[") or value.upper() in ("N/A", "NOT SUPPORTED"):
            return None
        return float(value)
    except ValueError:
        return None


def rnd(value, digits=1):
    return None if value is None else round(value, digits)


def fmt_dur(seconds):
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    return f"{s // 3600}h {s % 3600 // 60}m"


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never proxy localhost


def http_get(url, timeout=1.5, limit=8 * 1024 * 1024):
    """Return (status, body). status is None when nothing answered."""
    req = urllib.request.Request(url, headers={"User-Agent": "spark-monitor"})
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, r.read(limit).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception:
        return None, None


# --------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------

class _NvmlUtil(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class NvmlGPU:
    """Reads the GPU through NVML directly (much cheaper than running nvidia-smi)."""

    source = "NVML"
    THROTTLE = [(0x4, "SW power cap"), (0x8, "HW slowdown"), (0x20, "SW thermal"),
                (0x40, "HW thermal"), (0x80, "HW power brake")]

    def __init__(self):
        lib = None
        for name in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                pass
        if lib is None:
            raise RuntimeError("NVML library not found")
        self.lib = lib
        init = getattr(lib, "nvmlInit_v2", None) or lib.nvmlInit
        if init() != 0:
            raise RuntimeError("nvmlInit failed")
        count = ctypes.c_uint(0)
        get_count = getattr(lib, "nvmlDeviceGetCount_v2", None) or lib.nvmlDeviceGetCount
        if get_count(ctypes.byref(count)) != 0 or count.value == 0:
            raise RuntimeError("no NVIDIA GPU found")
        get_handle = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or lib.nvmlDeviceGetHandleByIndex
        self.handle = ctypes.c_void_p()
        if get_handle(0, ctypes.byref(self.handle)) != 0:
            raise RuntimeError("cannot open GPU 0")
        buf = ctypes.create_string_buffer(96)
        self.name = buf.value.decode() if lib.nvmlDeviceGetName(self.handle, buf, 96) == 0 else "NVIDIA GPU"
        self._throttle = (getattr(lib, "nvmlDeviceGetCurrentClocksEventReasons", None)
                          or getattr(lib, "nvmlDeviceGetCurrentClocksThrottleReasons", None))
        self._pcie_ts, self._pcie = 0.0, (None, None)
        self.info = {"name": self.name}
        drv = ctypes.create_string_buffer(96)
        if getattr(lib, "nvmlSystemGetDriverVersion", None) and lib.nvmlSystemGetDriverVersion(drv, 96) == 0:
            self.info["driver"] = drv.value.decode()
        cuda = ctypes.c_int(0)
        fn = getattr(lib, "nvmlSystemGetCudaDriverVersion_v2", None) or getattr(lib, "nvmlSystemGetCudaDriverVersion", None)
        if fn and fn(ctypes.byref(cuda)) == 0 and cuda.value:
            self.info["cuda"] = f"{cuda.value // 1000}.{cuda.value % 1000 // 10}"
        for key, clock in (("max_gr_clock", 0), ("max_sm_clock", 1), ("max_mem_clock", 2), ("max_video_clock", 3)):
            self.info[key] = self._fn_uint("nvmlDeviceGetMaxClockInfo", clock)
        self.info["pcie_max_gen"] = self._fn_uint("nvmlDeviceGetMaxPcieLinkGeneration")
        self.info["pcie_max_width"] = self._fn_uint("nvmlDeviceGetMaxPcieLinkWidth")
        self.info["power_max"] = (lambda v: v / 1000 if v else None)(self._fn_uint("nvmlDeviceGetPowerManagementLimit"))

    def _fn_uint(self, name, *args):
        fn = getattr(self.lib, name, None)
        return self._uint(fn, *args) if fn is not None else None

    def _util_pair(self, name):
        fn = getattr(self.lib, name, None)
        if fn is None:
            return None
        value, period = ctypes.c_uint(0), ctypes.c_uint(0)
        try:
            return value.value if fn(self.handle, ctypes.byref(value), ctypes.byref(period)) == 0 else None
        except Exception:
            return None

    def _uint(self, fn, *args):
        value = ctypes.c_uint(0)
        try:
            return value.value if fn(self.handle, *args, ctypes.byref(value)) == 0 else None
        except Exception:
            return None

    def sample(self):
        lib = self.lib
        util = _NvmlUtil()
        gpu_util = util.gpu if lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(util)) == 0 else None
        power_mw = self._uint(lib.nvmlDeviceGetPowerUsage)
        pstate = self._uint(lib.nvmlDeviceGetPerformanceState)
        throttle, supported = [], False
        if self._throttle is not None:
            reasons = ctypes.c_ulonglong(0)
            try:
                if self._throttle(self.handle, ctypes.byref(reasons)) == 0:
                    supported = True
                    throttle = [label for bit, label in self.THROTTLE if reasons.value & bit]
            except Exception:
                pass
        now = time.time()
        if now - self._pcie_ts >= 5:  # PCIe counters take a short sampling window, so read them less often
            self._pcie = (self._fn_uint("nvmlDeviceGetPcieThroughput", 1), self._fn_uint("nvmlDeviceGetPcieThroughput", 0))
            self._pcie_ts = now
        limit = self._fn_uint("nvmlDeviceGetEnforcedPowerLimit")
        sessions = None
        fn = getattr(lib, "nvmlDeviceGetEncoderSessions", None)
        if fn is not None:
            count = ctypes.c_uint(0)
            try:
                if fn(self.handle, ctypes.byref(count), None) == 0:
                    sessions = count.value
            except Exception:
                pass
        return {
            "gr_clock": self._uint(lib.nvmlDeviceGetClockInfo, 0),
            "video_clock": self._uint(lib.nvmlDeviceGetClockInfo, 3),
            "fan": self._fn_uint("nvmlDeviceGetFanSpeed"),
            "power_limit": limit / 1000 if limit else None,
            "pcie_gen": self._fn_uint("nvmlDeviceGetCurrPcieLinkGeneration"),
            "pcie_width": self._fn_uint("nvmlDeviceGetCurrPcieLinkWidth"),
            "pcie_rx": self._pcie[0] / 1024 if self._pcie[0] is not None else None,   # MB/s
            "pcie_tx": self._pcie[1] / 1024 if self._pcie[1] is not None else None,
            "enc": self._util_pair("nvmlDeviceGetEncoderUtilization"),
            "dec": self._util_pair("nvmlDeviceGetDecoderUtilization"),
            "enc_sessions": sessions,
            "gpu_util": gpu_util,
            "gpu_temp": self._uint(lib.nvmlDeviceGetTemperature, 0),
            "gpu_power": power_mw / 1000.0 if power_mw is not None else None,
            "sm_clock": self._uint(lib.nvmlDeviceGetClockInfo, 1),
            "mem_clock": self._uint(lib.nvmlDeviceGetClockInfo, 2),
            "pstate": f"P{pstate}" if pstate is not None and pstate < 32 else None,
            "throttle": throttle,
            "throttle_supported": supported,
        }


class SmiGPU:
    """Fallback: parse nvidia-smi output."""

    source = "nvidia-smi"
    FIELDS = ["name", "utilization.gpu", "temperature.gpu", "power.draw", "clocks.sm", "clocks.mem", "pstate"]
    EXTRA = ["clocks.gr", "clocks.video", "fan.speed", "power.limit", "pcie.link.gen.current",
             "pcie.link.width.current", "utilization.encoder", "utilization.decoder", "driver_version",
             "clocks.max.sm", "clocks.max.mem", "pcie.link.gen.max", "pcie.link.width.max"]

    def __init__(self):
        self.fields = self.FIELDS + self.EXTRA
        parts = self._query()
        if not parts:                       # older nvidia-smi: fall back to the basic field list
            self.fields = list(self.FIELDS)
            parts = self._query()
        self.name = parts[0] if parts else "NVIDIA GPU"
        self.info = {"name": self.name}
        if parts and len(parts) > len(self.FIELDS):
            v = dict(zip(self.fields, parts))
            self.info.update(driver=v.get("driver_version"), max_sm_clock=num(v.get("clocks.max.sm")),
                             max_mem_clock=num(v.get("clocks.max.mem")), pcie_max_gen=num(v.get("pcie.link.gen.max")),
                             pcie_max_width=num(v.get("pcie.link.width.max")))

    def _query(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(self.fields),
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")] if out else []
        return parts if len(parts) == len(self.fields) else None

    def sample(self):
        p = self._query()
        if not p:
            return {}
        v = dict(zip(self.fields, p))
        return {"gpu_util": num(p[1]), "gpu_temp": num(p[2]), "gpu_power": num(p[3]),
                "sm_clock": num(p[4]), "mem_clock": num(p[5]), "pstate": p[6], "throttle": [],
                "gr_clock": num(v.get("clocks.gr")), "video_clock": num(v.get("clocks.video")),
                "fan": num(v.get("fan.speed")), "power_limit": num(v.get("power.limit")),
                "pcie_gen": num(v.get("pcie.link.gen.current")), "pcie_width": num(v.get("pcie.link.width.current")),
                "enc": num(v.get("utilization.encoder")), "dec": num(v.get("utilization.decoder"))}


class NoGPU:
    source = "none"
    name = "No NVIDIA GPU detected"
    info = {}

    def sample(self):
        return {}


class DemoGPU:
    """Synthetic GPU for trying the dashboard on a machine without one (--demo)."""

    source = "demo"
    name = "Demo GPU (synthetic data)"
    info = {"name": name, "driver": "580.00", "cuda": "13.0", "max_sm_clock": 3003, "max_gr_clock": 3003,
            "power_max": 140.0}

    def __init__(self):
        self.t0 = time.time()
        self.temp = 45.0

    def sample(self):
        import math
        import random
        t = time.time() - self.t0
        busy = int(t // 45) % 2 == 1
        util = min(100, max(0, (88 if busy else 2) + random.uniform(-6, 6)))
        self.temp += ((48 + util * 0.38) - self.temp) * 0.08
        power = 8 + util * 0.9 + random.uniform(-2, 2)
        return {"gpu_util": round(util), "gpu_temp": round(self.temp), "gpu_power": round(power, 1),
                "sm_clock": round(2400 + 400 * math.sin(t / 30)) if busy else 600, "mem_clock": None,
                "pstate": "P0" if busy else "P8", "throttle": [],
                "gr_clock": round(2400 + 400 * math.sin(t / 30)) if busy else 600, "power_limit": 140.0,
                "enc": 0, "dec": 0, "enc_sessions": 0}


def make_gpu(demo):
    if demo:
        return DemoGPU()
    try:
        return NvmlGPU()
    except Exception as e:
        log("NVML unavailable:", e)
    if shutil.which("nvidia-smi"):
        return SmiGPU()
    return NoGPU()


def gpu_processes():
    """pid -> (process name, GPU memory MiB or None), from nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return {}
    result = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit():
            pid, mib = int(parts[0]), num(parts[-1])
            name = ",".join(parts[1:-1])
            old = result.get(pid)
            total = (old[1] or 0) + mib if old and mib is not None else (mib if mib is not None else (old[1] if old else None))
            result[pid] = (name, total)
    return result


def gpu_process_memory(procs=None):
    """pid -> GPU memory in MiB."""
    procs = gpu_processes() if procs is None else procs
    return {pid: mib for pid, (_, mib) in procs.items() if mib is not None}


_CLK_TCK = os.sysconf("SC_CLK_TCK")


def _boot_time():
    for line in (read_text("/proc/stat", "") or "").splitlines():
        if line.startswith("btime"):
            return int(line.split()[1])
    return time.time() - system_uptime()


class ProcessSampler:
    """Details for the GPU process table: user, command, RAM, CPU %, running time."""

    def __init__(self):
        self.prev = {}  # pid -> (cpu ticks, wall time)
        self.boot = _boot_time()
        self.users = {}

    def _user(self, uid):
        if uid not in self.users:
            try:
                import pwd
                self.users[uid] = pwd.getpwuid(uid).pw_name
            except (KeyError, ImportError):
                self.users[uid] = str(uid)
        return self.users[uid]

    def describe(self, gpu_procs, pid_model):
        now, page, rows, seen = time.time(), os.sysconf("SC_PAGE_SIZE"), [], set()
        for pid, (pname, mib) in gpu_procs.items():
            seen.add(pid)
            row = {"pid": pid, "name": os.path.basename(pname or "") or "?", "gpu_mem_gb": rnd(mib / 1024, 2)
                   if mib is not None else None, "model": pid_model.get(pid)}
            stat = read_text(f"/proc/{pid}/stat")
            if stat:
                try:
                    f = stat.rsplit(")", 1)[1].split()
                    ticks = int(f[11]) + int(f[12])
                    row["rss_gb"] = rnd(int(f[21]) * page / 2 ** 30, 2)
                    row["running_s"] = round(now - (self.boot + int(f[19]) / _CLK_TCK))
                    prev = self.prev.get(pid)
                    if prev and now > prev[1]:
                        row["cpu"] = rnd(100.0 * (ticks - prev[0]) / _CLK_TCK / (now - prev[1]))
                    self.prev[pid] = (ticks, now)
                except (IndexError, ValueError):
                    pass
                try:
                    row["user"] = self._user(os.stat(f"/proc/{pid}").st_uid)
                except OSError:
                    pass
                cmd = (read_text(f"/proc/{pid}/cmdline", "") or "").replace("\0", " ").strip()
                row["command"] = cmd[:160]
            rows.append(row)
        for pid in [p for p in self.prev if p not in seen]:
            del self.prev[pid]
        rows.sort(key=lambda r: -(r.get("gpu_mem_gb") or 0))
        return rows


# --------------------------------------------------------------------------
# CPU, memory, temperatures
# --------------------------------------------------------------------------

class CpuSampler:
    def __init__(self):
        self.prev = self._read()
        self.freq_files = sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"))

    @staticmethod
    def _read():
        out = {}
        for line in (read_text("/proc/stat", "") or "").splitlines():
            if not line.startswith("cpu"):
                break
            parts = line.split()
            vals = [int(x) for x in parts[1:9]]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            out[parts[0]] = (sum(vals), idle)
        return out

    def sample(self):
        cur = self._read()
        usage = {}
        for name, (total, idle) in cur.items():
            p_total, p_idle = self.prev.get(name, (total, idle))
            dt = total - p_total
            usage[name] = round(100.0 * (dt - (idle - p_idle)) / dt, 1) if dt > 0 else 0.0
        self.prev = cur
        overall = usage.pop("cpu", None)
        cores = [usage[k] for k in sorted(usage, key=lambda k: int(k[3:]))]
        freqs = [f for f in (num(read_text(p)) for p in self.freq_files) if f]
        return {
            "util": overall,
            "cores": cores,
            "freq": round(sum(freqs) / len(freqs) / 1000) if freqs else None,
            "freq_max": round(max(freqs) / 1000) if freqs else None,
            "load": [round(x, 2) for x in os.getloadavg()],
        }


_PHYS_DISK = re.compile(r"^(nvme\d+n\d+|sd[a-z]+|vd[a-z]+|xvd[a-z]+|mmcblk\d+)$")
_SKIP_NET = ("lo", "docker", "veth", "br-", "virbr", "cni", "flannel", "vxlan", "ifb")


class IoSampler:
    """Disk and network throughput (MB/s) plus root disk usage."""

    def __init__(self):
        self.prev = None

    @staticmethod
    def _read():
        disk_r = disk_w = 0
        for line in (read_text("/proc/diskstats", "") or "").splitlines():
            f = line.split()
            if len(f) > 9 and _PHYS_DISK.match(f[2]):
                disk_r += int(f[5]) * 512
                disk_w += int(f[9]) * 512
        nets = {}
        for line in (read_text("/proc/net/dev", "") or "").splitlines()[2:]:
            name, _, rest = line.partition(":")
            name = name.strip()
            f = rest.split()
            if len(f) >= 9 and not name.startswith(_SKIP_NET):
                nets[name] = (int(f[0]), int(f[8]))
        return time.time(), disk_r, disk_w, nets

    def sample(self):
        cur = self._read()
        out = {"disk_r": None, "disk_w": None, "net_rx": None, "net_tx": None, "ifaces": []}
        if self.prev:
            dt = cur[0] - self.prev[0]
            if dt > 0:
                mb = 1024 * 1024
                out["disk_r"] = max(0, cur[1] - self.prev[1]) / dt / mb
                out["disk_w"] = max(0, cur[2] - self.prev[2]) / dt / mb
                rx = tx = 0.0
                for name, (r, t) in cur[3].items():
                    pr, pt = self.prev[3].get(name, (r, t))
                    ir, it = max(0, r - pr) / dt / mb, max(0, t - pt) / dt / mb
                    rx, tx = rx + ir, tx + it
                    out["ifaces"].append({"name": name, "rx": rnd(ir, 2), "tx": rnd(it, 2)})
                out["net_rx"], out["net_tx"] = rx, tx
        self.prev = cur
        try:
            st = os.statvfs("/")
            out["disk_total"] = st.f_blocks * st.f_frsize / 2 ** 30
            out["disk_used"] = (st.f_blocks - st.f_bfree) * st.f_frsize / 2 ** 30
        except OSError:
            out["disk_total"] = out["disk_used"] = None
        return out


def read_mem():
    info = {}
    for line in (read_text("/proc/meminfo", "") or "").splitlines():
        key, _, rest = line.partition(":")
        try:
            info[key] = int(rest.split()[0])  # kB
        except (IndexError, ValueError):
            pass
    gib = 1024 * 1024
    total = info.get("MemTotal", 0) / gib
    avail = info.get("MemAvailable", 0) / gib
    return {
        "total": total,
        "used": total - avail,
        "cached": (info.get("Cached", 0) + info.get("Buffers", 0)) / gib,
        "swap_total": info.get("SwapTotal", 0) / gib,
        "swap": (info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / gib,
    }


def read_temps():
    """All readable temperature sensors, name -> deg C."""
    out = {}

    def add(name, value):
        base, i = name, 2
        while name in out:
            name = f"{base} #{i}"
            i += 1
        out[name] = round(value, 1)

    for zone in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        v = num(read_text(zone + "/temp"))
        if v is None or v == 0:
            continue
        v /= 1000.0
        if -30 < v < 150:
            add((read_text(zone + "/type", "") or "").strip() or os.path.basename(zone), v)
    for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        hname = (read_text(hw + "/name", "") or "hwmon").strip()
        for inp in sorted(glob.glob(hw + "/temp*_input")):
            v = num(read_text(inp))
            if v is None or v == 0:
                continue
            v /= 1000.0
            if not -30 < v < 150:
                continue
            label = (read_text(inp[:-6] + "_label", "") or "").strip()
            add(f"{hname} {label or os.path.basename(inp)[:-6]}", v)
    return out


def system_uptime():
    return num((read_text("/proc/uptime", "0") or "0").split()[0]) or 0


# --------------------------------------------------------------------------
# Inference server / model detection
# --------------------------------------------------------------------------

ENGINE_PORTS = {"vLLM": 8000, "SGLang": 30000, "llama.cpp": 8080, "TensorRT-LLM": 8000,
                "Ollama": 11434, "LMDeploy": 23333, "TGI": 80, "Hibana": 8888,
                "Infernix": 8080, "NInfer": 8080}
OWNED_BY = {"vllm": "vLLM", "sglang": "SGLang", "llamacpp": "llama.cpp", "tensorrt_llm": "TensorRT-LLM",
            "trtllm": "TensorRT-LLM", "lmdeploy": "LMDeploy"}

RUNNING = ("vllm:num_requests_running", "sglang:num_running_reqs", "llamacpp:requests_processing",
           "hibana_running", "infernix_requests_running")
WAITING = ("vllm:num_requests_waiting", "sglang:num_queue_reqs", "llamacpp:requests_deferred", "hibana_queued",
           "infernix_requests_waiting")
GEN_TOKENS = ("vllm:generation_tokens_total", "sglang:generation_tokens_total", "llamacpp:tokens_predicted_total",
              "hibana_decode_tokens", "infernix_generation_tokens_total")
PROMPT_TOKENS = ("vllm:prompt_tokens_total", "sglang:prompt_tokens_total", "llamacpp:prompt_tokens_total",
                 "hibana_prefill_tokens", "infernix_prefill_tokens_total")
KV_CACHE = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage",
            "llamacpp:kv_cache_usage_ratio")
KV_USED = ("sglang:num_used_tokens", "llamacpp:kv_cache_tokens")
KV_TOTAL = ("sglang:max_total_num_tokens",)
TTFT_SUM = ("vllm:time_to_first_token_seconds_sum", "sglang:time_to_first_token_seconds_sum",
            "infernix_time_to_first_token_seconds_sum")
TTFT_COUNT = ("vllm:time_to_first_token_seconds_count", "sglang:time_to_first_token_seconds_count",
              "infernix_time_to_first_token_seconds_count")
KV_PAGES = ("infernix_device_kv_used_pages", "infernix_device_kv_capacity_pages")
# Time spent in prefill (exact). Engines without it use time-to-first-token as the prefill time.
PREFILL_TIME = ("vllm:request_prefill_time_seconds_sum", "infernix_request_prefill_time_seconds_sum",
                "infernix_prefill_time_seconds_sum", "llamacpp:prompt_seconds_total")
# Live generation-speed gauges (tok/s). SGLang and llama.cpp only add to their token counters when a
# request finishes, so while a long request runs these gauges are the only live figure.
GEN_RATE = ("sglang:gen_throughput", "llamacpp:predicted_tokens_seconds")
# Engines known to add to token counters only when a request finishes (re-checked live, see _rates).
def _with_ninfer(names):
    """NInfer (which Infernix was forked from) likely uses the same metric names with a ninfer_ prefix."""
    return tuple(names) + tuple("ninfer_" + n[len("infernix_"):] for n in names if n.startswith("infernix_"))


# Prompt-cache reuse: input tokens seen, and how many were served from the cache.
CACHE_IN = ("infernix_prompt_tokens_total", "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total")
CACHE_HIT = ("infernix_prompt_tokens_cached_total", "vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total")
# What each engine's KV-usage figure means:
#   "active"         - only memory held by requests (reusable prefix cache is counted as free)
#   "includes_cache" - also counts reusable cache, so it stays high when idle
KV_SEMANTICS = {"vLLM": "active", "SGLang": "active", "Infernix": "includes_cache", "NInfer": "includes_cache",
                "llama.cpp": "includes_cache"}
# Requests paused/evicted because the KV cache was full.
PREEMPT = ("infernix_preemptions_total", "vllm:num_preemptions_total", "hibana_retractions")
FINISH_ONLY_ENGINES = {"SGLang": ("gen", "prompt"), "llama.cpp": ("gen", "prompt")}
VLLM_CACHE_INFO = "vllm:cache_config_info"
RUNNING, WAITING, GEN_TOKENS, PROMPT_TOKENS = map(_with_ninfer, (RUNNING, WAITING, GEN_TOKENS, PROMPT_TOKENS))
TTFT_SUM, TTFT_COUNT, KV_PAGES, PREFILL_TIME = map(_with_ninfer, (TTFT_SUM, TTFT_COUNT, KV_PAGES, PREFILL_TIME))
CACHE_IN, CACHE_HIT, PREEMPT = map(_with_ninfer, (CACHE_IN, CACHE_HIT, PREEMPT))
REQ_DONE = ("vllm:request_success_total", "hibana_finished", "sglang:num_requests_total")
# Latency histograms (Prometheus _sum/_count/_bucket). Infernix/NInfer names follow vLLM's, unconfirmed.
HIST = {
    "ttft": tuple(n[:-4] for n in TTFT_SUM),
    "itl": _with_ninfer(("vllm:inter_token_latency_seconds", "vllm:time_per_output_token_seconds",
                         "sglang:inter_token_latency_seconds", "sglang:time_per_output_token_seconds",
                         "infernix_inter_token_latency_seconds", "infernix_time_per_output_token_seconds")),
    "e2e": _with_ninfer(("vllm:e2e_request_latency_seconds", "sglang:e2e_request_latency_seconds",
                         "infernix_e2e_request_latency_seconds", "infernix_request_latency_seconds")),
    "prefill": _with_ninfer(("vllm:request_prefill_time_seconds", "infernix_request_prefill_time_seconds")),
    "decode": _with_ninfer(("vllm:request_decode_time_seconds", "infernix_request_decode_time_seconds")),
    "queue": _with_ninfer(("vllm:request_queue_time_seconds", "sglang:queue_time_seconds",
                           "infernix_request_queue_time_seconds", "infernix_queue_time_seconds")),
}
HIST_PARTS = {n + sfx for names in HIST.values() for n in names for sfx in ("_sum", "_count", "_bucket")}
# llama.cpp: total seconds spent generating, gives the per-token latency
GEN_SECONDS = ("llamacpp:tokens_predicted_seconds_total",)
# Speculative decoding: matched by name since engines differ (vLLM spec_decode_*, SGLang spec_accept_length, MTP)
SPEC_RE = re.compile(r"(spec|mtp|draft|eagle)", re.I)
KV_PAGES_USED = tuple(n for n in KV_PAGES if n.endswith("_used_pages"))
KV_PAGES_CAP = tuple(n for n in KV_PAGES if n.endswith("_capacity_pages"))
WANTED = set(RUNNING + WAITING + GEN_TOKENS + PROMPT_TOKENS + KV_CACHE + KV_USED + KV_TOTAL
             + TTFT_SUM + TTFT_COUNT + KV_PAGES + PREFILL_TIME + GEN_RATE + PREEMPT + CACHE_IN + CACHE_HIT + REQ_DONE
             + GEN_SECONDS + (VLLM_CACHE_INFO,)) | HIST_PARTS

_PROM_LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)')
_PROM_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_prom(text):
    out = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = _PROM_LINE.match(line)
        if not m or (m.group(1) not in WANTED and not SPEC_RE.search(m.group(1))):
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        labels = dict(_PROM_LABEL.findall(m.group(2) or ""))
        out.setdefault(m.group(1), []).append((labels, value))
    return out


KV_PAGE_TOKENS = 64  # tokens per Infernix KV page (16,384 pages x 64 = 1,048,576-token capacity); --kv-page-tokens


def metrics_for(metrics, model_id, n_models):
    if not metrics:
        return None

    def pick(names, agg=sum):
        for n in names:
            if n in metrics:
                vals = [v for labels, v in metrics[n]
                        if n_models <= 1 or labels.get("model_name") in (None, model_id)]
                if vals:
                    return agg(vals)
        return None

    out = {"running": pick(RUNNING), "waiting": pick(WAITING), "gen": pick(GEN_TOKENS),
           "prompt": pick(PROMPT_TOKENS), "kv": pick(KV_CACHE, max),
           "kv_used": pick(KV_USED, max), "kv_total": pick(KV_TOTAL, max),
           "ttft_sum": pick(TTFT_SUM), "ttft_count": pick(TTFT_COUNT), "gen_rate": pick(GEN_RATE),
           "preempt": pick(PREEMPT), "cache_in": pick(CACHE_IN), "cache_hit": pick(CACHE_HIT),
           "req_done": pick(REQ_DONE), "prefill_time": pick(PREFILL_TIME), "gen_secs": pick(GEN_SECONDS)}

    def model_rows(n):
        return [(labels, v) for labels, v in metrics.get(n, [])
                if n_models <= 1 or labels.get("model_name") in (None, model_id)]

    hist = {}
    for kind, names in HIST.items():
        for n in names:
            if n + "_count" in metrics:
                buckets = collections.defaultdict(float)
                for labels, v in model_rows(n + "_bucket"):
                    le = labels.get("le")
                    try:
                        buckets[float("inf") if le in ("+Inf", "Inf", "inf") else float(le)] += v
                    except (TypeError, ValueError):
                        pass
                hist[kind] = {"sum": pick((n + "_sum",)), "count": pick((n + "_count",)),
                              "buckets": sorted(buckets.items())}
                break
    out["hist"] = hist
    spec = {}
    for n in metrics:
        if not SPEC_RE.search(n) or n.endswith(("_bucket", "_sum", "_count", "_created")):
            continue
        ln = n.lower()
        vals = [v for _, v in model_rows(n)]
        if not vals:
            continue
        if "accept" in ln and ("len" in ln or "length" in ln):
            spec.setdefault("len", sum(vals) / len(vals))
        elif "accept" in ln and "rate" in ln:
            spec.setdefault("rate", sum(vals) / len(vals))
        elif "accept" in ln and "per_pos" in ln:
            pos = collections.defaultdict(float)
            for labels, v in model_rows(n):
                try:
                    pos[int(labels.get("position", 0))] += v
                except ValueError:
                    pass
            spec["per_pos"] = [pos[i] for i in sorted(pos)]
        elif "accept" in ln:
            spec.setdefault("accepted", sum(vals))
        elif "draft" in ln and "token" in ln:
            spec.setdefault("drafted", sum(vals))
        elif "num_drafts" in ln or ln.endswith("drafts_total"):
            spec.setdefault("drafts", sum(vals))
    out["spec"] = spec
    fin = collections.defaultdict(float)
    for n in REQ_DONE:
        for labels, v in model_rows(n):
            r = (labels.get("finished_reason") or labels.get("finish_reason") or "").lower()
            if r:
                fin["length" if r in ("length", "max_tokens") else "abort" if r.startswith("abort") else
                    "stop" if r in ("stop", "eos", "stop_sequence") else "other"] += v
        if fin:
            break
    out["finish"] = dict(fin)
    if out["kv_total"] is None:
        for labels, _ in metrics.get(VLLM_CACHE_INFO, []):  # vLLM: capacity = blocks * block size
            try:
                out["kv_total"] = float(labels["num_gpu_blocks"]) * float(labels["block_size"])
                break
            except (KeyError, ValueError):
                pass
    used_pages, cap_pages = pick(KV_PAGES_USED, max), pick(KV_PAGES_CAP, max)
    if out["kv"] is None and used_pages is not None and cap_pages:
        out["kv"] = used_pages / cap_pages
        out["kv_pages"] = (used_pages, cap_pages)
        if KV_PAGE_TOKENS:  # also express it in tokens, like vLLM and SGLang
            out["kv_used"], out["kv_total"] = used_pages * KV_PAGE_TOKENS, cap_pages * KV_PAGE_TOKENS
    kv, used, total = out["kv"], out["kv_used"], out["kv_total"]
    if used is None and kv is not None and total:
        out["kv_used"] = kv * total
    elif kv is None and used is not None and total:
        out["kv"] = used / total
    elif total is None and used and kv:
        out["kv_total"] = used / kv
    return None if all(v is None for v in out.values()) else out


def _opt(argv, *names):
    for i, a in enumerate(argv):
        for n in names:
            if a == n and i + 1 < len(argv):
                return argv[i + 1]
            if a.startswith(n + "="):
                return a.split("=", 1)[1]
    return None


def _after(argv, word):
    for i, a in enumerate(argv):
        if os.path.basename(a) == word and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            return argv[i + 1]
    return None


def _port(argv, default, *names):
    value = _opt(argv, *(names or ("--port",)))
    try:
        return int(value) if value else default
    except ValueError:
        return default


def clean_name(name):
    if not name:
        return None
    name = name.strip().strip("'\"")
    if name.startswith(("/", "./", "~")):
        name = os.path.basename(name.rstrip("/")) or name
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    return name


def classify(argv):
    """Recognise an inference-server process from its command line."""
    if not argv:
        return None
    heads = [os.path.basename(a) for a in argv[:3]]
    joined = " ".join(argv)
    if heads[0].startswith("VLLM::"):  # vLLM worker / renamed process
        return {"engine": "vLLM", "worker": True}
    if ("vllm" in heads and "serve" in argv) or "vllm.entrypoints.openai.api_server" in argv:
        model = _opt(argv, "--served-model-name") or _after(argv, "serve") or _opt(argv, "--model")
        return {"engine": "vLLM", "model": model, "port": _port(argv, 8000)}
    if "sglang.launch_server" in argv or ("sglang" in heads and "serve" in argv):
        model = _opt(argv, "--served-model-name") or _opt(argv, "--model-path", "--model")
        return {"engine": "SGLang", "model": model, "port": _port(argv, 30000)}
    if any(h.startswith("llama-server") for h in heads[:2]):
        model = (_opt(argv, "--alias", "-a") or _opt(argv, "-m", "--model")
                 or _opt(argv, "-hf", "--hf-repo", "-mu", "--model-url"))
        return {"engine": "llama.cpp", "model": model, "port": _port(argv, 8080)}
    if "trtllm-serve" in heads:
        model = _after(argv, "trtllm-serve")
        if model == "serve":
            model = _after(argv, "serve")
        return {"engine": "TensorRT-LLM", "model": model, "port": _port(argv, 8000)}
    if any(h.startswith("ninfer-serve") for h in heads[:2]):
        i = next(n for n, h in enumerate(heads[:2]) if h.startswith("ninfer-serve"))
        rest = argv[i + 1:]
        positional = [a for n, a in enumerate(rest) if not a.startswith("-")
                      and not (n and rest[n - 1].startswith("-") and "=" not in rest[n - 1])]
        artifact = next((a for a in rest if not a.startswith("-") and "/" in a), None) or \
            (positional[0] if positional else None)                    # ninfer-serve <artifact> ...
        model = _opt(argv, "--alias", "--served-model-name", "--model-name", "--model") or artifact
        return {"engine": "NInfer", "model": model, "port": _port(argv, 8080),
                "request_log": _opt(argv, "--request-log-jsonl")}
    if any(h.startswith("infernix-serve") for h in heads[:2]):
        model = _opt(argv, "--model", "-m", "--model-path", "--alias", "--served-model-name")
        return {"engine": "Infernix", "model": model, "port": _port(argv, 8080),
                "request_log": _opt(argv, "--request-log-jsonl")}
    if "hibana" in heads and "serve" in argv:
        return {"engine": "Hibana", "model": _after(argv, "serve"), "port": _port(argv, 8888)}
    if heads[0] == "ollama" and len(argv) > 1 and argv[1] == "serve":
        return {"engine": "Ollama", "model": None, "port": 11434}
    if "text-generation-launcher" in heads:
        return {"engine": "TGI", "model": _opt(argv, "--model-id"), "port": _port(argv, 80)}
    if "lmdeploy" in heads and "api_server" in argv:
        return {"engine": "LMDeploy", "model": _opt(argv, "--model-name") or _after(argv, "api_server"),
                "port": _port(argv, 23333, "--server-port")}
    return None


def ollama_port(pid):
    env = read_text(f"/proc/{pid}/environ", "") or ""
    for item in env.split("\0"):
        if item.startswith("OLLAMA_HOST="):
            m = re.search(r":(\d+)\s*/?$", item.split("=", 1)[1])
            if m:
                return int(m.group(1))
    return 11434


def process_table():
    """pid -> (ppid, argv, rss_bytes)"""
    page = os.sysconf("SC_PAGE_SIZE")
    procs = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        stat = read_text(f"/proc/{d}/stat")
        if not stat:
            continue
        try:
            fields = stat.rsplit(")", 1)[1].split()
            ppid, rss = int(fields[1]), int(fields[21]) * page
        except (IndexError, ValueError):
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                raw = f.read()
        except OSError:
            raw = b""
        argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
        procs[int(d)] = (ppid, argv, rss)
    return procs


def probe(base):
    """Ask a URL what it serves. None when nothing is listening."""
    status, body = http_get(base + "/v1/models")
    if status is None:
        return None
    info = {"engine": None, "models": [], "auth": status in (401, 403), "metrics": None, "ollama": {}}
    if status == 200:
        try:
            for d in json.loads(body).get("data") or []:
                if isinstance(d, dict) and d.get("id"):
                    info["models"].append(str(d["id"]))
                    owner = str(d.get("owned_by", "")).lower()
                    if owner in OWNED_BY:
                        info["engine"] = OWNED_BY[owner]
        except (ValueError, AttributeError):
            pass
    if info["engine"] is None:
        st, b = http_get(base + "/api/ps")
        if st == 200:
            try:
                j = json.loads(b)
                if isinstance(j, dict) and "models" in j:
                    info["engine"], info["models"] = "Ollama", []
                    for m in j.get("models") or []:
                        name = m.get("name") or m.get("model")
                        if name:
                            info["models"].append(name)
                            info["ollama"][name] = m
            except ValueError:
                pass
    if info["engine"] != "Ollama":
        st, b = http_get(base + "/metrics")
        parsed = parse_prom(b) if st == 200 and b else {}
        if parsed:  # Hibana prints plain "name value" lines without # TYPE headers
            info["metrics"] = parsed
            if any(k.startswith("infernix_") for k in parsed):
                info["engine"] = "Infernix"  # its /v1/models may look vLLM-like; the metrics say otherwise
            elif any(k.startswith("ninfer_") for k in parsed):
                info["engine"] = "NInfer"
            if info["engine"] is None:
                for prefix, engine in (("vllm:", "vLLM"), ("sglang:", "SGLang"), ("llamacpp:", "llama.cpp"),
                                       ("hibana_", "Hibana")):
                    if any(k.startswith(prefix) for k in info["metrics"]):
                        info["engine"] = engine
                        break
    return info


_DOCKER_PORT = re.compile(r":(\d+)->\d+/tcp")


def docker_containers():
    """Running containers: host port -> {id, name, image} (docker compose / docker run -p)."""
    if not shutil.which("docker"):
        return {}
    try:
        out = subprocess.run(["docker", "ps", "--no-trunc", "--format", "{{.ID}}|{{.Names}}|{{.Image}}|{{.Ports}}"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return {}
    ports = {}
    for line in out.splitlines():
        parts = line.split("|", 3)
        if len(parts) == 4:
            info = {"id": parts[0], "name": parts[1], "image": parts[2]}
            for p in _DOCKER_PORT.findall(parts[3]):
                ports[int(p)] = info
    return ports


_CGROUP_ID = re.compile(r"(?:docker[-/]|/docker/)([0-9a-f]{64})")


def container_of(pid):
    """Docker container id a host process belongs to, from its cgroup."""
    m = _CGROUP_ID.search(read_text(f"/proc/{pid}/cgroup", "") or "")
    return m.group(1) if m else None


def docker_inspect(cid):
    try:
        out = subprocess.run(["docker", "inspect", "--format", "{{.Name}}|{{.Config.Image}}", cid],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        name, image = out.split("|", 1)
        return {"id": cid, "name": name.lstrip("/"), "image": image}
    except Exception:
        return {"id": cid, "name": cid[:12], "image": None}


# Launch settings worth showing, by the flags engines use for them
SETTING_FLAGS = (
    ("Context length", ("--max-model-len", "--context-length", "--ctx-size", "-c", "--max-seq-len",
                        "--max-context-len", "--max-context")),
    ("Max batch (request slots)", ("--max-num-seqs", "--max-running-requests", "--parallel", "-np",
                                   "--max-batch-size", "--max-concurrency", "--max-num-requests")),
    ("KV capacity", ("--kv-capacity", "--kv-cache-tokens", "--max-total-tokens", "--num-gpu-blocks-override")),
    ("Quantization", ("--quantization", "-q", "--quant")),
    ("Weights dtype", ("--dtype",)),
    ("KV cache dtype", ("--kv-cache-dtype", "--cache-type-k", "-ctk", "--kv-dtype")),
    ("Tensor parallel", ("--tensor-parallel-size", "-tp", "--tp-size", "--tp")),
    ("GPU memory share", ("--gpu-memory-utilization", "--mem-fraction-static")),
    ("Prefill chunk", ("--max-num-batched-tokens", "--chunked-prefill-size", "--prefill-chunk",
                       "--prefill-chunk-size", "--ubatch-size", "-ub")),
    ("Speculative decoding", ("--speculative-config", "--speculative-algorithm", "--speculative-algo",
                              "--model-draft", "-md", "--draft-model", "--num-speculative-tokens", "--mtp",
                              "--spec", "--speculative")),
    ("Expert parallel", ("--ep-size", "--expert-parallel-size")),
)
BOOL_FLAGS = ("--enable-prefix-caching", "--no-enable-prefix-caching", "--disable-radix-cache", "--enforce-eager",
              "--enable-chunked-prefill", "--enable-expert-parallel", "--flash-attn", "-fa", "--cpu-moe", "-cmoe",
              "--enable-mtp", "--trust-remote-code")
_MOE_NAME = re.compile(r"(?i)(\bA\d+(?:\.\d+)?B\b|[-_]A\d+(?:\.\d+)?B|moe|mixtral|deepseek|gpt-oss|qwen3-next|"
                       r"flash-next|qwen3\.\d-flash|glm-4\.[56]|kimi|ernie-4\.5)")


def flag_values(argv, names):
    vals = []
    for i, a in enumerate(argv):
        for n in names:
            if a == n and i + 1 < len(argv):
                vals.append(argv[i + 1])
            elif a.startswith(n + "="):
                vals.append(a.split("=", 1)[1])
    return vals


def launch_settings(argv):
    out = []
    for label, names in SETTING_FLAGS:
        v = flag_values(argv, names)
        if v:
            out.append([label, v[-1][:200]])
    flags = [a for a in argv if a.split("=", 1)[0] in BOOL_FLAGS]
    return out, flags


def expert_placement(argv, name):
    """Where a mixture-of-experts model's experts live, from its launch flags."""
    text = " ".join([name or ""] + list(argv))
    n_cpu = flag_values(argv, ("--n-cpu-moe", "-ncmoe"))
    all_cpu = any(a in ("--cpu-moe", "-cmoe") for a in argv)
    ot = [v for v in flag_values(argv, ("-ot", "--override-tensor")) if "exps" in v.lower()]
    offload_gb = flag_values(argv, ("--cpu-offload-gb",))
    other = [a for a in argv if a.startswith("--") and re.search(r"moe|expert", a, re.I)
             and a.split("=", 1)[0] not in ("--n-cpu-moe", "--cpu-moe", "--enable-expert-parallel")]
    moe = bool(_MOE_NAME.search(text)) or bool(n_cpu or all_cpu or ot)
    if not moe and not offload_gb:
        return None
    if all_cpu:
        return {"moe": True, "placement": "CPU", "detail": "all expert weights on the CPU (--cpu-moe)"}
    if n_cpu:
        return {"moe": True, "placement": "split",
                "detail": f"experts of the first {n_cpu[-1]} layers on the CPU (--n-cpu-moe), the rest on the GPU"}
    if ot:
        cpu = [v for v in ot if v.lower().endswith("=cpu")]
        if cpu:
            return {"moe": True, "placement": "split" if len(cpu) < len(ot) else "CPU",
                    "detail": "experts matching " + ", ".join(v.split("=")[0] for v in cpu) + " on the CPU (-ot)"}
    if offload_gb and offload_gb[-1] not in ("0", "0.0"):
        return {"moe": moe, "placement": "split",
                "detail": f"{offload_gb[-1]} GB of weights offloaded to host memory (--cpu-offload-gb)"}
    detail = "all experts on the GPU (no CPU-offload flags)"
    if other:
        detail += " · engine flags: " + " ".join(other[:4])
    return {"moe": True, "placement": "GPU", "detail": detail}


def engine_details(base, engine):
    """Version and limits the server reports about itself."""
    out = {"version": None, "ctx": None, "slots": None, "reported": []}
    if not base:
        return out

    def get(path):
        st, body = http_get(base + path, timeout=2)
        if st == 200 and body:
            try:
                return json.loads(body)
            except ValueError:
                return None
        return None
    v = get("/version")
    if isinstance(v, dict):
        out["version"] = v.get("version")
    models = get("/v1/models")
    if isinstance(models, dict):
        for d in models.get("data") or []:
            if isinstance(d, dict) and d.get("max_model_len"):
                out["ctx"] = d["max_model_len"]
                break
    if engine == "SGLang":
        info = get("/get_server_info") or get("/server_info")
        if isinstance(info, dict):
            out["version"] = out["version"] or info.get("version")
            out["ctx"] = out["ctx"] or info.get("context_length")
            out["slots"] = info.get("max_running_requests")
            for k in ("max_total_num_tokens", "tp_size", "quantization", "kv_cache_dtype", "chunked_prefill_size",
                      "speculative_algorithm", "speculative_num_draft_tokens", "mem_fraction_static",
                      "disable_radix_cache", "dtype", "attention_backend"):
                if info.get(k) not in (None, "", False):
                    out["reported"].append([k.replace("_", " "), str(info[k])[:120]])
    if engine == "llama.cpp":
        props = get("/props")
        if isinstance(props, dict):
            out["version"] = out["version"] or props.get("build_info")
            out["slots"] = props.get("total_slots")
            dgs = props.get("default_generation_settings") or {}
            out["ctx"] = out["ctx"] or dgs.get("n_ctx") or props.get("n_ctx")
            if props.get("model_path"):
                out["reported"].append(["model path", str(props["model_path"])[:200]])
    return out


def tail_file(path, lines):
    with open(path, "rb") as f:
        f.seek(0, 2)
        end, data = f.tell(), b""
        while end > 0 and data.count(b"\n") <= lines and len(data) < 4 * 1024 * 1024:
            step = min(65536, end)
            end -= step
            f.seek(end)
            data = f.read(step) + data
    return data.decode("utf-8", "replace").splitlines()[-lines:]


def parse_ports(spec):
    ports = set()
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            ports.update(range(int(a), int(b) + 1))
        else:
            ports.add(int(part))
    return ports


def parse_endpoints(items):
    out = []
    for item in items or []:
        label, url = (item.split("=", 1) if "=" in item and not item.startswith("http") else (None, item))
        url = url.strip().rstrip("/")
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        out.append((label.strip() if label else None, url))
    return out


def _find_key(obj, name):
    """Depth-first search for a key in nested JSON; prefers the copy under a 'hybrid' object."""
    if isinstance(obj, dict):
        hybrid = obj.get("hybrid")
        if isinstance(hybrid, dict) and name in hybrid:
            return hybrid[name]
        if name in obj:
            return obj[name]
        for v in obj.values():
            found = _find_key(v, name)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_key(v, name)
            if found is not None:
                return found
    return None


class JsonlTail:
    """Follows Infernix's --request-log-jsonl file and keeps the latest cache-occupancy figures."""

    def __init__(self, path):
        self.path, self.pos, self.ino, self.buf = path, None, None, b""
        self.evictable, self.seen_at, self.error = None, 0.0, None

    def poll(self):
        try:
            st = os.stat(self.path)
            if self.pos is None:                       # first read: start near the end
                self.pos, self.ino = max(0, st.st_size - 512 * 1024), st.st_ino
            elif st.st_ino != self.ino or st.st_size < self.pos:   # rotated or truncated
                self.pos, self.ino, self.buf = 0, st.st_ino, b""
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read(8 * 1024 * 1024)
            self.pos += len(data)
            self.error = None
        except OSError as e:
            self.error = e.strerror or str(e)
            return
        lines = (self.buf + data).split(b"\n")
        self.buf = lines.pop()
        for line in lines:
            if b"evictable_blocks" not in line:
                continue
            try:
                value = _find_key(json.loads(line), "evictable_blocks")
            except ValueError:
                continue
            if isinstance(value, (int, float)):
                self.evictable, self.seen_at = float(value), time.time()

    def fresh_evictable(self, max_age=30.0):
        return self.evictable if self.evictable is not None and time.time() - self.seen_at <= max_age else None


class ModelTracker:
    """Finds inference servers (by process and by probing ports) and reads their metrics."""

    def __init__(self, args, events):
        self.args = args
        self.events = events
        self.lock = threading.Lock()
        self.models = {}
        self.counters = {}
        self.last_act = {}
        self.last_ttft = {}
        self.stalled = {}
        self.finish_only = set()
        self.finish_hits = {}
        self.seeded = set()
        self.tails = {}
        self.last_reuse = {}
        self.last_lat = {}
        self.last_spec = {}
        self.prefill_acc = {}      # key -> [tokens, seconds, first_ts] waiting to become one speed reading
        self.last_prefill = {}     # key -> (speed tok/s, tokens, seconds, ts)
        self.infernix_logs = {}       # port (or None = any) -> path, from --infernix-log
        for item in getattr(args, "infernix_log", None) or []:
            port, _, path = item.rpartition("=") if "=" in item else ("", "", item)
            self.infernix_logs[int(port) if port.isdigit() else None] = os.path.expanduser(path)
        self.gpu_mem = {}
        self.gpu_procs = {}
        self.pid_model = {}
        self.gpu_mem_ts = 0
        self.docker_ports = set()
        self.docker_map = {}
        self.engine_info = {}     # key -> launch command, settings, version, container ...
        self.container_cache = {}
        self.docker_ts = 0
        self.first = True
        self.scan_ports = parse_ports(args.scan_ports)
        self.extra = parse_endpoints(args.endpoint)

    def snapshot(self):
        with self.lock:
            return [dict(m) for m in self.models.values()]

    def _event(self, ts, kind, key, text):
        self.events.put((ts, kind, key, text))

    def _rates(self, entry, mt, now):
        if not mt:
            return
        entry.update(running=mt["running"], waiting=mt["waiting"], kv=mt["kv"], kv_pages=mt.get("kv_pages"),
                     kv_used=mt["kv_used"], kv_total=mt["kv_total"], probe_ts=now)
        key = entry["key"]
        if key not in self.seeded:
            self.seeded.add(key)
            for f in FINISH_ONLY_ENGINES.get(entry.get("engine"), ()):
                self.finish_only.add((key, f))
        signal = (mt["running"] or 0) > 0
        prev = self.counters.get(key)
        if prev and now > prev["ts"]:
            dt = now - prev["ts"]
            for field, out in (("gen", "gen_tps"), ("prompt", "prompt_tps")):
                if mt[field] is not None and prev[field] is not None:
                    delta = mt[field] - prev[field]
                    entry[out] = max(0.0, delta) / dt
                    signal = signal or delta > 0
            if None not in (mt["ttft_sum"], mt["ttft_count"], prev["ttft_sum"], prev["ttft_count"]):
                n = mt["ttft_count"] - prev["ttft_count"]
                if n > 0:  # mean TTFT of the requests that started since the last check
                    entry["ttft_new"] = max(0.0, mt["ttft_sum"] - prev["ttft_sum"]) / n
                    entry["ttft_n"] = n
                    self.last_ttft[key] = entry["ttft_new"]
        running_n = mt["running"] or 0
        running = running_n > 0
        prev_running = prev.get("running", 0) if prev else 0

        def delta(field):
            if prev and mt[field] is not None and prev.get(field) is not None:
                return mt[field] - prev[field]
            return None

        # Some engines (SGLang, llama.cpp) add to their token counters only when a request finishes.
        # Detect it: a counter that stayed flat for 2+ checks while busy, then jumped exactly as a request
        # ended. Once confirmed, rates from that counter are not shown (they would be 0 while running and a
        # false spike at the end); a live gauge is used instead where the engine has one.
        for field, out in (("gen", "gen_tps"), ("prompt", "prompt_tps")):
            d = delta(field)
            skey = (key, field)
            stall = self.stalled.get(skey, 0)
            if d is not None and d > 0:
                if stall >= 2 and running_n < prev_running:
                    entry[out] = 0.0                     # a jump at request end is not a real rate
                    self.finish_hits[skey] = self.finish_hits.get(skey, 0) + 1
                    if self.finish_hits[skey] >= 2:      # seen on two requests: confirmed
                        self.finish_only.add(skey)
                elif running and prev_running and running_n >= prev_running:
                    self.finish_only.discard(skey)       # counter moves mid-request: it is live after all
                    self.finish_hits[skey] = 0
            stall = stall + 1 if running and d == 0 else 0
            self.stalled[skey] = stall
            if skey in self.finish_only or stall >= 2:
                entry[out] = None
                entry[field + "_pending"] = True
        if mt.get("gen_rate") is not None:
            # Live gauge: use it while requests run; it is not reset when idle, so ignore it then.
            entry["gen_tps"] = max(0.0, mt["gen_rate"]) if running else 0.0
            entry["gen_pending"] = False
            entry["gen_source"] = "gauge"
        else:
            entry["gen_source"] = "counter"
        if (key, "gen") in self.finish_only and not running and entry["gen_source"] == "counter":
            entry["gen_tps"], entry["gen_pending"] = 0.0, False      # idle: 0 is accurate
        if (key, "prompt") in self.finish_only and not running:
            entry["prompt_tps"], entry["prompt_pending"] = 0.0, False
        entry["finish_only"] = sorted(f for (k, f) in self.finish_only if k == key)
        entry["has_cache_reuse"] = mt.get("cache_in") is not None and mt.get("cache_hit") is not None
        if entry["has_cache_reuse"] and prev and prev.get("cache_in") is not None and prev.get("cache_hit") is not None:
            d_in, d_hit = mt["cache_in"] - prev["cache_in"], mt["cache_hit"] - prev["cache_hit"]
            if d_in > 0 and d_hit >= 0:
                entry["cache_in_new"], entry["cache_hit_new"] = d_in, min(d_hit, d_in)
                self.last_reuse[key] = min(d_hit, d_in) / d_in
        entry["cache_reuse_last"] = self.last_reuse.get(key)

        # Read = all input taken in (incl. cache hits); Prefill = input actually processed.
        def cdelta(field):
            if prev and mt.get(field) is not None and prev.get(field) is not None:
                d = mt[field] - prev[field]
                return d if d >= 0 else None   # negative: server restarted
            return None
        dt = now - prev["ts"] if prev else None
        d_in, d_hit = cdelta("cache_in"), cdelta("cache_hit")
        prompt_rate = entry.get("prompt_tps")
        pending = entry.get("prompt_pending")
        if pending:
            entry["read_tps"] = entry["prefill_tps"] = None
        else:
            entry["read_tps"] = d_in / dt if d_in is not None and dt else prompt_rate
            if entry.get("engine") in ("Infernix", "NInfer") or d_in is None:
                entry["prefill_tps"] = prompt_rate          # their prompt counter is already "processed"
            else:
                entry["prefill_tps"] = max(0.0, d_in - (d_hit or 0)) / dt if dt else None
        # Prefill amount: input tokens actually computed (cache hits excluded).
        d_prompt = cdelta("prompt")
        if entry.get("engine") in ("Infernix", "NInfer") or d_in is None:
            d_pf = d_prompt                       # their prompt counter already excludes cache hits
        else:
            d_pf = max(0.0, d_in - (d_hit or 0))
        entry["prefill_new"] = d_pf          # 0 when idle, None when unknown
        # Prefill speed: tokens computed / time spent computing them, per request rather than averaged
        # over the check interval. The engine's prefill timer if it has one, else time to first token.
        d_time = cdelta("prefill_time")
        source = "prefill timer" if mt.get("prefill_time") is not None else (
            "time to first token" if mt.get("ttft_sum") is not None else None)
        if d_time is None and source == "time to first token":
            d_time = cdelta("ttft_sum")
        entry["prefill_speed_source"] = source
        if source:
            acc = self.prefill_acc.get(key)
            if acc and now - acc[2] > 60:            # one side never arrived: drop it
                acc = None
            if (d_pf or 0) > 0 or (d_time or 0) > 0:
                acc = acc or [0.0, 0.0, now]
                acc[0] += d_pf or 0
                acc[1] += d_time or 0
            finish_only = (key, "prompt") in self.finish_only
            if acc and acc[0] > 0 and acc[1] > 0 and (not finish_only or running_n < prev_running or not running):
                speed = acc[0] / acc[1]
                self.last_prefill[key] = (speed, acc[0], acc[1], now)
                entry["prefill_speed_new"], entry["prefill_tok_new"] = speed, acc[0]
                acc = None
            self.prefill_acc[key] = acc
        lp = self.last_prefill.get(key)
        entry["prefill_speed"], entry["prefill_last_tokens"], entry["prefill_last_s"], entry["prefill_last_ts"] = \
            lp if lp else (None, None, None, None)
        # Latency: mean of the requests/tokens observed since the last check, from the engine's histograms.
        hist, phist = mt.get("hist") or {}, (prev or {}).get("hist") or {}
        lat = self.last_lat.setdefault(key, {})
        hd = {}
        for kind, h in hist.items():
            p = phist.get(kind)
            if not p or h["count"] is None or p["count"] is None or h["sum"] is None or p["sum"] is None:
                continue
            n = h["count"] - p["count"]
            if n <= 0:
                continue
            pb = dict(p["buckets"])
            hd[kind] = {"n": n, "mean": max(0.0, h["sum"] - p["sum"]) / n,
                        "buckets": [(le, v - pb.get(le, 0)) for le, v in h["buckets"]]}
            if kind in ("itl", "e2e", "queue"):
                entry[kind + "_new"], entry[kind + "_n"] = hd[kind]["mean"], n
                lat[kind] = hd[kind]["mean"]
        d_gen_tok = cdelta("gen")
        itl_src = "engine" if "itl" in hist else None
        if "itl" not in hist and mt.get("gen_secs") is not None:
            itl_src = "engine"
            d_secs = cdelta("gen_secs")
            if d_secs and d_gen_tok:
                entry["itl_new"], entry["itl_n"] = d_secs / d_gen_tok, d_gen_tok
                lat["itl"] = entry["itl_new"]
        if itl_src is None and running_n > 0 and (entry.get("gen_tps") or 0) > 0:
            itl_src = "estimated"           # each of N streams gets one token per N/tok_s seconds
            entry["itl_new"] = min(running_n, max(1, running_n)) / entry["gen_tps"]
            entry["itl_n"] = d_gen_tok or 1
            lat["itl"] = entry["itl_new"]
        if itl_src is None and lat.get("itl") is not None:
            itl_src = "estimated"
        entry["itl_source"] = itl_src
        entry["itl_last"], entry["e2e_last"], entry["queue_last"] = lat.get("itl"), lat.get("e2e"), lat.get("queue")

        # SLO goodput: requests that met the TTFT target, scaled by the share of tokens within the ITL target.
        def within(h, target_s):
            ok = 0.0
            for le, v in h["buckets"]:
                if le <= target_s + 1e-9:
                    ok = v
            return min(ok, h["n"])
        slo_ttft, slo_itl = self.args.slo_ttft_ms / 1000.0, self.args.slo_itl_ms / 1000.0
        t_ok = t_n = None
        if "ttft" in hd and hd["ttft"]["buckets"]:
            t_n, t_ok = hd["ttft"]["n"], within(hd["ttft"], slo_ttft)
        elif entry.get("ttft_new") is not None:
            t_n = entry["ttft_n"]
            t_ok = t_n if entry["ttft_new"] <= slo_ttft else 0.0
        i_ok = i_tot = None
        if "itl" in hd and hd["itl"]["buckets"]:
            i_tot, i_ok = hd["itl"]["n"], within(hd["itl"], slo_itl)
        elif entry.get("itl_new") is not None:
            i_tot = entry["itl_n"]
            i_ok = i_tot if entry["itl_new"] <= slo_itl else 0.0
        entry["slo_ok"], entry["slo_n"], entry["itl_ok"], entry["itl_tot"] = t_ok, t_n, i_ok, i_tot
        entry["slo_good"] = (t_ok * (i_ok / i_tot if i_tot else 1.0)) if t_n else None
        entry["slo_exact"] = bool("ttft" in hd and hd["ttft"]["buckets"])

        # Speculative decoding: share of drafted tokens accepted, and tokens gained per draft.
        spec, pspec = mt.get("spec") or {}, (prev or {}).get("spec") or {}
        entry["has_spec"] = bool(spec)
        sp = self.last_spec.setdefault(key, {})
        if spec:
            d_acc = spec["accepted"] - pspec["accepted"] if "accepted" in spec and "accepted" in pspec else None
            d_dt = spec["drafted"] - pspec["drafted"] if "drafted" in spec and "drafted" in pspec else None
            d_dr = spec["drafts"] - pspec["drafts"] if "drafts" in spec and "drafts" in pspec else None
            if d_acc is not None and d_acc >= 0 and d_dt and d_dt > 0:
                entry["spec_acc_new"], entry["spec_draft_new"] = d_acc, d_dt
                sp["rate"] = d_acc / d_dt
                if d_dr and d_dr > 0:
                    entry["spec_drafts_new"] = d_dr
                    sp["len"] = 1 + d_acc / d_dr
            if spec.get("len") is not None and running:
                sp["len"] = spec["len"]
                entry["spec_len_gauge"] = spec["len"]
            if spec.get("rate") is not None and running:
                sp["rate"] = spec["rate"] if spec["rate"] <= 1 else spec["rate"] / 100
        entry["spec_rate"], entry["spec_len"] = sp.get("rate"), sp.get("len")
        if spec.get("per_pos") and spec.get("drafts"):          # cumulative since the engine started
            entry["spec_pos"] = [round(100 * v / spec["drafts"], 1) for v in spec["per_pos"][:8]]
        for kind in ("prefill", "decode"):
            if kind in hd:
                entry[kind + "_t_new"], entry[kind + "_t_n"] = hd[kind]["mean"], hd[kind]["n"]
        fin, pfin = mt.get("finish") or {}, (prev or {}).get("finish") or {}
        for r in ("stop", "length", "abort"):
            if r in fin and r in pfin and fin[r] - pfin[r] > 0:
                entry["fin_" + r] = fin[r] - pfin[r]

        # Token usage and request count for this check (counters, so finish-only engines count too)
        d_gen = cdelta("gen")
        d_req = cdelta("ttft_count")
        if d_req is None:
            d_req = cdelta("req_done")
        entry["tok_in_new"] = d_in if d_in is not None else d_prompt
        entry["tok_out_new"] = d_gen
        entry["req_new"] = d_req
        entry["has_usage"] = mt.get("gen") is not None
        entry["has_preempt"] = mt.get("preempt") is not None
        entry["preempt_total"] = mt.get("preempt")
        if prev and mt.get("preempt") is not None and prev.get("preempt") is not None:
            pd = mt["preempt"] - prev["preempt"]
            if pd > 0:   # (a negative delta means the server restarted)
                entry["preempt_new"] = pd
                n = int(pd)
                self._event(now, "preempt", key, f"{entry['name']}: KV cache full, {n} request{'s' if n != 1 else ''} "
                                                 f"paused (preemption)")
        self.counters[key] = {"ts": now, "gen": mt["gen"], "prompt": mt["prompt"], "running": running_n,
                              "preempt": mt.get("preempt"), "cache_in": mt.get("cache_in"),
                              "cache_hit": mt.get("cache_hit"), "req_done": mt.get("req_done"),
                              "ttft_sum": mt["ttft_sum"], "ttft_count": mt["ttft_count"],
                              "prefill_time": mt.get("prefill_time"), "gen_secs": mt.get("gen_secs"),
                              "hist": mt.get("hist"), "spec": mt.get("spec"), "finish": mt.get("finish")}
        entry["ttft_last"] = self.last_ttft.get(key)
        if signal:
            self.last_act[key] = now
        entry["last_activity"] = self.last_act.get(key)

    def _describe(self, e, procs, now):
        """Launch command, settings, version, container and expert placement (refreshed every 5 minutes)."""
        key, pid = e["key"], e.get("pid")
        info = self.engine_info.get(key)
        if info and info.get("pid") == pid and now - info["ts"] < 300:
            e["brief"] = info["brief"]
            return
        argv = procs[pid][1] if pid in procs else []
        cid = container_of(pid) if pid else None
        container = None
        if cid:
            container = self.container_cache.get(cid) or self.container_cache.setdefault(cid, docker_inspect(cid))
        elif e.get("port") in self.docker_map and (e.get("base") or "").startswith("http://127.0.0.1"):
            container = self.docker_map[e["port"]]
        settings, flags = launch_settings(argv)
        det = engine_details(e.get("base"), e.get("engine")) if e.get("status") == "ready" else {}
        lookup = dict(settings)
        max_batch = det.get("slots") or lookup.get("Max batch (request slots)")
        try:
            max_batch = int(float(max_batch)) if max_batch is not None else None
        except ValueError:
            max_batch = None
        spec_cfg = lookup.get("Speculative decoding") or next(
            (v for k, v in det.get("reported", []) if k == "speculative algorithm"), None)
        experts = expert_placement(argv, e.get("name"))
        brief = {"max_batch": max_batch, "ctx": det.get("ctx") or lookup.get("Context length"),
                 "spec_configured": spec_cfg, "experts": experts, "version": det.get("version"),
                 "container": container["name"] if container else None}
        self.engine_info[key] = {
            "ts": now, "pid": pid, "key": key, "name": e["name"], "engine": e["engine"], "port": e.get("port"),
            "base": e.get("base"), "command": argv, "settings": settings, "flags": flags,
            "reported": det.get("reported", []), "version": det.get("version"), "container": container,
            "brief": brief}
        e["brief"] = brief

    def _log_for(self, entry, cand):
        """Infernix request-log path for this server: --infernix-log, else its own --request-log-jsonl."""
        path = self.infernix_logs.get(entry.get("port")) or self.infernix_logs.get(None)
        candidates = [path] if path else []
        own = cand.get("request_log") if cand else None
        if own:
            candidates.append(own)
            if cand.get("pid") and own.startswith("/"):
                candidates.append(f"/proc/{cand['pid']}/root{own}")   # inside a container
        for c in candidates:
            if os.access(c, os.R_OK):
                return c
        return candidates[0] if candidates else None

    def _kv_split(self, entry, mt, cand):
        """Work out how much of the KV cache is held by requests (active) vs reusable cache."""
        if not mt or mt.get("kv") is None:
            return
        meaning = KV_SEMANTICS.get(entry.get("engine"))
        entry["kv_meaning"] = meaning
        if meaning == "active":
            # the engine already excludes reusable cache from its figure
            entry["kv_split"] = "engine"
            return
        if meaning != "includes_cache":
            return                      # unknown engine: show its figure as-is, no claims
        used = mt["kv"]
        in_flight = (mt.get("running") or 0) + (mt.get("waiting") or 0)
        active, source, tail, path = None, None, None, None
        if entry.get("engine") in ("Infernix", "NInfer") and mt.get("kv_pages"):
            path = self._log_for(entry, cand)
            if path:
                tail = self.tails.get(path) or self.tails.setdefault(path, JsonlTail(path))
                tail.poll()
            evictable = tail.fresh_evictable() if tail else None
            pages_used, cap = mt["kv_pages"]
            if evictable is not None and cap:
                ev_pages = evictable * 64 / KV_PAGE_TOKENS if KV_PAGE_TOKENS else evictable
                active, source = (0.0 if in_flight == 0 else max(0.0, pages_used - ev_pages) / cap), "log"
        if active is None and in_flight == 0:
            active, source = 0.0, "idle"    # no request holds memory, so everything used is cache
        entry["kv_split"] = source
        entry["kv_log"] = path
        entry["kv_log_error"] = tail.error if tail else None
        if active is not None:
            entry["kv_active"] = min(1.0, active)
            entry["kv_cache"] = max(0.0, used - active)

    def discover(self):
        now = time.time()
        if now - self.gpu_mem_ts >= 5:
            self.gpu_procs = gpu_processes()
            self.gpu_mem = gpu_process_memory(self.gpu_procs)
            self.gpu_mem_ts = now
        if now - self.docker_ts >= 10:
            self.docker_map = docker_containers()
            self.docker_ports = set(sorted(self.docker_map)[:40])
            self.docker_ts = now
        procs = process_table()
        children = collections.defaultdict(list)
        for pid, (ppid, _, _) in procs.items():
            children[ppid].append(pid)

        cands, workers = [], []
        for pid, (ppid, argv, _) in procs.items():
            c = classify(argv)
            if not c:
                continue
            if c.get("worker"):
                workers.append(pid)
                continue
            if c["engine"] == "Ollama":
                c["port"] = ollama_port(pid)
            c.update(pid=pid, ppid=ppid, model=clean_name(c.get("model")))
            cands.append(c)
        # keep only the top process of each server (children often share the command line)
        key_of = {c["pid"]: (c["engine"], c["port"]) for c in cands}
        cands = [c for c in cands if key_of.get(c["ppid"]) != (c["engine"], c["port"])]
        if workers and not any(c["engine"] == "vLLM" for c in cands):
            wset = set(workers)
            for p in [w for w in workers if procs[w][0] not in wset][:1]:
                cands.append({"engine": "vLLM", "model": None, "port": None, "pid": p, "ppid": procs[p][0]})

        def tree(root):
            out, stack = [], [root]
            while stack:
                p = stack.pop()
                out.append(p)
                stack.extend(children.get(p, ()))
            return out

        for c in cands:
            pids = tree(c["pid"])
            c["tree"] = pids
            c["rss_gb"] = sum(procs[p][2] for p in pids if p in procs) / 2 ** 30
            g = sum(self.gpu_mem.get(p, 0) for p in pids)
            c["gpu_mem_gb"] = g / 1024 if g else None

        targets = {}
        ports = set(self.scan_ports) | self.docker_ports
        for c in cands:
            ports.add(c["port"] or ENGINE_PORTS.get(c["engine"], 8000))
        ports.discard(self.args.port)
        for p in sorted(ports):
            targets[f"http://127.0.0.1:{p}"] = None
        for label, url in self.extra:
            targets[url] = label

        entries, matched = {}, set()
        for base, label in targets.items():
            info = probe(base)
            if info is None:
                continue
            u = urlparse(base)
            port = u.port or (443 if u.scheme == "https" else 80)
            local = u.hostname in ("127.0.0.1", "localhost", "::1")
            cand = next((c for c in cands
                         if local and (c["port"] or ENGINE_PORTS.get(c["engine"])) == port), None)
            engine = info["engine"] or (cand["engine"] if cand else None)
            ids = list(info["models"])
            if not ids and cand and cand["model"] and engine != "Ollama":
                ids = [cand["model"]]
            if not ids:
                continue
            engine = engine or "OpenAI-compatible"
            if cand:
                matched.add(cand["pid"])
            for mid in ids:
                name = label if (label and len(ids) == 1) else (clean_name(mid) or mid)
                key = f"{engine}|{name}|{port}"
                mt = metrics_for(info["metrics"], mid, len(ids))
                e = {"key": key, "engine": engine, "name": name, "port": port, "base": base,
                     "status": "ready", "has_metrics": mt is not None, "auth": info["auth"],
                     "pid": None, "rss_gb": None, "gpu_mem_gb": None, "running": None, "waiting": None,
                     "kv": None, "gen_tps": None, "prompt_tps": None, "last_activity": None,
                     "kv_used": None, "kv_total": None, "ttft_new": None, "ttft_n": None,
                     "ttft_last": None, "probe_ts": None, "kv_active": None, "kv_cache": None,
                     "kv_split": None}
                if cand:
                    e.update(pid=cand["pid"], rss_gb=cand["rss_gb"], gpu_mem_gb=cand["gpu_mem_gb"])
                om = info["ollama"].get(mid)
                if om and om.get("size_vram"):
                    e["gpu_mem_gb"] = om["size_vram"] / 2 ** 30
                self._rates(e, mt, now)
                self._kv_split(e, mt, cand)
                entries[key] = e

        for c in cands:
            if c["pid"] in matched:
                continue
            hit = None
            if c["model"]:
                h = c["model"].lower()
                for e in entries.values():
                    n = e["name"].lower()
                    if e["pid"] is None and e["engine"] == c["engine"] and (
                            n == h or n.split("/")[-1] == h.split("/")[-1]):
                        hit = e
                        break
            if hit:
                hit.update(pid=c["pid"], rss_gb=c["rss_gb"], gpu_mem_gb=c["gpu_mem_gb"])
                continue
            if c["engine"] == "Ollama":
                continue  # Ollama is running but no model is loaded
            name = c["model"] or f"{c['engine']} server"
            key = f"{c['engine']}|{name}|{c['port'] or '?'}"
            if key in entries:
                continue  # e.g. a short-lived `docker run` client carrying the same command line
            entries[key] = {"key": key, "engine": c["engine"], "name": name, "port": c["port"], "base": None,
                            "status": "starting", "has_metrics": False, "auth": False, "pid": c["pid"],
                            "rss_gb": c["rss_gb"], "gpu_mem_gb": c["gpu_mem_gb"], "running": None,
                            "waiting": None, "kv": None, "gen_tps": None, "prompt_tps": None,
                            "last_activity": None, "kv_used": None, "kv_total": None,
                            "ttft_new": None, "ttft_n": None, "ttft_last": None, "probe_ts": None}

        # Anything else holding a real amount of GPU memory is probably a model server we don't know:
        # show it anyway (memory + busy time from GPU load) so the Models tab is never silently empty.
        cand_by_pid = {c["pid"]: c for c in cands}
        covered = set()
        for e in entries.values():
            c = cand_by_pid.get(e.get("pid"))
            covered.update(c["tree"] if c else ([e["pid"]] if e.get("pid") else []))
        for c in cands:
            covered.update(c.get("tree", [c["pid"]]))
        for pid, (pname, mib) in self.gpu_procs.items():
            if pid in covered or mib is None or mib < 1024 or pid not in procs:
                continue
            argv = procs[pid][1]
            base, first = os.path.basename(argv[0] if argv else pname or "?"), 1
            if base.startswith("python") and len(argv) > 1:   # python script / -m module: name it after that
                if argv[1] == "-m" and len(argv) > 2:
                    base, first = argv[2], 3
                else:
                    base, first = os.path.basename(argv[1]), 2
            hint = next((clean_name(a) for a in argv[first:] if "/" in a and not a.startswith("-")), None)
            name = hint or base
            key = f"GPU process|{name}|pid{pid}"
            entries[key] = {"key": key, "engine": f"GPU process · {base}" if hint else "GPU process", "name": name, "port": None, "base": None,
                            "status": "ready", "has_metrics": False, "auth": False, "pid": pid,
                            "rss_gb": procs[pid][2] / 2 ** 30, "gpu_mem_gb": mib / 1024, "running": None,
                            "waiting": None, "kv": None, "gen_tps": None, "prompt_tps": None,
                            "last_activity": None, "kv_used": None, "kv_total": None, "ttft_new": None,
                            "ttft_n": None, "ttft_last": None, "probe_ts": None, "kv_active": None,
                            "kv_cache": None, "kv_split": None, "unrecognised": True}
        pid_model = {}
        for key, e in entries.items():
            c = cand_by_pid.get(e.get("pid"))
            for p in (c["tree"] if c else ([e["pid"]] if e.get("pid") else [])):
                pid_model[p] = key
        self.pid_model = pid_model
        for key, e in entries.items():
            self._describe(e, procs, now)
        with self.lock:
            prev, new = self.models, {}
            for key, e in entries.items():
                old = prev.get(key)
                e["first_seen"] = old["first_seen"] if old else now
                e["missing"] = 0
                if e["status"] == "ready" and (not old or old["status"] != "ready"):
                    verb = "detected" if self.first else "ready"
                    self._event(now, "loaded", key, f"{e['name']} {verb} ({e['engine']} :{e['port']})")
                new[key] = e
            for key, old in prev.items():
                if key in new:
                    continue
                old = dict(old)
                old["missing"] = old.get("missing", 0) + 1
                old["gen_tps"] = old["prompt_tps"] = old["ttft_new"] = None
                if old["missing"] < 3:
                    new[key] = old
                elif old["status"] == "ready":
                    self._event(now, "unloaded", key, f"{old['name']} stopped ({old['engine']} :{old['port']})")
            self.models = new
            self.first = False


# --------------------------------------------------------------------------
# storage
# --------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples(
  ts REAL PRIMARY KEY, dt REAL, gpu_util REAL, gpu_temp REAL, gpu_power REAL, sm_clock REAL,
  cpu_util REAL, cpu_temp REAL, cpu_freq REAL, mem_used REAL, swap_used REAL, tok_s REAL, throttle INTEGER,
  gr_clock REAL, mem_clock REAL, video_clock REAL, fan REAL, enc REAL, dec REAL,
  disk_r REAL, disk_w REAL, net_rx REAL, net_tx REAL, pcie_rx REAL, pcie_tx REAL);
CREATE TABLE IF NOT EXISTS model_samples(ts REAL, model TEXT, tok_s REAL);
CREATE TABLE IF NOT EXISTS model_metrics(ts REAL, model TEXT, tok_s REAL, ttft REAL, ttft_n REAL,
  kv_pct REAL, kv_used REAL, kv_total REAL, prompt_tps REAL, running REAL, waiting REAL, gpu_mem REAL, rss REAL,
  preempt REAL, kv_active REAL, cache_in REAL, cache_hit REAL, read_tps REAL, prefill_tps REAL,
  tok_in REAL, tok_out REAL, req_n REAL, prefill_n REAL, pf_speed REAL, pf_tok REAL,
  itl REAL, itl_n REAL, e2e REAL, e2e_n REAL, queue REAL, queue_n REAL, slo_ok REAL, slo_n REAL, slo_good REAL,
  itl_ok REAL, itl_tot REAL, spec_acc REAL, spec_draft REAL, spec_drafts REAL, spec_len REAL, pre_t REAL,
  pre_t_n REAL, dec_t REAL, dec_t_n REAL, fin_stop REAL, fin_length REAL, fin_abort REAL);
CREATE INDEX IF NOT EXISTS model_metrics_ts ON model_metrics(ts);
CREATE INDEX IF NOT EXISTS model_samples_ts ON model_samples(ts);
CREATE TABLE IF NOT EXISTS models(key TEXT PRIMARY KEY, engine TEXT, name TEXT, port INTEGER,
  first_seen REAL, last_seen REAL);
CREATE TABLE IF NOT EXISTS events(ts REAL, kind TEXT, model TEXT, text TEXT);
CREATE INDEX IF NOT EXISTS events_ts ON events(ts);
CREATE TABLE IF NOT EXISTS daily_models(day TEXT, model TEXT, active_s REAL, tok_known_s REAL, tokens REAL,
  energy_wh REAL, ttft_sum REAL, ttft_n REAL, preempt REAL, cache_in REAL, cache_hit REAL, tok_in REAL,
  tok_out REAL, req_n REAL, peak_tok_s REAL, gpu_temp_max REAL, power_max REAL, prefill_n REAL,
  PRIMARY KEY(day, model));
CREATE TABLE IF NOT EXISTS daily_system(day TEXT PRIMARY KEY, sampled_s REAL, busy_s REAL, energy_wh REAL,
  util_dt REAL, gpu_temp_max REAL, cpu_temp_max REAL, power_max REAL, throttle_s REAL);
"""

# per-day statistics: kept forever (raw samples are pruned after --retention-days)
DAY_MODEL_FIELDS = ("active_s", "tok_known_s", "tokens", "energy_wh", "ttft_sum", "ttft_n", "preempt", "cache_in",
                    "cache_hit", "tok_in", "tok_out", "req_n", "peak_tok_s", "gpu_temp_max", "power_max", "prefill_n")
DAY_SYSTEM_FIELDS = ("sampled_s", "busy_s", "energy_wh", "util_dt", "gpu_temp_max", "cpu_temp_max", "power_max",
                     "throttle_s")
DAY_MAX_FIELDS = {"peak_tok_s", "gpu_temp_max", "power_max", "cpu_temp_max"}


def wpercentile(pairs, q):
    """Weighted percentile of (value, weight) pairs."""
    pairs = sorted((v, w) for v, w in pairs if v is not None and w)
    total = sum(w for _, w in pairs)
    if not total:
        return None
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= q * total:
            return v
    return pairs[-1][0]


def local_day(ts):
    return datetime.date.fromtimestamp(ts).isoformat()


def day_start(day):
    d = datetime.date.fromisoformat(day)
    return datetime.datetime(d.year, d.month, d.day).timestamp()


def day_aggregate(con, start, end):
    """Statistics for [start, end) from the raw tables: ({model: fields}, system fields)."""
    models = {}
    for r in con.execute(
            "SELECT m.model, SUM(s.dt), SUM(m.tok_s * s.dt), SUM(m.tok_s IS NULL), COUNT(*), "
            "SUM(s.gpu_power * s.dt) / 3600.0, MAX(m.tok_s), MAX(s.gpu_temp), MAX(s.gpu_power) "
            "FROM model_samples m JOIN samples s ON s.ts = m.ts WHERE m.ts >= ? AND m.ts < ? GROUP BY m.model",
            (start, end)):
        known = not (r[3] and r[3] * 2 > r[4])          # mostly unknown: finish-only counters, no gauge
        models[r[0]] = {"active_s": r[1] or 0, "tok_known_s": (r[1] or 0) if known else 0,
                        "tokens": r[2] if known else None, "energy_wh": r[5], "peak_tok_s": r[6],
                        "gpu_temp_max": r[7], "power_max": r[8]}
    for r in con.execute(
            "SELECT model, SUM(ttft * ttft_n), SUM(ttft_n), SUM(preempt), SUM(cache_in), SUM(cache_hit), "
            "SUM(tok_in), SUM(tok_out), SUM(req_n), SUM(prefill_n) FROM model_metrics WHERE ts >= ? AND ts < ? "
            "GROUP BY model", (start, end)):
        if not any(v for v in r[1:]) and r[0] not in models:
            continue
        d = models.setdefault(r[0], {"active_s": 0, "tok_known_s": 0})
        d.update(zip(("ttft_sum", "ttft_n", "preempt", "cache_in", "cache_hit", "tok_in", "tok_out", "req_n",
                      "prefill_n"), r[1:]))
    r = con.execute(
        "SELECT SUM(dt), SUM(gpu_power * dt) / 3600.0, SUM(gpu_util * dt), MAX(gpu_temp), MAX(cpu_temp), "
        "MAX(gpu_power), SUM(throttle * dt) FROM samples WHERE ts >= ? AND ts < ?", (start, end)).fetchone()
    busy = con.execute(
        "SELECT SUM(dt) FROM samples WHERE ts >= ? AND ts < ? AND ts IN "
        "(SELECT ts FROM model_samples WHERE ts >= ? AND ts < ?)", (start, end, start, end)).fetchone()[0]
    system = None
    if r[0]:
        system = dict(zip(DAY_SYSTEM_FIELDS, (r[0], busy or 0, r[1], r[2], r[3], r[4], r[5], r[6])))
    return models, system


def merge_day(acc, d, fields):
    for f in fields:
        v = d.get(f)
        if v is None:
            continue
        if f in DAY_MAX_FIELDS:
            acc[f] = v if acc.get(f) is None else max(acc[f], v)
        else:
            acc[f] = (acc.get(f) or 0) + v
    return acc


LAT_COLUMNS = ("itl", "itl_n", "e2e", "e2e_n", "queue", "queue_n", "slo_ok", "slo_n", "slo_good", "itl_ok",
               "itl_tot", "spec_acc", "spec_draft", "spec_drafts", "spec_len", "pre_t", "pre_t_n", "dec_t",
               "dec_t_n", "fin_stop", "fin_length", "fin_abort")
LAT_SOURCE = {"itl": "itl_new", "itl_n": "itl_n", "e2e": "e2e_new", "e2e_n": "e2e_n", "queue": "queue_new",
              "queue_n": "queue_n", "slo_ok": "slo_ok", "slo_n": "slo_n", "slo_good": "slo_good",
              "itl_ok": "itl_ok", "itl_tot": "itl_tot", "spec_acc": "spec_acc_new", "spec_draft": "spec_draft_new",
              "spec_drafts": "spec_drafts_new", "spec_len": "spec_len_gauge", "pre_t": "prefill_t_new",
              "pre_t_n": "prefill_t_n", "dec_t": "decode_t_new", "dec_t_n": "decode_t_n", "fin_stop": "fin_stop",
              "fin_length": "fin_length", "fin_abort": "fin_abort"}

SAMPLE_EXTRA = ("gr_clock", "mem_clock", "video_clock", "fan", "enc", "dec",
                "disk_r", "disk_w", "net_rx", "net_tx", "pcie_rx", "pcie_tx")


class Store:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.path = path
        self.w = sqlite3.connect(path, timeout=10, check_same_thread=False)
        self.w.execute("PRAGMA journal_mode=WAL")
        self.w.execute("PRAGMA synchronous=NORMAL")
        self.w.executescript(SCHEMA)
        have_s = {row[1] for row in self.w.execute("PRAGMA table_info(samples)")}
        for column in SAMPLE_EXTRA:  # upgrade older databases
            if column not in have_s:
                self.w.execute(f"ALTER TABLE samples ADD COLUMN {column} REAL")
        have_d = {row[1] for row in self.w.execute("PRAGMA table_info(daily_models)")}
        if "prefill_n" not in have_d:
            self.w.execute("ALTER TABLE daily_models ADD COLUMN prefill_n REAL")
        have = {row[1] for row in self.w.execute("PRAGMA table_info(model_metrics)")}
        for column in ("prompt_tps", "running", "waiting", "gpu_mem", "rss", "preempt", "kv_active",
                       "cache_in", "cache_hit", "read_tps", "prefill_tps", "tok_in", "tok_out",
                       "req_n", "prefill_n", "pf_speed", "pf_tok") + LAT_COLUMNS:  # upgrade older databases
            if column not in have:
                self.w.execute(f"ALTER TABLE model_metrics ADD COLUMN {column} REAL")
        self.w.commit()

    def reader(self):
        return sqlite3.connect(self.path, timeout=10)

    def rollup(self):
        """Write finished days that are still in the raw tables to the permanent daily tables."""
        oldest = self.w.execute("SELECT MIN(ts) FROM samples").fetchone()[0]
        if oldest is None:
            return 0
        done = {r[0] for r in self.w.execute("SELECT day FROM daily_system")}
        today = local_day(time.time())
        day, written = local_day(oldest), 0
        while day < today:
            if day not in done:
                start = day_start(day)
                nxt = (datetime.date.fromisoformat(day) + datetime.timedelta(days=1)).isoformat()
                models, system = day_aggregate(self.w, start, day_start(nxt))
                for key, d in models.items():
                    self.w.execute("INSERT OR REPLACE INTO daily_models(day, model, " + ", ".join(DAY_MODEL_FIELDS) +
                                   ") VALUES (?,?," + ",".join("?" * len(DAY_MODEL_FIELDS)) + ")",
                                   (day, key) + tuple(d.get(f) for f in DAY_MODEL_FIELDS))
                self.w.execute("INSERT OR REPLACE INTO daily_system(day, " + ", ".join(DAY_SYSTEM_FIELDS) +
                               ") VALUES (?," + ",".join("?" * len(DAY_SYSTEM_FIELDS)) + ")",
                               (day,) + tuple((system or {}).get(f) for f in DAY_SYSTEM_FIELDS))
                written += 1
            day = (datetime.date.fromisoformat(day) + datetime.timedelta(days=1)).isoformat()
        self.w.commit()
        return written

    def prune(self, days):
        cutoff = time.time() - days * 86400
        for table in ("samples", "model_samples", "model_metrics", "events"):
            self.w.execute(f"DELETE FROM {table} WHERE ts < ?", (cutoff,))
        self.w.commit()


# --------------------------------------------------------------------------
# the app
# --------------------------------------------------------------------------

class App:
    def __init__(self, args):
        self.args = args
        self.interval = max(0.5, args.interval)
        self.gpu = make_gpu(args.demo)
        self.cpu = CpuSampler()
        self.io = IoSampler()
        self.procs = ProcessSampler()
        self.store = Store(os.path.expanduser(args.db))
        self.events = queue.Queue()
        self.tracker = ModelTracker(args, self.events)
        self.host = socket.gethostname()
        self.lock = threading.Lock()
        self.live_state = {}
        self.recent = collections.deque(maxlen=80)
        self.started = time.time()
        self.core_hist = collections.deque(maxlen=3700)   # ~1 hour of per-core CPU use, kept in memory
        self.colors, self.names = {}, {}
        self.active, self.inferred_last = {}, {}
        self.unattributed = False
        self.ttft_written = {}
        self.preempt_written = {}
        self.reuse_written = {}
        self.usage_written = {}
        self.prefill_written = {}
        self.prev_throttle = ()
        self.smi_cache = (0.0, "")
        db = self.store.w
        for rowid, key, name in db.execute("SELECT rowid, key, name FROM models"):
            self.colors[key] = (rowid - 1) % PALETTE_SIZE
            self.names[key] = name
        rows = db.execute("SELECT ts, kind, model, text FROM events ORDER BY ts DESC LIMIT 80").fetchall()
        for ts, kind, model, text in reversed(rows):
            self.recent.append({"ts": ts, "kind": kind, "model": model, "text": text})
        self.events.put((time.time(), "monitor", None, f"Monitor started (GPU via {self.gpu.source})"))

    def start(self):
        threading.Thread(target=self._discover_loop, name="discover", daemon=True).start()
        threading.Thread(target=self._sample_loop, name="sample", daemon=True).start()

    # ---- loops
    def _discover_loop(self):
        while True:
            t0 = time.time()
            try:
                self.tracker.discover()
            except Exception:
                log("discovery error:\n" + traceback.format_exc())
            time.sleep(max(0.2, self.args.probe_interval - (time.time() - t0)))

    def _sample_loop(self):
        last, last_prune = time.time() - self.interval, 0.0
        while True:
            t0 = time.time()
            try:
                self._sample_once(t0, min(t0 - last, self.interval * 5))
            except Exception:
                log("sample error:\n" + traceback.format_exc())
            last = t0
            if t0 - last_prune > 600:
                try:
                    self.store.rollup()             # save finished days before their raw rows go
                    self.store.prune(self.args.retention_days)
                except Exception:
                    log("prune error:\n" + traceback.format_exc())
                last_prune = t0
            time.sleep(max(0.05, self.interval - (time.time() - t0)))

    # ---- activity
    def _resolve_activity(self, models, gpu_util, now):
        hold = max(6.0, 2.2 * self.args.probe_interval)
        ready = [m for m in models if m["status"] == "ready"]
        for m in models:
            m["active"], m["activity_source"] = False, None
        for m in ready:
            la = m.get("last_activity")
            if m["has_metrics"] and la and now - la <= hold:
                m["active"], m["activity_source"] = True, "requests"
        busy = gpu_util is not None and gpu_util >= self.args.busy_threshold
        unattributed = False
        if busy and not any(m["active"] for m in ready):
            no_metrics = [m for m in ready if not m["has_metrics"]]
            if len(no_metrics) == 1:
                self.inferred_last[no_metrics[0]["key"]] = now
            elif len(no_metrics) > 1:
                unattributed = True
        for m in ready:
            if not m["active"] and not m["has_metrics"] and now - self.inferred_last.get(m["key"], 0) <= hold:
                m["active"], m["activity_source"] = True, "GPU load"
        self.unattributed = unattributed

        current = {m["key"]: m for m in ready if m["active"]}
        for key, m in current.items():
            self.names[key] = m["name"]
            if key not in self.active:
                self.active[key] = now
                self.events.put((now, "busy", key, f"{m['name']} busy"))
        for key in list(self.active):
            if key not in current:
                since = self.active.pop(key)
                self.events.put((now, "idle", key, f"{self.names.get(key, key)} idle after {fmt_dur(now - since)}"))

    def _color(self, key):
        return self.colors.get(key)

    def _sample_once(self, now, dt):
        g = self.gpu.sample() or {}
        c = self.cpu.sample()
        with self.lock:
            self.core_hist.append((now, list(c["cores"])))
        mem = read_mem()
        io = self.io.sample()
        sensors = read_temps()
        hot_name, hot_val = max(sensors.items(), key=lambda kv: kv[1]) if sensors else (None, None)
        models = self.tracker.snapshot()
        self._resolve_activity(models, g.get("gpu_util"), now)
        tok = sum(m["gen_tps"] or 0 for m in models if m["status"] == "ready")
        ts = round(now, 3)
        throttle = tuple(g.get("throttle") or ())

        db = self.store.w
        db.execute("INSERT OR REPLACE INTO samples(ts, dt, gpu_util, gpu_temp, gpu_power, sm_clock, cpu_util, "
                   "cpu_temp, cpu_freq, mem_used, swap_used, tok_s, throttle, " + ", ".join(SAMPLE_EXTRA) + ") "
                   "VALUES (" + ",".join("?" * (13 + len(SAMPLE_EXTRA))) + ")",
                   (ts, dt, g.get("gpu_util"), g.get("gpu_temp"), g.get("gpu_power"), g.get("sm_clock"),
                    c["util"], hot_val, c["freq"], mem["used"], mem["swap"], tok, 1 if throttle else 0,
                    g.get("gr_clock"), g.get("mem_clock"), g.get("video_clock"), g.get("fan"), g.get("enc"),
                    g.get("dec"), io["disk_r"], io["disk_w"], io["net_rx"], io["net_tx"], g.get("pcie_rx"),
                    g.get("pcie_tx")))
        for m in models:
            if m["status"] != "ready":
                continue
            db.execute("INSERT INTO models(key, engine, name, port, first_seen, last_seen) VALUES (?,?,?,?,?,?) "
                       "ON CONFLICT(key) DO UPDATE SET last_seen=excluded.last_seen",
                       (m["key"], m["engine"], m["name"], m["port"], now, now))
            if m["key"] not in self.colors:
                rowid = db.execute("SELECT rowid FROM models WHERE key=?", (m["key"],)).fetchone()[0]
                self.colors[m["key"]] = (rowid - 1) % PALETTE_SIZE
            self.names[m["key"]] = m["name"]
            # tok/s is unknown (not 0) while an engine with finish-only counters and no gauge is busy
            unknown = m.get("gen_pending") or ("gen" in (m.get("finish_only") or []) and m.get("gen_source") == "counter")
            gen_value = None if unknown else (m["gen_tps"] or 0.0)
            if m["active"]:
                db.execute("INSERT INTO model_samples VALUES (?,?,?)", (ts, m["key"], gen_value))
            ttft = ttft_n = None
            if m.get("ttft_new") is not None and m.get("probe_ts") != self.ttft_written.get(m["key"]):
                ttft, ttft_n = m["ttft_new"], m["ttft_n"]  # store each measurement once
                self.ttft_written[m["key"]] = m.get("probe_ts")
            metered = m["has_metrics"]
            u_in = u_out = u_req = None
            if m.get("has_usage") and m.get("probe_ts") != self.usage_written.get(m["key"]):
                u_in, u_out, u_req = m.get("tok_in_new"), m.get("tok_out_new"), m.get("req_new")
                self.usage_written[m["key"]] = m.get("probe_ts")   # store each check once
            pf_n = pf_speed = pf_tok = None
            lat_vals = (None,) * len(LAT_COLUMNS)
            if m.get("probe_ts") != self.prefill_written.get(m["key"]):
                self.prefill_written[m["key"]] = m.get("probe_ts")        # store each check once
                pf_n, pf_speed, pf_tok = m.get("prefill_new"), m.get("prefill_speed_new"), m.get("prefill_tok_new")
                lat_vals = tuple(m.get(LAT_SOURCE[c]) for c in LAT_COLUMNS)
            c_in = c_hit = None
            if m.get("cache_in_new") and m.get("probe_ts") != self.reuse_written.get(m["key"]):
                c_in, c_hit = m["cache_in_new"], m["cache_hit_new"]    # store each check once
                self.reuse_written[m["key"]] = m.get("probe_ts")
            preempt = None
            if m.get("has_preempt"):
                preempt = 0.0
                if m.get("preempt_new") and m.get("probe_ts") != self.preempt_written.get(m["key"]):
                    preempt = m["preempt_new"]          # store each increase once
                    self.preempt_written[m["key"]] = m.get("probe_ts")
            db.execute("INSERT INTO model_metrics(ts, model, tok_s, ttft, ttft_n, kv_pct, kv_used, kv_total, "
                       "prompt_tps, running, waiting, gpu_mem, rss, preempt, kv_active, cache_in, cache_hit, "
                       "read_tps, prefill_tps, tok_in, tok_out, req_n, prefill_n, pf_speed, pf_tok, "
                       + ", ".join(LAT_COLUMNS) + ") "
                       "VALUES (" + ",".join("?" * (25 + len(LAT_COLUMNS))) + ")",
                       (ts, m["key"], gen_value if metered else None, ttft, ttft_n,
                        m["kv"] * 100 if m["kv"] is not None else None, m.get("kv_used"), m.get("kv_total"),
                        (m.get("prompt_tps") or 0.0) if metered else None, m.get("running"), m.get("waiting"),
                        m.get("gpu_mem_gb"), m.get("rss_gb"), preempt,
                        m["kv_active"] * 100 if m.get("kv_active") is not None else None, c_in, c_hit,
                        m.get("read_tps") if metered else None, m.get("prefill_tps") if metered else None,
                        u_in, u_out, u_req, pf_n, pf_speed, pf_tok) + lat_vals)
        if throttle != self.prev_throttle:
            text = ("GPU throttling: " + ", ".join(throttle)) if throttle else "GPU throttling cleared"
            self.events.put((now, "throttle", None, text))
            self.prev_throttle = throttle
        while True:
            try:
                ets, kind, key, text = self.events.get_nowait()
            except queue.Empty:
                break
            db.execute("INSERT INTO events VALUES (?,?,?,?)", (ets, kind, key, text))
            self.recent.append({"ts": ets, "kind": kind, "model": key, "text": text})
        db.commit()

        public = []
        for m in sorted(models, key=lambda m: (m["status"] != "ready", not m["active"], m["name"].lower())):
            public.append({
                "key": m["key"], "engine": m["engine"], "name": m["name"], "port": m["port"],
                "status": "active" if m["active"] else ("idle" if m["status"] == "ready" else "starting"),
                "activity_source": m["activity_source"], "has_metrics": m["has_metrics"],
                "running": m["running"], "waiting": m["waiting"],
                "kv": rnd(m["kv"] * 100 if m["kv"] is not None else None),
                "kv_used": rnd(m.get("kv_used"), 0), "kv_total": rnd(m.get("kv_total"), 0),
                "kv_pages": m.get("kv_pages"), "gen_pending": bool(m.get("gen_pending")),
                "prompt_pending": bool(m.get("prompt_pending")), "finish_only": m.get("finish_only") or [],
                "has_preempt": bool(m.get("has_preempt")), "preempt_total": m.get("preempt_total"),
                "kv_active": rnd(m["kv_active"] * 100 if m.get("kv_active") is not None else None),
                "kv_cache": rnd(m["kv_cache"] * 100 if m.get("kv_cache") is not None else None),
                "kv_split": m.get("kv_split"), "kv_log": m.get("kv_log"), "kv_log_error": m.get("kv_log_error"),
                "kv_meaning": m.get("kv_meaning"), "has_cache_reuse": bool(m.get("has_cache_reuse")),
                "unrecognised": bool(m.get("unrecognised")),
                "read_tps": rnd(m.get("read_tps")), "prefill_tps": rnd(m.get("prefill_tps")),
                "prefill_speed": rnd(m.get("prefill_speed")), "prefill_last_tokens": rnd(m.get("prefill_last_tokens"), 0),
                "prefill_last_s": rnd(m.get("prefill_last_s"), 3), "prefill_last_ts": m.get("prefill_last_ts"),
                "prefill_speed_source": m.get("prefill_speed_source"),
                "itl_ms": rnd(m["itl_last"] * 1000) if m.get("itl_last") is not None else None,
                "itl_source": m.get("itl_source"),
                "e2e_ms": rnd(m["e2e_last"] * 1000, 0) if m.get("e2e_last") is not None else None,
                "queue_ms": rnd(m["queue_last"] * 1000, 0) if m.get("queue_last") is not None else None,
                "has_spec": bool(m.get("has_spec")),
                "spec_rate": rnd(m["spec_rate"] * 100) if m.get("spec_rate") is not None else None,
                "spec_len": rnd(m.get("spec_len"), 2), "brief": m.get("brief"), "spec_pos": m.get("spec_pos"),
                "cache_reuse_last": rnd(m["cache_reuse_last"] * 100 if m.get("cache_reuse_last") is not None else None),
                "gen_source": m.get("gen_source"),
                "ttft_ms": rnd(m["ttft_last"] * 1000 if m.get("ttft_last") is not None else None),
                "gen_tps": rnd(m["gen_tps"]), "prompt_tps": rnd(m["prompt_tps"]),
                "rss_gb": rnd(m["rss_gb"], 1), "gpu_mem_gb": rnd(m["gpu_mem_gb"], 1),
                "pid": m["pid"], "since": self.active.get(m["key"]), "color": self._color(m["key"]),
                "auth": m.get("auth"),
            })
        live = {
            "version": VERSION, "host": self.host, "gpu_name": self.gpu.name, "gpu_source": self.gpu.source,
            "ts": ts, "interval": self.interval, "uptime": system_uptime(), "monitor_started": self.started,
            "s": {
                "gpu_util": rnd(g.get("gpu_util")), "gpu_temp": rnd(g.get("gpu_temp")),
                "gpu_power": rnd(g.get("gpu_power")), "sm_clock": g.get("sm_clock"),
                "mem_clock": g.get("mem_clock"), "pstate": g.get("pstate"), "throttle": list(throttle),
                "throttle_supported": bool(g.get("throttle_supported")),
                "cpu_util": c["util"], "cpu_freq": c["freq"], "cpu_freq_max": c["freq_max"], "load": c["load"],
                "cpu_temp": hot_val, "cpu_temp_name": hot_name,
                "mem_used": rnd(mem["used"], 2), "mem_total": rnd(mem["total"], 1),
                "mem_cached": rnd(mem["cached"], 1), "swap_used": rnd(mem["swap"], 2),
                "swap_total": rnd(mem["swap_total"], 1), "tok_s": rnd(tok),
                "gr_clock": g.get("gr_clock"), "video_clock": g.get("video_clock"), "fan": g.get("fan"),
                "power_limit": rnd(g.get("power_limit")), "pcie_gen": g.get("pcie_gen"),
                "pcie_width": g.get("pcie_width"), "pcie_rx": rnd(g.get("pcie_rx"), 2),
                "pcie_tx": rnd(g.get("pcie_tx"), 2), "enc": g.get("enc"), "dec": g.get("dec"),
                "enc_sessions": g.get("enc_sessions"),
                "disk_r": rnd(io["disk_r"], 2), "disk_w": rnd(io["disk_w"], 2),
                "disk_used": rnd(io["disk_used"]), "disk_total": rnd(io["disk_total"]),
                "net_rx": rnd(io["net_rx"], 2), "net_tx": rnd(io["net_tx"], 2),
            },
            "gpu_info": getattr(self.gpu, "info", {}) or {},
            "ifaces": io["ifaces"],
            "processes": self.procs.describe(self.tracker.gpu_procs, self.tracker.pid_model),
            "cores": c["cores"],
            "sensors": sorted(sensors.items(), key=lambda kv: -kv[1]),
            "models": public,
            "unattributed": self.unattributed,
            "events": list(self.recent)[::-1][:50],
        }
        with self.lock:
            self.live_state = live

    # ---- API
    def live(self):
        with self.lock:
            return self.live_state

    def _models_meta(self, con):
        return {key: {"name": name, "engine": engine, "port": port, "color": (rowid - 1) % PALETTE_SIZE}
                for rowid, key, engine, name, port in
                con.execute("SELECT rowid, key, engine, name, port FROM models")}

    def history(self, window):
        now = time.time()
        start = now - window
        bucket = max(self.interval, window / 600.0)
        con = self.store.reader()
        try:
            rows = con.execute(
                "SELECT CAST(ts / ? AS INTEGER) AS b, AVG(gpu_util), AVG(cpu_util), MAX(gpu_temp), MAX(cpu_temp), "
                "AVG(gpu_power), AVG(mem_used), AVG(sm_clock), AVG(swap_used), COUNT(*), "
                + ", ".join(f"AVG({c})" for c in SAMPLE_EXTRA) + ", AVG(tok_s) "
                "FROM samples WHERE ts >= ? GROUP BY b ORDER BY b", (bucket, start)).fetchall()
            index = {r[0]: i for i, r in enumerate(rows)}
            counts = [r[9] for r in rows]
            tok = {}
            for model, b, total in con.execute(
                    "SELECT model, CAST(ts / ? AS INTEGER) AS b, SUM(tok_s) FROM model_samples "
                    "WHERE ts >= ? GROUP BY model, b", (bucket, start)):
                i = index.get(b)
                if i is None:
                    continue
                series = tok.setdefault(model, [0.0] * len(rows))
                series[i] = None if total is None else round(total / counts[i], 2)
            # per-model TTFT / KV cache series and window averages
            ttft, kv_pct, kv_used, kv_total = {}, {}, {}, {}
            prompt, running, waiting, gpu_mem, rss, preempt, kv_active = {}, {}, {}, {}, {}, {}, {}
            read, prefill, prefill_n, pf_speed = {}, {}, {}, {}
            for model, b, t_sum, t_n, kp, ku, kt, pr, ru, wa, gm, rs, pe, ka, rd, pf, pfn, pft, pfs in con.execute(
                    "SELECT model, CAST(ts / ? AS INTEGER) AS b, SUM(ttft * ttft_n), SUM(ttft_n), "
                    "AVG(kv_pct), AVG(kv_used), MAX(kv_total), AVG(prompt_tps), AVG(running), AVG(waiting), "
                    "AVG(gpu_mem), AVG(rss), SUM(preempt), AVG(kv_active), AVG(read_tps), AVG(prefill_tps), "
                    "SUM(prefill_n), SUM(pf_tok), SUM(pf_tok / pf_speed) "
                    "FROM model_metrics WHERE ts >= ? "
                    "GROUP BY model, b", (bucket, start)):
                i = index.get(b)
                if i is None:
                    continue
                for store, value, digits in ((ttft, t_sum / t_n * 1000 if t_n else None, 1),
                                             (kv_pct, kp, 1), (kv_used, ku, 0), (kv_total, kt, 0),
                                             (prompt, pr, 1), (running, ru, 2), (waiting, wa, 2),
                                             (gpu_mem, gm, 2), (rss, rs, 2), (preempt, pe, 0), (kv_active, ka, 1),
                                             (read, rd, 1), (prefill, pf, 1), (prefill_n, pfn, 0),
                                             (pf_speed, pft / pfs if pft and pfs else None, 1)):
                    series = store.setdefault(model, [None] * len(rows))
                    series[i] = None if value is None else round(value, digits)
            for store in (ttft, kv_pct, kv_used, kv_total, prompt, running, waiting, gpu_mem, rss, preempt, kv_active,
                          read, prefill, prefill_n, pf_speed):
                for model in [m for m, vals in store.items() if all(v is None for v in vals)]:
                    del store[model]
            averages = {}
            for model, tps, t_sum, t_n in con.execute(
                    "SELECT m.model, AVG(m.tok_s), "
                    "(SELECT SUM(ttft * ttft_n) FROM model_metrics x WHERE x.model = m.model AND x.ts >= ?), "
                    "(SELECT SUM(ttft_n) FROM model_metrics x WHERE x.model = m.model AND x.ts >= ?) "
                    "FROM model_samples m WHERE m.ts >= ? GROUP BY m.model", (start, start, start)):
                averages[model] = {"tok_s": rnd(tps), "ttft_ms": rnd(t_sum / t_n * 1000 if t_n else None)}
            for model, t_sum, t_n in con.execute(
                    "SELECT model, SUM(ttft * ttft_n), SUM(ttft_n) FROM model_metrics WHERE ts >= ? "
                    "GROUP BY model", (start,)):
                averages.setdefault(model, {"tok_s": None,
                                            "ttft_ms": rnd(t_sum / t_n * 1000 if t_n else None)})
            for model, t_in, t_out, n_req in con.execute(
                    "SELECT model, SUM(tok_in), SUM(tok_out), SUM(req_n) FROM model_metrics WHERE ts >= ? "
                    "GROUP BY model", (start,)):
                if t_in is not None or t_out is not None:
                    avg = averages.setdefault(model, {"tok_s": None, "ttft_ms": None})
                    avg.update(tokens_in=round(t_in or 0), tokens_out=round(t_out or 0),
                               requests=round(n_req) if n_req is not None else None)
            for model, c_in, c_hit in con.execute(
                    "SELECT model, SUM(cache_in), SUM(cache_hit) FROM model_metrics WHERE ts >= ? "
                    "AND cache_in IS NOT NULL GROUP BY model", (start,)):
                if c_in:
                    averages.setdefault(model, {"tok_s": None, "ttft_ms": None})["cache_reuse"] = rnd(100 * c_hit / c_in)
            itl, e2e, queue, slo, spec = {}, {}, {}, {}, {}
            for model, b, i_s, i_n, e_s, e_n, q_s, q_n, s_ok, s_n, sa, sd, sl, b_iok, b_itot in con.execute(
                    "SELECT model, CAST(ts / ? AS INTEGER) AS b, SUM(itl * itl_n), SUM(itl_n), SUM(e2e * e2e_n), "
                    "SUM(e2e_n), SUM(queue * queue_n), SUM(queue_n), SUM(slo_ok), SUM(slo_n), SUM(spec_acc), "
                    "SUM(spec_draft), AVG(spec_len), SUM(itl_ok), SUM(itl_tot) FROM model_metrics WHERE ts >= ? "
                    "GROUP BY model, b",
                    (bucket, start)):
                i = index.get(b)
                if i is None:
                    continue
                for store_, value, digits in ((itl, i_s / i_n * 1000 if i_n else None, 1),
                                              (e2e, e_s / e_n * 1000 if e_n else None, 0),
                                              (queue, q_s / q_n * 1000 if q_n else None, 0),
                                              (slo, 100 * s_ok / s_n * (b_iok / b_itot if b_itot else 1) if s_n else None, 1),
                                              (spec, 100 * sa / sd if sd else None, 1)):
                    if value is not None:
                        store_.setdefault(model, [None] * len(rows))[i] = round(value, digits)
            for model, i_s, i_n, e_s, e_n, q_s, q_n, s_good, s_ok, s_n, i_ok, i_tot, sa, sd, sdr, sl in con.execute(
                    "SELECT model, SUM(itl * itl_n), SUM(itl_n), SUM(e2e * e2e_n), SUM(e2e_n), SUM(queue * queue_n), "
                    "SUM(queue_n), SUM(slo_good), SUM(slo_ok), SUM(slo_n), SUM(itl_ok), SUM(itl_tot), SUM(spec_acc), "
                    "SUM(spec_draft), SUM(spec_drafts), AVG(spec_len) FROM model_metrics WHERE ts >= ? GROUP BY model",
                    (start,)):
                itl_frac = i_ok / i_tot if i_tot else 1.0      # TTFT and ITL histograms are separate: combine them
                s_good = s_ok * itl_frac if s_n else None
                a = {"itl_ms": rnd(i_s / i_n * 1000) if i_n else None, "e2e_ms": rnd(e_s / e_n * 1000) if e_n else None,
                     "queue_ms": rnd(q_s / q_n * 1000) if q_n else None,
                     "goodput_rpm": rnd(s_good / window * 60, 2) if s_n else None,
                     "goodput_pct": rnd(100 * s_good / s_n) if s_n else None,
                     "ttft_slo_pct": rnd(100 * s_ok / s_n) if s_n else None,
                     "itl_slo_pct": rnd(100 * i_ok / i_tot) if i_tot else None,
                     "slo_requests": round(s_n) if s_n else None,
                     "spec_rate": rnd(100 * sa / sd) if sd else None,
                     "spec_len": rnd(1 + sa / sdr, 2) if sdr and sa is not None else rnd(sl, 2)}
                if any(v is not None for v in a.values()):
                    averages.setdefault(model, {"tok_s": None, "ttft_ms": None}).update(a)
            pct_rows = collections.defaultdict(lambda: {"ttft": [], "itl": []})
            for model, tt, tn, it, inn in con.execute(
                    "SELECT model, ttft, ttft_n, itl, itl_n FROM model_metrics WHERE ts >= ? AND "
                    "(ttft IS NOT NULL OR itl IS NOT NULL)", (start,)):
                if tt is not None:
                    pct_rows[model]["ttft"].append((tt, tn or 1))
                if it is not None:
                    pct_rows[model]["itl"].append((it, inn or 1))
            for model, d in pct_rows.items():
                a = averages.setdefault(model, {"tok_s": None, "ttft_ms": None})
                for kind in ("ttft", "itl"):
                    for q, label in ((0.5, "p50"), (0.95, "p95")):
                        v = wpercentile(d[kind], q)
                        a[f"{kind}_{label}_ms"] = rnd(v * 1000) if v is not None else None
            for model, p_s, p_n, d_s, d_n, fs, fl, fa, rq in con.execute(
                    "SELECT model, SUM(pre_t * pre_t_n), SUM(pre_t_n), SUM(dec_t * dec_t_n), SUM(dec_t_n), "
                    "SUM(fin_stop), SUM(fin_length), SUM(fin_abort), SUM(req_n) FROM model_metrics WHERE ts >= ? "
                    "GROUP BY model", (start,)):
                a = averages.setdefault(model, {"tok_s": None, "ttft_ms": None})
                a.update(prefill_t_ms=rnd(p_s / p_n * 1000) if p_n else None,
                         decode_t_ms=rnd(d_s / d_n * 1000) if d_n else None,
                         fin_stop=round(fs) if fs else (0 if fl or fa else None),
                         fin_length=round(fl) if fl else (0 if fs or fa else None),
                         fin_abort=round(fa) if fa else (0 if fs or fl else None),
                         finished_per_min=rnd(rq / window * 60, 2) if rq else None)
            dec_series, pre_series = {}, {}
            for model, b, d_s, d_n, p_s, p_n in con.execute(
                    "SELECT model, CAST(ts / ? AS INTEGER) AS b, SUM(dec_t * dec_t_n), SUM(dec_t_n), "
                    "SUM(pre_t * pre_t_n), SUM(pre_t_n) FROM model_metrics WHERE ts >= ? GROUP BY model, b",
                    (bucket, start)):
                i = index.get(b)
                if i is None:
                    continue
                if d_n:
                    dec_series.setdefault(model, [None] * len(rows))[i] = round(d_s / d_n * 1000)
                if p_n:
                    pre_series.setdefault(model, [None] * len(rows))[i] = round(p_s / p_n * 1000)
            for model, pfn, pft, pfs, pmax in con.execute(
                    "SELECT model, SUM(prefill_n), SUM(pf_tok), SUM(pf_tok / pf_speed), MAX(pf_speed) "
                    "FROM model_metrics WHERE ts >= ? GROUP BY model", (start,)):
                if pfn or pft:
                    averages.setdefault(model, {"tok_s": None, "ttft_ms": None}).update(
                        prefill_tokens=round(pfn or 0), prefill_speed=rnd(pft / pfs) if pft and pfs else None,
                        prefill_speed_max=rnd(pmax))
            gap = max(5.0, 3 * self.interval)
            segments, cur = [], None
            for model, ts in con.execute("SELECT model, ts FROM model_samples WHERE ts >= ? ORDER BY model, ts",
                                         (start,)):
                if cur and cur["key"] == model and ts - cur["end"] <= gap:
                    cur["end"] = ts
                else:
                    if cur:
                        segments.append(cur)
                    cur = {"key": model, "start": ts, "end": ts}
            if cur:
                segments.append(cur)
            for s in segments:
                s["end"] += self.interval
            events = [{"ts": ts, "kind": kind, "model": model, "text": text} for ts, kind, model, text in
                      con.execute("SELECT ts, kind, model, text FROM events WHERE ts >= ? "
                                  "ORDER BY ts DESC LIMIT 500", (start,))]
            models = self._models_meta(con)
        finally:
            con.close()

        def col(i, digits=1):
            return [None if r[i] is None else round(r[i], digits) for r in rows]

        return {
            "now": now, "window": window, "bucket": bucket,
            "t": [round((r[0] + 0.5) * bucket, 1) for r in rows],
            "gpu_util": col(1), "cpu_util": col(2), "gpu_temp": col(3), "cpu_temp": col(4),
            "gpu_power": col(5), "mem_used": col(6, 2), "sm_clock": col(7, 0), "swap_used": col(8, 2),
            **{name: col(10 + i, 2) for i, name in enumerate(SAMPLE_EXTRA)},
            "tok_s": col(10 + len(SAMPLE_EXTRA), 1),
            "tok": tok, "ttft": ttft, "kv_pct": kv_pct, "kv_used": kv_used, "kv_total": kv_total,
            "prompt": prompt, "running": running, "waiting": waiting, "gpu_mem": gpu_mem, "rss": rss,
            "preempt": preempt, "kv_active": kv_active, "read": read, "prefill": prefill, "prefill_n": prefill_n, "pf_speed": pf_speed,
            "itl": itl, "e2e": e2e, "queue": queue, "slo": slo, "spec": spec, "dec_t": dec_series,
            "pre_t": pre_series,
            "slo_targets": {"ttft_ms": self.args.slo_ttft_ms, "itl_ms": self.args.slo_itl_ms},
            "averages": averages, "segments": segments, "events": events, "models": models,
        }

    def summary(self, window):
        start = time.time() - window
        con = self.store.reader()
        try:
            rows = con.execute(
                "SELECT m.model, SUM(s.dt), AVG(s.gpu_util), MAX(s.gpu_util), AVG(s.gpu_temp), MAX(s.gpu_temp), "
                "AVG(s.gpu_power), MAX(s.gpu_power), SUM(s.gpu_power * s.dt), AVG(s.cpu_util), MAX(s.cpu_temp), "
                "SUM(m.tok_s * s.dt), MAX(s.mem_used), MIN(m.ts), MAX(m.ts), MAX(s.throttle), "
                "SUM(m.tok_s IS NULL), COUNT(*) "
                "FROM model_samples m JOIN samples s ON s.ts = m.ts WHERE m.ts >= ? "
                "GROUP BY m.model ORDER BY MAX(m.ts) DESC", (start,)).fetchall()
            extra = {row[0]: row[1:] for row in con.execute(
                "SELECT model, SUM(ttft * ttft_n), SUM(ttft_n), MAX(kv_pct), SUM(preempt), MAX(kv_active), "
                "SUM(cache_in), SUM(cache_hit), SUM(tok_in), SUM(tok_out), SUM(req_n), SUM(prefill_n), "
                "SUM(pf_tok), SUM(pf_tok / pf_speed), SUM(itl * itl_n), SUM(itl_n), SUM(e2e * e2e_n), SUM(e2e_n), "
                "SUM(slo_ok), SUM(slo_n), SUM(spec_acc), SUM(spec_draft), SUM(itl_ok), SUM(itl_tot) FROM model_metrics "
                "WHERE ts >= ? GROUP BY model", (start,))}
            models = self._models_meta(con)
        finally:
            con.close()
        out = []
        for r in rows:
            (t_sum, t_n, kv_max, pre, kv_act_max, c_in, c_hit, u_in, u_out, u_req, pf_n, pf_t, pf_s,
             i_s, i_n, e_s, e_n, s_ok, s_n, sa, sd, i_ok, i_tot) = extra.get(r[0], (None,) * 23)
            s_good = s_ok * (i_ok / i_tot if i_tot else 1.0) if s_n else None
            meta = models.get(r[0], {})
            secs = r[1] or 0
            energy_wh = (r[8] or 0) / 3600.0
            tokens = r[11]
            if r[16] and r[16] * 2 > r[17]:  # mostly unknown (finish-only counters, no live gauge)
                tokens = None
            out.append({
                "key": r[0], "name": meta.get("name", r[0]), "engine": meta.get("engine"),
                "port": meta.get("port"), "color": meta.get("color"),
                "active_s": round(secs), "gpu_util_avg": rnd(r[2]), "gpu_util_max": rnd(r[3]),
                "gpu_temp_avg": rnd(r[4]), "gpu_temp_max": rnd(r[5]),
                "power_avg": rnd(r[6]), "power_max": rnd(r[7]), "energy_wh": rnd(energy_wh, 2),
                "cpu_util_avg": rnd(r[9]), "cpu_temp_max": rnd(r[10]),
                "tokens": round(tokens) if tokens is not None else None,
                "tok_s_avg": rnd(tokens / secs if secs and tokens is not None else None),
                "tok_per_wh": rnd(tokens / energy_wh if energy_wh > 0 and tokens else None, 0),
                "mem_max": rnd(r[12], 1), "first": r[13], "last": r[14], "throttled": bool(r[15]),
                "ttft_avg_ms": rnd(t_sum / t_n * 1000 if t_n else None), "kv_max": rnd(kv_max),
                "preemptions": int(pre) if pre is not None else None, "kv_active_max": rnd(kv_act_max),
                "cache_reuse": rnd(100 * c_hit / c_in) if c_in else None,
                "tokens_used": round((u_in or 0) + (u_out or 0)) if (u_in or u_out) else None,
                "tokens_per_request": round(((u_in or 0) + (u_out or 0)) / u_req) if u_req and (u_in or u_out) else None,
                "requests": round(u_req) if u_req else None,
                "prefilled": round(pf_n) if pf_n else None,
                "prefill_speed_avg": rnd(pf_t / pf_s) if pf_t and pf_s else None,
                "itl_ms": rnd(i_s / i_n * 1000) if i_n else None, "e2e_ms": rnd(e_s / e_n * 1000) if e_n else None,
                "goodput_pct": rnd(100 * s_good / s_n) if s_n else None,
                "spec_rate": rnd(100 * sa / sd) if sd else None,
            })
        return {"window": window, "models": out}

    def stats(self):
        now = time.time()
        today = local_day(now)
        con = self.store.reader()
        try:
            t_models, t_system = day_aggregate(con, day_start(today), now + 1)
            day_models = collections.defaultdict(dict)
            for row in con.execute("SELECT day, model, " + ", ".join(DAY_MODEL_FIELDS) + " FROM daily_models "
                                   "WHERE day < ?", (today,)):
                day_models[row[0]][row[1]] = dict(zip(DAY_MODEL_FIELDS, row[2:]))
            day_system = {row[0]: dict(zip(DAY_SYSTEM_FIELDS, row[1:])) for row in con.execute(
                "SELECT day, " + ", ".join(DAY_SYSTEM_FIELDS) + " FROM daily_system WHERE day < ?", (today,))}
            meta = self._models_meta(con)
        finally:
            con.close()
        day_models[today] = t_models
        if t_system:
            day_system[today] = t_system
        days = sorted(set(day_models) | set(day_system))
        week_from = (datetime.date.fromisoformat(today) - datetime.timedelta(days=6)).isoformat()

        def derive(d):
            t_in, t_out, req = d.get("tok_in"), d.get("tok_out"), d.get("req_n")
            used = (t_in or 0) + (t_out or 0) if (t_in or t_out) else None
            gen = t_out if t_out else d.get("tokens")
            return {
                "busy_s": round(d.get("active_s") or 0), "tokens_used": round(used) if used else None,
                "prompt_tokens": round(t_in) if t_in else None, "generated": round(gen) if gen else None,
                "requests": round(req) if req else None,
                "tokens_per_request": round(used / req) if used and req else None,
                "tok_s_avg": rnd(d["tokens"] / d["tok_known_s"]) if d.get("tokens") and d.get("tok_known_s") else None,
                "peak_tok_s": rnd(d.get("peak_tok_s")),
                "ttft_avg_ms": rnd(d["ttft_sum"] / d["ttft_n"] * 1000) if d.get("ttft_n") else None,
                "cache_reuse": rnd(100 * d["cache_hit"] / d["cache_in"]) if d.get("cache_in") else None,
                "preemptions": int(d["preempt"]) if d.get("preempt") is not None else None,
                "prefilled": round(d["prefill_n"]) if d.get("prefill_n") else None,
                "from_cache": round(d["cache_hit"]) if d.get("cache_hit") else None,
                "energy_wh": rnd(d.get("energy_wh"), 2), "gpu_temp_max": rnd(d.get("gpu_temp_max")),
                "power_max": rnd(d.get("power_max")),
            }

        def period(sel):
            per_model, total, system, active_days = {}, {}, {}, 0
            for day in sel:
                for key, d in day_models.get(day, {}).items():
                    merge_day(per_model.setdefault(key, {}), d, DAY_MODEL_FIELDS)
                    merge_day(total, d, DAY_MODEL_FIELDS)
                if day in day_system:
                    merge_day(system, day_system[day], DAY_SYSTEM_FIELDS)
                if day_models.get(day):
                    active_days += 1
            sysout = {
                "monitored_s": round(system.get("sampled_s") or 0), "busy_s": round(system.get("busy_s") or 0),
                "energy_wh": rnd(system.get("energy_wh"), 2),
                "gpu_util_avg": rnd(system["util_dt"] / system["sampled_s"]) if system.get("sampled_s") and system.get("util_dt") is not None else None,
                "gpu_temp_max": rnd(system.get("gpu_temp_max")), "cpu_temp_max": rnd(system.get("cpu_temp_max")),
                "power_max": rnd(system.get("power_max")), "throttle_s": round(system.get("throttle_s") or 0),
            }
            models = []
            for key, d in sorted(per_model.items(), key=lambda kv: -((kv[1].get("tok_in") or 0) + (kv[1].get("tok_out") or 0) + (kv[1].get("active_s") or 0))):
                m = meta.get(key, {})
                models.append(dict(derive(d), key=key, name=m.get("name", key), engine=m.get("engine"),
                                   port=m.get("port"), color=m.get("color")))
            tot = derive(total)
            tot["busy_s"] = sysout["busy_s"] or tot["busy_s"]    # overlapping models count once
            tot["tokens_per_wh"] = rnd(tot["generated"] / sysout["energy_wh"], 1) \
                if tot.get("generated") and sysout.get("energy_wh") else None
            return {"from": sel[0] if sel else None, "days": len(sel), "active_days": active_days,
                    "total": tot, "system": sysout, "models": models}

        daily = []
        for day in days[-60:]:
            ms = day_models.get(day, {})
            acc = {}
            for d in ms.values():
                merge_day(acc, d, DAY_MODEL_FIELDS)
            tot = derive(acc)
            sysd = day_system.get(day, {})
            daily.append({"day": day, "tokens_used": tot["tokens_used"], "generated": tot["generated"],
                          "prefilled": tot["prefilled"], "from_cache": tot["from_cache"],
                          "requests": tot["requests"], "tok_s_avg": tot["tok_s_avg"],
                          "busy_s": round(sysd.get("busy_s") or tot["busy_s"] or 0),
                          "energy_wh": rnd(sysd.get("energy_wh"), 2), "gpu_temp_max": rnd(sysd.get("gpu_temp_max")),
                          "per_model": {k: round((d.get("tok_in") or 0) + (d.get("tok_out") or 0)) for k, d in ms.items()},
                          "per_model_busy": {k: round(d.get("active_s") or 0) for k, d in ms.items()}})
        month_from = today[:8] + "01"
        # last 24 hours, hourly: generated, prefill computed, from cache, GPU energy
        h0 = int(now // 3600) * 3600 - 23 * 3600
        hourly = [{"ts": h0 + i * 3600, "generated": 0.0, "prefilled": 0.0, "from_cache": 0.0, "energy_wh": 0.0,
                   "busy_s": 0.0} for i in range(24)]
        con = self.store.reader()
        try:
            gen_int = collections.defaultdict(float)
            for hb, model, g in con.execute(
                    "SELECT CAST((m.ts - ?) / 3600 AS INTEGER), m.model, SUM(m.tok_s * s.dt) FROM model_samples m "
                    "JOIN samples s ON s.ts = m.ts WHERE m.ts >= ? GROUP BY 1, 2", (h0, h0)):
                gen_int[(hb, model)] = g or 0
            for hb, model, out_, pf, ch in con.execute(
                    "SELECT CAST((ts - ?) / 3600 AS INTEGER), model, SUM(tok_out), SUM(prefill_n), SUM(cache_hit) "
                    "FROM model_metrics WHERE ts >= ? GROUP BY 1, 2", (h0, h0)):
                if 0 <= hb < 24:
                    hourly[hb]["generated"] += out_ if out_ else gen_int.pop((hb, model), 0)
                    gen_int.pop((hb, model), None)
                    hourly[hb]["prefilled"] += pf or 0
                    hourly[hb]["from_cache"] += ch or 0
            for (hb, _), g in gen_int.items():
                if 0 <= hb < 24:
                    hourly[hb]["generated"] += g
            for hb, e in con.execute(
                    "SELECT CAST((ts - ?) / 3600 AS INTEGER), SUM(gpu_power * dt) / 3600.0 FROM samples "
                    "WHERE ts >= ? GROUP BY 1", (h0, h0)):
                if 0 <= hb < 24:
                    hourly[hb]["energy_wh"] = e or 0
            for hb, b in con.execute(
                    "SELECT CAST((ts - ?) / 3600 AS INTEGER), SUM(dt) FROM samples WHERE ts >= ? AND ts IN "
                    "(SELECT ts FROM model_samples WHERE ts >= ?) GROUP BY 1", (h0, h0, h0)):
                if 0 <= hb < 24:
                    hourly[hb]["busy_s"] = b or 0
        finally:
            con.close()
        for h in hourly:
            for k in ("generated", "prefilled", "from_cache", "busy_s"):
                h[k] = round(h[k])
            h["energy_wh"] = round(h["energy_wh"], 2)
        return {
            "now": now, "today": today, "first_day": days[0] if days else None, "hourly": hourly,
            "retention_days": self.args.retention_days,
            "periods": {"today": period([today]), "week": period([d for d in days if d >= week_from]),
                        "month": period([d for d in days if d >= month_from]), "all": period(days)},
            "daily": daily,
        }

    def engines(self):
        out = []
        for m in self.tracker.snapshot():
            info = self.tracker.engine_info.get(m["key"])
            if not info:
                continue
            d = {k: v for k, v in info.items() if k != "ts"}
            cmd = " ".join(info["command"])
            d["command"] = cmd[:4000]
            d["color"] = self._color(m["key"])
            d["metrics_url"] = (info["base"] + "/metrics") if info.get("base") and m.get("has_metrics") else None
            d["log_source"] = None if self.args.no_logs else self._log_source(info)[0]
            out.append(d)
        return {"engines": out}

    def _log_source(self, info):
        """(description, kind, target) of where a server's output can be read."""
        c = info.get("container")
        if c and shutil.which("docker"):
            return f"docker logs {c['name']}", "docker", c["id"]
        pid = info.get("pid")
        if pid:
            seen = []
            for fd in (1, 2):
                try:
                    target = os.readlink(f"/proc/{pid}/fd/{fd}")
                except OSError:
                    continue
                if target.startswith("/") and not target.startswith("/dev/") and os.path.isfile(target) \
                        and target not in seen:
                    seen.append(target)
            if seen:
                return seen[0], "file", seen
            if shutil.which("journalctl"):
                return f"journalctl _PID={pid}", "journal", pid
        return None, None, None

    def logs(self, key, lines):
        if self.args.no_logs:
            return {"error": "Log viewing is turned off (--no-logs).", "lines": []}
        info = self.tracker.engine_info.get(key)
        if not info:
            return {"error": "Unknown model.", "lines": []}
        desc, kind, target = self._log_source(info)
        lines = max(20, min(int(lines), 3000))
        try:
            if kind == "docker":
                p = subprocess.run(["docker", "logs", "--tail", str(lines), target], capture_output=True,
                                   text=True, timeout=8, errors="replace")
                out = (p.stdout + p.stderr).splitlines()[-lines:] if p.returncode == 0 else []
                if p.returncode != 0:
                    return {"source": desc, "error": (p.stderr or "docker logs failed").strip()[:300], "lines": []}
            elif kind == "file":
                out = []
                for path in target:
                    out += tail_file(path, lines)
                out = out[-lines:]
            elif kind == "journal":
                p = subprocess.run(["journalctl", f"_PID={target}", "-n", str(lines), "--no-pager", "-o", "cat"],
                                   capture_output=True, text=True, timeout=8, errors="replace")
                out = p.stdout.splitlines()
                if not out:
                    return {"source": desc, "lines": [], "error": "Nothing in the journal for this process. Its output "
                            "goes to a terminal or pipe; start it with output redirected to a file (> server.log 2>&1) "
                            "to see it here."}
            else:
                return {"source": None, "lines": [], "error": "No readable output found for this server (it isn't "
                        "a container and its output isn't going to a file)."}
        except PermissionError:
            return {"source": desc, "lines": [], "error": "Permission denied: run the monitor as the same user as the "
                    "model server (or a member of the docker group)."}
        except Exception as ex:
            return {"source": desc, "lines": [], "error": str(ex)[:300]}
        return {"source": desc, "lines": [ln[:2000] for ln in out], "error": None}

    def cores(self, window):
        with self.lock:
            rows = [r for r in self.core_hist if r[0] >= time.time() - window]
        if not rows:
            return {"t": [], "cores": []}
        step = max(1, len(rows) // 300)
        cols = [rows[i:i + step] for i in range(0, len(rows), step)]
        n = max(len(r[1]) for r in rows)
        grid = [[round(sum(r[1][c] for r in col if c < len(r[1])) / len(col), 1) for col in cols] for c in range(n)]
        return {"t": [round(col[-1][0], 1) for col in cols], "cores": grid}

    def nvidia_smi(self):
        now = time.time()
        if now - self.smi_cache[0] < 3:
            return self.smi_cache[1]
        if not shutil.which("nvidia-smi"):
            text = "nvidia-smi was not found on this machine."
        else:
            try:
                p = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15)
                text = p.stdout + (("\n" + p.stderr) if p.stderr else "")
            except Exception as e:
                text = f"nvidia-smi failed: {e}"
        self.smi_cache = (now, text)
        return text


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------

def window_from(query, default="15m"):
    value = (query.get("window") or [default])[0]
    if value in WINDOWS:
        return WINDOWS[value]
    try:
        return max(60, min(int(value), 31 * 86400))
    except ValueError:
        return WINDOWS[default]


class Handler(BaseHTTPRequestHandler):
    server_version = "SparkMonitor/" + VERSION

    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj):
        self._send(200, json.dumps(obj, separators=(",", ":")), "application/json")

    def do_GET(self):
        app = self.server.app
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            if url.path in ("/", "/index.html"):
                self._send(200, INDEX_HTML, "text/html; charset=utf-8")
            elif url.path == "/api/live":
                self._json(app.live())
            elif url.path == "/api/history":
                self._json(app.history(window_from(query)))
            elif url.path == "/api/summary":
                self._json(app.summary(window_from(query)))
            elif url.path == "/api/engines":
                self._json(app.engines())
            elif url.path == "/api/logs":
                self._json(app.logs((query.get("key") or [""])[0], (query.get("lines") or ["300"])[0]))
            elif url.path == "/api/cores":
                self._json(app.cores(window_from(query, "15m")))
            elif url.path == "/api/stats":
                self._json(app.stats())
            elif url.path == "/api/nvidia-smi":
                self._send(200, app.nvidia_smi(), "text/plain; charset=utf-8")
            elif url.path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            elif url.path == "/healthz":
                self._send(200, "ok", "text/plain")
            else:
                self._send(404, "not found", "text/plain")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            log("request error:\n" + traceback.format_exc())
            try:
                self._send(500, json.dumps({"error": str(e)}), "application/json")
            except Exception:
                pass


def main():
    ap = argparse.ArgumentParser(description="Spark Monitor - dashboard for NVIDIA DGX Spark")
    ap.add_argument("--host", default="0.0.0.0", help="address to listen on (default 0.0.0.0, all interfaces)")
    ap.add_argument("--port", type=int, default=9000, help="dashboard port (default 9000)")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between samples (default 1)")
    ap.add_argument("--probe-interval", type=float, default=3.0,
                    help="seconds between inference-server checks (default 3)")
    ap.add_argument("--db", default="~/.local/share/spark-monitor/metrics.db", help="history database path")
    ap.add_argument("--retention-days", type=float, default=7, help="days of history to keep (default 7)")
    ap.add_argument("--endpoint", action="append", default=[], metavar="[NAME=]URL",
                    help="extra inference server to watch, e.g. --endpoint qwen=http://127.0.0.1:9001 "
                         "(repeatable; useful for Docker port mappings)")
    ap.add_argument("--scan-ports", default="8000-8010,8080-8082,8888,11434,30000,23333",
                    help="local ports to check for OpenAI-compatible servers")
    ap.add_argument("--infernix-log", action="append", default=[], metavar="[PORT=]PATH",
                    help="Infernix --request-log-jsonl file, for the exact active/cache KV split "
                         "(found automatically when readable; repeatable)")
    ap.add_argument("--kv-page-tokens", type=int, default=64,
                    help="tokens per KV cache page for engines that report pages (Infernix); 0 shows pages")
    ap.add_argument("--busy-threshold", type=float, default=15,
                    help="GPU %% above which a server without metrics is counted as busy (default 15)")
    ap.add_argument("--slo-ttft-ms", type=float, default=2000,
                    help=argparse.SUPPRESS)
    ap.add_argument("--slo-itl-ms", type=float, default=100,
                    help=argparse.SUPPRESS)
    ap.add_argument("--no-logs", action="store_true", help="don't show model server logs on the Logs tab")
    ap.add_argument("--demo", action="store_true", help="use synthetic GPU data (for trying it without a GPU)")
    args = ap.parse_args()
    global KV_PAGE_TOKENS
    KV_PAGE_TOKENS = max(0, args.kv_page_tokens)

    app = App(args)
    app.start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    server.app = app
    shown = "localhost" if args.host in ("0.0.0.0", "::") else args.host
    log(f"Spark Monitor {VERSION} on http://{shown}:{args.port}  (GPU: {app.gpu.name} via {app.gpu.source})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spark Monitor</title>
<style>
:root{
  --bg:#111318;--surface:#16191f;--elevated:#1d2027;
  --text:#e6e8eb;--text2:#9aa1ac;--text3:#5f6672;
  --border:rgba(255,255,255,.06);--panel:rgba(255,255,255,.015);--hover:rgba(255,255,255,.04);
  --accent:#ffaa32;--accent-bg:rgba(255,170,50,.12);--accent-line:rgba(255,170,50,.3);
  --warn:#ffb74d;--danger:#ff5f57;--ok:#76b900;--track:rgba(255,255,255,.06);
  --font:"Inter",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --mono:"SF Mono",ui-monospace,Menlo,Consolas,"Liberation Mono",monospace;
  --sidebar:56px;
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{background:var(--bg);color:var(--text);font:13px/1.45 var(--font);-webkit-font-smoothing:antialiased}
::-webkit-scrollbar{width:8px;height:8px}::-webkit-scrollbar-thumb{background:rgba(255,255,255,.08);border-radius:4px}::-webkit-scrollbar-track{background:transparent}
::selection{background:var(--accent-bg)}
code{font:12px var(--mono);color:var(--text2)}
button{font:inherit}

/* sidebar */
.side{position:fixed;inset:0 auto 0 0;width:var(--sidebar);background:var(--surface);border-right:1px solid var(--border);display:flex;flex-direction:column;align-items:center;padding:16px 0 14px;gap:6px;z-index:20}
.logo{writing-mode:vertical-rl;transform:rotate(180deg);font-weight:800;font-size:12px;letter-spacing:4px;background:linear-gradient(0deg,#76b900,#ffaa32);-webkit-background-clip:text;background-clip:text;color:transparent;margin-bottom:14px;user-select:none}
.nav{width:40px;height:40px;border-radius:8px;border:0;background:transparent;color:var(--text3);display:grid;place-items:center;cursor:pointer;transition:background .15s,color .15s;position:relative}
.nav:hover{background:var(--hover);color:var(--text2)}
.nav.on{background:var(--accent-bg);color:var(--accent)}
.nav svg{width:18px;height:18px;fill:none;stroke:currentColor;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round}
.nav .tipx{position:absolute;left:48px;background:var(--elevated);color:var(--text);font-size:11.5px;padding:4px 9px;border-radius:6px;white-space:nowrap;opacity:0;pointer-events:none;transition:opacity .15s;box-shadow:0 4px 18px rgba(0,0,0,.35)}
.nav:hover .tipx{opacity:1}
.grow{flex:1}
.sys{display:flex;flex-direction:column;gap:12px;align-items:center}
.sys>div{display:flex;flex-direction:column;align-items:center}
.sys .l{font-size:9px;font-weight:600;letter-spacing:1px;text-transform:uppercase;color:var(--text3)}
.sys .v{font:600 11px var(--mono);color:var(--text2);margin-top:1px}
.sys .b{width:36px;height:3px;background:var(--track);border-radius:2px;margin-top:4px;overflow:hidden}
.sys .b i{display:block;height:100%;border-radius:2px;transition:width .4s cubic-bezier(.4,0,.2,1)}

/* main + header */
main{margin-left:var(--sidebar);padding:22px clamp(16px,3vw,44px) 70px}
.wrap{max-width:1800px;margin:0 auto}
header{display:flex;align-items:center;gap:14px 18px;flex-wrap:wrap;margin-bottom:6px}
.title{font-size:14px;font-weight:600}
.status{display:flex;align-items:center;gap:8px;color:var(--text3);font:11px var(--mono)}
.dot{width:7px;height:7px;border-radius:50%;background:var(--text3);flex:none}
.dot.ok{background:var(--ok);box-shadow:0 0 8px rgba(118,185,0,.55)}
.dot.bad{background:var(--danger)}
.spacer{flex:1}
.chips{display:flex;gap:4px;flex-wrap:wrap}
.chip{border:1px solid var(--border);background:transparent;color:var(--text3);border-radius:100px;padding:4px 11px;font-size:11.5px;font-weight:500;cursor:pointer;transition:color .15s,background .15s}
.chip:hover{color:var(--text2)}
.chip.on{background:var(--accent-bg);color:var(--accent);border-color:var(--accent-line)}
.alert{margin-top:16px;padding:10px 14px;border-radius:8px;font-size:12.5px;display:none}
.alert.red{background:rgba(255,95,87,.08);color:#ffb3ae;border:1px solid rgba(255,95,87,.2)}
.alert.amber{background:rgba(255,183,77,.07);color:#ffd8a0;border:1px solid rgba(255,183,77,.18)}
.tab{display:none}.tab.on{display:block;animation:fade .2s ease}
@keyframes fade{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.section{margin-top:34px}
.sec-h{display:flex;align-items:baseline;gap:10px;margin-bottom:14px}
.sec-h h2{font-size:10px;font-weight:600;letter-spacing:1px;text-transform:uppercase;color:var(--text3)}
.sec-h em{font-style:normal;font-size:11px;color:var(--text3)}
.panel{background:var(--panel);border-radius:8px}
.empty{color:var(--text3);font-size:12.5px;padding:14px 0}

/* hero metrics */
.hero{margin-top:26px}
.hero-title{font-size:24px;font-weight:700;letter-spacing:-.3px}
.hero-sub{color:var(--text3);font:11px var(--mono);margin-top:5px}
.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:28px 30px;margin-top:24px}
#hero,#sys-metrics{grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:26px 18px}
.m .l{font-size:10px;font-weight:600;letter-spacing:1px;text-transform:uppercase;color:var(--text3);margin-bottom:8px}
.m .n{font:700 32px/1 var(--mono);letter-spacing:-1px;font-variant-numeric:tabular-nums;white-space:nowrap}
.metrics.primary .m .n{font-size:36px}
.m .u{font:400 14px var(--font);color:var(--text3);margin-left:5px;letter-spacing:0}
.m .s{color:var(--text3);font-size:11px;margin-top:7px;min-height:15px;line-height:1.4}
.n.warning{color:var(--warn)}.n.danger{color:var(--danger)}
.bar{height:4px;border-radius:2px;background:var(--track);margin-top:11px;overflow:hidden}
.bar i{display:block;height:100%;border-radius:2px;transition:width .4s cubic-bezier(.4,0,.2,1)}
.bar.split{display:flex}.bar.split i{border-radius:0}.bar.split i:first-child{border-radius:2px 0 0 2px}
.mini{height:48px;margin-top:10px;position:relative}
.g{display:flex;flex-direction:column;align-items:center;text-align:center;min-width:0}
.g .l{align-self:stretch;text-align:center;margin-bottom:6px;min-height:2.7em;display:flex;align-items:flex-end;justify-content:center}
.gw{position:relative;width:132px;height:132px}
.ring{width:100%;height:100%;transform:rotate(135deg);overflow:visible}
.ring circle{fill:none;stroke-width:9;stroke-linecap:round}
.ring .trk{stroke:var(--track)}
.ring .val{transition:stroke-dasharray .5s cubic-bezier(.4,0,.2,1)}
.gc{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;padding-top:4px}
.metrics .g .n{font:700 27px/1 var(--mono);letter-spacing:-1px}
.g .gc .u{margin:5px 0 0;font-size:11px;letter-spacing:0}
.g .mini{align-self:stretch;margin-top:2px}
.g .s{text-align:center;margin-top:4px}
.mini canvas{display:block;width:100%;height:100%}
.mhero{padding-bottom:30px;margin-bottom:4px;border-bottom:1px solid var(--border)}
.mhero:last-child{border-bottom:0}
.mhero .metrics{grid-template-columns:repeat(6,minmax(0,1fr))}
@media (max-width:1200px){.mhero .metrics{grid-template-columns:repeat(3,minmax(0,1fr))}}
@media (max-width:620px){.mhero .metrics{grid-template-columns:repeat(2,minmax(0,1fr))}}
.mhero .hero-title{display:flex;align-items:center;gap:12px;flex-wrap:wrap;word-break:break-all}
.mhero .hero-title .mdot{width:10px;height:10px}
.tier2{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:18px 26px;margin-top:28px;padding-top:22px;border-top:1px solid var(--border)}
.tier2 .m .n{font-size:18px;font-weight:600;letter-spacing:-.3px}
.tier2 .m .u{font-size:12px}

/* model cards */
.models{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:14px}
.model{background:var(--panel);border-radius:8px;padding:16px 18px;transition:background .15s}
.model:hover{background:rgba(255,255,255,.025)}
.model-h{display:flex;align-items:center;gap:10px}
.mdot{width:8px;height:8px;border-radius:50%;flex:none}
.model-name{font-weight:600;font-size:14px;word-break:break-all}
.badge{font-size:10.5px;font-weight:600;padding:2px 8px;border-radius:100px;background:var(--hover);color:var(--text3);white-space:nowrap}
.badge.busy{background:rgba(118,185,0,.14);color:#a6e22e}
.badge.loading{background:rgba(255,183,77,.12);color:var(--warn)}
.model-sub{color:var(--text3);font:11px var(--mono);margin:4px 0 0 18px}
.model-m{display:grid;grid-template-columns:repeat(auto-fill,minmax(96px,1fr));gap:14px 18px;margin-top:16px}
.model-m .n{font-size:20px;font-weight:600;letter-spacing:-.4px}
.model-m .u{font-size:11px}
.model-m .l{margin-bottom:5px}
.model-note{color:var(--text3);font-size:11.5px;margin-top:12px}

/* charts */
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:8px 22px}
.spark{padding:10px 10px 8px;border-radius:4px;cursor:pointer;transition:background .15s}
.spark:hover{background:rgba(255,255,255,.02)}
.spark:hover .sh{color:var(--text2)}
.sh{display:flex;justify-content:space-between;align-items:baseline;gap:10px;font-size:10px;font-weight:600;letter-spacing:1px;text-transform:uppercase;color:var(--text3);margin-bottom:8px;transition:color .15s}
.sh span{font:600 11px var(--mono);letter-spacing:0;text-transform:none;color:var(--text2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.cw{position:relative;height:120px}
.cw canvas{display:block;width:100%;height:100%;cursor:crosshair}
.legend{display:flex;flex-wrap:wrap;gap:3px 12px;font-size:11px;color:var(--text3);margin-top:6px;min-height:15px}
.legend i{display:inline-block;width:10px;height:2px;border-radius:1px;margin-right:5px;vertical-align:middle}
.tip{position:absolute;pointer-events:none;background:var(--elevated);border-radius:6px;padding:7px 10px;font:11.5px var(--mono);white-space:nowrap;z-index:5;display:none;box-shadow:0 4px 24px rgba(0,0,0,.35)}
.tip .t{color:var(--text3);margin-bottom:3px}
.sw{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:7px;flex:none}
.timeline .row{display:flex;align-items:center;gap:12px;height:24px;font-size:12px}
.timeline .lbl{width:220px;flex:none;color:var(--text2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:flex;align-items:center}
.timeline .track{position:relative;flex:1;height:6px;background:var(--track);border-radius:3px;overflow:hidden}
.timeline .track i{position:absolute;top:0;bottom:0;border-radius:3px;min-width:2px;opacity:.85}
.timeline .dur{width:70px;text-align:right;color:var(--text3);font:11px var(--mono)}

/* tables */
.tbl{width:100%;border-collapse:collapse;font-size:12.5px}
.tbl th{font-size:10px;font-weight:600;letter-spacing:1px;text-transform:uppercase;color:var(--text3);text-align:right;padding:8px 12px;border-bottom:1px solid var(--border);white-space:nowrap}
.tbl td{padding:9px 12px;text-align:right;font:12px var(--mono);white-space:nowrap}
.tbl th:first-child,.tbl td:first-child{text-align:left}
.tbl td.txt{font-family:var(--font);font-size:12.5px;white-space:normal}
.tbl tr:nth-child(even) td{background:rgba(255,255,255,.015)}
.tbl tbody tr:hover td{background:var(--hover)}
.tbl .left{text-align:left}
.tbl .cmd{color:var(--text3);max-width:520px;overflow:hidden;text-overflow:ellipsis}
.scroll{overflow-x:auto}
.foot{color:var(--text3);font-size:11px;margin-top:10px}
.strip{display:flex;align-items:center;gap:0;border:1px solid var(--border);border-radius:100px;padding:3px;font:11.5px var(--mono);color:var(--text3);background:var(--panel)}
.strip b{font:700 11px var(--font);letter-spacing:.8px;padding:4px 12px;border-radius:100px;background:rgba(118,185,0,.15);color:#9be15d}
.strip.warning b{background:rgba(255,183,77,.15);color:#ffb74d}.strip.danger b{background:rgba(255,95,87,.18);color:#ff7b72}
.strip span{padding:0 12px;border-left:1px solid var(--border)}.strip span:nth-of-type(1){border-left:0}
.strip em{font-style:normal;font-weight:700;color:var(--text)}
.metrics.inf{grid-template-columns:repeat(4,minmax(0,1fr));margin-top:6px}
@media (max-width:1000px){.metrics.inf{grid-template-columns:repeat(2,minmax(0,1fr))}}
.tbadge{display:inline-block;font:600 9.5px var(--font);letter-spacing:.3px;text-transform:none;padding:2px 8px;border-radius:100px;background:var(--hover);color:var(--text3);margin-left:8px;vertical-align:1px;text-decoration:none}
.tbadge.ok{background:rgba(118,185,0,.15);color:#9be15d}.tbadge.warn{background:rgba(255,183,77,.15);color:#ffb74d}.tbadge.link{cursor:pointer}
.duo{display:flex;gap:22px;margin-top:6px}.duo span{display:block;font-size:10px;color:var(--text3);text-transform:uppercase;letter-spacing:.6px}
.duo b{font:700 26px/1.2 var(--mono);white-space:nowrap}.duo.tri{gap:14px}.duo.tri b{font-size:20px}.duo b small{font:500 11px var(--font);color:var(--text3);margin-left:2px}
.tp{padding:18px 20px;min-height:290px}
.tp .ph{display:flex;justify-content:space-between;align-items:center}.tp .pt{font-size:13px;font-weight:600}
.tp .pd{font-size:11px;color:var(--text3);margin-top:3px}
.tp .big{font:700 30px/1.1 var(--mono);margin:14px 0 10px}.tp .big small{font:500 12px var(--font);color:var(--text3);margin-left:6px}
.hbars{display:flex;align-items:flex-end;gap:3px;height:72px}.hbars i{flex:1;border-radius:2px 2px 0 0;min-height:2px}
.hax{display:flex;justify-content:space-between;font:9.5px var(--mono);color:var(--text3);margin-top:4px}
.trio{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:16px}.trio span{display:block;font-size:10.5px;color:var(--text3)}
.trio b{font:600 14px var(--mono)}.trio em{display:block;font-style:normal;font-size:10px;color:var(--text3)}
.mini-t{width:100%;margin-top:14px;font-size:12px;border-collapse:collapse}.mini-t th{font:600 10px var(--font);color:var(--text3);text-transform:uppercase;letter-spacing:.6px;text-align:right;padding:3px 0}
.mini-t td{padding:4px 0;text-align:right;font-family:var(--mono)}.mini-t td:first-child,.mini-t th:first-child{text-align:left;font-family:var(--font);color:var(--text2)}
.today{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
@media (max-width:1100px){.today{grid-template-columns:1fr}}
.act{margin-top:12px;max-height:230px;overflow:auto}.act div{display:grid;grid-template-columns:10px 1fr auto;gap:8px;align-items:baseline;padding:5px 0;font-size:11.5px;border-bottom:1px solid var(--border)}
.act i{width:6px;height:6px;border-radius:50%;background:#5b8def;display:block}.act i.w{background:#ffb74d}.act i.e{background:#ff5f57}
.act time{font:10px var(--mono);color:var(--text3);white-space:nowrap}.act b{font-weight:600}
.health{display:flex;align-items:center;gap:26px;flex-wrap:wrap;margin-top:22px;padding:20px 24px;border-radius:10px;background:linear-gradient(100deg,rgba(118,185,0,.13),rgba(118,185,0,.02) 60%),var(--panel);border:1px solid rgba(118,185,0,.22)}
.health.warning{background:linear-gradient(100deg,rgba(255,183,77,.14),rgba(255,183,77,.02) 60%),var(--panel);border-color:rgba(255,183,77,.3)}
.health.danger{background:linear-gradient(100deg,rgba(255,95,87,.16),rgba(255,95,87,.02) 60%),var(--panel);border-color:rgba(255,95,87,.35)}
.health .hi{width:46px;height:46px;border-radius:12px;display:grid;place-items:center;background:#5fa83a;flex:none}
.health.warning .hi{background:#d68a1c}.health.danger .hi{background:#d6453d}
.health .hi svg{width:24px;height:24px;fill:none;stroke:#fff;stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round}
.health .ht{flex:1 1 300px;min-width:0}.health .h1{font-size:19px;font-weight:700}.health .h2{font-size:12px;color:var(--text2);margin-top:4px}
.health .hc{padding-left:22px;border-left:1px solid var(--border);min-width:110px}
.health .hc .l{font-size:10px;font-weight:600;letter-spacing:1px;text-transform:uppercase;color:var(--text3)}
.health .hc .v{font:700 24px/1.25 var(--mono);margin-top:4px}.health .hc .v small{font:500 11px var(--font);color:var(--text3);margin-left:3px}
.health .hc .s{font-size:11px;color:var(--text3)}
.eng-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:16px}
.eng{background:var(--panel);border-radius:8px;padding:16px 18px}
.eng h3{font-size:13px;font-weight:600;margin:0 0 12px;display:flex;align-items:center;gap:8px;word-break:break-all}
.eng .kv{padding:0;gap:6px 20px}
.eng code{display:block;margin-top:12px;font:11px/1.5 var(--mono);color:var(--text2);background:rgba(255,255,255,.03);border-radius:6px;padding:10px 12px;word-break:break-all;max-height:120px;overflow:auto}
.log-bar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.log-bar .spacer{flex:1}
.inp{background:var(--panel);border:1px solid var(--border);color:var(--text);border-radius:6px;padding:5px 9px;font:12px var(--mono)}
#log-filter{width:200px}
.tog{font-size:11.5px;color:var(--text3);display:flex;align-items:center;gap:5px;cursor:pointer}
pre.logs{background:var(--panel);border-radius:8px;padding:14px 16px;font:11.5px/1.55 var(--mono);height:calc(100vh - 290px);min-height:300px;overflow:auto;white-space:pre-wrap;word-break:break-all;margin:0;color:var(--text2)}
pre.logs .e{color:#ff7b72}pre.logs .w{color:#ffb74d}pre.logs mark{background:rgba(250,204,21,.25);color:inherit}
.heat-wrap{padding:14px 16px 10px;position:relative}
#heat{width:100%;display:block;height:220px}
.heat-scale{display:flex;align-items:center;gap:8px;justify-content:flex-end;font:10px var(--mono);color:var(--text3);margin-top:8px}
.heat-scale i{display:block;width:140px;height:7px;border-radius:4px;background:linear-gradient(90deg,#1b1f27,#1f6f4a,#76b900,#ffb74d,#ff5f57)}
.st-two{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
@media (max-width:1000px){.st-two{grid-template-columns:1fr}}
.pt2{font-size:13px;font-weight:600;margin-bottom:10px}
.st-g{grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:26px 18px;margin-top:10px}
.st-t{grid-template-columns:repeat(auto-fit,minmax(190px,1fr));margin-top:30px}
.tp .hbars.tall{height:120px}
.st-bars .stack.e{flex-direction:row;align-items:flex-end;gap:1px;background:none}.st-bars .stack.e i{flex:1;border-radius:2px 2px 0 0}
#st-models td:first-child{white-space:nowrap}
.st-bars-wrap{padding:16px 18px 10px}
.st-legend{display:flex;gap:14px;flex-wrap:wrap;font-size:11px;color:var(--text2);margin-bottom:12px}
.st-legend i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px;vertical-align:-1px}
.st-bars{display:flex;align-items:stretch;gap:4px;height:190px}
.st-bars .col{flex:1;display:flex;flex-direction:column;min-width:0;cursor:default}
.st-bars .stack{flex:1;display:flex;flex-direction:column-reverse;border-radius:3px;overflow:hidden;background:rgba(255,255,255,.025)}
.st-bars .stack i{display:block;width:100%}
.st-bars .col:hover .stack{outline:1px solid var(--border)}
.st-bars .col.today .d{color:var(--text)}
.st-bars .d{font:9.5px var(--mono);color:var(--text3);text-align:center;margin-top:5px;height:12px;overflow:hidden}

/* key-value + lists */
.kv{display:grid;grid-template-columns:max-content 1fr;gap:9px 28px;padding:16px 18px;font-size:12.5px}
.kv span{color:var(--text3)}
.kv b{font:500 12px var(--mono)}
.kv b em{font-style:normal;color:var(--text3)}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:22px}
.ev{display:flex;gap:14px;padding:9px 4px;border-bottom:1px solid var(--border);font-size:12.5px;align-items:baseline}
.ev:last-child{border:0}
.ev time{color:var(--text3);font:11px var(--mono);white-space:nowrap;min-width:66px}
.ev .k{font-size:10px;font-weight:600;letter-spacing:.8px;text-transform:uppercase;color:var(--text3);min-width:62px}
.cores{display:grid;grid-template-columns:repeat(auto-fill,minmax(42px,1fr));gap:6px;padding:16px 18px}
.core{display:flex;flex-direction:column;gap:5px;align-items:center}
.core .cb{width:100%;height:36px;background:var(--track);border-radius:3px;position:relative;overflow:hidden}
.core .cb i{position:absolute;left:0;right:0;bottom:0;transition:height .4s cubic-bezier(.4,0,.2,1)}
.core span{font:10px var(--mono);color:var(--text3)}
.sensors{padding:10px 18px}
.sensor{display:flex;align-items:center;gap:12px;padding:6px 0;font-size:12.5px}
.sensor .nm{flex:1;color:var(--text2);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.sensor .bar{width:120px;margin:0}
.sensor b{font:600 12px var(--mono);width:62px;text-align:right}
pre{background:var(--panel);border-radius:8px;padding:16px;overflow:auto;font:12px/1.4 var(--mono);color:var(--text2);max-height:560px;margin-top:12px}
.btn{border:1px solid var(--border);background:transparent;color:var(--text2);border-radius:6px;padding:6px 13px;font-size:12px;cursor:pointer;transition:background .15s}
.btn:hover{background:var(--hover);color:var(--text)}

/* drawer */
.overlay{position:fixed;inset:0;background:rgba(0,0,0,.6);opacity:0;pointer-events:none;transition:opacity .25s;z-index:40}
.overlay.on{opacity:1;pointer-events:auto}
.drawer{position:fixed;top:0;right:0;bottom:0;width:min(960px,94vw);background:var(--surface);border-left:1px solid var(--border);transform:translateX(100%);transition:transform .25s cubic-bezier(.4,0,.2,1);z-index:41;padding:24px 28px;overflow:auto}
.drawer.on{transform:none}
.drawer-h{display:flex;align-items:center;gap:12px}
.drawer-h h3{font-size:16px;font-weight:600}
.drawer-h span{font:12px var(--mono);color:var(--text2)}
.x{margin-left:auto;width:28px;height:28px;border:0;border-radius:4px;background:transparent;color:var(--text3);font-size:20px;line-height:1;cursor:pointer}
.x:hover{color:var(--text);background:var(--hover)}
.dchart{height:420px;background:rgba(255,255,255,.015);border-radius:6px;padding:12px 10px 8px;margin-top:18px;position:relative}
.dchart .cw{height:100%}
.dlegend{margin-top:10px}
.dnote{color:var(--text3);font-size:11.5px;margin:22px 0 8px}

@media (max-width:768px){
  .side{inset:auto 0 0 0;width:100%;height:48px;flex-direction:row;padding:0 8px;justify-content:space-around;border-right:0;border-top:1px solid var(--border)}
  .logo,.sys,.grow,.nav .tipx{display:none}
  main{margin-left:0;padding-bottom:80px}
  .charts,.cols{grid-template-columns:1fr}
  .drawer{width:100vw}
  .timeline .lbl{width:120px}
}
@media (max-width:480px){main{padding:16px 12px 80px}.metrics{grid-template-columns:1fr 1fr;gap:22px}.m .n{font-size:26px}.metrics.primary .m .n{font-size:28px}}
</style>
</head>
<body>
<nav class="side">
  <div class="logo">SPARK</div>
  <button class="nav" data-tab="overview"><svg viewBox="0 0 24 24"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/></svg><span class="tipx">Overview</span></button>
  <button class="nav" data-tab="models"><svg viewBox="0 0 24 24"><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/></svg><span class="tipx">Models</span></button>
  <button class="nav" data-tab="stats"><svg viewBox="0 0 24 24"><path d="M4 20h16"/><rect x="5" y="11" width="3.2" height="6" rx=".8"/><rect x="10.4" y="6" width="3.2" height="11" rx=".8"/><rect x="15.8" y="13" width="3.2" height="4" rx=".8"/></svg><span class="tipx">Statistics</span></button>
  <button class="nav" data-tab="system"><svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="7" rx="1.5"/><rect x="3" y="13" width="18" height="7" rx="1.5"/><path d="M7 7.5h.01M7 16.5h.01"/></svg><span class="tipx">System</span></button>
  <button class="nav" data-tab="events"><svg viewBox="0 0 24 24"><path d="M8 6h13M8 12h13M8 18h13M3.5 6h.01M3.5 12h.01M3.5 18h.01"/></svg><span class="tipx">Events</span></button>
  <button class="nav" data-tab="logs"><svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 9l3 3-3 3M12 15h5"/></svg><span class="tipx">Logs</span></button>
  <div class="grow"></div>
  <div class="sys">
    <div><span class="l">GPU</span><span class="v" id="sb-gpu">–</span><span class="b"><i id="sb-gpu-b" style="background:rgba(79,195,247,.6)"></i></span></div>
    <div><span class="l">CPU</span><span class="v" id="sb-cpu">–</span><span class="b"><i id="sb-cpu-b" style="background:rgba(129,199,132,.6)"></i></span></div>
    <div><span class="l">RAM</span><span class="v" id="sb-ram">–</span><span class="b"><i id="sb-ram-b" style="background:rgba(179,157,219,.6)"></i></span></div>
  </div>
</nav>

<main><div class="wrap">
  <header>
    <div class="title">Spark Monitor</div>
    <div class="status"><span class="dot" id="conn"></span><span id="hostmeta">connecting…</span></div>
    <div class="spacer"></div>
    <div class="strip ok" id="strip"></div>
    <div class="spacer"></div>
    <div class="status" id="clock"></div>
    <div class="chips" id="win"></div>
  </header>
  <div class="alert red" id="thr"></div>
  <div class="alert amber" id="unattr">The GPU is busy but the work can't be pinned to one model: several loaded servers report no request metrics. Enable metrics (llama.cpp <code>--metrics</code>, SGLang <code>--enable-metrics</code>) to attribute it exactly.</div>

  <!-- OVERVIEW -->
  <section class="tab" id="tab-overview">
    <div class="health ok" id="health"></div>
    <div class="hero">
      <div class="hero-title" id="gpu-title">GPU</div>
      <div class="hero-sub" id="gpu-sub"></div>
      <div class="metrics primary" id="hero"></div>
    </div>
    <div class="section"><div class="sec-h"><h2>Inference</h2><em>all models together</em></div><div class="metrics inf" id="ov-inf"></div></div>
    <div class="section"><div class="today"><div class="panel tp" id="ov-energy"></div><div class="panel tp" id="ov-tokens"></div><div class="panel tp" id="ov-activity"></div></div></div>
    <div class="section"><div class="sec-h"><h2>Models</h2><em id="ov-models-note"></em></div><div class="models" id="ov-models"></div></div>
    <div class="section"><div class="sec-h"><h2>History</h2><em>click a chart to expand and compare</em></div><div class="charts" id="ov-charts"></div></div>
  </section>

  <!-- MODELS -->
  <section class="tab" id="tab-models">
    <div id="md-models"></div>
    <div class="section"><div class="sec-h"><h2>GPU &amp; system history</h2><em>click a chart to expand and compare</em></div><div class="charts" id="md-sys"></div></div>
    <div class="section" id="engwrap" style="display:none"><div class="sec-h"><h2>Engines</h2><em>launch settings and what each server reports about itself</em></div><div class="eng-grid" id="engines"></div></div>
    <div class="section"><div class="sec-h"><h2>Busy timeline</h2><em id="tl-note"></em></div><div class="panel timeline" id="timeline" style="padding:14px 18px"></div></div>
    <div class="section"><div class="sec-h"><h2>Per-model history</h2></div><div class="charts" id="md-charts"></div></div>
    <div class="section"><div class="sec-h"><h2>Model comparison</h2><em id="sumnote"></em></div>
      <div class="panel scroll"><table class="tbl" id="summary"></table></div>
      <div class="foot">Busy time comes from each server's request metrics, or from GPU load when a server has none. When two models are busy at once they share the same GPU readings and energy.</div></div>
  </section>

  <!-- STATISTICS -->
  <section class="tab" id="tab-stats">
    <div class="hero"><div class="hero-title">Statistics</div><div class="hero-sub" id="st-sub"></div></div>
    <div class="section"><div class="sec-h"><h2 id="st-ptitle">Today</h2><em id="st-prange"></em><div class="spacer"></div><div class="chips" id="st-period"></div></div>
      <div class="metrics primary st-g" id="st-gauges"></div>
      <div class="metrics st-t" id="st-tiles"></div></div>
    <div class="section"><div class="sec-h"><h2>Last 24 hours</h2><em>hourly</em></div><div class="st-two">
      <div class="panel tp" id="st-h-tok"></div><div class="panel tp" id="st-h-energy"></div></div></div>
    <div class="section"><div class="sec-h"><h2>Per day</h2><em id="st-bars-note"></em></div><div class="st-two">
      <div class="panel st-bars-wrap"><div class="pt2">Tokens used</div><div class="st-legend" id="st-legend"></div><div class="st-bars" id="st-bars"></div></div>
      <div class="panel st-bars-wrap"><div class="pt2">GPU energy and busy time</div><div class="st-legend"><span><i style="background:#ffb74d"></i>energy</span><span><i style="background:#4fc3f7"></i>busy hours</span></div><div class="st-bars" id="st-ebars"></div></div></div></div>
    <div class="section"><div class="sec-h"><h2>By model</h2><em id="st-mnote"></em></div>
      <div class="panel scroll"><table class="tbl" id="st-models"></table></div>
      <div class="foot" id="st-foot"></div></div>
  </section>

  <!-- GPU -->

  <!-- SYSTEM -->
  <section class="tab" id="tab-system">
    <div class="hero"><div class="hero-title" id="sys-title">System</div><div class="hero-sub" id="sys-sub"></div>
      <div class="metrics" id="sys-metrics"></div></div>
    <div class="section"><div class="sec-h"><h2>History</h2><em>click a chart to expand and compare</em></div><div class="charts" id="gpu-charts"></div><div class="charts" id="sys-charts" style="margin-top:16px"></div></div>
    <div class="section" id="sensorwrap"><div class="sec-h"><h2>Temperature sensors</h2></div><div class="panel sensors" id="sensors"></div></div>
    <div class="section"><div class="sec-h"><h2>Per-core CPU heatmap</h2><em id="heatnote"></em></div><div class="panel heat-wrap"><canvas id="heat"></canvas><div class="tip" id="heattip"></div><div class="heat-scale"><span>0%</span><i></i><span>100%</span></div></div></div>
    <div class="section" id="procwrap"><div class="sec-h"><h2>GPU processes</h2><em id="procnote"></em></div><div class="panel scroll"><table class="tbl" id="procs"></table></div></div>
    <div class="section"><div class="sec-h"><h2>GPU details</h2></div><div class="panel kv" id="gpuinfo"></div></div>
    <div class="section"><div class="sec-h"><h2>nvidia-smi</h2></div><button class="btn" id="smibtn">Show output</button><pre id="smi" style="display:none"></pre></div>
    <div class="section" id="netwrap"><div class="sec-h"><h2>Network interfaces</h2></div><div class="panel kv" id="ifaces"></div></div>
  </section>

  <!-- LOGS -->
  <section class="tab" id="tab-logs">
    <div class="hero"><div class="hero-title">Logs</div><div class="hero-sub" id="log-sub">model server output</div></div>
    <div class="section"><div class="log-bar"><div class="chips" id="log-models"></div><div class="spacer"></div>
      <input id="log-filter" class="inp" placeholder="filter" spellcheck="false">
      <label class="tog"><input type="checkbox" id="log-errs"> errors &amp; warnings</label>
      <select id="log-lines" class="inp"><option>200</option><option selected>500</option><option>1000</option><option>3000</option></select>
      <label class="tog"><input type="checkbox" id="log-follow" checked> follow</label></div>
      <pre class="logs" id="log-out">Choose a model.</pre><div class="foot" id="log-foot"></div></div>
  </section>

  <!-- EVENTS -->
  <section class="tab" id="tab-events">
    <div class="section"><div class="sec-h"><h2>Events</h2><em>model starts and stops, busy and idle periods, throttling</em></div><div class="panel" style="padding:6px 16px" id="events"></div></div>
  </section>
</div></main>

<div class="overlay" id="overlay"></div>
<aside class="drawer" id="drawer">
  <div class="drawer-h"><h3 id="d-title"></h3><span id="d-now"></span><button class="x" id="d-close" title="Close">×</button></div>
  <div class="dchart"><div class="cw" id="d-chart"></div></div>
  <div class="legend dlegend" id="d-legend"></div>
  <div class="dnote">Overlay another metric (scaled to fit; hover shows real values):</div>
  <div class="chips" id="d-chips"></div>
</aside>

<script>
"use strict";
const PALETTE=['#76b900','#ff6b8b','#c77dff','#2dd4bf','#fb923c','#3fa7ff','#facc15','#a3e635'];
const RGB={util:'79,195,247',temp:'255,138,101',mem:'179,157,219',power:'255,213,79',fan:'128,203,196',cpu:'129,199,132',
  net:'77,208,225',net2:'192,132,252',disk:'56,189,248',disk2:'251,113,133',clock:'144,224,239',gr:'167,139,250',mclk:'244,114,182',
  vclk:'251,191,36',hot:'255,123,114',enc:'245,158,11',dec:'34,211,238',swap:'107,114,128',
  tok:'163,230,53',prompt:'77,208,225',prefill:'45,212,191',hit:'250,204,21',used:'125,211,252',avgreq:'251,146,60',ttft:'255,183,77',kv:'179,157,219',kvidle:'179,157,219',reqs:'79,195,247',mmem:'240,98,146',
  itl:'244,114,182',e2e:'192,132,252',slo:'52,211,153',spec:'96,165,250',expert:'251,191,36'};
const FIELD_COLOR={tok:'tok',prompt:'prompt',read:'prompt',prefill:'prompt',pf_speed:'prompt',prefill_n:'prefill',dec_t:'e2e',pre_t:'e2e',itl:'itl',e2e:'e2e',queue:'e2e',slo:'slo',spec:'spec',ttft:'ttft',kv_pct:'kv',kv_active:'kv',running:'reqs',waiting:'reqs',gpu_mem:'mmem',rss:'mmem'};
const col=(k,a=1)=>`rgba(${RGB[k]},${a})`;
const WINDOWS=['5m','15m','1h','6h','24h','7d'];
const HIST_EVERY={'5m':2000,'15m':3000,'1h':5000,'6h':15000,'24h':30000,'7d':60000};
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const store={get(k,d){try{return localStorage.getItem(k)||d}catch(e){return d}},set(k,v){try{localStorage.setItem(k,v)}catch(e){}}};
let WIN=store.get('sparkmon.win','15m');if(!HIST_EVERY[WIN])WIN='15m';
let TAB=(location.hash||'').slice(1)||store.get('sparkmon.tab','overview');
let MODELS={},LASTH=null,LASTL=null,BUILT={};
const colorOf=k=>{const m=MODELS[k];return m&&m.color!=null?PALETTE[m.color%PALETTE.length]:'#8c95a3'};
const nameOf=k=>(MODELS[k]&&MODELS[k].name)||String(k).split('|')[1]||k;
const fmt=(v,d=0)=>v==null||isNaN(v)?'–':Number(v).toFixed(d);
const pad=n=>String(n).padStart(2,'0');
function fmtTime(ts,secs){const d=new Date(ts*1000);return pad(d.getHours())+':'+pad(d.getMinutes())+(secs?':'+pad(d.getSeconds()):'')}
function fmtDay(ts){const d=new Date(ts*1000);return (d.getMonth()+1)+'/'+d.getDate()+' '+pad(d.getHours())+':'+pad(d.getMinutes())}
function fmtWhen(ts){const d=new Date(ts*1000);return d.toDateString()===new Date().toDateString()?fmtTime(ts,true):fmtDay(ts)}
function fmtDur(s){s=Math.round(s||0);if(s<60)return s+'s';if(s<3600)return Math.floor(s/60)+'m '+(s%60)+'s';if(s<86400)return Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m';return Math.floor(s/86400)+'d '+Math.floor(s%86400/3600)+'h'}
function fmtBig(v){if(v==null)return '–';if(v>=1e6)return (v/1e6).toFixed(2)+'M';if(v>=1e4)return (v/1e3).toFixed(1)+'k';return Math.round(v).toLocaleString()}
function fmtMs(v){return v==null?'–':v>=1000?(v/1000).toFixed(2)+' s':Math.round(v)+' ms'}
function hexA(h,a){if(h.startsWith('rgba'))return h.replace(/[\d.]+\)$/,a+')');const n=parseInt(h.slice(1),16);return `rgba(${n>>16&255},${n>>8&255},${n&255},${a})`}
function niceMax(v){if(!(v>0))return 1;const p=Math.pow(10,Math.floor(Math.log10(v)));for(const m of [1,1.2,1.6,2,4,6,8,10])if(m*p>=v)return m*p;return 10*p}
function niceStep(t){for(const s of [10,15,30,60,120,300,600,900,1800,3600,7200,10800,21600,43200,86400])if(s>=t)return s;return 86400}
function axisFmt(v){return Math.abs(v)>=1000?(v/1000).toFixed(v%1000?1:0)+'k':(Math.abs(v)<10&&v%1?v.toFixed(1):v.toFixed(0))}
const tempCls=v=>v==null?'':v>=95?'danger':v>=85?'warning':'';
const has=a=>Array.isArray(a)&&a.some(v=>v!=null&&v>0.05);

/* ---------------- chart ---------------- */
class Chart{
  constructor(box,o){
    this.o=o||{};this.box=box;
    box.innerHTML='<canvas></canvas><div class="tip"></div>';
    this.cv=box.querySelector('canvas');this.tip=box.querySelector('.tip');this.ctx=this.cv.getContext('2d');
    this.d=null;this.hx=null;
    if(!this.o.mini){
      this.cv.addEventListener('mousemove',e=>{const r=this.cv.getBoundingClientRect();this.hx=e.clientX-r.left;this.draw()});
      this.cv.addEventListener('mouseleave',()=>{this.hx=null;this.draw()});
    }
    new ResizeObserver(()=>this.draw()).observe(box);
  }
  set(d){this.d=d;this.draw()}
  draw(){
    const W=this.box.clientWidth,H=this.box.clientHeight,dpr=window.devicePixelRatio||1;
    if(!W||!H)return;
    const cw=Math.round(W*dpr),ch=Math.round(H*dpr);
    if(this.cv.width!==cw||this.cv.height!==ch){this.cv.width=cw;this.cv.height=ch}
    const c=this.ctx,o=this.o,d=this.d;c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,W,H);
    c.font='10.5px '+getComputedStyle(document.body).getPropertyValue('--mono');
    const L=o.mini?0:40,R=o.mini?0:6,T=o.mini?2:10,B=o.mini?2:18,pw=W-L-R,ph=H-T-B;
    if(!d||!d.t.length||!d.series.length){if(!o.mini){c.fillStyle='#5f6672';c.textBaseline='middle';c.fillText('Waiting for data…',L+8,T+ph/2)}this.tip.style.display='none';return}
    const t0=d.t0,t1=d.t1,X=t=>L+(t-t0)/(t1-t0)*pw;
    let lo=Infinity,hi=-Infinity;
    for(const s of d.series)if(!s.overlay)for(const v of s.values)if(v!=null){if(v<lo)lo=v;if(v>hi)hi=v}
    let mx=o.max!=null?o.max:niceMax(Math.max(hi*1.12,o.floor||1)),mn=o.min||0;
    if(o.autoMin&&lo<Infinity){mn=Math.max(0,Math.floor((lo-5)/10)*10);mx=mn+Math.max(20,Math.ceil((hi+5-mn)/20)*20)}
    d._mx=mx;
    const Y=v=>T+ph-(Math.min(Math.max(v,mn),mx)-mn)/(mx-mn)*ph;
    if(!o.mini)for(const b of d.bands){const x0=Math.max(L,X(b.start)),x1=Math.min(L+pw,X(b.end));if(x1<x0)continue;c.fillStyle=hexA(b.color,.07);c.fillRect(x0,T,Math.max(1.5,x1-x0),ph);c.fillStyle=hexA(b.color,.8);c.fillRect(x0,T+ph+1,Math.max(1.5,x1-x0),2)}
    if(!o.mini){
      c.strokeStyle='rgba(255,255,255,.045)';c.lineWidth=1;c.fillStyle='#5f6672';c.textAlign='right';c.textBaseline='middle';
      for(let i=0;i<=3;i++){const v=mn+(mx-mn)*i/3,y=Math.round(Y(v))+.5;c.beginPath();c.moveTo(L,y);c.lineTo(L+pw,y);c.stroke();c.fillText(axisFmt(v),L-7,y)}
      c.textAlign='center';c.textBaseline='top';
      const span=t1-t0,step=niceStep(span/Math.max(2,Math.floor(pw/110))),tz=new Date().getTimezoneOffset()*60;
      for(let t=Math.ceil((t0-tz)/step)*step+tz;t<=t1;t+=step){const x=X(t);if(x<L+16||x>L+pw-16)continue;c.fillText(span>129600?fmtDay(t):fmtTime(t,span<=600),x,T+ph+5)}
      for(const m of d.markers){const x=Math.round(X(m.ts))+.5;if(x<L||x>L+pw)continue;c.strokeStyle=hexA(m.color,.5);c.setLineDash([2,3]);c.beginPath();c.moveTo(x,T);c.lineTo(x,T+ph);c.stroke();c.setLineDash([])}
    }
    c.save();c.beginPath();c.rect(L,T-1,pw,ph+2);c.clip();
    const fillOne=d.series.filter(s=>!s.dash&&!s.overlay).length<=2;
    for(const s of d.series){
      const pts=[];let seg=[];let lastT=null;const maxGap=s.connect?Math.max(d.gap,60):d.gap;
      for(let i=0;i<d.t.length;i++){const v=s.values[i];
        if(v==null){if(!s.connect&&seg.length){pts.push(seg);seg=[]}continue}
        if(lastT!=null&&d.t[i]-lastT>maxGap&&seg.length){pts.push(seg);seg=[]}
        lastT=d.t[i];seg.push([X(d.t[i]),Y(v)])}
      if(seg.length)pts.push(seg);
      for(const sg of pts){
        if(fillOne&&!s.dash&&!s.overlay&&sg.length>1){
          const g=c.createLinearGradient(0,T,0,T+ph);g.addColorStop(0,hexA(s.color,o.mini?.28:.18));g.addColorStop(1,hexA(s.color,0));
          c.fillStyle=g;c.beginPath();c.moveTo(sg[0][0],T+ph);for(const p of sg)c.lineTo(p[0],p[1]);c.lineTo(sg[sg.length-1][0],T+ph);c.closePath();c.fill()}
        c.strokeStyle=s.color;c.lineWidth=s.width||(o.mini?1.4:1.5);c.lineJoin='round';c.setLineDash(s.dash?[5,4]:(s.overlay?[2,3]:[]));
        c.beginPath();sg.forEach((p,i)=>i?c.lineTo(p[0],p[1]):c.moveTo(p[0],p[1]));c.stroke();c.setLineDash([]);
        if(s.connect||sg.length===1){c.fillStyle=s.color;for(const p of sg){c.beginPath();c.arc(p[0],p[1],o.mini?1.8:2.6,0,7);c.fill()}}}
    }
    c.restore();
    if(o.mini||this.hx==null||this.hx<L||this.hx>L+pw){this.tip.style.display='none';return}
    const tt=t0+(this.hx-L)/pw*(t1-t0);let bi=0,bd=Infinity;
    for(let i=0;i<d.t.length;i++){const dd=Math.abs(d.t[i]-tt);if(dd<bd){bd=dd;bi=i}}
    const x=X(d.t[bi]);c.strokeStyle='rgba(255,255,255,.18)';c.beginPath();c.moveTo(Math.round(x)+.5,T);c.lineTo(Math.round(x)+.5,T+ph);c.stroke();
    let rows='';
    for(const s of d.series){const v=s.values[bi];if(v==null)continue;c.fillStyle=s.color;c.beginPath();c.arc(x,Y(v),2.8,0,7);c.fill();
      const real=s.real?s.real[bi]:v,unit=s.unit!=null?s.unit:(o.unit||''),dec=s.dec!=null?s.dec:(o.dec||0);
      rows+=`<div><span class="sw" style="background:${s.color}"></span>${esc(s.name)}: <b>${fmt(real,dec)}</b> ${unit}${s.notes&&s.notes[bi]?' <span style="color:#5f6672">'+esc(s.notes[bi])+'</span>':''}</div>`}
    const seen=new Set();for(const b of d.bands){if(d.t[bi]>=b.start-d.bucket&&d.t[bi]<=b.end+d.bucket&&!seen.has(b.label)){seen.add(b.label);rows+=`<div style="color:${b.color}">▮ ${esc(b.label)} busy</div>`}}
    this.tip.innerHTML=`<div class="t">${(t1-t0)>86400?fmtDay(d.t[bi]):fmtTime(d.t[bi],true)}</div>${rows||'<div>no data</div>'}`;
    this.tip.style.display='block';const tw=this.tip.offsetWidth;
    this.tip.style.left=(x+14+tw>W?x-14-tw:x+14)+'px';this.tip.style.top='4px';
  }
}

/* ---------------- chart specs ---------------- */
const per=(obj,k,label,mk)=>({name:nameOf(k)+(label||''),color:mk&&Object.keys(obj).length<=1?col(mk):colorOf(k),values:obj[k]});
const S1=(name,key,values,extra)=>Object.assign({name,color:col(key),values},extra||{});
const SPECS={
  gpu_util:{title:'GPU utilization',unit:'%',max:100,build:H=>[S1('GPU','util',H.gpu_util)],now:L=>fmt(L.s.gpu_util)+' %'},
  gpu_temp:{title:'Temperature',unit:'°C',autoMin:true,build:H=>[S1('GPU','temp',H.gpu_temp)].concat(has(H.cpu_temp)?[S1('Hottest sensor','hot',H.cpu_temp)]:[]),
    now:L=>'GPU '+fmt(L.s.gpu_temp)+' °C'+(L.s.cpu_temp!=null?' · hottest '+fmt(L.s.cpu_temp)+' °C':'')},
  gpu_power:{title:'GPU power',unit:'W',dec:1,floor:20,build:H=>has(H.gpu_power)?[S1('Power','power',H.gpu_power)]:null,now:L=>fmt(L.s.gpu_power,1)+' W'},
  mem:{title:'Unified memory',unit:'GB',dec:1,floor:8,maxFrom:L=>Math.ceil(L.s.mem_total||0)||null,
    build:H=>[S1('Used','mem',H.mem_used)].concat(has(H.swap_used)?[S1('Swap','swap',H.swap_used)]:[]),now:L=>`${fmt(L.s.mem_used,1)} / ${fmt(L.s.mem_total,0)} GB`},
  cpu_temp:{title:'CPU / SoC temperature',unit:'°C',autoMin:true,build:H=>has(H.cpu_temp)?[S1('Hottest sensor','hot',H.cpu_temp)]:null,now:L=>fmt(L.s.cpu_temp)+' °C'},
  cpu_util:{title:'CPU utilization',unit:'%',max:100,build:H=>[S1('CPU','cpu',H.cpu_util)],now:L=>fmt(L.s.cpu_util)+' %'},
  clocks:{title:'GPU clocks',unit:'MHz',floor:500,build:H=>{const a=[['SM','clock',H.sm_clock],['Graphics','gr',H.gr_clock],['Memory','mclk',H.mem_clock],['Video','vclk',H.video_clock]].filter(x=>has(x[2])).map(x=>S1(x[0],x[1],x[2]));return a.length?a:null},
    now:L=>L.s.sm_clock!=null?'SM '+L.s.sm_clock+' MHz':'–'},
  pcie:{title:'PCIe throughput',unit:'MB/s',dec:1,floor:5,build:H=>has(H.pcie_rx)||has(H.pcie_tx)?[S1('RX','net',H.pcie_rx),S1('TX','net2',H.pcie_tx)]:null,now:L=>L.s.pcie_rx!=null?`RX ${fmt(L.s.pcie_rx,1)} · TX ${fmt(L.s.pcie_tx,1)} MB/s`:'–'},
  fan:{title:'Fan speed',unit:'%',max:100,build:H=>has(H.fan)?[S1('Fan','fan',H.fan)]:null,now:L=>L.s.fan!=null?L.s.fan+' %':'–'},
  codec:{title:'Video encoder / decoder',unit:'%',max:100,build:H=>has(H.enc)||has(H.dec)?[S1('Encoder','enc',H.enc),S1('Decoder','dec',H.dec)]:null,now:L=>L.s.enc!=null?`enc ${L.s.enc} % · dec ${fmt(L.s.dec)} %`:'–'},
  disk:{title:'Disk I/O',unit:'MB/s',dec:1,floor:5,build:H=>H.disk_r&&H.disk_r.some(v=>v!=null)?[S1('Read','disk',H.disk_r),S1('Write','disk2',H.disk_w)]:null,now:L=>`read ${fmt(L.s.disk_r,1)} · write ${fmt(L.s.disk_w,1)} MB/s`},
  net:{title:'Network',unit:'MB/s',dec:2,floor:1,build:H=>H.net_rx&&H.net_rx.some(v=>v!=null)?[S1('Received','net',H.net_rx),S1('Sent','net2',H.net_tx)]:null,now:L=>`↓ ${fmt(L.s.net_rx,2)} · ↑ ${fmt(L.s.net_tx,2)} MB/s`},
  tok:{title:'Token generation / decode throughput',unit:'tok/s',dec:1,floor:10,build:H=>{const a=[];for(const k of Object.keys(H.tok||{})){const sr=per(H.tok,k,'','tok');a.push(sr);const v=H.averages&&H.averages[k]&&H.averages[k].tok_s;if(v!=null)a.push({name:nameOf(k)+' avg',color:sr.color,values:H.t.map(()=>v),dash:true,width:1.1})}return a.length?a:null},
    now:L=>fmt(L.s.tok_s,1)+' tok/s'},
  tok_total:{title:'Token generation / decode throughput (all models)',unit:'tok/s',dec:1,floor:10,build:H=>H.tok_s&&H.tok_s.some(v=>v!=null)?[S1('All models','tok',H.tok_s)]:null,now:L=>fmt(L.s.tok_s,1)+' tok/s'},
  prompt:{title:'Prompt processing / prefill throughput (per request)',unit:'tok/s',dec:0,floor:100,build:H=>{
    const sp=Object.keys(H.pf_speed||{});const rest=Object.keys(H.prefill||{}).filter(x=>!sp.includes(x));
    const a=sp.map(x=>Object.assign(per(H.pf_speed,x,' per request','prompt'),{connect:true})).concat(rest.map(x=>per(H.prefill,x,' input rate','prompt')))
      .concat(sp.filter(x=>H.prefill&&H.prefill[x]).map(x=>Object.assign(per(H.prefill,x,' computed/s','prompt'),{dash:true,width:1.1})))
      .concat(sp.filter(x=>H.read&&H.prefill&&H.read[x]&&H.prefill[x]).map(x=>Object.assign(per({[x]:H.read[x].map((v,i)=>v!=null&&H.prefill[x][i]!=null?Math.max(0,v-H.prefill[x][i]):null)},x,' from cache/s','prompt'),{dash:true,width:.9,color:'#8c95a3'})));
    return a.length?a:null},
    now:L=>{const m=L.models.filter(x=>x.prefill_speed!=null);return m.length?'last '+fmtBig(Math.max(...m.map(x=>x.prefill_speed)))+' tok/s':'–'}},
  prefill_n:{title:'Prefill amount (tokens computed, excl. cache)',unit:'tokens',dec:0,floor:10,build:H=>{const ks=Object.keys(H.prefill_n||{});return ks.length?ks.map(x=>per(H.prefill_n,x,'','prompt')):null},
    now:L=>{const a=LASTH&&LASTH.averages?Object.values(LASTH.averages).reduce((s,v)=>s+(v.prefill_tokens||0),0):0;return a?fmtBig(a)+' tokens ('+WIN+')':'–'}},
  tpr:{title:'Time per request (solid prefill · dashed decode · dotted queue)',unit:'ms',dec:0,floor:100,build:H=>{const a=[];
    for(const x of new Set(Object.keys(H.pre_t||{}).concat(Object.keys(H.dec_t||{}),Object.keys(H.queue||{})))){
      if(H.pre_t&&H.pre_t[x])a.push(Object.assign(per(H.pre_t,x,' prefill','e2e'),{connect:true}));
      if(H.dec_t&&H.dec_t[x])a.push(Object.assign(per(H.dec_t,x,' decode','e2e'),{connect:true,dash:true}));
      if(H.queue&&H.queue[x])a.push(Object.assign(per(H.queue,x,' queue','e2e'),{connect:true,dash:true,width:.9}))}return a.length?a:null},
    now:L=>{const a=LASTH&&LASTH.averages?Object.values(LASTH.averages).find(v=>v.decode_t_ms!=null):null;return a?'decode '+fmtMs(a.decode_t_ms)+' avg':'–'}},
  spec:{title:'Speculative decoding acceptance',unit:'%',dec:1,max:100,build:H=>{const ks=Object.keys(H.spec||{});return ks.length?ks.map(x=>Object.assign(per(H.spec,x,'','spec'),{connect:true})):null},
    now:L=>{const m=L.models.find(x=>x.spec_rate!=null);return m?fmt(m.spec_rate,0)+' % accepted':'–'}},
  prompt_rate:{title:'Prompt input rate (dashed: incl. cache)',unit:'tok/s',dec:1,floor:10,build:H=>{const ks=[...new Set(Object.keys(H.prefill||{}).concat(Object.keys(H.read||{})))];
    return ks.length?ks.flatMap(x=>{const pf=H.prefill&&H.prefill[x],rd=H.read&&H.read[x];const same=pf&&rd&&pf.every((v,i)=>v===rd[i]);
      return [].concat(pf?[per(H.prefill,x,'','prompt')]:[],rd&&!same?[Object.assign(per(H.read,x,' incl. cache','prompt'),{dash:true,width:1.2})]:[])}):null},
    now:L=>{const m=L.models.filter(x=>x.has_metrics);return m.length?fmtBig(m.reduce((a,x)=>a+(x.prefill_tps||0),0))+' tok/s':'–'}},
  ttft:{title:'Time to first token',unit:'ms',floor:100,build:H=>{const k=Object.keys(H.ttft||{});return k.length?k.map(x=>Object.assign(per(H.ttft,x,'','ttft'),{connect:true})):null},
    now:L=>{const m=L.models.find(x=>x.ttft_ms!=null);return m?'last '+fmtMs(m.ttft_ms):'–'}},
  kv:{title:'KV cache (solid active · dashed incl. cache)',unit:'%',dec:1,max:100,build:H=>{const ks=Object.keys(H.kv_pct||{});if(!ks.length)return null;
    const note=x=>H.t.map((_,i)=>{const uu=(H.kv_used[x]||[])[i],t=(H.kv_total[x]||[])[i];return uu!=null&&t?`(${fmtBig(uu)} / ${fmtBig(t)} tok)`:''});
    return ks.flatMap(x=>{const act=H.kv_active&&H.kv_active[x];const eo=['vLLM','SGLang'].includes((MODELS[x]||{}).engine);const tot=Object.assign(per(H.kv_pct,x,act?' incl. cache':(eo?' active':''),'kv'),{notes:note(x)});
      if(!act)return [tot];const a=per(H.kv_active,x,' active','kv');return [a,Object.assign(tot,{dash:true,width:1.2})]})},
    now:L=>{const m=L.models.find(x=>x.kv!=null);if(!m)return '–';return m.kv_active!=null?`active ${fmt(m.kv_active,1)} % · cache ${fmt(m.kv_cache,1)} %`:(m.kv_split==='engine'?'active ':'')+fmt(m.kv,1)+' %'}},
  reqs:{title:'Requests (solid running · dashed waiting)',unit:'',dec:1,floor:2,build:H=>{const ks=[...new Set(Object.keys(H.running||{}).concat(Object.keys(H.waiting||{})))];
    return ks.length?ks.flatMap(k=>[].concat(H.running[k]?[per(H.running,k,' running','reqs')]:[],H.waiting[k]?[Object.assign(per(H.waiting,k,' waiting','reqs'),{dash:true,width:1.2})]:[])):null},
    now:L=>{const m=L.models.filter(x=>x.has_metrics);return m.length?m.reduce((a,x)=>a+(x.running||0),0)+' running · '+m.reduce((a,x)=>a+(x.waiting||0),0)+' waiting':'–'}},
  model_mem:{title:'Memory per model (solid GPU · dashed RAM)',unit:'GB',dec:1,floor:4,build:H=>{const ks=[...new Set(Object.keys(H.gpu_mem||{}).concat(Object.keys(H.rss||{})))];
    return ks.length?ks.flatMap(k=>[].concat(H.gpu_mem[k]?[per(H.gpu_mem,k,' GPU','mmem')]:[],H.rss[k]?[Object.assign(per(H.rss,k,' RAM','mmem'),{dash:true,width:1.2})]:[])):null},
    now:L=>`GPU ${fmt(L.models.reduce((a,m)=>a+(m.gpu_mem_gb||0),0),1)} · RAM ${fmt(L.models.reduce((a,m)=>a+(m.rss_gb||0),0),1)} GB`},
};
const PLACES={'ov-charts':['gpu_util','gpu_temp','gpu_power','tok','mem','cpu_util'],
  'md-sys':['gpu_util','gpu_temp','gpu_power','mem','cpu_util'],
  'md-charts':['tok','prompt','prefill_n','ttft','tpr','spec','kv','reqs','model_mem'],
  'gpu-charts':['clocks'],
  'sys-charts':['disk','net']};
const CHARTS=[];
for(const [cid,ids] of Object.entries(PLACES))for(const id of ids){
  const spec=SPECS[id],el=document.createElement('div');el.className='spark';
  el.innerHTML=`<div class="sh">${esc(spec.title)}<span></span></div><div class="cw"></div><div class="legend"></div>`;
  $(cid).appendChild(el);el.addEventListener('click',e=>{if(e.target.tagName!=='CANVAS'||true)openDrawer(id)});
  CHARTS.push({id,el,now:el.querySelector('.sh span'),leg:el.querySelector('.legend'),chart:new Chart(el.querySelector('.cw'),spec)});
}

/* ---------------- tiles ---------------- */
function gauge(label,value,unit,sub,cls,pct,key,mini){
  const p=pct==null||isNaN(pct)?0:Math.max(0,Math.min(100,pct)),R=54,C=2*Math.PI*R,arc=C*0.75;
  const color=cls==='danger'?'#ff5f57':cls==='warning'?'#ffb74d':(String(key||'').startsWith('#')?key:col(key||'util',.95));
  return `<div class="m g"><div class="l">${esc(label)}</div><div class="gw"><svg viewBox="0 0 132 132" class="ring"><circle cx="66" cy="66" r="${R}" class="trk" stroke-dasharray="${arc.toFixed(1)} ${C.toFixed(1)}"/>`+
    `<circle cx="66" cy="66" r="${R}" class="val" stroke="${color}" stroke-dasharray="${(arc*p/100).toFixed(1)} ${C.toFixed(1)}"${p<=0?' stroke-opacity="0"':''}/></svg>`+
    `<div class="gc"><div class="n ${cls||''}"${(len=>len>6?' style="font-size:19px"':len>4?' style="font-size:22px"':'')(String(value).replace(/<[^>]*>/g,'').length)}>${value}</div>${unit?`<div class="u">${unit}</div>`:''}</div></div>`+
    (mini?`<div class="mini" data-mini="${esc(mini)}"></div>`:'')+`<div class="s">${sub||''}</div></div>`;
}
function multi(label,parts,sub,key,mini){
  return `<div class="m"><div class="l">${label}</div><div class="duo${parts.length>2?' tri':''}">${parts.map(p=>`<div><span>${esc(p[0])}</span><b${p[3]?` class="${p[3]}"`:''}>${p[1]}<small>${p[2]||''}</small></b></div>`).join('')}</div>`+
    (mini?`<div class="mini" data-mini="${esc(mini)}"></div>`:'')+`<div class="s">${sub||''}</div></div>`}
const EFF={};
function msSplit(v){const t=fmtMs(v);return [t.replace(/ (ms|s)$/,''),/ s$/.test(t)?'s':'ms']}
function metric(label,value,unit,sub,cls,barPct,barKey,mini){
  return `<div class="m"><div class="l">${label}</div><div class="n ${cls||''}">${value}${unit?`<span class="u">${unit}</span>`:''}</div>`+
    (barPct!=null?`<div class="bar"><i style="width:${Math.max(0,Math.min(100,barPct))}%;background:${String(barKey).startsWith('#')?hexA(barKey,.45):barPct>=90&&['temp','power','mem','kv','mmem','disk','swap','hot'].includes(barKey)?'rgba(255,183,77,.55)':col(barKey,.4)}"></i></div>`:'')+
    (mini?`<div class="mini" data-mini="${esc(mini)}"></div>`:'')+`<div class="s">${sub||''}</div></div>`;
}
const MINIS={};
function mountMinis(container){
  for(const el of container.querySelectorAll('[data-mini]')){const id=el.dataset.mini;
    if(MINIS[id]){if(MINIS[id].box!==el){el.replaceWith(MINIS[id].box);MINIS[id].draw()}}
    else{const f=id.startsWith('pm:')?id.split(':')[1]:null;
      MINIS[id]=new Chart(el,f?{mini:true,floor:1,max:f==='kv_pct'?100:undefined}:{...SPECS[id],mini:true});if(LASTH)updateMinis()}}
}
function pmSplit(id){const p=id.split(':');return [p[1],p.slice(2).join(':')]}
function miniSeries(id){
  if(id.startsWith('pm:')){const [f,k]=pmSplit(id);const v=LASTH&&LASTH[f]&&LASTH[f][k];return v?[{name:f,color:FIELD_COLOR[f]?col(FIELD_COLOR[f]):colorOf(k),values:v,connect:['ttft','pf_speed','itl','e2e','queue','slo','spec','dec_t','pre_t'].includes(f)}]:null}
  return BUILT[id]?BUILT[id].slice(0,1):null}
function updateMinis(){if(!LASTH)return;for(const [id,ch] of Object.entries(MINIS)){const s=miniSeries(id);ch.set(s?{...baseData(LASTH),series:s}:null)}}
const wmax=(f,k)=>{const v=LASTH&&LASTH[f]&&LASTH[f][k];if(!v)return null;let m=null;for(const x of v)if(x!=null&&(m==null||x>m))m=x;return m};
function kvTile(m,k){
  const tot=m.kv_total,toks=p=>tot!=null&&p!=null?fmtBig(p/100*tot):null;
  const pre=LASTH&&LASTH.preempt&&LASTH.preempt[k]?LASTH.preempt[k].reduce((a,v)=>a+(v||0),0):(m.has_preempt?0:null);
  const preTxt=pre==null?'':(pre>0?` · <span style="color:var(--warn)">${pre} preemption${pre===1?'':'s'} (${WIN})</span>`:` · no preemptions (${WIN})`);
  const hasAct=LASTH&&LASTH.kv_active&&LASTH.kv_active[k];
  const mini=`<div class="mini" data-mini="${esc(hasAct?'pm:kv_active:'+k:'pm:kv_pct:'+k)}"></div>`;
  let label='KV cache',value,unit='%',cls='',bar,sub;
  const eng=esc(m.engine);
  if(m.kv_split==='engine'){
    // vLLM / SGLang: the figure is already active-only
    label='KV cache · active';value=fmt(m.kv,1);cls=m.kv>90?'warning':'';
    bar=`<div class="bar"><i style="width:${Math.min(100,m.kv)}%;background:${m.kv>90?'rgba(255,183,77,.7)':col('kv',.75)}"></i></div>`;
    sub=(toks(m.kv)?'active '+toks(m.kv)+' / '+fmtBig(tot)+' tokens':'held by requests')+
        ` · ${eng} counts reusable prefix cache as free`+(!(m.running>0)&&m.kv>1?' · <span style="color:var(--text3)">some memory still held</span>':'')+preTxt;
  }else if(m.kv_active!=null){
    const act=m.kv_active,cache=m.kv_cache||0;
    label='KV cache · active';value=fmt(act,1);cls=act>90?'warning':'';
    bar=`<div class="bar split"><i style="width:${Math.min(100,act)}%;background:${act>90?'rgba(255,183,77,.7)':col('kv',.75)}"></i><i style="width:${Math.min(100-act,cache)}%;background:${col('kv',.2)}"></i></div>`;
    sub=`active ${toks(act)!=null?toks(act)+' tokens':fmt(act,1)+'%'}`+
        ` · <span style="color:${col('kv',.9)}">cache ${fmt(cache,1)}%</span> reusable, freed when needed`+
        (m.kv_split==='idle'?' · no requests running':'')+preTxt;
  }else{
    value=fmt(m.kv,1);cls=m.kv>90?'warning':'';
    bar=`<div class="bar"><i style="width:${Math.min(100,m.kv)}%;background:${m.kv>90?'rgba(255,183,77,.55)':col('kv',.4)}"></i></div>`;
    sub=(toks(m.kv)?toks(m.kv)+' / '+fmtBig(tot)+' tokens used':'')+
        (m.kv_meaning==='includes_cache'?` · active and cache combined while requests run`+
          (m.engine==='Infernix'?(m.kv_log?(m.kv_log_error?' (request log not readable: '+esc(m.kv_log_error)+')':''):' (enable the request log for the split)'):` (${eng} doesn't report the split)`):'')+preTxt;
  }
  return `<div class="m"><div class="l">${label}</div><div class="n ${cls}">${value}<span class="u">${unit}</span></div>${bar}${mini}<div class="s">${sub}</div></div>`;
}
function modelHero(m,L){
  const c=m.color!=null?PALETTE[m.color%PALETTE.length]:'#8c95a3',k=m.key,avg=(LASTH&&LASTH.averages&&LASTH.averages[k])||{};
  const badge=m.status==='active'?`<span class="badge busy">busy${m.activity_source==='GPU load'?' · GPU load':''}</span>`:m.status==='starting'?'<span class="badge loading">loading</span>':'<span class="badge">idle</span>';
  const sub=[m.engine,m.port!=null?'port '+m.port:'',m.pid?'pid '+m.pid:'',m.status==='active'&&m.since?'busy for '+fmtDur(L.ts-m.since):'',m.auth?'API key':'',m.unrecognised?'not a recognised inference server: memory and GPU-load busy time only':(!m.has_metrics&&m.status!=='starting'?'no request metrics, busy time estimated from GPU load':'')].filter(Boolean).join(' · ');
  const pct=(v,f)=>{const mx=wmax(f,k);return v!=null&&mx?v/mx*100:null};
  const out=[];
  if(m.has_metrics){
    const pk=wmax('tok',k);
    const fo=f=>(m.finish_only||[]).includes(f),eng=esc(m.engine);
    const gNote=m.gen_pending?(fo('gen')?eng+' counts output only when a request finishes':'waiting for tokens…'):'';
    const pNote=m.prompt_pending?(fo('prompt')?eng+' counts prompts only when a request finishes':'prefilling…'):(fo('prompt')?eng+' counts prompts at request end':'');
    out.push(metric('Token Generation / Decode Throughput',m.gen_pending?'…':fmt(m.gen_tps,1),'tok/s',gNote||[avg.tok_s!=null?'avg '+fmt(avg.tok_s,1)+' while busy':'',pk?'peak '+fmt(pk,1):''].filter(Boolean).join(' · ')+(m.gen_source==='gauge'?' · live gauge':''),'',pct(m.gen_tps,'tok'),'tok','pm:tok:'+k));
    const itl=m.itl_ms!=null?m.itl_ms:avg.itl_ms;
    if(itl&&m.itl_source==='engine')out.push(metric('Decode per Request',fmt(1000/itl,1),'tok/s',`one request's speed (1 ÷ time per output token) · ITL ${fmt(itl,1)} ms`+(avg.itl_p95_ms!=null?` · p95 ${fmt(avg.itl_p95_ms,1)} ms`:''),'',null,'tok',null));
    if(m.prefill_speed_source){
      const sp=m.prefill_speed!=null?m.prefill_speed:avg.prefill_speed,mx=avg.prefill_speed_max;
      const last=m.prefill_last_tokens!=null?`last request: ${fmtBig(m.prefill_last_tokens)} tokens in ${fmtMs(m.prefill_last_s*1000)}`:(avg.prefill_speed!=null?'window average (no request since the monitor started)':'measured per request, waiting for the first one');
      const ppNote=[last,avg.prefill_speed!=null?'avg '+fmtBig(avg.prefill_speed)+' ('+WIN+')':'',mx?'peak '+fmtBig(mx):'',
        m.prefill_speed_source==='time to first token'?'timed from TTFT (includes queue wait)':''].filter(Boolean).join(' · ');
      const thr=[m.prefill_tps?'throughput '+fmtBig(m.prefill_tps)+' computed tok/s':'',m.read_tps!=null&&m.prefill_tps!=null&&m.read_tps>m.prefill_tps?fmtBig(m.read_tps-m.prefill_tps)+' cached tok/s':''].filter(Boolean).join(' · ');
      out.push(metric('Prompt Processing / Prefill Throughput'+(m.prefill_speed_source==='prefill timer'?'<span class="tbadge ok">exact</span>':''),sp!=null?fmtBig(sp):'–','tok/s','per request, cache excluded · '+ppNote+(thr?' · '+thr:''),'',sp!=null&&mx?sp/mx*100:null,'prompt','pm:pf_speed:'+k));
    }else{
      const ppNote=m.prompt_pending?pNote:`input rate averaged over each check: ${eng} reports no prefill timing, so per-request speed can't be measured`+(wmax('prefill',k)?' · peak '+fmtBig(wmax('prefill',k)):'');
      out.push(metric('Prompt Processing / Prefill Throughput',m.prompt_pending?'…':fmt(m.prefill_tps,0),'tok/s',ppNote,'',pct(m.prefill_tps,'prefill'),'prompt','pm:prefill:'+k));
    }
    if(m.prefill_last_tokens!=null||avg.prefill_tokens){
      const lastN=m.prefill_last_tokens,tot=avg.prefill_tokens||0,ti=avg.tokens_in;
      const parts=[lastN!=null?`last request · ${fmtBig(tot)} total (${WIN})`:`total in the last ${WIN}`,
        ti&&m.has_cache_reuse?`${fmt(Math.min(100,tot/ti*100),0)}% of ${fmtBig(ti)} input tokens, the rest came from cache`:(m.has_cache_reuse?'':`${eng} doesn't report cache hits`)].filter(Boolean);
      out.push(metric('Prefill Amount',fmtBig(lastN!=null?lastN:tot),'tokens',parts.join(' · '),'',null,'prefill',LASTH&&LASTH.prefill_n&&LASTH.prefill_n[k]?'pm:prefill_n:'+k:null));
    }
    if(m.ttft_ms!=null||avg.ttft_ms!=null){const tv=m.ttft_ms!=null?m.ttft_ms:avg.ttft_ms,t=fmtMs(tv);out.push(metric('Time to first token',t.replace(/ (ms|s)$/,''),/ s$/.test(t)?'s':'ms',[m.ttft_ms!=null?'last request':'window average','avg '+fmtMs(avg.ttft_ms),avg.ttft_p50_ms!=null?'p50 '+fmtMs(avg.ttft_p50_ms):'',avg.ttft_p95_ms!=null?'p95 '+fmtMs(avg.ttft_p95_ms):''].filter(Boolean).join(' · ')+' ('+WIN+')','',wmax('ttft',k)?tv/wmax('ttft',k)*100:null,'ttft','pm:ttft:'+k))}
    if(m.kv!=null)out.push(kvTile(m,k));
    if(m.has_cache_reuse)out.push(metric('Prefix hit',avg.cache_reuse!=null?fmt(avg.cache_reuse,0):'–',avg.cache_reuse!=null?'%':'','input served from cache ('+WIN+')'+(m.cache_reuse_last!=null?' · last request '+fmt(m.cache_reuse_last,0)+'%':''),'',avg.cache_reuse,'hit'));
    const br=m.brief||{},mb=br.max_batch;
    out.push(metric('Requests',fmt(m.running),'running',[`batch ${fmt(m.running||0,0)}${mb?' of '+mb+' slots':''}`,fmt(m.waiting)+' queued',wmax('running',k)?'peak '+fmt(wmax('running',k),0)+' running':''].filter(Boolean).join(' · '),m.waiting>0?'warning':'',mb?(m.running||0)/mb*100:pct(m.running,'running'),'reqs','pm:running:'+k));
    if(m.has_spec||br.spec_configured){const r=m.spec_rate!=null?m.spec_rate:avg.spec_rate,len=m.spec_len!=null?m.spec_len:avg.spec_len;
      out.push(metric('Speculative Decoding',r!=null?fmt(r,0):(len!=null?fmt(len,2):'–'),r!=null?'% accepted':(len!=null?'tok/step':''),
        [len!=null&&r!=null?fmt(len,2)+' tokens per step on average':'',avg.spec_rate!=null?'avg '+fmt(avg.spec_rate,0)+'% ('+WIN+')':'',
         m.spec_pos&&m.spec_pos.length?'accepted by draft position: '+m.spec_pos.map((v,i)=>'#'+(i+1)+' '+fmt(v,0)+'%').join(' · '):'',
         br.spec_configured&&!(m.spec_pos&&m.spec_pos.length)?'config '+esc(String(br.spec_configured).slice(0,80)):'',!m.has_spec?esc(m.engine)+' reports no acceptance stats':''].filter(Boolean).join(' · '),'',r,'spec',LASTH&&LASTH.spec&&LASTH.spec[k]?'pm:spec:'+k:null))}

    if(avg.tokens_in!=null||avg.tokens_out!=null){const ti=avg.tokens_in||0,to=avg.tokens_out||0,n=avg.requests;
      out.push(metric('Tokens used',fmtBig(ti+to),'tokens',`prompt ${fmtBig(ti)} · generated ${fmtBig(to)} (${WIN})`,'',null,'used'));
      const pfShare=n&&avg.prefill_tokens&&ti?avg.prefill_tokens/ti:null;
      out.push(multi('Request Size',[['Prompt',n?fmtBig(ti/n):'–',''],['Output',n?fmtBig(to/n):'–','']],
        n?['average tokens per request',pfShare!=null&&m.has_cache_reuse?`${fmtBig(ti/n*pfShare)} of each prompt computed, the rest from cache`:'',`${n} request${n===1?'':'s'} (${WIN})`].filter(Boolean).join(' · '):'no completed requests counted yet','avgreq'))}
    {const q=avg.queue_ms,p=avg.prefill_t_ms!=null?avg.prefill_t_ms:(avg.ttft_ms!=null&&q!=null?Math.max(0,avg.ttft_ms-q):avg.ttft_ms),
      d=avg.decode_t_ms!=null?avg.decode_t_ms:(avg.itl_ms&&avg.requests&&avg.tokens_out&&m.itl_source==='engine'?avg.itl_ms*avg.tokens_out/avg.requests:null);
     if(p!=null||d!=null){const P=[];if(q!=null)P.push(['Queue',...msSplit(q)]);if(p!=null)P.push(['Prefill',...msSplit(p)]);if(d!=null)P.push(['Decode',...msSplit(d)]);
      out.push(multi('Time per Request',P,`average of requests finished in the last ${WIN}`+(avg.prefill_t_ms==null&&p!=null?' · prefill timed from TTFT':'')+(avg.decode_t_ms==null&&d!=null?' · decode estimated from output tokens × ITL':''),'e2e',LASTH&&LASTH.dec_t&&LASTH.dec_t[k]?'pm:dec_t:'+k:null))}}
    if(avg.finished_per_min!=null||avg.fin_stop!=null){const fs=avg.fin_stop,fl=avg.fin_length,fa=avg.fin_abort;
      out.push(metric('Finished Requests',avg.finished_per_min!=null?fmt(avg.finished_per_min,1):'0','/ min',fs!=null?`stopped ${fs} · hit max tokens <span${fl?' style="color:var(--warn)"':''}>${fl||0}</span> · aborted <span${fa?' style="color:var(--warn)"':''}>${fa||0}</span> (${WIN})`:`${avg.requests||0} finished in the last ${WIN}`,'',null,'reqs',null))}
    {const p=L.s.gpu_power,busy=L.models.filter(x=>x.status==='active').length;const b=EFF[k]=EFF[k]||[];
     if(m.gen_tps!=null&&p){b.push([L.ts,m.gen_tps,p]);while(b.length&&b[0][0]<L.ts-30)b.shift()}
     const g=b.reduce((a,x)=>a+x[1],0),w=b.reduce((a,x)=>a+x[2],0);
     if(b.length&&p)out.push(metric('Efficiency',w?fmt(g/w,2):'–','tok/J',`generated tokens per joule of GPU energy, 30 s average`+(busy>1?' · several models busy, energy shared':'')+(w&&g?` · ≈ ${fmtBig(g/w*3600)} tok/Wh`:''),'',null,'power',null))}
  }
  if(m.gpu_mem_gb!=null||m.rss_gb!=null){const tot=L.s.mem_total;
    out.push(metric('Memory',fmt(m.gpu_mem_gb!=null?m.gpu_mem_gb:m.rss_gb,1),'GB',(m.gpu_mem_gb!=null?'GPU':'RAM')+(m.gpu_mem_gb!=null&&m.rss_gb!=null?' · RAM '+fmt(m.rss_gb,1)+' GB':'')+(tot&&(m.gpu_mem_gb||m.rss_gb)<=tot?' · '+fmt((m.gpu_mem_gb||m.rss_gb)/tot*100,0)+'% of '+fmt(tot,0)+' GB':''),'',tot?(m.gpu_mem_gb||m.rss_gb)/tot*100:null,'mmem',LASTH&&LASTH.gpu_mem&&LASTH.gpu_mem[k]?'pm:gpu_mem:'+k:(LASTH&&LASTH.rss&&LASTH.rss[k]?'pm:rss:'+k:null)))}
  return `<div class="hero mhero"><div class="hero-title"><span class="mdot" style="background:${c}"></span>${esc(m.name)}${badge}</div><div class="hero-sub">${esc(sub)}</div><div class="metrics primary">${out.join('')}</div></div>`;
}

/* ---------------- live rendering ---------------- */
function modelCard(m,L){
  const c=m.color!=null?PALETTE[m.color%PALETTE.length]:'#8c95a3';
  const badge=m.status==='active'?`<span class="badge busy">busy${m.activity_source==='GPU load'?' · GPU load':''}</span>`:m.status==='starting'?'<span class="badge loading">loading</span>':'<span class="badge">idle</span>';
  const mm=[];const add=(l,v,u)=>mm.push(`<div class="m"><div class="l">${l}</div><div class="n">${v}${u?`<span class="u">${u}</span>`:''}</div></div>`);
  if(m.has_metrics){add('Token generation',m.gen_pending?'…':fmt(m.gen_tps,1),'tok/s');add('Prefill',m.prefill_speed_source?(m.prefill_speed!=null?fmtBig(m.prefill_speed):'–'):(m.prompt_pending?'…':fmt(m.prefill_tps,0)),'tok/s');add('Requests',`${fmt(m.running)}<span class="u">run</span> ${fmt(m.waiting)}`,'wait');
    if(m.ttft_ms!=null)add('TTFT',fmtMs(m.ttft_ms).replace(/ (ms|s)$/,''),/ s$/.test(fmtMs(m.ttft_ms))?'s':'ms');
    if(m.kv!=null)add(m.kv_active!=null||m.kv_split==='engine'?'KV active':'KV cache',fmt(m.kv_active!=null?m.kv_active:m.kv,1),'%')}
  if(m.gpu_mem_gb!=null)add('GPU mem',fmt(m.gpu_mem_gb,1),'GB');
  if(m.rss_gb!=null&&m.rss_gb>=0.1)add('RAM',fmt(m.rss_gb,1),'GB');
  const kvbar=m.kv!=null?`<div class="bar"><i style="width:${m.kv}%;background:${hexA(c,.45)}"></i></div>`:'';
  const notes=[];if(!m.has_metrics&&m.status!=='starting')notes.push('No request metrics: busy time is estimated from GPU load.');
  if(m.status==='active'&&m.since)notes.push('Busy for '+fmtDur(L.ts-m.since)+'.');
  return `<div class="model"><div class="model-h"><span class="mdot" style="background:${c}"></span><span class="model-name">${esc(m.name)}</span>${badge}</div>
    <div class="model-sub">${esc(m.engine)}${m.port!=null?' · port '+m.port:''}${m.pid?' · pid '+m.pid:''}${m.auth?' · API key':''}</div>
    <div class="model-m">${mm.join('')}</div>${kvbar}${notes.length?`<div class="model-note">${notes.join(' ')}</div>`:''}</div>`;
}

function renderLive(L){
  LASTL=L;const s=L.s,GI=L.gpu_info||{};
  for(const m of L.models)if(m.color!=null)MODELS[m.key]=Object.assign(MODELS[m.key]||{},{name:m.name,engine:m.engine,port:m.port,color:m.color});
  $('hostmeta').textContent=`${L.host} · v${L.version}`;
  $('clock').textContent=fmtTime(L.ts,true);
  // sidebar
  const ram=s.mem_total?s.mem_used/s.mem_total*100:null;
  $('sb-gpu').textContent=fmt(s.gpu_util)+'%';$('sb-gpu-b').style.width=(s.gpu_util||0)+'%';
  $('sb-cpu').textContent=fmt(s.cpu_util)+'%';$('sb-cpu-b').style.width=(s.cpu_util||0)+'%';
  $('sb-ram').textContent=fmt(ram)+'%';$('sb-ram-b').style.width=(ram||0)+'%';
  // alerts
  const thr=s.throttle&&s.throttle.length;
  $('thr').style.display=thr?'block':'none';
  if(thr)$('thr').textContent='GPU is throttling: '+s.throttle.join(', ')+'. Clocks are reduced, so tok/s will drop. Check cooling and airflow around the Spark.';
  $('unattr').style.display=L.unattributed?'block':'none';
  // titles
  const gsub=[L.gpu_source==='demo'?'synthetic data':'via '+L.gpu_source,GI.driver?'driver '+GI.driver:'',GI.cuda?'CUDA '+GI.cuda:'',s.pstate||'','up '+fmtDur(L.uptime)].filter(Boolean).join(' · ');
  $('gpu-title').textContent=L.gpu_name;$('gpu-sub').textContent=gsub;
  $('sys-title').textContent=L.host;
  $('sys-sub').textContent=`${L.cores.length} CPU cores · ${fmt(s.mem_total,0)} GB unified memory · up ${fmtDur(L.uptime)}`;
  // overview hero
  const active=L.models.filter(m=>m.status==='active');
  const metered=L.models.some(m=>m.has_metrics);
  const powerPct=s.power_limit&&s.gpu_power!=null?s.gpu_power/s.power_limit*100:null;
  const tokPeak=LASTH&&LASTH.tok_s?Math.max(0,...LASTH.tok_s.filter(v=>v!=null)):0;
  $('hero').innerHTML=[
    gauge('GPU utilization',fmt(s.gpu_util),'%',s.sm_clock!=null?'SM clock '+s.sm_clock+' MHz':'',  '',s.gpu_util,'util','gpu_util'),
    gauge('GPU temperature',fmt(s.gpu_temp),'°C',thr?'throttling: '+esc(s.throttle.join(', ')):(s.throttle_supported?'not throttling':''),thr?'danger':tempCls(s.gpu_temp),s.gpu_temp!=null?s.gpu_temp/100*100:null,'temp','gpu_temp'),
    s.cpu_temp!=null?gauge('CPU temperature',fmt(s.cpu_temp),'°C',esc(s.cpu_temp_name||'hottest sensor'),tempCls(s.cpu_temp),s.cpu_temp,'hot','cpu_temp'):'',
    gauge('Power',fmt(s.gpu_power,1),'W',s.power_limit?'limit '+fmt(s.power_limit,0)+' W':'','',powerPct,'power','gpu_power'),
    gauge('Memory',fmt(s.mem_used,1),'/ '+fmt(s.mem_total,0)+' GB',`cache ${fmt(s.mem_cached,1)} GB`+(s.swap_used>0.05?` · swap ${fmt(s.swap_used,1)} GB`:''),ram>92?'warning':'',ram,'mem','mem'),
    metered?gauge('Token Generation / Decode Throughput',fmt(s.tok_s,1),'tok/s',(active.length?'busy: '+esc(active.map(m=>m.name).join(', ')):'no model busy')+(tokPeak?' · peak '+fmt(tokPeak,1)+' ('+WIN+')':''),'',tokPeak?(s.tok_s||0)/tokPeak*100:0,'tok','tok_total'):'',
    gauge('CPU',fmt(s.cpu_util),'%','load '+(s.load||[]).join(' '),'',s.cpu_util,'cpu','cpu_util'),
  ].join('');
  mountMinis($('hero'));
  renderHealth(L);renderInference(L);renderActivity(L);if(!OVSTATS)tickOvStats();
  // models
  const cards=L.models.length?L.models.map(m=>modelCard(m,L)).join(''):'<div class="empty">No inference server found yet. vLLM, SGLang, llama.cpp, Ollama, TensorRT-LLM, LMDeploy, TGI, Hibana and other OpenAI-compatible servers are detected automatically. For a Docker port mapping, add <code>--endpoint name=http://127.0.0.1:PORT</code>.</div>';
  $('ov-models').innerHTML=cards;
  renderLogChips(L);
  $('md-models').innerHTML=L.models.length?L.models.map(m=>modelHero(m,L)).join(''):`<div class="hero">${cards}</div>`;
  mountMinis($('md-models'));
  $('ov-models-note').textContent=L.models.length?`${L.models.length} loaded · ${active.length} busy`:'';
  // GPU tab
  renderDetails(L);
  // system tab
  const dk=s.disk_total?s.disk_used/s.disk_total*100:null;
  $('sys-metrics').innerHTML=[
    gauge('SM clock',fmt(s.sm_clock),'MHz',(GI.max_sm_clock?'max '+GI.max_sm_clock+' MHz':'')+(s.pstate?' · state '+s.pstate:''),'',GI.max_sm_clock&&s.sm_clock!=null?s.sm_clock/GI.max_sm_clock*100:null,'clock'),
    s.gr_clock!=null?gauge('Graphics clock',fmt(s.gr_clock),'MHz',GI.max_gr_clock?'max '+GI.max_gr_clock+' MHz':'','',GI.max_gr_clock?s.gr_clock/GI.max_gr_clock*100:null,'clock'):'',
    s.mem_clock!=null?gauge('Memory clock',fmt(s.mem_clock),'MHz',GI.max_mem_clock?'max '+GI.max_mem_clock+' MHz':'','',GI.max_mem_clock?s.mem_clock/GI.max_mem_clock*100:null,'clock'):'',
    s.swap_total>0?gauge('Swap',fmt(s.swap_used,1),'/ '+fmt(s.swap_total,0)+' GB','','',s.swap_used/s.swap_total*100,'swap'):'',
    gauge('Disk /',fmt(s.disk_used,0),'/ '+fmt(s.disk_total,0)+' GB',`read ${fmt(s.disk_r,1)} · write ${fmt(s.disk_w,1)} MB/s`,dk>90?'warning':'',dk,'disk'),
    gauge('Network',fmt((s.net_rx||0)+(s.net_tx||0),2),'MB/s',`↓ ${fmt(s.net_rx,2)} · ↑ ${fmt(s.net_tx,2)} MB/s`,'',null,null),
  ].join('');
  $('sensorwrap').style.display=L.sensors.length?'':'none';
  $('sensors').innerHTML=L.sensors.map(([n,v])=>`<div class="sensor"><span class="nm" title="${esc(n)}">${esc(n)}</span><div class="bar"><i style="width:${Math.min(100,v)}%;background:${v>=85?'rgba(255,183,77,.5)':col('temp',.35)}"></i></div><b class="${tempCls(v)}">${fmt(v,1)} °C</b></div>`).join('');
  const ifs=L.ifaces||[];$('netwrap').style.display=ifs.length?'':'none';
  $('ifaces').innerHTML=ifs.map(i=>`<span>${esc(i.name)}</span><b>↓ ${fmt(i.rx,2)} · ↑ ${fmt(i.tx,2)} <em>MB/s</em></b>`).join('');
  // events
  $('events').innerHTML=L.events.length?L.events.map(e=>`<div class="ev"><time>${fmtWhen(e.ts)}</time><span class="k">${esc(e.kind)}</span><span>${e.model?`<span class="sw" style="background:${colorOf(e.model)}"></span>`:''}${esc(e.text)}</span></div>`).join(''):'<div class="empty">No events yet.</div>';
  // chart headers
  for(const p of CHARTS){const sp=SPECS[p.id];if(sp.now)p.now.textContent=sp.now(L);if(sp.maxFrom){const mx=sp.maxFrom(L);if(mx)p.chart.o.max=mx}}
  if(DRAWER.id&&SPECS[DRAWER.id].now)$('d-now').textContent=SPECS[DRAWER.id].now(L);
}

function renderDetails(L){
  const s=L.s,GI=L.gpu_info||{},rows=[];
  const add=(k,v)=>{if(v!=null&&v!=='')rows.push(`<span>${esc(k)}</span><b>${v}</b>`)};
  const cm=(cur,max)=>cur==null?null:`${cur} MHz`+(max?` <em>/ max ${max} MHz</em>`:'');
  add('GPU',esc(GI.name||L.gpu_name));add('Driver',GI.driver?esc(GI.driver):null);add('CUDA',GI.cuda?esc(GI.cuda):null);
  add('Data source',esc(L.gpu_source));add('Performance state',s.pstate?esc(s.pstate):null);
  add('Power',s.gpu_power!=null?`${fmt(s.gpu_power,1)} W`+(s.power_limit?` <em>/ limit ${fmt(s.power_limit,0)} W${GI.power_max&&GI.power_max!==s.power_limit?' (max '+fmt(GI.power_max,0)+' W)':''}</em>`:''):null);
  add('Graphics clock',cm(s.gr_clock,GI.max_gr_clock));add('SM clock',cm(s.sm_clock,GI.max_sm_clock));
  add('Memory clock',cm(s.mem_clock,GI.max_mem_clock));add('Video clock',cm(s.video_clock,GI.max_video_clock));
  add('PCIe link',s.pcie_gen!=null?`Gen ${s.pcie_gen} x${s.pcie_width}`+(GI.pcie_max_gen?` <em>/ max Gen ${GI.pcie_max_gen} x${GI.pcie_max_width}</em>`:''):null);
  add('PCIe traffic',s.pcie_rx!=null?`RX ${fmt(s.pcie_rx,1)} · TX ${fmt(s.pcie_tx,1)} <em>MB/s</em>`:null);
  add('Fan',s.fan!=null?s.fan+' %':null);
  add('Video encoder',s.enc!=null?`${s.enc} %`+(s.enc_sessions!=null?` <em>· ${s.enc_sessions} sessions</em>`:''):null);
  add('Video decoder',s.dec!=null?`${s.dec} %`:null);
  add('Throttling',s.throttle&&s.throttle.length?`<span style="color:var(--danger)">${esc(s.throttle.join(', '))}</span>`:(s.throttle_supported?'none':null));
  $('gpuinfo').innerHTML=rows.join('');
  const P=L.processes||[];
  $('procwrap').style.display=P.length?'':'none';
  $('procnote').textContent=P.length?P.length+' using the GPU':'';
  $('procs').innerHTML=P.length?'<thead><tr><th>PID</th><th class="left">Process</th><th class="left">Model</th><th class="left">User</th><th>GPU memory</th><th>RAM</th><th>CPU</th><th>Running for</th><th class="left">Command</th></tr></thead><tbody>'+
    P.map(p=>`<tr><td>${p.pid}</td><td class="left">${esc(p.name)}</td><td class="left">${p.model?`<span class="sw" style="background:${colorOf(p.model)}"></span>${esc(nameOf(p.model))}`:'–'}</td><td class="left">${esc(p.user||'–')}</td><td style="font-weight:600">${p.gpu_mem_gb!=null?fmt(p.gpu_mem_gb,1)+' GB':'–'}</td><td>${p.rss_gb!=null?fmt(p.rss_gb,1)+' GB':'–'}</td><td>${p.cpu!=null?fmt(p.cpu,0)+' %':'–'}</td><td>${p.running_s!=null?fmtDur(p.running_s):'–'}</td><td class="left cmd" title="${esc(p.command||'')}">${esc(p.command||'')}</td></tr>`).join('')+'</tbody>':'';
}

/* ---------------- history rendering ---------------- */
function baseData(H){
  const bands=H.segments.map(s=>({start:s.start,end:s.end,color:colorOf(s.key),label:nameOf(s.key)}));
  const markers=H.events.filter(e=>e.kind==='loaded'||e.kind==='unloaded'||e.kind==='throttle').map(e=>({ts:e.ts,color:e.kind==='throttle'?'#ff5f57':e.kind==='loaded'?colorOf(e.model):'#5f6672'}));
  return {t:H.t,t0:H.now-H.window,t1:H.now,gap:H.bucket*3.5,bands,markers,bucket:H.bucket};
}
function renderHist(H){
  Object.assign(MODELS,H.models);LASTH=H;
  BUILT={};for(const [id,sp] of Object.entries(SPECS)){try{BUILT[id]=sp.build(H)}catch(e){BUILT[id]=null}}
  const base=baseData(H);
  for(const p of CHARTS){const s=BUILT[p.id];p.el.style.display=s&&s.length?'':'none';if(!s)continue;
    p.leg.innerHTML=s.map(x=>`<span><i style="background:${x.color}"></i>${esc(x.name)}</span>`).join('');
    p.chart.set({...base,series:s})}
  updateMinis();
  if(DRAWER.id)drawDrawer();
  // timeline
  const t1=H.now,t0=H.now-H.window,keys=[...new Set(H.segments.map(s=>s.key))];
  $('tl-note').textContent=keys.length?'last '+WIN:'';
  $('timeline').innerHTML=keys.length?keys.map(k=>{const segs=H.segments.filter(s=>s.key===k);
    const busy=segs.reduce((a,s)=>a+(Math.min(s.end,t1)-Math.max(s.start,t0)),0);
    const bars=segs.map(s=>{const l=Math.max(0,(s.start-t0)/(t1-t0)*100),r=Math.min(100,(s.end-t0)/(t1-t0)*100);return `<i title="${esc(nameOf(k))}: ${fmtTime(s.start,true)} – ${fmtTime(s.end,true)}" style="left:${l}%;width:${Math.max(.15,r-l)}%;background:${colorOf(k)}"></i>`}).join('');
    return `<div class="row"><div class="lbl"><span class="sw" style="background:${colorOf(k)}"></span>${esc(nameOf(k))}</div><div class="track">${bars}</div><div class="dur">${fmtDur(busy)}</div></div>`}).join('')
    :'<div class="empty" style="padding:2px 0">No model was busy in this window. Send a request to one of your models and it will show up here and on every chart.</div>';
}
function renderSummary(S){
  $('sumnote').textContent='last '+WIN;
  if(!S.models.length){$('summary').innerHTML='<tr><td class="txt" style="color:var(--text3);padding:14px">No model activity recorded in this window yet.</td></tr>';return}
  const C=[
    ['Model',m=>`<span class="sw" style="background:${m.color!=null?PALETTE[m.color%PALETTE.length]:'#8c95a3'}"></span>${esc(m.name)}${m.throttled?' <span class="badge" style="color:var(--danger)">throttled</span>':''}`,null,'txt'],
    ['Engine',m=>esc(m.engine||'')+(m.port?' :'+m.port:''),null,'txt'],
    ['Busy',m=>fmtDur(m.active_s)],
    ['Avg GPU',m=>fmt(m.gpu_util_avg)+' %',m=>m.gpu_util_avg],
    ['GPU temp avg/peak',m=>`<span class="${tempCls(m.gpu_temp_max)}">${fmt(m.gpu_temp_avg)} / ${fmt(m.gpu_temp_max)} °C</span>`,m=>m.gpu_temp_max],
    ['Peak sensor',m=>fmt(m.cpu_temp_max)+' °C',m=>m.cpu_temp_max],
    ['Power avg/peak',m=>fmt(m.power_avg,1)+' / '+fmt(m.power_max,1)+' W',m=>m.power_max],
    ['Energy',m=>fmt(m.energy_wh,2)+' Wh',m=>m.energy_wh||null],
    ['Generated',m=>m.tokens?fmtBig(m.tokens):'–',m=>m.tokens||null],
    ['Tokens used',m=>m.tokens_used!=null?fmtBig(m.tokens_used):'–',m=>m.tokens_used],
    ['Requests',m=>m.requests!=null?fmtBig(m.requests):'–',m=>m.requests],
    ['Avg per request',m=>m.tokens_per_request!=null?fmtBig(m.tokens_per_request):'–',m=>m.tokens_per_request],
    ['Avg decode (tok/s)',m=>fmt(m.tok_s_avg,1),m=>m.tok_s_avg||null],
    ['Spec accept',m=>m.spec_rate!=null?fmt(m.spec_rate,0)+' %':'–',m=>m.spec_rate],
    ['Avg prefill (tok/s)',m=>m.prefill_speed_avg!=null?fmtBig(m.prefill_speed_avg):'–',m=>m.prefill_speed_avg],
    ['Prefilled',m=>m.prefilled!=null?fmtBig(m.prefilled):'–',m=>m.prefilled],
    ['Prefix hit',m=>m.cache_reuse!=null?fmt(m.cache_reuse,0)+' %':'–',m=>m.cache_reuse],
    ['Avg TTFT',m=>fmtMs(m.ttft_avg_ms),m=>m.ttft_avg_ms],
    ['Peak KV',m=>m.kv_max!=null?fmt(m.kv_max,1)+' %':'–',m=>m.kv_max],
    ['Peak active KV',m=>m.kv_active_max!=null?fmt(m.kv_active_max,1)+' %':'–',m=>m.kv_active_max],
    ['Preemptions',m=>m.preemptions==null?'–':(m.preemptions>0?`<span style="color:var(--warn)">${m.preemptions}</span>`:'0'),m=>m.preemptions],
    ['Tokens / Wh',m=>m.tok_per_wh!=null?fmtBig(m.tok_per_wh):'–',m=>m.tok_per_wh],
    ['Peak memory',m=>fmt(m.mem_max,1)+' GB',m=>m.mem_max],
  ].filter(c=>!c[2]||S.models.some(m=>c[2](m)!=null));
  $('summary').innerHTML='<thead><tr>'+C.map(c=>`<th class="${c[3]?'left':''}">${c[0]}</th>`).join('')+'</tr></thead><tbody>'+
    S.models.map(m=>'<tr>'+C.map(c=>`<td class="${c[3]||''}">${c[1](m)}</td>`).join('')+'</tr>').join('')+'</tbody>';
}

/* ---------------- overview: health, inference, today ---------------- */
function healthOf(L){
  const s=L.s,iss=[],ram=s.mem_total?s.mem_used/s.mem_total*100:0;
  if(s.throttle&&s.throttle.length)iss.push(['danger','GPU throttling: '+s.throttle.join(', ')]);
  if(s.gpu_temp>=90)iss.push(['danger',`GPU at ${fmt(s.gpu_temp,0)} °C`]);else if(s.gpu_temp>=85)iss.push(['warning',`GPU warm, ${fmt(s.gpu_temp,0)} °C`]);
  if(s.cpu_temp>=95)iss.push(['danger',`CPU at ${fmt(s.cpu_temp,0)} °C`]);else if(s.cpu_temp>=90)iss.push(['warning',`CPU warm, ${fmt(s.cpu_temp,0)} °C`]);
  if(ram>=95)iss.push(['danger',`memory ${fmt(ram,0)}% full`]);else if(ram>=90)iss.push(['warning',`memory ${fmt(ram,0)}% full`]);
  if(s.swap_used>1)iss.push(['warning',`swapping ${fmt(s.swap_used,1)} GB`]);
  for(const m of L.models){if(m.status==='starting'&&m.since==null&&m.has_metrics===false&&m.pid)continue;
    if(m.kv_active!=null&&m.kv_active>=95)iss.push(['warning',`${m.name}: KV cache ${fmt(m.kv_active,0)}% active`]);
    if(m.waiting>0&&m.running>0&&m.brief&&m.brief.max_batch&&m.running>=m.brief.max_batch)iss.push(['warning',`${m.name}: all ${m.brief.max_batch} slots busy, ${m.waiting} queued`])}
  const lvl=iss.some(i=>i[0]==='danger')?'danger':iss.length?'warning':'ok';
  return {lvl,iss,label:lvl==='ok'?'NORMAL':lvl==='warning'?'WARNING':'CRITICAL'};
}
function renderHealth(L){
  const s=L.s,H=healthOf(L),act=L.models.filter(m=>m.status==='active'),run=L.models.reduce((a,m)=>a+(m.running||0),0),wait=L.models.reduce((a,m)=>a+(m.waiting||0),0);
  const watch=L.monitor_started?fmtDur(L.ts-L.monitor_started):'';
  $('strip').className='strip '+H.lvl;
  $('strip').innerHTML=`<b>${H.label}</b><span>decode <em>${fmt(s.tok_s,0)}</em> tok/s</span><span>GPU <em>${fmt(s.gpu_temp,0)}</em> °C</span>`+
    (s.cpu_temp!=null?`<span>CPU <em>${fmt(s.cpu_temp,0)}</em> °C</span>`:'')+`<span><em>${fmt(s.gpu_power,0)}</em> W</span><span>running <em>${run}</em></span>`;
  const names=L.models.map(m=>m.name).join(' · ')||'no model loaded';
  const pAvg=LASTH&&LASTH.gpu_power?(a=>a.length?a.reduce((x,y)=>x+y,0)/a.length:null)(LASTH.gpu_power.filter(v=>v!=null)):null;
  const tPeak=LASTH&&LASTH.tok_s?Math.max(0,...LASTH.tok_s.filter(v=>v!=null)):null;
  const cell=(l,v,u,sub,cls)=>`<div class="hc"><div class="l">${l}</div><div class="v ${cls||''}">${v}<small>${u}</small></div><div class="s">${sub}</div></div>`;
  $('health').className='health '+H.lvl;
  $('health').innerHTML=`<div class="hi">${H.lvl==='ok'?'<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>':'<svg viewBox="0 0 24 24"><path d="M12 7v6M12 16.5v.5"/></svg>'}</div>`+
    `<div class="ht"><div class="h1">${H.lvl==='ok'?'All systems normal':esc(H.iss.map(i=>i[1]).join(' · '))}</div><div class="h2">${esc(names)} · ${esc(L.gpu_name||'GPU')} · ${fmt(s.mem_total,0)} GB unified${watch?' · watching for '+watch:''}</div></div>`+
    cell('Decode',fmt(s.tok_s,1),'tok/s',`${run} running · ${wait} waiting`)+
    cell('GPU',fmt(s.gpu_temp,0),'°C',s.throttle_supported?(s.throttle&&s.throttle.length?'throttling':'hot at 85 °C'):'hot at 85 °C',tempCls(s.gpu_temp))+
    (s.cpu_temp!=null?cell('Hottest CPU sensor',fmt(s.cpu_temp,0),'°C','hot at 90 °C',tempCls(s.cpu_temp)):'')+
    cell('GPU power',fmt(s.gpu_power,1),'W',pAvg!=null?`${fmt(pAvg,1)} W average (${WIN})`:(s.power_limit?'limit '+fmt(s.power_limit,0)+' W':''))+
    cell('Peak decode',tPeak?fmt(tPeak,0):'–','tok/s',`in the last ${WIN}`);
}
function sumBy(ms,f){let t=null;for(const m of ms){const v=f(m);if(v!=null)t=(t||0)+v}return t}
function renderInference(L){
  const ms=L.models,A=(LASTH&&LASTH.averages)||{},av=ms.map(m=>A[m.key]||{});
  const sp=ms.filter(m=>m.prefill_speed!=null),pfSpeed=sp.length?Math.max(...sp.map(m=>m.prefill_speed)):(av.some(a=>a.prefill_speed!=null)?Math.max(...av.filter(a=>a.prefill_speed!=null).map(a=>a.prefill_speed)):null);
  const exact=sp.some(m=>m.prefill_speed_source==='prefill timer');
  const comp=sumBy(ms,m=>m.prefill_tps),cached=sumBy(ms,m=>m.read_tps!=null&&m.prefill_tps!=null?Math.max(0,m.read_tps-m.prefill_tps):null);
  const t50=av.map(a=>a.ttft_p50_ms).filter(v=>v!=null),t95=av.map(a=>a.ttft_p95_ms).filter(v=>v!=null);
  let lastT=ms.filter(m=>m.ttft_ms!=null);const winT=!lastT.length;
  if(winT)lastT=ms.filter(m=>A[m.key]&&A[m.key].ttft_ms!=null).map(m=>({ttft_ms:A[m.key].ttft_ms}));
  const run=sumBy(ms,m=>m.running)||0,wait=sumBy(ms,m=>m.waiting)||0,slots=sumBy(ms,m=>m.brief&&m.brief.max_batch);
  const fpm=sumBy(av,a=>a.finished_per_min);
  const kv=ms.filter(m=>m.kv_active!=null||m.kv!=null).map(m=>m.kv_active!=null?m.kv_active:m.kv);
  const hit=av.map(a=>a.cache_reuse).filter(v=>v!=null);
  const spec=ms.filter(m=>m.spec_rate!=null),len=ms.filter(m=>m.spec_len!=null);
  const badge=(t,c)=>`<span class="tbadge ${c||''}">${t}</span>`;
  const tiles=[
    metric('Prefill'+(exact?badge('exact','ok'):sp.length?badge('from TTFT'):''),pfSpeed!=null?fmtBig(pfSpeed):'–','tok/s',
      ['per request · cache hits excluded',comp?'throughput '+fmtBig(comp)+' computed tok/s':'',cached?fmtBig(cached)+' cached tok/s':''].filter(Boolean).join(' · '),'',null,'prompt',null),
    metric('Time to first token',lastT.length?fmtMs(Math.min(...lastT.map(m=>m.ttft_ms))).replace(/ (ms|s)$/,''):'–',lastT.length?(/ s$/.test(fmtMs(Math.min(...lastT.map(m=>m.ttft_ms))))?'s':'ms'):'',
      [lastT.length?(winT?'window average':'last request'):'',t50.length?'p50 '+fmtMs(Math.min(...t50)):'',t95.length?'p95 '+fmtMs(Math.max(...t95)):''].filter(Boolean).join(' · ')+(t50.length?` (${WIN})`:''),'',null,'ttft',null),
    metric('Requests'+(wait?badge(wait+' queued','warn'):badge('no queue','ok')),fmt(run,0),slots?' / '+slots+' slots':'running',
      [`${wait} waiting`,fpm!=null?fmt(fpm,1)+' finished / min':''].filter(Boolean).join(' · '),wait?'warning':'',slots?run/slots*100:null,'reqs',null),
    `<div class="m"><div class="l">Cache &amp; speculation</div><div class="duo">`+
      `<div><span>KV cache</span><b>${kv.length?fmt(Math.max(...kv),0):'–'}<small>%</small></b></div>`+
      `<div><span>Prefix hit</span><b>${hit.length?fmt(Math.max(...hit),0):'–'}<small>%</small></b></div>`+
      (spec.length||len.length?`<div><span>Draft accepted</span><b>${spec.length?fmt(spec[0].spec_rate,0):'–'}<small>%</small></b></div>`:'')+`</div>`+
      `<div class="s">${['KV active share of capacity',len.length?fmt(len[0].spec_len,1)+' tokens / step':''].filter(Boolean).join(' · ')}</div></div>`,
  ];
  $('ov-inf').innerHTML=tiles.join('');
}
function hourBars(H,field,color,fmtv){const mx=Math.max(1,...H.map(h=>h[field]||0));
  return `<div class="hbars">${H.map((h,i)=>`<i title="${esc(new Date(h.ts*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'})+' · '+fmtv(h[field]||0))}" style="height:${Math.max(2,(h[field]||0)/mx*100)}%;background:${i===H.length-1?color:hexA(color,.7)}"></i>`).join('')}</div><div class="hax"><span>24 h ago</span><span>12 h</span><span>now</span></div>`}



let OVSTATS=null;
function renderToday(S,L){
  if(!S)return;const T=S.periods.today,M=S.periods.month,H=S.hourly||[],mon=new Date(S.today+'T00:00:00').toLocaleDateString(undefined,{month:'long'});
  const lastH=H.length?H[H.length-1]:null;
  $('ov-energy').innerHTML=`<div class="ph"><div class="pt">GPU energy</div><span class="tbadge">today</span></div><div class="pd">GPU power × time</div>`+
    `<div class="big">${fmtWh(T.system.energy_wh)}</div>`+hourBars(H,'energy_wh','#ffb74d',v=>fmtWh(v))+
    `<div class="trio"><div><span>${esc(mon)}</span><b>${fmtWh(M.system.energy_wh)}</b></div><div><span>This hour</span><b>${lastH?fmtWh(lastH.energy_wh):'–'}</b></div><div><span>Tokens per Wh</span><b>${T.total.tokens_per_wh!=null?fmtBig(T.total.tokens_per_wh):'–'}</b><em>generated today</em></div></div>`;
  const row=(l,a,b)=>`<tr><td>${l}</td><td>${a!=null?fmtBig(a):'–'}</td><td>${b!=null?fmtBig(b):'–'}</td></tr>`;
  $('ov-tokens').innerHTML=`<div class="ph"><div class="pt">LLM tokens</div><span class="tbadge">today</span></div><div class="pd">everything the models generated and prefilled</div>`+
    `<div class="big">${T.total.generated!=null?fmtBig(T.total.generated):'0'}<small>generated</small></div>`+hourBars(H,'generated','#5b8def',v=>fmtBig(v)+' generated')+
    `<table class="mini-t"><tr><th></th><th>Today</th><th>${esc(mon)}</th></tr>${row('Generated',T.total.generated,M.total.generated)}${row('Prefill (computed)',T.total.prefilled,M.total.prefilled)}${row('From prefix cache',T.total.from_cache,M.total.from_cache)}</table>`;
}
function renderActivity(L){
  const ev=(L.events||[]).slice(0,9);
  $('ov-activity').innerHTML=`<div class="ph"><div class="pt">Recent activity</div><a class="tbadge link" href="#events">All events</a></div>`+
    (ev.length?`<div class="act">${ev.map(e=>`<div><i class="${/error|fail|throttl|down|crash/i.test(e.kind+e.text)?'e':/warn|preempt|hot|start/i.test(e.kind+e.text)?'w':''}"></i><span>${e.model&&!String(e.text).includes(nameOf(e.model))?`<b>${esc(nameOf(e.model))}</b> `:''}${esc(e.text)}</span><time>${fmtWhen(e.ts)}</time></div>`).join('')}</div>`:'<div class="empty">No events yet.</div>');
}
async function tickOvStats(){if(TAB!=='overview'||document.hidden)return;try{OVSTATS=await getJSON('/api/stats');renderToday(OVSTATS,LASTL)}catch(e){}}
setInterval(tickOvStats,30000);


/* ---------------- engines ---------------- */
async function tickEngines(){try{renderEngines(await getJSON('/api/engines'))}catch(e){}}
function renderEngines(E){
  const list=E.engines||[];$('engwrap').style.display=list.length?'':'none';
  $('engines').innerHTML=list.map(e=>{
    const rows=[['Engine',esc(e.engine)+(e.version?` <em>${esc(e.version)}</em>`:'')],['Endpoint',esc(e.base||'–')],['Process',e.pid?'pid '+e.pid:'–'],
      e.container?['Container',`${esc(e.container.name)}${e.container.image?' <em>'+esc(e.container.image)+'</em>':''}`]:null,
      e.brief&&e.brief.ctx?['Context length',fmtBig(+e.brief.ctx)+' tokens']:null,
      ]
      .concat((e.settings||[]).filter(s=>s[0]!=='Context length').map(s=>[esc(s[0]),esc(s[1])]))
      .concat((e.reported||[]).map(s=>[esc(s[0]),esc(s[1])+' <em>reported</em>']))
      .concat(e.flags&&e.flags.length?[['Flags',esc(e.flags.join(' '))]]:[])
      .concat([['Metrics',e.metrics_url?esc(e.metrics_url):'not exposed'],['Logs',e.log_source?esc(e.log_source):'not readable']]).filter(Boolean);
    return `<div class="eng"><h3><span class="sw" style="background:${e.color!=null?PALETTE[e.color%PALETTE.length]:'#8c95a3'}"></span>${esc(e.name)}</h3>`+
      `<div class="kv">${rows.map(r=>`<span>${r[0]}</span><b>${r[1]}</b>`).join('')}</div>`+(e.command?`<code>${esc(e.command)}</code>`:'')+`</div>`}).join('');
}

/* ---------------- logs ---------------- */
let LOG_KEY=store.get('sparkmon.logkey',''),LOG_LINES=[],logTimer=null;
function renderLogChips(L){
  const ms=L.models.filter(m=>m.status!=='starting'||m.pid);
  if(ms.length&&!ms.some(m=>m.key===LOG_KEY))LOG_KEY=ms[0].key;
  const html=ms.map(m=>`<button class="chip ${m.key===LOG_KEY?'on':''}" data-k="${esc(m.key)}"><span class="sw" style="background:${colorOf(m.key)}"></span>${esc(m.name)}</button>`).join('')||'<span style="color:var(--text3);font-size:12px">No model servers found.</span>';
  if($('log-models').dataset.h!==html){$('log-models').innerHTML=html;$('log-models').dataset.h=html}
}
const LOG_ERR=/\b(error|exception|traceback|fatal|failed|oom|out of memory|cuda error)\b/i,LOG_WARN=/\b(warn|warning|preempt|retract|evict)/i;
function drawLogs(){
  const f=$('log-filter').value.trim().toLowerCase(),errs=$('log-errs').checked,out=$('log-out');
  const atBottom=out.scrollTop+out.clientHeight>=out.scrollHeight-30;
  let ls=LOG_LINES;if(errs)ls=ls.filter(l=>LOG_ERR.test(l)||LOG_WARN.test(l));if(f)ls=ls.filter(l=>l.toLowerCase().includes(f));
  out.innerHTML=ls.length?ls.map(l=>{let h=esc(l);if(f){const ef=esc(f),i=h.toLowerCase().indexOf(ef);if(i>=0)h=h.slice(0,i)+'<mark>'+h.slice(i,i+ef.length)+'</mark>'+h.slice(i+ef.length)}
    return LOG_ERR.test(l)?`<span class="e">${h}</span>`:LOG_WARN.test(l)?`<span class="w">${h}</span>`:h}).join('\n'):(LOG_LINES.length?'No lines match.':'(empty)');
  if($('log-follow').checked&&atBottom)out.scrollTop=out.scrollHeight;
}
async function tickLogs(){clearTimeout(logTimer);
  if(TAB==='logs'&&LOG_KEY){try{const r=await getJSON('/api/logs?key='+encodeURIComponent(LOG_KEY)+'&lines='+$('log-lines').value);
    if(r.error){LOG_LINES=[];$('log-out').textContent=r.error}else{LOG_LINES=r.lines;drawLogs()}
    $('log-sub').textContent=[r.source?'from '+r.source:'',LOG_LINES.length+' lines',$('log-follow').checked?'refreshing every 3 s':''].filter(Boolean).join(' · ')}catch(e){}}
  if(TAB==='logs'&&$('log-follow').checked&&!document.hidden)logTimer=setTimeout(tickLogs,3000)}
$('log-models').addEventListener('click',e=>{const b=e.target.closest('.chip');if(!b)return;LOG_KEY=b.dataset.k;store.set('sparkmon.logkey',LOG_KEY);
  for(const c of $('log-models').querySelectorAll('.chip'))c.classList.toggle('on',c===b);$('log-models').dataset.h='';LOG_LINES=[];$('log-out').textContent='Loading…';tickLogs()});
$('log-filter').oninput=drawLogs;$('log-errs').onchange=drawLogs;$('log-lines').onchange=tickLogs;$('log-follow').onchange=tickLogs;

/* ---------------- per-core heatmap ---------------- */
let HEAT=null,heatTimer=null;
function heatColor(v){const s=[[0,[27,31,39]],[25,[31,111,74]],[55,[118,185,0]],[80,[255,183,77]],[100,[255,95,87]]];
  v=Math.max(0,Math.min(100,v||0));for(let i=1;i<s.length;i++)if(v<=s[i][0]){const [a,ca]=s[i-1],[b,cb]=s[i],t=(v-a)/(b-a);return `rgb(${ca.map((x,j)=>Math.round(x+(cb[j]-x)*t)).join(',')})`}return 'rgb(255,95,87)'}
function drawHeat(){const H=HEAT,cv=$('heat');if(!H||!cv||!H.cores.length)return;const dpr=window.devicePixelRatio||1,W=cv.clientWidth,n=H.cores.length,rowH=Math.max(6,Math.min(16,Math.floor(320/Math.max(1,n)))),Ht=n*rowH+4;
  cv.style.height=Ht+'px';cv.width=W*dpr;cv.height=Ht*dpr;const c=cv.getContext('2d');c.scale(dpr,dpr);c.clearRect(0,0,W,Ht);
  const L=34,cols=H.t.length,cw=(W-L)/Math.max(1,cols);c.font='9px monospace';c.textBaseline='middle';
  for(let r=0;r<n;r++){c.fillStyle='#6b7280';if(n<=24||r%2===0)c.fillText(String(r),4,r*rowH+rowH/2+2);for(let i=0;i<cols;i++){c.fillStyle=heatColor(H.cores[r][i]);c.fillRect(L+i*cw,r*rowH+2,Math.ceil(cw)+.5,rowH-1)}}
  HEAT.geo={L,cw,rowH,n,cols}}
$('heat').addEventListener('mousemove',e=>{const H=HEAT;if(!H||!H.geo)return;const r=$('heat').getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,g=H.geo;
  const i=Math.floor((x-g.L)/g.cw),row=Math.floor((y-2)/g.rowH),tip=$('heattip');
  if(i<0||i>=g.cols||row<0||row>=g.n){tip.style.display='none';return}
  tip.innerHTML=`<div class="t">${fmtTime(H.t[i],true)}</div><div>core ${row}: <b>${fmt(H.cores[row][i],0)} %</b></div>`;tip.style.display='block';tip.style.left=Math.min(x+28,r.width-150)+'px';tip.style.top=(y+6)+'px'});
$('heat').addEventListener('mouseleave',()=>{$('heattip').style.display='none'});
async function tickHeat(){clearTimeout(heatTimer);if(TAB==='system'&&!document.hidden){const w=['6h','24h','7d'].includes(WIN)?'1h':WIN;
  try{HEAT=await getJSON('/api/cores?window='+w);$('heatnote').textContent=`${HEAT.cores.length} cores · last ${w}`+(w!==WIN?' (kept in memory for 1 hour)':'')+(HEAT.t.length>1?' · each column ≈ '+fmtDur(HEAT.t[1]-HEAT.t[0]):'');drawHeat()}catch(e){}}
  heatTimer=setTimeout(tickHeat,5000)}
window.addEventListener('resize',()=>{if(TAB==='system')drawHeat()});

/* ---------------- statistics ---------------- */
let STATS=null,ST_PERIOD=store.get('sparkmon.stperiod','today');
const ST_NAMES={today:'Today',week:'Last 7 days',month:'This month',all:'All time'};
const stColor=m=>m&&m.color!=null?PALETTE[m.color%PALETTE.length]:'#8c95a3';
function fmtWh(v){return v==null?'–':v>=1000?fmt(v/1000,2)+' kWh':fmt(v,v<10?2:1)+' Wh'}
function dayLabel(d,long){const x=new Date(d+'T00:00:00');return long?x.toLocaleDateString(undefined,{weekday:'short',day:'numeric',month:'short',year:'numeric'}):x.toLocaleDateString(undefined,{day:'numeric',month:'short'})}
function addDays(d,n){const x=new Date(d+'T00:00:00');x.setDate(x.getDate()+n);return x.getFullYear()+'-'+String(x.getMonth()+1).padStart(2,'0')+'-'+String(x.getDate()).padStart(2,'0')}
function renderStatPeriod(S){
  const id=ST_PERIOD,P=S.periods[id]||S.periods.today,t=P.total,y=P.system;
  $('st-ptitle').textContent=ST_NAMES[id];
  $('st-prange').textContent=id==='today'?dayLabel(S.today,true):P.from?dayLabel(P.from)+' – '+dayLabel(S.today)+(id!=='today'?` · ${P.active_days} of ${P.days} days used`:''):'no data yet';
  const busyPct=y.monitored_s?y.busy_s/y.monitored_s*100:null;
  $('st-gauges').innerHTML=[
    gauge('Busy',busyPct!=null?fmt(busyPct,0):'–','%',`${fmtDur(y.busy_s||t.busy_s)} of ${fmtDur(y.monitored_s)} monitored`,'',busyPct,'reqs'),
    gauge('Avg GPU utilization',y.gpu_util_avg!=null?fmt(y.gpu_util_avg,0):'–','%','over all monitored time','',y.gpu_util_avg,'util'),
    gauge('Avg decode',t.tok_s_avg!=null?fmt(t.tok_s_avg,1):'–','tok/s',t.peak_tok_s!=null?'peak '+fmt(t.peak_tok_s,1)+' tok/s':'while busy','',t.tok_s_avg&&t.peak_tok_s?t.tok_s_avg/t.peak_tok_s*100:null,'tok'),
    gauge('Prefix hit',t.cache_reuse!=null?fmt(t.cache_reuse,0):'–','%',t.from_cache?fmtBig(t.from_cache)+' tokens from cache':'input served from cache','',t.cache_reuse,'hit'),
    gauge('Peak GPU temperature',y.gpu_temp_max!=null?fmt(y.gpu_temp_max,0):'–','°C',y.throttle_s?`<span style="color:var(--danger)">throttled ${fmtDur(y.throttle_s)}</span>`:'never throttled',tempCls(y.gpu_temp_max),y.gpu_temp_max,'temp'),
    y.cpu_temp_max!=null?gauge('Peak CPU temperature',fmt(y.cpu_temp_max,0),'°C','hottest sensor',tempCls(y.cpu_temp_max),y.cpu_temp_max,'hot'):'',
  ].join('');
  $('st-tiles').innerHTML=[
    metric('Tokens used',t.tokens_used!=null?fmtBig(t.tokens_used):'–','tokens',t.tokens_used!=null?`prompt ${fmtBig(t.prompt_tokens)} · generated ${fmtBig(t.generated)}`:'no token counts reported','',null,'used'),
    multi('Prefill',[['Computed',t.prefilled!=null?fmtBig(t.prefilled):'–',''],['From cache',t.from_cache!=null?fmtBig(t.from_cache):'–','']],'input tokens processed vs served from the prefix cache','prompt'),
    metric('Requests',t.requests!=null?fmtBig(t.requests):'–','',t.tokens_per_request!=null?`avg ${fmtBig(t.tokens_per_request)} tokens per request`:'','',null,'reqs'),
    metric('Avg time to first token',fmtMs(t.ttft_avg_ms).replace(/ (ms|s)$/,''),/ s$/.test(fmtMs(t.ttft_avg_ms))?'s':(t.ttft_avg_ms!=null?'ms':''),'per request','',null,'ttft'),
    metric('GPU energy',fmtWh(y.energy_wh).split(' ')[0],y.energy_wh!=null?fmtWh(y.energy_wh).split(' ')[1]:'',[t.tokens_per_wh!=null?fmtBig(t.tokens_per_wh)+' generated tokens per Wh':'',y.power_max!=null?'peak '+fmt(y.power_max,1)+' W':''].filter(Boolean).join(' · '),'',null,'power'),
    metric('Preemptions',t.preemptions!=null?fmt(t.preemptions,0):'–','',t.preemptions?'requests paused for KV cache space':'none','',null,'kv'),
  ].join('');
}
function renderStatHours(S){
  const H=S.hourly||[];if(!H.length)return;
  const gen=H.reduce((a,h)=>a+h.generated,0),pf=H.reduce((a,h)=>a+h.prefilled,0),e=H.reduce((a,h)=>a+h.energy_wh,0),pk=H.reduce((a,h)=>h.generated>a.generated?h:a,H[0]);
  $('st-h-tok').innerHTML=`<div class="ph"><div class="pt">Tokens generated</div><span class="tbadge">24 h</span></div><div class="pd">per hour · prefill computed ${fmtBig(pf)}</div>`+
    `<div class="big">${fmtBig(gen)}<small>generated</small></div>`+hourBars(H,'generated','#5b8def',v=>fmtBig(v)+' generated').replace('class="hbars"','class="hbars tall"')+
    `<div class="trio"><div><span>Busiest hour</span><b>${pk.generated?new Date(pk.ts*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'}):'–'}</b></div><div><span>Peak hour</span><b>${fmtBig(pk.generated)}</b></div><div><span>Avg per hour</span><b>${fmtBig(gen/24)}</b></div></div>`;
  const busy=H.reduce((a,h)=>a+h.busy_s,0);
  $('st-h-energy').innerHTML=`<div class="ph"><div class="pt">GPU energy</div><span class="tbadge">24 h</span></div><div class="pd">per hour · busy ${fmtDur(busy)}</div>`+
    `<div class="big">${fmtWh(e)}</div>`+hourBars(H,'energy_wh','#ffb74d',v=>fmtWh(v)).replace('class="hbars"','class="hbars tall"')+
    `<div class="trio"><div><span>Peak hour</span><b>${fmtWh(Math.max(...H.map(h=>h.energy_wh)))}</b></div><div><span>This hour</span><b>${fmtWh(H[H.length-1].energy_wh)}</b></div><div><span>Tokens per Wh</span><b>${e&&gen?fmtBig(gen/e):'–'}</b></div></div>`;
}
function renderStats(S){
  STATS=S;const A=S.periods.all;
  $('st-sub').textContent=S.first_day?`since ${dayLabel(S.first_day,true)} · days run midnight to midnight, local time · refreshed ${new Date(S.now*1000).toLocaleTimeString()}`:'collecting the first data';
  renderStatPeriod(S);renderStatHours(S);
  // per-day bars, last 30 days
  const meta={};for(const p of Object.values(S.periods))for(const m of p.models)meta[m.key]=m;
  const byDay=Object.fromEntries(S.daily.map(d=>[d.day,d]));
  const start=S.first_day&&S.first_day>addDays(S.today,-29)?S.first_day:addDays(S.today,-29);
  const days=[];for(let d=start;d<=S.today;d=addDays(d,1))days.push(d);
  const useTok=S.daily.some(d=>d.tokens_used);const field=useTok?'per_model':'per_model_busy';
  const keys=[...new Set(S.daily.flatMap(d=>Object.keys(d[field]||{})))];
  const tot=d=>{const x=byDay[d];return x?Object.values(x[field]||{}).reduce((a,v)=>a+v,0):0};
  const mx=Math.max(1,...days.map(tot));
  $('st-bars-note').textContent=(useTok?'prompt + generated tokens':'no token counts reported, showing busy time')+` · last ${days.length} day${days.length>1?'s':''}`;
  $('st-legend').innerHTML=keys.map(k=>`<span><i style="background:${stColor(meta[k])}"></i>${esc(meta[k]?meta[k].name:k)}</span>`).join('');
  $('st-bars').innerHTML=days.map((d,i)=>{const x=byDay[d],v=tot(d);
    const segs=x?keys.filter(k=>x[field][k]).map(k=>`<i style="height:${x[field][k]/mx*100}%;background:${stColor(meta[k])}"></i>`).join(''):'';
    const tip=dayLabel(d,true)+'\n'+(x?(useTok?`${fmtBig(v)} tokens used`:`busy ${fmtDur(v)}`)+(x.requests?` · ${fmtBig(x.requests)} requests`:'')+'\n'+keys.filter(k=>x[field][k]).map(k=>`${meta[k]?meta[k].name:k}: ${useTok?fmtBig(x[field][k]):fmtDur(x[field][k])}`).join('\n'):'no activity');
    const lab=days.length<=14||i%Math.ceil(days.length/15)===0||d===S.today?new Date(d+'T00:00:00').getDate():'';
    return `<div class="col${d===S.today?' today':''}" title="${esc(tip)}"><div class="stack">${segs}</div><div class="d">${lab}</div></div>`}).join('');
  // by model
  const emx=Math.max(0.001,...days.map(d=>byDay[d]&&byDay[d].energy_wh||0)),bmx=Math.max(1,...days.map(d=>byDay[d]&&byDay[d].busy_s||0));
  $('st-ebars').innerHTML=days.map((d,i)=>{const x=byDay[d]||{},e=x.energy_wh||0,b=x.busy_s||0;
    const lab=days.length<=14||i%Math.ceil(days.length/15)===0||d===S.today?new Date(d+'T00:00:00').getDate():'';
    return `<div class="col${d===S.today?' today':''}" title="${esc(dayLabel(d,true)+'\n'+fmtWh(e)+' GPU energy\nbusy '+fmtDur(b))}"><div class="stack e"><i style="height:${e/emx*100}%;background:#ffb74d"></i><i style="height:${b/bmx*100}%;background:#4fc3f7"></i></div><div class="d">${lab}</div></div>`}).join('');
  $('st-mnote').textContent=ST_NAMES[ST_PERIOD];
  $('st-period').innerHTML=['today','week','month','all'].map(p=>`<button class="chip ${p===ST_PERIOD?'on':''}" data-p="${p}">${ST_NAMES[p]}</button>`).join('');
  const M=S.periods[ST_PERIOD].models;
  const C=[
    ['Model',m=>`<span class="sw" style="background:${stColor(m)}"></span>${esc(m.name)}`,null,'txt'],
    ['Engine',m=>esc(m.engine||'')+(m.port?' :'+m.port:''),null,'txt'],
    ['Busy',m=>fmtDur(m.busy_s)],
    ['Tokens used',m=>m.tokens_used!=null?fmtBig(m.tokens_used):'–',m=>m.tokens_used],
    ['Prompt',m=>m.prompt_tokens!=null?fmtBig(m.prompt_tokens):'–',m=>m.prompt_tokens],
    ['Generated',m=>m.generated!=null?fmtBig(m.generated):'–',m=>m.generated],
    ['Requests',m=>m.requests!=null?fmtBig(m.requests):'–',m=>m.requests],
    ['Avg per request',m=>m.tokens_per_request!=null?fmtBig(m.tokens_per_request):'–',m=>m.tokens_per_request],
    ['Avg decode (tok/s)',m=>fmt(m.tok_s_avg,1),m=>m.tok_s_avg],
    ['Peak decode (tok/s)',m=>fmt(m.peak_tok_s,1),m=>m.peak_tok_s],
    ['Avg TTFT',m=>fmtMs(m.ttft_avg_ms),m=>m.ttft_avg_ms],
    ['Prefix hit',m=>m.cache_reuse!=null?fmt(m.cache_reuse,0)+' %':'–',m=>m.cache_reuse],
    ['Preemptions',m=>m.preemptions==null?'–':m.preemptions>0?`<span style="color:var(--warn)">${m.preemptions}</span>`:'0',m=>m.preemptions],
    ['Energy',m=>fmtWh(m.energy_wh),m=>m.energy_wh],
    ['Peak GPU temp',m=>m.gpu_temp_max!=null?`<span class="${tempCls(m.gpu_temp_max)}">${fmt(m.gpu_temp_max,0)} °C</span>`:'–',m=>m.gpu_temp_max],
  ].filter(c=>!c[2]||M.some(m=>c[2](m)!=null));
  $('st-models').innerHTML=M.length?'<thead><tr>'+C.map(c=>`<th class="${c[3]?'left':''}">${c[0]}</th>`).join('')+'</tr></thead><tbody>'+
    M.map(m=>'<tr>'+C.map(c=>`<td class="${c[3]||''}">${c[1](m)}</td>`).join('')+'</tr>').join('')+'</tbody>'
    :`<tr><td class="txt" style="color:var(--text3);padding:14px">No model activity ${ST_PERIOD==='today'?'today':ST_PERIOD==='week'?'in the last 7 days':'recorded yet'}.</td></tr>`;
  $('st-foot').textContent=`Finished days are saved permanently, so all-time figures stay after the detailed history is trimmed (kept ${S.retention_days} days). Energy is the GPU's draw while the monitor runs. In the model table, energy is counted for each busy model, so overlapping models share it.`;
}
$('st-period').addEventListener('click',e=>{const p=e.target.dataset&&e.target.dataset.p;if(!p)return;ST_PERIOD=p;store.set('sparkmon.stperiod',p);if(STATS)renderStats(STATS)});
if(!ST_NAMES[ST_PERIOD])ST_PERIOD='today';
async function tickStats(){try{renderStats(await getJSON('/api/stats'))}catch(e){}}

/* ---------------- drawer ---------------- */
const DRAWER={id:null,overlays:new Set(),chart:null};
function openDrawer(id){
  DRAWER.id=id;DRAWER.overlays=new Set();
  if(!DRAWER.chart)DRAWER.chart=new Chart($('d-chart'),{});
  $('d-title').textContent=SPECS[id].title;
  if(LASTL&&SPECS[id].now)$('d-now').textContent=SPECS[id].now(LASTL);
  $('overlay').classList.add('on');$('drawer').classList.add('on');
  drawDrawer();
}
function closeDrawer(){DRAWER.id=null;$('overlay').classList.remove('on');$('drawer').classList.remove('on')}
function drawDrawer(){
  const id=DRAWER.id;if(!id||!LASTH)return;const sp=SPECS[id];
  DRAWER.chart.o={...sp};const main=BUILT[id]||[];
  const pmax=sp.max!=null?sp.max:Math.max(sp.floor||1,...main.flatMap(s=>s.values.filter(v=>v!=null)))*1.0;
  const series=main.slice();
  for(const oid of DRAWER.overlays){const os=BUILT[oid];if(!os)continue;const osp=SPECS[oid];
    for(const s of os.slice(0,2)){const vals=s.values.filter(v=>v!=null);const omax=Math.max(...vals,0)||1;
      series.push({name:os.length>1?osp.title.split(' (')[0]+' · '+s.name:osp.title.split(' (')[0],color:s.color,values:s.values.map(v=>v==null?null:v/omax*pmax*0.95),real:s.values,unit:osp.unit,dec:osp.dec||0,overlay:true,width:1.3})}}
  DRAWER.chart.set({...baseData(LASTH),series});
  $('d-legend').innerHTML=series.map(x=>`<span><i style="background:${x.color}"></i>${esc(x.name)}${x.overlay?' (scaled)':''}</span>`).join('');
  $('d-chips').innerHTML=Object.keys(SPECS).filter(k=>k!==id&&BUILT[k]&&BUILT[k].length).map(k=>`<button class="chip ${DRAWER.overlays.has(k)?'on':''}" data-k="${k}">${esc(SPECS[k].title.split(' (')[0])}</button>`).join('');
}
$('d-chips').addEventListener('click',e=>{const k=e.target.dataset&&e.target.dataset.k;if(!k)return;DRAWER.overlays.has(k)?DRAWER.overlays.delete(k):DRAWER.overlays.add(k);drawDrawer()});
$('d-close').onclick=closeDrawer;$('overlay').onclick=closeDrawer;
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeDrawer()});

/* ---------------- tabs, window, polling ---------------- */
function setTab(t){if(t==='gpu')t='system';if(!$('tab-'+t))t='overview';TAB=t;store.set('sparkmon.tab',t);history.replaceState(null,'','#'+t);
  for(const s of document.querySelectorAll('.tab'))s.classList.toggle('on',s.id==='tab-'+t);
  for(const b of document.querySelectorAll('.nav'))b.classList.toggle('on',b.dataset.tab===t);
  $('win').style.visibility=t==='stats'||t==='events'||t==='logs'?'hidden':'';
  if(t==='stats'&&typeof tickStats==='function')tickStats();
  if(t==='overview'&&typeof tickOvStats==='function')tickOvStats();
  if(t==='models'&&typeof tickEngines==='function')tickEngines();
  if(t==='logs'&&typeof tickLogs==='function')tickLogs();
  if(t==='system'&&typeof tickHeat==='function')tickHeat()}
for(const b of document.querySelectorAll('.nav'))b.onclick=()=>setTab(b.dataset.tab);
window.addEventListener('hashchange',()=>{const t=location.hash.slice(1);if(t&&t!==TAB)setTab(t)});
$('win').innerHTML=WINDOWS.map(w=>`<button class="chip" data-w="${w}">${w}</button>`).join('');
let histTimer=null,sumTimer=null;
async function getJSON(u){const r=await fetch(u,{cache:'no-store'});if(!r.ok)throw new Error(r.status);return r.json()}
async function tickLive(){try{renderLive(await getJSON('/api/live'));$('conn').className='dot ok'}catch(e){$('conn').className='dot bad'}}
async function tickHist(){clearTimeout(histTimer);try{renderHist(await getJSON('/api/history?window='+WIN))}catch(e){}histTimer=setTimeout(tickHist,HIST_EVERY[WIN])}
async function tickSum(){clearTimeout(sumTimer);try{renderSummary(await getJSON('/api/summary?window='+WIN))}catch(e){}sumTimer=setTimeout(tickSum,10000)}
function setWin(w){WIN=w;store.set('sparkmon.win',w);for(const b of document.querySelectorAll('#win .chip'))b.classList.toggle('on',b.dataset.w===w);tickHist();tickSum();if(TAB==='system'&&typeof tickHeat==='function')tickHeat()}
for(const b of document.querySelectorAll('#win .chip'))b.onclick=()=>setWin(b.dataset.w);
$('smibtn').onclick=async()=>{const p=$('smi');if(p.style.display!=='none'){p.style.display='none';$('smibtn').textContent='Show output';return}
  p.style.display='block';p.textContent='Running nvidia-smi…';
  try{const r=await fetch('/api/nvidia-smi',{cache:'no-store'});p.textContent=await r.text()}catch(e){p.textContent='Request failed: '+e}
  $('smibtn').textContent='Hide output'};
setTab(TAB);tickLive();setInterval(tickLive,1000);setWin(WIN);
setInterval(()=>{if(TAB==='stats'&&!document.hidden)tickStats()},15000);
setInterval(()=>{if(TAB==='models'&&!document.hidden)tickEngines()},30000);
</script>
</body>
</html>"""

if __name__ == "__main__":
    main()
