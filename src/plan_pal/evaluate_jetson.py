"""Jetson Edge: On-Device Physical Edge Benchmark on NVIDIA Jetson (`Qwen/Qwen3-0.6B`).

Implements:
  - Step 1: Hardware/OS/CUDA/`nvpmodel` profiling + background `tegrastats --interval 200`
    telemetry (with sysfs `hwmon`/`ina3221` fallback), 30s undisturbed idle baseline power (`W`),
    active power (`W`), Total & Dynamic-Above-Idle Energy/Query (`Joules/query`), unified RAM (`MB`),
    and SoC/GPU peak temperatures (`C`).
  - Step 2: On-device caching/verification of `Base Q4_K_M`, `No-Library Plan-PAL SFT (Seed 42)`
    (`Q4_K_M` & `F16`), and `Full Plan-PAL (Seed 42)` (`Q4_K_M` + 15-fn `learned_library.py`).
  - Step 3: Suite A (`GSM-Symbolic Dev-200`, `N=200`, `allow_test=False`, 8 rows including
    `B1-Think`, `ARM 4-Core CPU-Only`, and `Tegra iGPU F16`) and Suite B (`GSM8K Test`,
    `N=1,319`, `allow_test=True`, paired 10,000-resample bootstrap 95% CIs & exact McNemar p).
"""

from __future__ import annotations

import ctypes
import gc
import json
import math
import os
import platform
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from plan_pal import progress as tracker_api
from plan_pal.checker import answers_match, check_domain_constraints, extract_answer_from_cot
from plan_pal.logger import RunLogger
from plan_pal.prompts import (
    build_cot_messages,
    build_pal_messages,
    build_pal_zeroshot_messages,
    build_plan_gated_library_messages,
    build_plan_pal_no_library_messages,
    build_thinking_cot_messages,
    extract_python_code,
)
from plan_pal.sandbox import run_single_snippet

DEFAULT_BRIDGE_URL = ""
EXPECTED_DEV_SHA256 = "82c9816ebba6f69c7343e9f9bc74106ab648d90cc7478e43096b10bacacf42e6"
EXPECTED_GSM8K_TEST_SHA256 = "21e0d2d83e646fa7f02b70b6fc8c5762a9b9ca987f60e0de61deef6b9242ba05"

_RAM_RE = re.compile(r"\bRAM\s+(\d+)/(\d+)MB\b", re.IGNORECASE)
_SWAP_RE = re.compile(r"\bSWAP\s+(\d+)/(\d+)MB\b", re.IGNORECASE)
_GR3D_RE = re.compile(r"\bGR3D(?:_FREQ)?\s+(\d+)%", re.IGNORECASE)
_TEMP_RE = re.compile(r"\b([A-Za-z0-9_]+)@(-?\d+(?:\.\d+)?)C\b")
_POWER_RAIL_RE = re.compile(r"\b([A-Za-z0-9_]+)\s+(\d+)(?:mW)?/(\d+)(?:mW)?\b")

_TOTAL_POWER_RAILS = (
    "VDD_IN",
    "POM_5V_IN",
    "VIN_SYS_5V0",
    "VDD_SYS_5V0",
    "TOT_PWR",
)
_COMPONENT_POWER_RAILS = (
    "VDD_CPU_GPU_CV",
    "VDD_SOC",
    "VDD_GPU_SOC",
    "VDD_CPU_CV",
    "VDD_GPU",
    "VDD_CPU",
    "POM_5V_GPU",
    "POM_5V_CPU",
)


def parse_tegrastats_line(line: str) -> dict[str, Any]:
    """Parse a single `tegrastats` line across Jetson Nano / Xavier / Orin (JetPack 4/5/6)."""
    out: dict[str, Any] = {
        "ram_used_mb": None,
        "ram_total_mb": None,
        "swap_used_mb": None,
        "gr3d_pct": None,
        "power_mw": None,
        "power_rail": None,
        "rails_mw": {},
        "temps_c": {},
        "gpu_temp_c": None,
        "cpu_temp_c": None,
        "peak_soc_temp_c": None,
    }
    if not line or not line.strip():
        return out

    m_ram = _RAM_RE.search(line)
    if m_ram:
        out["ram_used_mb"] = int(m_ram.group(1))
        out["ram_total_mb"] = int(m_ram.group(2))

    m_swap = _SWAP_RE.search(line)
    if m_swap:
        out["swap_used_mb"] = int(m_swap.group(1))

    m_gr3d = _GR3D_RE.search(line)
    if m_gr3d:
        out["gr3d_pct"] = int(m_gr3d.group(1))

    rails: dict[str, int] = {}
    for m_p in _POWER_RAIL_RE.finditer(line):
        r_name = m_p.group(1).upper()
        if r_name in {"RAM", "SWAP", "IRAM"}:
            continue
        if r_name.startswith(("VDD_", "POM_", "VIN_", "SYS", "TOT_")):
            rails[r_name] = int(m_p.group(2))
    out["rails_mw"] = rails

    for total_r in _TOTAL_POWER_RAILS:
        if total_r in rails:
            out["power_mw"] = rails[total_r]
            out["power_rail"] = total_r
            break
    if out["power_mw"] is None and rails:
        comp_vals = [rails[k] for k in _COMPONENT_POWER_RAILS if k in rails]
        if comp_vals:
            out["power_mw"] = sum(comp_vals)
            out["power_rail"] = "SUM_COMPONENTS"

    temps: dict[str, float] = {}
    real_temps: list[float] = []
    for m_t in _TEMP_RE.finditer(line):
        sensor = m_t.group(1)
        val = float(m_t.group(2))
        if val <= -100.0 or val >= 200.0:
            continue
        temps[sensor] = val
        # Exclude hardcoded dummy PMIC sensor on Jetson Nano/TX1/TX2 (50C or 100C constant)
        if sensor.upper() != "PMIC":
            real_temps.append(val)
    out["temps_c"] = temps

    for k, v in temps.items():
        kl = k.lower()
        if kl == "gpu" and out["gpu_temp_c"] is None:
            out["gpu_temp_c"] = v
        elif kl == "cpu" and out["cpu_temp_c"] is None:
            out["cpu_temp_c"] = v
    if real_temps:
        out["peak_soc_temp_c"] = round(max(real_temps), 2)
    return out


def read_sysfs_board_power_mw() -> tuple[Optional[float], Optional[str]]:
    """Fallback sysfs INA3221 / hwmon / iio total board power reader (in mW) if tegrastats omits rails."""
    # 1. Check hwmon ina3221 / power sensors
    hwmon_root = Path("/sys/class/hwmon")
    if hwmon_root.exists():
        for hm in sorted(hwmon_root.iterdir()):
            try:
                name = (hm / "name").read_text(encoding="utf-8").strip().lower()
            except Exception:
                name = ""
            if "ina3221" not in name and "power" not in name:
                continue
            for ch in (1, 2, 3):
                lbl_p = hm / f"in{ch}_label"
                lbl = lbl_p.read_text(encoding="utf-8").strip().upper() if lbl_p.exists() else ""
                p_uw = hm / f"power{ch}_input"
                in_mv = hm / f"in{ch}_input"
                cur_ma = hm / f"curr{ch}_input"
                try:
                    if p_uw.exists():
                        mw = float(p_uw.read_text().strip()) / 1000.0
                        if mw > 100.0 and (not lbl or lbl in _TOTAL_POWER_RAILS or ch == 1):
                            return round(mw, 2), f"hwmon:{lbl or f'ch{ch}'}"
                    if in_mv.exists() and cur_ma.exists():
                        mw = (float(in_mv.read_text().strip()) * float(cur_ma.read_text().strip())) / 1000.0
                        if mw > 100.0 and (not lbl or lbl in _TOTAL_POWER_RAILS or ch == 1):
                            return round(mw, 2), f"hwmon_vi:{lbl or f'ch{ch}'}"
                except Exception:
                    continue
    # 2. Check Jetson Nano/TX1 IIO ina3221x (`in_power0_input` in mW)
    for p in sorted(Path("/sys/devices").rglob("in_power0_input")):
        try:
            mw = float(p.read_text().strip())
            if mw > 100.0:
                return round(mw, 2), f"iio:{p.parent.name}:in_power0_input"
        except Exception:
            continue
    return None, None


def compute_energy_metrics(
    mean_active_power_w: float,
    idle_power_w: float,
    mean_latency_ms: float,
) -> dict[str, float]:
    """Compute Total Board Energy/Query and Dynamic Above-Idle Energy/Query (`Joules/query`)."""
    t_s = max(0.0, float(mean_latency_ms) / 1000.0)
    p_tot = max(0.0, float(mean_active_power_w))
    p_idle = max(0.0, float(idle_power_w))
    p_dyn = max(0.0, p_tot - p_idle)
    return {
        "mean_active_power_w": round(p_tot, 3),
        "idle_power_w": round(p_idle, 3),
        "dynamic_power_w": round(p_dyn, 3),
        "total_energy_per_query_j": round(p_tot * t_s, 4),
        "dynamic_energy_per_query_j": round(p_dyn * t_s, 4),
    }


class TegrastatsMonitor:
    """Background `tegrastats --interval 200` logger (`200 ms` sampling) with clean lifecycle."""

    def __init__(self, interval_ms: int = 200) -> None:
        self.interval_ms = int(interval_ms)
        self._proc: Optional[subprocess.Popen[str]] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self.samples: list[tuple[float, dict[str, Any]]] = []
        self.raw_preview: list[str] = []
        self._t_start: float = 0.0
        self._t_stop: float = 0.0
        self.tegrastats_bin = shutil.which("tegrastats") or (
            "/usr/bin/tegrastats" if os.path.exists("/usr/bin/tegrastats") else None
        )

    def start(self) -> None:
        self.samples.clear()
        self.raw_preview.clear()
        self._stop_evt.clear()
        self._t_start = time.monotonic()
        if self.tegrastats_bin:
            self._proc = subprocess.Popen(
                [self.tegrastats_bin, "--interval", str(self.interval_ms)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        else:
            self._thread = threading.Thread(target=self._sysfs_only_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop_evt.is_set():
                break
            t_now = time.monotonic()
            s = line.strip()
            if not s:
                continue
            if len(self.raw_preview) < 4:
                self.raw_preview.append(s)
            parsed = parse_tegrastats_line(s)
            if parsed["power_mw"] is None:
                fb_mw, fb_rail = read_sysfs_board_power_mw()
                if fb_mw is not None:
                    parsed["power_mw"] = fb_mw
                    parsed["power_rail"] = fb_rail
            self.samples.append((t_now, parsed))

    def _sysfs_only_loop(self) -> None:
        dt = self.interval_ms / 1000.0
        while not self._stop_evt.is_set():
            t_now = time.monotonic()
            fb_mw, fb_rail = read_sysfs_board_power_mw()
            ram_used, ram_tot = _read_proc_mem_used_mb()
            self.samples.append(
                (
                    t_now,
                    {
                        "ram_used_mb": ram_used,
                        "ram_total_mb": ram_tot,
                        "swap_used_mb": None,
                        "gr3d_pct": None,
                        "power_mw": fb_mw,
                        "power_rail": fb_rail,
                        "rails_mw": {},
                        "temps_c": {},
                        "gpu_temp_c": None,
                        "cpu_temp_c": None,
                        "peak_soc_temp_c": None,
                    },
                )
            )
            self._stop_evt.wait(dt)

    def stop(self) -> dict[str, Any]:
        self._stop_evt.set()
        self._t_stop = time.monotonic()
        if self._proc is not None:
            try:
                os.killpg(self._proc.pid, signal.SIGTERM)
            except Exception:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    os.killpg(self._proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.summarize()

    def summarize(self) -> dict[str, Any]:
        dur_s = max(1e-6, (self._t_stop or time.monotonic()) - self._t_start)
        p_mw = [float(s["power_mw"]) for _, s in self.samples if s.get("power_mw") is not None]
        ram_vals = [int(s["ram_used_mb"]) for _, s in self.samples if s.get("ram_used_mb") is not None]
        ram_tot = next((int(s["ram_total_mb"]) for _, s in self.samples if s.get("ram_total_mb") is not None), 0)
        gr3d_vals = [int(s["gr3d_pct"]) for _, s in self.samples if s.get("gr3d_pct") is not None]
        gpu_temps = [float(s["gpu_temp_c"]) for _, s in self.samples if s.get("gpu_temp_c") is not None]
        soc_temps = [float(s["peak_soc_temp_c"]) for _, s in self.samples if s.get("peak_soc_temp_c") is not None]
        rail_name = next((str(s["power_rail"]) for _, s in self.samples if s.get("power_rail")), "unknown")

        # Exact interval integration of board energy (Joules)
        integrated_j = 0.0
        p_samples_timed = [(t, float(s["power_mw"]) / 1000.0) for t, s in self.samples if s.get("power_mw") is not None]
        if len(p_samples_timed) >= 2:
            # Include leading/trailing edge intervals within [t_start, t_stop]
            t_end = self._t_stop or p_samples_timed[-1][0]
            integrated_j += p_samples_timed[0][1] * max(0.0, p_samples_timed[0][0] - self._t_start)
            for i in range(len(p_samples_timed) - 1):
                t0_i, p0_i = p_samples_timed[i]
                t1_i, p1_i = p_samples_timed[i + 1]
                integrated_j += 0.5 * (p0_i + p1_i) * max(0.0, t1_i - t0_i)
            integrated_j += p_samples_timed[-1][1] * max(0.0, t_end - p_samples_timed[-1][0])
        elif len(p_samples_timed) == 1:
            integrated_j = p_samples_timed[0][1] * dur_s

        mean_mw = statistics.mean(p_mw) if p_mw else 0.0
        std_mw = statistics.stdev(p_mw) if len(p_mw) > 1 else 0.0
        return {
            "sample_count": len(self.samples),
            "power_sample_count": len(p_mw),
            "duration_s": round(dur_s, 3),
            "power_rail": rail_name,
            "mean_power_mw": round(mean_mw, 1),
            "std_power_mw": round(std_mw, 1),
            "mean_power_w": round(mean_mw / 1000.0, 4),
            "std_power_w": round(std_mw / 1000.0, 4),
            "min_power_w": round(min(p_mw) / 1000.0, 4) if p_mw else 0.0,
            "max_power_w": round(max(p_mw) / 1000.0, 4) if p_mw else 0.0,
            "integrated_energy_j": round(integrated_j, 3),
            "peak_unified_ram_mb": max(ram_vals) if ram_vals else 0,
            "mean_unified_ram_mb": round(statistics.mean(ram_vals), 1) if ram_vals else 0.0,
            "total_unified_ram_mb": ram_tot,
            "mean_gr3d_pct": round(statistics.mean(gr3d_vals), 1) if gr3d_vals else 0.0,
            "max_gr3d_pct": max(gr3d_vals) if gr3d_vals else 0,
            "peak_gpu_temp_c": round(max(gpu_temps), 2) if gpu_temps else None,
            "peak_soc_temp_c": round(max(soc_temps), 2) if soc_temps else None,
            "raw_preview": self.raw_preview[:3],
        }


def _read_proc_mem_used_mb() -> tuple[int, int]:
    vals: dict[str, int] = {}
    try:
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if len(parts) >= 2:
                vals[parts[0].rstrip(":")] = int(parts[1])
        tot_kb = vals.get("MemTotal", 0)
        avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
        return max(0, (tot_kb - avail_kb) // 1024), tot_kb // 1024
    except Exception:
        return 0, 0


def _current_rss_mb() -> float:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                return round(float(ln.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def _peak_rss_mb() -> float:
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmHWM:"):
                return round(float(ln.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(ru) / 1024.0, 2)


def _run_cmd_text(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout or "").strip()
        if not out and p.stderr:
            out = p.stderr.strip()
        return out
    except Exception as exc:
        return f"unavailable ({type(exc).__name__})"


def bridge_upload_bytes(relpath: str, data: bytes, bridge_url: str = DEFAULT_BRIDGE_URL) -> bool:
    url = f"{bridge_url.rstrip('/')}/artifacts/{relpath.lstrip('/')}"
    req = urllib.request.Request(url, data=data, method="PUT", headers={"Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return 200 <= resp.status < 300
    except Exception as exc:
        print(f"[bridge_warn] PUT {relpath} failed: {exc}", flush=True)
        return False


def bridge_upload_file(local_path: Path, relpath: str, bridge_url: str = DEFAULT_BRIDGE_URL) -> bool:
    return bridge_upload_bytes(relpath, local_path.read_bytes(), bridge_url=bridge_url)


def bridge_download_file(filename: str, dest: Path, bridge_url: str = DEFAULT_BRIDGE_URL) -> bool:
    url = f"{bridge_url.rstrip('/')}/staging/{filename}"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.dl")
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=4 * 1024 * 1024)
        if tmp.stat().st_size > 0:
            os.replace(tmp, dest)
            return True
    except Exception:
        pass
    return False


def _probe_url(url: str, timeout: float = 4.0) -> bool:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status < 500
    except urllib.error.HTTPError as e:
        return e.code < 500
    except Exception:
        return False


def collect_jetson_hardware_spec(
    idle_summary: Optional[dict[str, Any]] = None,
    bridge_url: str = DEFAULT_BRIDGE_URL,
) -> dict[str, Any]:
    """Collect exact Jetson board, JetPack/L4T, CUDA, CPU/RAM, power mode, and llama.cpp build flags."""
    model_str = "unknown"
    dt_model = Path("/proc/device-tree/model")
    if dt_model.exists():
        model_str = dt_model.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="replace").strip()

    l4t_release = (
        Path("/etc/nv_tegra_release").read_text(encoding="utf-8").strip()
        if Path("/etc/nv_tegra_release").exists()
        else "not_present"
    )
    jetpack_pkg = _run_cmd_text(["bash", "-lc", "dpkg-query -W -f='${Package}=${Version} ' nvidia-jetpack* nvidia-l4t-core 2>/dev/null || true"])

    nvcc_bin = "/usr/local/cuda/bin/nvcc" if os.path.exists("/usr/local/cuda/bin/nvcc") else (shutil.which("nvcc") or "nvcc")
    nvcc_ver = _run_cmd_text([nvcc_bin, "--version"])

    nvpmodel_bin = shutil.which("nvpmodel") or ("/usr/sbin/nvpmodel" if os.path.exists("/usr/sbin/nvpmodel") else "nvpmodel")
    nvpmodel_q = _run_cmd_text([nvpmodel_bin, "-q"])
    nvpmodel_conf_link = os.path.realpath("/etc/nvpmodel.conf") if os.path.exists("/etc/nvpmodel.conf") else "unknown"

    jc_bin = shutil.which("jetson_clocks") or ("/usr/bin/jetson_clocks" if os.path.exists("/usr/bin/jetson_clocks") else "jetson_clocks")
    jc_show = _run_cmd_text([jc_bin, "--show"])

    lscpu_txt = _run_cmd_text(["lscpu"])
    cpu_topology: dict[str, str] = {}
    for ln in lscpu_txt.splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            if k.strip() in {"Architecture", "CPU(s)", "On-line CPU(s) list", "Model name", "CPU max MHz", "CPU min MHz", "Thread(s) per core", "Core(s) per socket"}:
                cpu_topology[k.strip()] = v.strip()

    ram_used_mb, ram_total_mb = _read_proc_mem_used_mb()
    disk_home = shutil.disk_usage(str(Path.home()))

    llama_info: dict[str, Any] = {"installed": False, "gpu_offload_supported": False, "system_info": None, "version": None}
    try:
        import llama_cpp  # type: ignore

        llama_info["installed"] = True
        llama_info["version"] = getattr(llama_cpp, "__version__", "unknown")
        llama_info["gpu_offload_supported"] = bool(llama_cpp.llama_supports_gpu_offload())
        sys_b = llama_cpp.llama_print_system_info()
        llama_info["system_info"] = sys_b.decode("utf-8", errors="replace").strip() if isinstance(sys_b, bytes) else str(sys_b)
    except Exception as exc:
        llama_info["error"] = f"{type(exc).__name__}: {exc}"

    spec: dict[str, Any] = {
        "board_model": model_str,
        "l4t_release": l4t_release,
        "jetpack_packages": jetpack_pkg,
        "kernel_platform": platform.platform(),
        "python_version": platform.python_version(),
        "nvcc_version": nvcc_ver,
        "cpu_topology": cpu_topology,
        "total_unified_ram_mb": ram_total_mb,
        "current_used_ram_mb": ram_used_mb,
        "home_disk_free_gb": round(disk_home.free / (1024**3), 2),
        "nvpmodel_query": nvpmodel_q,
        "nvpmodel_conf_realpath": nvpmodel_conf_link,
        "jetson_clocks_show": jc_show,
        "network": {
            "host_bridge_reachable": _probe_url(f"{bridge_url.rstrip('/')}/health", timeout=3.0),
            "huggingface_reachable": _probe_url("https://huggingface.co", timeout=4.0),
        },
        "llama_cpp_build": llama_info,
        "idle_baseline": idle_summary,
        "recorded_at_unix": round(time.time(), 2),
    }
    return spec


def measure_idle_power_baseline(duration_s: float = 30.0, interval_ms: int = 200) -> dict[str, Any]:
    """Measure undisturbed board idle power over a `30s` window before loading any models."""
    gc.collect()
    time.sleep(2.0)
    mon = TegrastatsMonitor(interval_ms=interval_ms)
    mon.start()
    time.sleep(float(duration_s))
    summary = mon.stop()
    print(f"[jetson_idle] duration_s={summary['duration_s']} rail={summary['power_rail']} "
          f"idle_power_mw={summary['mean_power_mw']} idle_power_w={summary['mean_power_w']} "
          f"samples={summary['power_sample_count']}", flush=True)
    return summary


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 1000:
        denom = 2.0**n
        tail = sum(math.comb(n, i) for i in range(k + 1)) / denom
        return min(1.0, 2.0 * tail)
    chi2 = (abs(b - c) - 1.0) ** 2 / n
    return math.erfc(math.sqrt(chi2 / 2.0))


def paired_question_bootstrap_ci(
    scores_a: Any,
    scores_b: Any,
    n_boot: int = 10000,
    seed: int = 20261128,
) -> tuple[float, float, float]:
    """10,000-resample paired question bootstrap 95% CI (in percentage points)."""
    import numpy as np

    assert scores_a.shape == scores_b.shape
    diffs = 100.0 * (scores_a - scores_b)
    mean_diff = float(diffs.mean())
    n = diffs.shape[0]
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return round(mean_diff, 2), round(float(lo), 2), round(float(hi), 2)


def compute_paired_comparison(
    name_a: str,
    recs_a: list[dict[str, Any]],
    name_b: str,
    recs_b: list[dict[str, Any]],
) -> dict[str, Any]:
    import numpy as np

    by_uid_a = {str(r["uid"]): bool(r["correct"]) for r in recs_a}
    by_uid_b = {str(r["uid"]): bool(r["correct"]) for r in recs_b}
    uids = [str(r["uid"]) for r in recs_a if str(r["uid"]) in by_uid_b]
    arr_a = np.array([1.0 if by_uid_a[u] else 0.0 for u in uids], dtype=np.float64)
    arr_b = np.array([1.0 if by_uid_b[u] else 0.0 for u in uids], dtype=np.float64)
    a_only = int(sum(1 for u in uids if by_uid_a[u] and not by_uid_b[u]))
    b_only = int(sum(1 for u in uids if (not by_uid_a[u]) and by_uid_b[u]))
    delta_pp, ci_lo, ci_hi = paired_question_bootstrap_ci(arr_a, arr_b, n_boot=10000)
    p_val = exact_mcnemar_pvalue(a_only, b_only)
    return {
        "comparison": f"{name_a} vs {name_b}",
        "n_questions": len(uids),
        "acc_a": round(100.0 * float(arr_a.mean()), 2),
        "acc_b": round(100.0 * float(arr_b.mean()), 2),
        "delta_pp": delta_pp,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "a_only": a_only,
        "b_only": b_only,
        "exact_mcnemar_p": p_val,
    }


def format_qwen3_messages_exact(messages: list[dict[str, str]], enable_thinking: bool = False) -> str:
    """Zero-overhead exact implementation of `Qwen/Qwen3-0.6B` `chat_template.jinja`
    for non-tool chat messages (`system`, `user`, `assistant`), avoiding importing PyTorch/Transformers
    (~1 GB RSS) inside the pure `llama.cpp` edge inference process."""
    parts: list[str] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "user"))
        content = str(msg.get("content", ""))
        if idx == 0 and role == "system":
            parts.append(f"<|im_start|>system\n{content}<|im_end|>\n")
        elif role in {"user", "system"}:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        elif role == "assistant":
            if "</think>" in content:
                content = content.split("</think>")[-1].lstrip("\n")
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        else:
            raise ValueError(f"Unsupported chat role: {role!r}")
    parts.append("<|im_start|>assistant\n")
    if not enable_thinking:
        parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


def _format_qwen3_prompt(tokenizer: Any, messages: list[dict[str, str]], enable_thinking: bool = False) -> str:
    if tokenizer is None:
        return format_qwen3_messages_exact(messages, enable_thinking=enable_thinking)
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return format_qwen3_messages_exact(messages, enable_thinking=enable_thinking)


def _load_or_fetch_problems(
    split_kind: str,
    cache_dir: Path,
    bridge_url: str = DEFAULT_BRIDGE_URL,
) -> tuple[list[Any], str]:
    """Load locked `dev_200` (`allow_test=False`) or `gsm8k_test` (`allow_test=True`) with strict SHA-256 verification."""
    from plan_pal.data import (
        MathProblem,
        compute_split_sha256,
        load_final_test_splits,
        load_gsm_symbolic_dev,
    )
    if split_kind == "dev_200":
        staged_json = cache_dir / "dev_full_1000.jsonl"
        if not staged_json.exists():
            bridge_download_file("dev_full_1000.jsonl", staged_json, bridge_url=bridge_url)
        if staged_json.exists():
            rows = [json.loads(ln) for ln in staged_json.read_text(encoding="utf-8").splitlines() if ln.strip()]
            dev_all = [MathProblem(**r) for r in rows]
        else:
            dev_all, _ = load_gsm_symbolic_dev(num_sets=10)
        sha = compute_split_sha256(dev_all)
        if sha != EXPECTED_DEV_SHA256:
            raise RuntimeError(f"GSM-Symbolic Dev SHA-256 mismatch: got {sha}, expected {EXPECTED_DEV_SHA256}")
        return dev_all[:200], sha

    if split_kind == "gsm8k_test":
        staged_json = cache_dir / "gsm8k_test_1319.jsonl"
        if not staged_json.exists():
            bridge_download_file("gsm8k_test_1319.jsonl", staged_json, bridge_url=bridge_url)
        if staged_json.exists():
            rows = [json.loads(ln) for ln in staged_json.read_text(encoding="utf-8").splitlines() if ln.strip()]
            probs = [MathProblem(**r) for r in rows]
        else:
            splits = load_final_test_splits(allow_test=True, dev_num_sets=10)
            probs = splits["gsm8k_test"]
        sha = compute_split_sha256(probs)
        if sha != EXPECTED_GSM8K_TEST_SHA256:
            raise RuntimeError(f"GSM8K Test SHA-256 mismatch: got {sha}, expected {EXPECTED_GSM8K_TEST_SHA256}")
        return probs, sha

    raise ValueError(f"Unsupported split_kind: {split_kind!r}")


def _ensure_gguf_artifact(
    artifact_key: str,
    cache_dir: Path,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    model_name: str = "Qwen/Qwen3-0.6B",
) -> Path:
    """Resolve or download a GGUF artifact into persistent `~/.cache/plan_pal/gguf/`."""
    fname_map = {
        "base_q4_k_m": "qwen3_0.6b_base_q4_k_m.gguf",
        "nolib_q4_k_m": "qwen3_0.6b_nolib_s42_q4_k_m.gguf",
        "nolib_f16": "qwen3_0.6b_nolib_s42_f16.gguf",
        "alt_q4_k_m": "qwen3_0.6b_alt_s42_q4_k_m.gguf",
    }
    if artifact_key not in fname_map:
        raise ValueError(f"Unknown GGUF artifact_key: {artifact_key!r}")
    fname = fname_map[artifact_key]
    dest = cache_dir / fname
    min_bytes = 900_000_000 if artifact_key.endswith("_f16") else 250_000_000
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

    # 1. Try fast local USB Ethernet staging bridge (optional local HTTP bridge)
    if bridge_download_file(fname, dest, bridge_url=bridge_url) and dest.stat().st_size >= min_bytes:
        print(f"[gguf_cache] fetched {fname} via USB bridge ({dest.stat().st_size / (1024**2):.2f} MB)", flush=True)
        return dest

    # 2. Fallback for base_q4_k_m: download from `unsloth/Qwen3-0.6B-GGUF` (matches CPU Edge 378.33 MB)
    if artifact_key == "base_q4_k_m":
        from huggingface_hub import hf_hub_download  # type: ignore

        dl = Path(
            hf_hub_download(
                repo_id="unsloth/Qwen3-0.6B-GGUF",
                filename="Qwen3-0.6B-Q4_K_M.gguf",
                local_dir=str(cache_dir / "hf_dl"),
            )
        )
        shutil.copy2(dl, dest)
        return dest

    # 3. Fallback for `nolib_q4_k_m` if `nolib_f16` exists locally on Jetson: quantize via llama_cpp
    if artifact_key == "nolib_q4_k_m":
        f16_p = _ensure_gguf_artifact("nolib_f16", cache_dir, bridge_url=bridge_url, model_name=model_name)
        import llama_cpp  # type: ignore

        params = llama_cpp.llama_model_quantize_default_params()
        params.ftype = 15  # LLAMA_FTYPE_MOSTLY_Q4_K_M
        params.nthread = 4
        rc = llama_cpp.llama_model_quantize(str(f16_p).encode("utf-8"), str(dest).encode("utf-8"), ctypes.byref(params))
        if rc == 0 and dest.exists() and dest.stat().st_size >= min_bytes:
            return dest

    raise FileNotFoundError(f"Required GGUF model {fname} ({artifact_key}) not found in {cache_dir} or USB bridge.")


def _load_tokenizer(cache_dir: Path, model_name: str, bridge_url: str = DEFAULT_BRIDGE_URL) -> Any:
    """Return None on edge devices so `format_qwen3_messages_exact` formats prompts with zero
    PyTorch/Transformers RSS overhead while `llama.cpp` uses the embedded GGUF BPE tokenizer."""
    return None


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, int(pct * len(s)))
    return round(s[idx], 2)


def evaluate_single_jetson_spec(
    spec: dict[str, Any],
    problems: list[Any],
    tokenizer: Any,
    cache_dir: Path,
    out_dir: Path,
    idle_power_w: float,
    active_fns: list[Any],
    lib_module_src: str,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    seed: int = 42,
    tracker: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run one benchmark configuration on Jetson (`batch_size=1`, `5` warmup queries, `tegrastats --interval 200`)."""
    from llama_cpp import Llama  # type: ignore

    mode_id = str(spec["id"])
    sys_label = str(spec["system_label"])
    backend_label = str(spec["backend_label"])
    artifact_key = str(spec["gguf_key"])
    kind = str(spec["kind"])  # "cot" | "thinking_cot" | "pal" | "nolib_plan" | "alt_plan"
    shots = int(spec.get("shots", 0))
    n_gpu_layers = int(spec.get("n_gpu_layers", -1))
    n_threads = int(spec.get("n_threads", 4))
    max_tokens = int(spec.get("max_tokens", 256))
    stage1_max_tokens = int(spec.get("stage1_max_tokens", 192))
    fallback_max_tokens = int(spec.get("fallback_max_tokens", 224))
    warmup_n = int(spec.get("warmup_queries", 5))
    enable_thinking = bool(spec.get("enable_thinking", False))
    n_ctx = int(spec.get("n_ctx", 2560 if enable_thinking else 2048))
    max_wall_s = float(spec.get("max_wall_s", 0.0))

    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)

    gguf_path = _ensure_gguf_artifact(artifact_key, cache_dir=cache_dir, bridge_url=bridge_url)
    gguf_size_mb = round(gguf_path.stat().st_size / (1024.0 * 1024.0), 2)

    gc.collect()
    time.sleep(1.5)
    rss_before_mb = _current_rss_mb()
    uram_before_mb, uram_total_mb = _read_proc_mem_used_mb()

    llm = Llama(
        model_path=str(gguf_path),
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        n_threads=n_threads,
        n_threads_batch=n_threads,
        n_batch=512,
        use_mmap=False if n_gpu_layers != 0 else True,
        verbose=False,
        seed=seed,
    )
    rss_loaded_mb = _current_rss_mb()
    uram_loaded_mb, _ = _read_proc_mem_used_mb()

    menu_sigs = [f.signature for f in active_fns]
    known_fn_names = {f.name for f in active_fns}

    def _build_msgs(question: str) -> list[dict[str, str]]:
        if kind == "cot":
            return build_cot_messages(question, num_shots=shots)
        if kind == "thinking_cot":
            return build_thinking_cot_messages(question)
        if kind == "pal":
            return build_pal_messages(question, num_shots=shots) if shots > 0 else build_pal_zeroshot_messages(question)
        if kind == "nolib_plan":
            return build_plan_pal_no_library_messages(question)
        if kind == "alt_plan":
            return build_plan_gated_library_messages(question, menu_sigs)
        raise ValueError(f"Unknown benchmark kind: {kind!r}")

    # 1. Mandatory 5 warmup queries BEFORE starting tegrastats & latency clock
    for wp in problems[: min(warmup_n, len(problems))]:
        w_prompt = _format_qwen3_prompt(tokenizer, _build_msgs(wp.question), enable_thinking=enable_thinking)
        llm(w_prompt, max_tokens=24, temperature=0.0, echo=False)
    if kind in {"pal", "nolib_plan", "alt_plan"}:
        run_single_snippet("x = 6 * 7\nprint(x)", timeout_sec=5.0)

    # Prime the shared prompt prefix KV cache if the last warmup differed, so Q1 starts with warm prefix cache
    if problems:
        prime_prompt = _format_qwen3_prompt(tokenizer, _build_msgs(problems[0].question), enable_thinking=enable_thinking)
        llm(prime_prompt, max_tokens=1, temperature=0.0, echo=False)

    records: list[dict[str, Any]] = []
    mon = TegrastatsMonitor(interval_ms=200)
    mon.start()
    t_suite0 = time.perf_counter()

    emit_progress = bool(tracker)
    if emit_progress:
        init_rec: dict[str, Any] = {"phase": mode_id, "t": round(time.monotonic(), 2)}
        if max_wall_s <= 0.0:
            init_rec.update({"step": 0, "of": len(problems), "unit": "questions"})
        print("[progress] " + json.dumps(init_rec, separators=(",", ":")), flush=True)

    try:
        for qi, prob in enumerate(problems, 1):
            t_q0 = time.perf_counter()
            prompt_str = _format_qwen3_prompt(tokenizer, _build_msgs(prob.question), enable_thinking=enable_thinking)
            eff_max_toks = stage1_max_tokens if kind in {"nolib_plan", "alt_plan"} else max_tokens

            t_llm0 = time.perf_counter()
            res = llm(prompt_str, max_tokens=eff_max_toks, temperature=0.0, echo=False)
            llm_ms = (time.perf_counter() - t_llm0) * 1000.0

            txt = res["choices"][0]["text"]
            c_tok = int(res["usage"]["completion_tokens"])
            p_tok = int(res["usage"]["prompt_tokens"])
            s1_tok = c_tok
            s2_tok = 0
            sbx_ms = 0.0
            used_fb = False
            fail_reason: Optional[str] = None
            reused_lib = False
            nofb_correct = False
            code_used = ""

            if kind in {"cot", "thinking_cot"}:
                pred = extract_answer_from_cot(txt)
                is_valid = pred is not None
                is_correct = bool(is_valid and answers_match(pred, prob.gold_answer))
                nofb_correct = is_correct
            elif kind == "pal":
                code_used = extract_python_code(txt)
                t_sbx0 = time.perf_counter()
                sr = run_single_snippet(code_used, timeout_sec=5.0)
                sbx_ms = (time.perf_counter() - t_sbx0) * 1000.0
                pred = sr.answer if sr.ok else None
                is_valid = bool(sr.ok and pred is not None)
                is_correct = bool(is_valid and answers_match(pred, prob.gold_answer))
                nofb_correct = is_correct
            else:
                prelude = lib_module_src if kind == "alt_plan" else ""
                code_used = extract_python_code(txt)
                t_sbx0 = time.perf_counter()
                sr = run_single_snippet(code_used, prelude_code=prelude, timeout_sec=5.0)
                sbx_ms = (time.perf_counter() - t_sbx0) * 1000.0
                dom_ok, dom_reason = check_domain_constraints(sr.answer, prob.question) if sr.ok else (False, "sandbox_err")
                nofb_correct = bool(sr.ok and dom_ok and answers_match(sr.answer, prob.gold_answer))

                if not (sr.ok and dom_ok):
                    used_fb = True
                    reused_lib = False
                    fail_reason = f"sandbox_{sr.error_type or 'error'}" if not sr.ok else f"domain_{dom_reason}"
                    fb_prompt = _format_qwen3_prompt(tokenizer, build_pal_zeroshot_messages(prob.question), enable_thinking=False)
                    t_llm2 = time.perf_counter()
                    fb_res = llm(fb_prompt, max_tokens=fallback_max_tokens, temperature=0.0, echo=False)
                    llm_ms += (time.perf_counter() - t_llm2) * 1000.0
                    s2_tok = int(fb_res["usage"]["completion_tokens"])
                    c_tok += s2_tok
                    p_tok += int(fb_res["usage"]["prompt_tokens"])
                    code_used = extract_python_code(fb_res["choices"][0]["text"])
                    t_sbx2 = time.perf_counter()
                    sr = run_single_snippet(code_used, timeout_sec=5.0)
                    sbx_ms += (time.perf_counter() - t_sbx2) * 1000.0
                    # Re-prime primary system prompt prefix in KV cache after rare fallback
                    reprime = _format_qwen3_prompt(tokenizer, _build_msgs(prob.question), enable_thinking=False)
                    t_rp = time.perf_counter()
                    llm(reprime, max_tokens=1, temperature=0.0, echo=False)
                    llm_ms += (time.perf_counter() - t_rp) * 1000.0

                pred = sr.answer if sr.ok else None
                is_valid = bool(sr.ok and pred is not None)
                is_correct = bool(is_valid and answers_match(pred, prob.gold_answer))

            tot_ms = (time.perf_counter() - t_q0) * 1000.0
            records.append(
                {
                    "uid": prob.uid,
                    "gold_answer": prob.gold_answer,
                    "pred_answer": pred,
                    "correct": is_correct,
                    "no_fallback_correct": nofb_correct,
                    "exec_valid": is_valid,
                    "prompt_tokens": p_tok,
                    "gen_tokens": c_tok,
                    "stage1_tokens": s1_tok,
                    "stage2_tokens": s2_tok,
                    "llm_latency_ms": round(llm_ms, 2),
                    "sandbox_exec_ms": round(sbx_ms, 2),
                    "total_latency_ms": round(tot_ms, 2),
                    "used_fallback": used_fb,
                    "stage1_fail_reason": fail_reason,
                    "reused_library": reused_lib,
                    "hit_max_tokens": bool(s1_tok >= eff_max_toks),
                }
            )

            if emit_progress and (qi % 10 == 0 or qi == len(problems)):
                step_rec: dict[str, Any] = {"step": qi, "t": round(time.monotonic(), 2)}
                if max_wall_s <= 0.0:
                    step_rec["of"] = len(problems)
                print("[progress] " + json.dumps(step_rec, separators=(",", ":")), flush=True)

            # Dynamic wall-clock cap for `B1-Think` per Step 3.6 (run 200, or first 50-100 if >45 min)
            if max_wall_s > 0.0 and qi in (50, 100) and qi < len(problems):
                elapsed = time.perf_counter() - t_suite0
                projected_full = elapsed * (len(problems) / qi)
                if qi == 50 and elapsed > (0.5 * max_wall_s):
                    print(f"[jetson_cap] mode={mode_id} stopping cleanly at N={qi} (elapsed={elapsed:.1f}s, projected={projected_full:.1f}s > {max_wall_s:.0f}s)", flush=True)
                    break
                if qi == 100 and projected_full > max_wall_s:
                    print(f"[jetson_cap] mode={mode_id} stopping cleanly at N={qi} (elapsed={elapsed:.1f}s, projected={projected_full:.1f}s > {max_wall_s:.0f}s)", flush=True)
                    break
    finally:
        tegra_stats = mon.stop()

    peak_rss = _peak_rss_mb()
    del llm
    gc.collect()

    n = max(len(records), 1)
    tot_lats = [float(r["total_latency_ms"]) for r in records]
    llm_lats = [float(r["llm_latency_ms"]) for r in records]
    sbx_lats = [float(r["sandbox_exec_ms"]) for r in records]
    gen_toks = [int(r["gen_tokens"]) for r in records]
    prompt_toks = [int(r["prompt_tokens"]) for r in records]

    acc = round(100.0 * sum(1 for r in records if r["correct"]) / n, 2)
    nofb_acc = round(100.0 * sum(1 for r in records if r["no_fallback_correct"]) / n, 2)
    valid_rate = round(100.0 * sum(1 for r in records if r["exec_valid"]) / n, 2)
    fb_rate = round(100.0 * sum(1 for r in records if r["used_fallback"]) / n, 2)
    fb_rescues = sum(1 for r in records if r["used_fallback"] and r["correct"])
    reuse_rate = round(100.0 * sum(1 for r in records if r["reused_library"]) / n, 2)
    trunc_rate = round(100.0 * sum(1 for r in records if r["hit_max_tokens"]) / n, 2)

    mean_tot_ms = round(statistics.mean(tot_lats), 2)
    mean_llm_ms = round(statistics.mean(llm_lats), 2)
    mean_sbx_ms = round(statistics.mean(sbx_lats), 2)

    decode_tok_s = round(sum(gen_toks) / max(sum(llm_lats) / 1000.0, 1e-6), 2)
    eff_tok_s = round(sum(gen_toks) / max(sum(tot_lats) / 1000.0, 1e-6), 2)

    energy = compute_energy_metrics(
        mean_active_power_w=tegra_stats["mean_power_w"],
        idle_power_w=idle_power_w,
        mean_latency_ms=mean_tot_ms,
    )
    peak_unified_mb = max(int(tegra_stats["peak_unified_ram_mb"]), uram_loaded_mb)
    model_unified_delta_mb = max(0, uram_loaded_mb - uram_before_mb)
    model_rss_delta_mb = round(max(0.0, rss_loaded_mb - rss_before_mb), 2)

    summary = {
        "mode_id": mode_id,
        "system": sys_label,
        "backend_precision": backend_label,
        "gguf_key": artifact_key,
        "n_gpu_layers": n_gpu_layers,
        "n_threads": n_threads,
        "enable_thinking": enable_thinking,
        "n_questions": len(records),
        "gguf_size_mb": gguf_size_mb,
        "rss_before_mb": rss_before_mb,
        "rss_loaded_mb": rss_loaded_mb,
        "model_rss_delta_mb": model_rss_delta_mb,
        "peak_rss_mb": peak_rss,
        "unified_ram_before_mb": uram_before_mb,
        "unified_ram_loaded_mb": uram_loaded_mb,
        "model_unified_delta_mb": model_unified_delta_mb,
        "peak_unified_ram_mb": peak_unified_mb,
        "total_unified_ram_mb": uram_total_mb,
        "accuracy": acc,
        "no_fallback_accuracy": nofb_acc,
        "exec_valid_rate": valid_rate,
        "fallback_rate": fb_rate,
        "fallback_rescues": fb_rescues,
        "reuse_rate": reuse_rate,
        "truncation_rate": trunc_rate,
        "avg_prompt_tokens": round(sum(prompt_toks) / n, 1),
        "avg_gen_tokens": round(sum(gen_toks) / n, 2),
        "total_latency_mean_ms": mean_tot_ms,
        "total_latency_median_ms": round(statistics.median(tot_lats), 2),
        "total_latency_p90_ms": _percentile(tot_lats, 0.90),
        "llm_latency_mean_ms": mean_llm_ms,
        "llm_latency_median_ms": round(statistics.median(llm_lats), 2),
        "llm_latency_p90_ms": _percentile(llm_lats, 0.90),
        "sandbox_exec_mean_ms": mean_sbx_ms,
        "sandbox_exec_median_ms": round(statistics.median(sbx_lats), 2),
        "sandbox_exec_p90_ms": _percentile(sbx_lats, 0.90),
        "decode_tok_per_s": decode_tok_s,
        "effective_tok_per_s": eff_tok_s,
        **energy,
        "integrated_total_energy_per_query_j": round(tegra_stats["integrated_energy_j"] / n, 4),
        "tegrastats": tegra_stats,
    }

    preds_dir = out_dir / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)
    pred_file = preds_dir / f"{mode_id}.jsonl"
    with pred_file.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sum_dir = out_dir / "mode_summaries"
    sum_dir.mkdir(parents=True, exist_ok=True)
    sum_file = sum_dir / f"{mode_id}.json"
    sum_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    bridge_upload_file(pred_file, f"predictions/{mode_id}.jsonl", bridge_url=bridge_url)
    bridge_upload_file(sum_file, f"mode_summaries/{mode_id}.json", bridge_url=bridge_url)

    print(
        f"[jetson_bench] mode={mode_id} acc={acc}% valid={valid_rate}% tok={summary['avg_gen_tokens']} "
        f"tot_ms={mean_tot_ms} (llm={mean_llm_ms}+sbx={mean_sbx_ms}) tok_s={decode_tok_s} "
        f"pwr_w={summary['mean_active_power_w']} E_tot_J={summary['total_energy_per_query_j']} "
        f"E_dyn_J={summary['dynamic_energy_per_query_j']} peak_ram_mb={peak_unified_mb}",
        flush=True,
    )
    return records, summary


SUITE_A_MODES: list[dict[str, Any]] = [
    {
        "id": "dev200_b1_cot_8shot_igpu_q4",
        "system_label": "B1: 8-shot CoT (Frozen)",
        "backend_label": "Tegra iGPU Q4_K_M",
        "gguf_key": "base_q4_k_m",
        "kind": "cot",
        "shots": 8,
        "n_gpu_layers": -1,
        "n_threads": 4,
        "max_tokens": 256,
        "enable_thinking": False,
    },
    {
        "id": "dev200_b2_pal_8shot_igpu_q4",
        "system_label": "B2: 8-shot PAL (Frozen)",
        "backend_label": "Tegra iGPU Q4_K_M",
        "gguf_key": "base_q4_k_m",
        "kind": "pal",
        "shots": 8,
        "n_gpu_layers": -1,
        "n_threads": 4,
        "max_tokens": 256,
        "enable_thinking": False,
    },
    {
        "id": "dev200_base_pal_0shot_igpu_q4",
        "system_label": "Base 0-shot PAL (Frozen)",
        "backend_label": "Tegra iGPU Q4_K_M",
        "gguf_key": "base_q4_k_m",
        "kind": "pal",
        "shots": 0,
        "n_gpu_layers": -1,
        "n_threads": 4,
        "max_tokens": 256,
        "enable_thinking": False,
    },
    {
        "id": "dev200_nolib_plan_pal_igpu_q4",
        "system_label": "No-Library Plan-PAL SFT + Fallback",
        "backend_label": "Tegra iGPU Q4_K_M",
        "gguf_key": "nolib_q4_k_m",
        "kind": "nolib_plan",
        "n_gpu_layers": -1,
        "n_threads": 4,
        "stage1_max_tokens": 192,
        "fallback_max_tokens": 224,
        "enable_thinking": False,
    },
    {
        "id": "dev200_alt_menu_igpu_q4",
        "system_label": "Full Plan-PAL (Static 15-fn + Fallback)",
        "backend_label": "Tegra iGPU Q4_K_M",
        "gguf_key": "alt_q4_k_m",
        "kind": "alt_plan",
        "n_gpu_layers": -1,
        "n_threads": 4,
        "stage1_max_tokens": 192,
        "fallback_max_tokens": 224,
        "enable_thinking": False,
    },
    {
        "id": "dev200_nolib_plan_pal_igpu_f16",
        "system_label": "No-Library Plan-PAL SFT + Fallback (F16)",
        "backend_label": "Tegra iGPU F16",
        "gguf_key": "nolib_f16",
        "kind": "nolib_plan",
        "n_gpu_layers": -1,
        "n_threads": 4,
        "stage1_max_tokens": 192,
        "fallback_max_tokens": 224,
        "enable_thinking": False,
    },
    {
        "id": "dev200_nolib_plan_pal_arm_cpu_q4",
        "system_label": "No-Library Plan-PAL SFT + Fallback (ARM CPU)",
        "backend_label": "ARM 4-Core Q4_K_M",
        "gguf_key": "nolib_q4_k_m",
        "kind": "nolib_plan",
        "n_gpu_layers": 0,
        "n_threads": 4,
        "stage1_max_tokens": 192,
        "fallback_max_tokens": 224,
        "enable_thinking": False,
    },
    {
        "id": "dev200_b1_think_igpu_q4",
        "system_label": "B1-Think (Long-CoT Energy Reference)",
        "backend_label": "Tegra iGPU Q4_K_M",
        "gguf_key": "base_q4_k_m",
        "kind": "thinking_cot",
        "n_gpu_layers": -1,
        "n_threads": 4,
        "max_tokens": 1536,
        "n_ctx": 2560,
        "enable_thinking": True,
        "max_wall_s": 2700.0,
    },
]

SUITE_B_MODES: list[dict[str, Any]] = [
    {
        "id": "test_b1_cot_8shot_igpu_q4",
        "system_label": "B1: 8-shot CoT (Frozen)",
        "backend_label": "Tegra iGPU Q4_K_M",
        "gguf_key": "base_q4_k_m",
        "kind": "cot",
        "shots": 8,
        "n_gpu_layers": -1,
        "n_threads": 4,
        "max_tokens": 256,
        "enable_thinking": False,
    },
    {
        "id": "test_base_pal_0shot_igpu_q4",
        "system_label": "Base 0-shot PAL (Frozen)",
        "backend_label": "Tegra iGPU Q4_K_M",
        "gguf_key": "base_q4_k_m",
        "kind": "pal",
        "shots": 0,
        "n_gpu_layers": -1,
        "n_threads": 4,
        "max_tokens": 256,
        "enable_thinking": False,
    },
    {
        "id": "test_nolib_plan_pal_igpu_q4",
        "system_label": "No-Library Plan-PAL SFT + Fallback",
        "backend_label": "Tegra iGPU Q4_K_M",
        "gguf_key": "nolib_q4_k_m",
        "kind": "nolib_plan",
        "n_gpu_layers": -1,
        "n_threads": 4,
        "stage1_max_tokens": 192,
        "fallback_max_tokens": 224,
        "enable_thinking": False,
    },
    {
        "id": "test_alt_menu_igpu_q4",
        "system_label": "Full Plan-PAL (Static 15-fn + Fallback)",
        "backend_label": "Tegra iGPU Q4_K_M",
        "gguf_key": "alt_q4_k_m",
        "kind": "alt_plan",
        "n_gpu_layers": -1,
        "n_threads": 4,
        "stage1_max_tokens": 192,
        "fallback_max_tokens": 224,
        "enable_thinking": False,
    },
]


def run_evaluate_jetson(cfg: dict[str, Any], logger: RunLogger) -> None:
    jetson_cfg = cfg.get("jetson", {})
    data_cfg = cfg.get("data", {})
    mode = str(jetson_cfg.get("mode", "probe_and_smoke"))
    bridge_url = str(jetson_cfg.get("bridge_url", DEFAULT_BRIDGE_URL))
    seed = int(cfg.get("seed", 42))
    model_name = str(cfg.get("model", {}).get("name", "Qwen/Qwen3-0.6B"))
    allow_test = bool(data_cfg.get("allow_test", False))

    cache_dir = Path.home() / ".cache" / "plan_pal" / "gguf"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = logger.output_dir

    # Load or record canonical 30s undisturbed idle baseline power BEFORE loading any models
    idle_file = cache_dir / "idle_baseline_30s.json"
    if idle_file.exists() and not bool(jetson_cfg.get("remeasure_idle", False)):
        idle_summary = json.loads(idle_file.read_text(encoding="utf-8"))
        print(f"[jetson_idle_cached] idle_power_w={idle_summary['mean_power_w']} rail={idle_summary['power_rail']}", flush=True)
    else:
        idle_summary = measure_idle_power_baseline(duration_s=float(jetson_cfg.get("idle_seconds", 30.0)), interval_ms=200)
        idle_file.write_text(json.dumps(idle_summary, indent=2) + "\n", encoding="utf-8")

    hw_spec = collect_jetson_hardware_spec(idle_summary=idle_summary, bridge_url=bridge_url)
    spec_path = out / "jetson_hardware_spec.json"
    spec_path.write_text(json.dumps(hw_spec, indent=2) + "\n", encoding="utf-8")
    bridge_upload_file(spec_path, "jetson_hardware_spec.json", bridge_url=bridge_url)
    print(f"[jetson_spec] {json.dumps(hw_spec)}", flush=True)

    if not hw_spec["llama_cpp_build"].get("gpu_offload_supported", False):
        raise RuntimeError(f"llama-cpp-python GPU/CUDA offload is NOT enabled: {hw_spec['llama_cpp_build']}")

    active_fns: list[Any] = []
    lib_module_src = ""

    tokenizer = _load_tokenizer(cache_dir=cache_dir, model_name=model_name, bridge_url=bridge_url)
    idle_w = float(idle_summary["mean_power_w"])

    if mode == "probe_and_smoke":
        if allow_test:
            raise PermissionError("probe_and_smoke must run with allow_test=false")
        tracker = tracker_api.progress(total=5, unit="questions", phase="smoke_igpu")
        dev_probs, dev_sha = _load_or_fetch_problems("dev_200", cache_dir=cache_dir, bridge_url=bridge_url)
        smoke_probs = dev_probs[:5]
        smoke_spec = {
            "id": "smoke_base_pal_0shot_igpu_q4",
            "system_label": "Smoke Base 0-shot PAL",
            "backend_label": "Tegra iGPU Q4_K_M",
            "gguf_key": "base_q4_k_m",
            "kind": "pal",
            "shots": 0,
            "n_gpu_layers": -1,
            "n_threads": 4,
            "max_tokens": 192,
            "warmup_queries": 2,
            "enable_thinking": False,
        }
        _, smoke_sum = evaluate_single_jetson_spec(
            spec=smoke_spec,
            problems=smoke_probs,
            tokenizer=tokenizer,
            cache_dir=cache_dir,
            out_dir=out,
            idle_power_w=idle_w,
            active_fns=active_fns,
            lib_module_src=lib_module_src,
            bridge_url=bridge_url,
            seed=seed,
            tracker=None,
        )
        tracker.row(
            "benchmarks",
            split="smoke_igpu_q4",
            accuracy=smoke_sum["accuracy"],
            reuse_rate=0.0,
            reused_acc=0.0,
            avg_gen_tokens=smoke_sum["avg_gen_tokens"],
            latency_ms=smoke_sum["total_latency_mean_ms"],
            exec_valid_rate=smoke_sum["exec_valid_rate"],
        )
        tracker.step(
            5,
            accuracy=smoke_sum["accuracy"],
            avg_gen_tokens=smoke_sum["avg_gen_tokens"],
            latency_ms=smoke_sum["total_latency_mean_ms"],
            exec_valid_rate=smoke_sum["exec_valid_rate"],
        )
        logger.log_result(
            {
                "accuracy": smoke_sum["accuracy"],
                "latency_ms": smoke_sum["total_latency_mean_ms"],
                "llm_latency_ms": smoke_sum["llm_latency_mean_ms"],
                "sandbox_exec_ms": smoke_sum["sandbox_exec_mean_ms"],
                "decode_tok_per_s": smoke_sum["decode_tok_per_s"],
                "idle_power_w": idle_w,
                "mean_active_power_w": smoke_sum["mean_active_power_w"],
                "total_energy_per_query_j": smoke_sum["total_energy_per_query_j"],
                "dynamic_energy_per_query_j": smoke_sum["dynamic_energy_per_query_j"],
                "peak_unified_ram_mb": smoke_sum["peak_unified_ram_mb"],
                "dev_sha256": dev_sha,
            },
            phase="phase6_jetson_probe",
        )
        return

    if mode == "suite_a_dev200":
        if allow_test:
            raise PermissionError("suite_a_dev200 must run with allow_test=false")
        probs, split_sha = _load_or_fetch_problems("dev_200", cache_dir=cache_dir, bridge_url=bridge_url)
        selected_ids = jetson_cfg.get("only_modes")
        specs = [m for m in SUITE_A_MODES if (not selected_ids or m["id"] in selected_ids)]
        tracker = tracker_api.progress(total=1, unit="steps", phase="setup_suite_a")
        tracker.step(1)
        tracker.flush()

        all_recs: dict[str, list[dict[str, Any]]] = {}
        all_sums: dict[str, dict[str, Any]] = {}
        for sp in specs:
            recs, m_sum = _run_isolated_mode_subprocess(
                spec=sp,
                split_kind="dev_200",
                cache_dir=cache_dir,
                out_dir=out,
                idle_power_w=idle_w,
                bridge_url=bridge_url,
                seed=seed,
            )
            all_recs[sp["id"]] = recs
            all_sums[sp["id"]] = m_sum
            tracker.row(
                "benchmarks",
                split=sp["id"].replace("dev200_", ""),
                accuracy=m_sum["accuracy"],
                reuse_rate=m_sum["reuse_rate"],
                reused_acc=0.0,
                avg_gen_tokens=m_sum["avg_gen_tokens"],
                latency_ms=m_sum["total_latency_mean_ms"],
                exec_valid_rate=m_sum["exec_valid_rate"],
            )
            print(
                "[progress] "
                + json.dumps(
                    {
                        "m": {
                            "accuracy": m_sum["accuracy"],
                            "avg_gen_tokens": m_sum["avg_gen_tokens"],
                            "latency_ms": m_sum["total_latency_mean_ms"],
                            "exec_valid_rate": m_sum["exec_valid_rate"],
                            "decode_tok_per_s": m_sum["decode_tok_per_s"],
                            "mean_active_power_w": m_sum["mean_active_power_w"],
                            "total_energy_per_query_j": m_sum["total_energy_per_query_j"],
                            "dynamic_energy_per_query_j": m_sum["dynamic_energy_per_query_j"],
                        }
                    },
                    separators=(",", ":"),
                ),
                flush=True,
            )

        comparisons = []
        if "dev200_nolib_plan_pal_igpu_q4" in all_recs and "dev200_b1_cot_8shot_igpu_q4" in all_recs:
            comparisons.append(
                compute_paired_comparison(
                    "No-Library Plan-PAL (iGPU Q4_K_M)",
                    all_recs["dev200_nolib_plan_pal_igpu_q4"],
                    "B1 8-shot CoT (iGPU Q4_K_M)",
                    all_recs["dev200_b1_cot_8shot_igpu_q4"],
                )
            )
        if "dev200_nolib_plan_pal_igpu_q4" in all_recs and "dev200_nolib_plan_pal_igpu_f16" in all_recs:
            comparisons.append(
                compute_paired_comparison(
                    "No-Library Plan-PAL (iGPU Q4_K_M)",
                    all_recs["dev200_nolib_plan_pal_igpu_q4"],
                    "No-Library Plan-PAL (iGPU F16)",
                    all_recs["dev200_nolib_plan_pal_igpu_f16"],
                )
            )

        suite_out = {
            "suite": "suite_a_dev200",
            "split": "gsm_symbolic_dev_200",
            "n_questions": len(probs),
            "split_sha256": split_sha,
            "idle_power_w": idle_w,
            "modes": all_sums,
            "paired_stat_tests": comparisons,
        }
        suite_path = out / "suite_a_dev200_summary.json"
        suite_path.write_text(json.dumps(suite_out, indent=2) + "\n", encoding="utf-8")
        bridge_upload_file(suite_path, "suite_a_dev200_summary.json", bridge_url=bridge_url)

        anchor = all_sums.get("dev200_nolib_plan_pal_igpu_q4") or next(iter(all_sums.values()))
        logger.log_result(
            {
                "accuracy": anchor["accuracy"],
                "latency_ms": anchor["total_latency_mean_ms"],
                "avg_gen_tokens": anchor["avg_gen_tokens"],
                "exec_valid_rate": anchor["exec_valid_rate"],
                "decode_tok_per_s": anchor["decode_tok_per_s"],
                "mean_active_power_w": anchor["mean_active_power_w"],
                "total_energy_per_query_j": anchor["total_energy_per_query_j"],
                "dynamic_energy_per_query_j": anchor["dynamic_energy_per_query_j"],
            },
            phase="phase6_suite_a_dev200",
        )
        return

    if mode == "suite_b_gsm8k_test":
        if not allow_test:
            raise PermissionError("suite_b_gsm8k_test requires allow_test=true")
        probs, split_sha = _load_or_fetch_problems("gsm8k_test", cache_dir=cache_dir, bridge_url=bridge_url)
        selected_ids = jetson_cfg.get("only_modes")
        specs = [m for m in SUITE_B_MODES if (not selected_ids or m["id"] in selected_ids)]
        tracker = tracker_api.progress(total=1, unit="steps", phase="setup_suite_b")
        tracker.step(1)
        tracker.flush()

        all_recs = {}
        all_sums = {}
        for sp in specs:
            recs, m_sum = _run_isolated_mode_subprocess(
                spec=sp,
                split_kind="gsm8k_test",
                cache_dir=cache_dir,
                out_dir=out,
                idle_power_w=idle_w,
                bridge_url=bridge_url,
                seed=seed,
            )
            all_recs[sp["id"]] = recs
            all_sums[sp["id"]] = m_sum
            tracker.row(
                "benchmarks",
                split=sp["id"].replace("test_", ""),
                accuracy=m_sum["accuracy"],
                reuse_rate=m_sum["reuse_rate"],
                reused_acc=0.0,
                avg_gen_tokens=m_sum["avg_gen_tokens"],
                latency_ms=m_sum["total_latency_mean_ms"],
                exec_valid_rate=m_sum["exec_valid_rate"],
            )
            print(
                "[progress] "
                + json.dumps(
                    {
                        "m": {
                            "accuracy": m_sum["accuracy"],
                            "avg_gen_tokens": m_sum["avg_gen_tokens"],
                            "latency_ms": m_sum["total_latency_mean_ms"],
                            "exec_valid_rate": m_sum["exec_valid_rate"],
                            "decode_tok_per_s": m_sum["decode_tok_per_s"],
                            "mean_active_power_w": m_sum["mean_active_power_w"],
                            "total_energy_per_query_j": m_sum["total_energy_per_query_j"],
                            "dynamic_energy_per_query_j": m_sum["dynamic_energy_per_query_j"],
                        }
                    },
                    separators=(",", ":"),
                ),
                flush=True,
            )

        stat_pairs = [
            ("test_nolib_plan_pal_igpu_q4", "No-Library Plan-PAL SFT", "test_b1_cot_8shot_igpu_q4", "B1: 8-shot CoT"),
            ("test_nolib_plan_pal_igpu_q4", "No-Library Plan-PAL SFT", "test_base_pal_0shot_igpu_q4", "Base 0-shot PAL"),
            ("test_alt_menu_igpu_q4", "Full Plan-PAL", "test_b1_cot_8shot_igpu_q4", "B1: 8-shot CoT"),
            ("test_alt_menu_igpu_q4", "Full Plan-PAL", "test_base_pal_0shot_igpu_q4", "Base 0-shot PAL"),
            ("test_alt_menu_igpu_q4", "Full Plan-PAL", "test_nolib_plan_pal_igpu_q4", "No-Library Plan-PAL SFT"),
            ("test_base_pal_0shot_igpu_q4", "Base 0-shot PAL", "test_b1_cot_8shot_igpu_q4", "B1: 8-shot CoT"),
        ]
        comparisons = []
        for id_a, lbl_a, id_b, lbl_b in stat_pairs:
            if id_a in all_recs and id_b in all_recs:
                comparisons.append(compute_paired_comparison(lbl_a, all_recs[id_a], lbl_b, all_recs[id_b]))

        suite_out = {
            "suite": "suite_b_gsm8k_test",
            "split": "gsm8k_test",
            "n_questions": len(probs),
            "split_sha256": split_sha,
            "idle_power_w": idle_w,
            "modes": all_sums,
            "paired_stat_tests": comparisons,
        }
        suite_path = out / "suite_b_gsm8k_test_summary.json"
        suite_path.write_text(json.dumps(suite_out, indent=2) + "\n", encoding="utf-8")
        bridge_upload_file(suite_path, "suite_b_gsm8k_test_summary.json", bridge_url=bridge_url)

        anchor = all_sums.get("test_nolib_plan_pal_igpu_q4") or next(iter(all_sums.values()))
        logger.log_result(
            {
                "accuracy": anchor["accuracy"],
                "latency_ms": anchor["total_latency_mean_ms"],
                "avg_gen_tokens": anchor["avg_gen_tokens"],
                "exec_valid_rate": anchor["exec_valid_rate"],
                "decode_tok_per_s": anchor["decode_tok_per_s"],
                "mean_active_power_w": anchor["mean_active_power_w"],
                "total_energy_per_query_j": anchor["total_energy_per_query_j"],
                "dynamic_energy_per_query_j": anchor["dynamic_energy_per_query_j"],
            },
            phase="phase6_suite_b_gsm8k_test",
        )
        return

    raise ValueError(f"Unknown jetson.mode: {mode!r}")


def _run_isolated_mode_subprocess(
    spec: dict[str, Any],
    split_kind: str,
    cache_dir: Path,
    out_dir: Path,
    idle_power_w: float,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute one benchmark mode in a fresh Python OS process so `VmHWM` (`peak_rss_mb`),
    `model_rss_delta_mb`, and Tegra CUDA unified memory start completely uncontaminated."""
    time.sleep(2.5)
    job_dir = out_dir / "_subproc_specs"
    job_dir.mkdir(parents=True, exist_ok=True)
    job_file = job_dir / f"{spec['id']}.job.json"
    payload = {
        "spec": spec,
        "split_kind": split_kind,
        "cache_dir": str(cache_dir),
        "out_dir": str(out_dir),
        "idle_power_w": idle_power_w,
        "bridge_url": bridge_url,
        "seed": seed,
    }
    job_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "plan_pal.evaluate_jetson", "--mode-job", str(job_file)])
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated Jetson benchmark subprocess for {spec['id']} failed with rc={proc.returncode}")
    pred_file = out_dir / "predictions" / f"{spec['id']}.jsonl"
    sum_file = out_dir / "mode_summaries" / f"{spec['id']}.json"
    recs = [json.loads(ln) for ln in pred_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    m_sum = json.loads(sum_file.read_text(encoding="utf-8"))
    return recs, m_sum


def _worker_mode_job(job_path: Path) -> None:
    job = json.loads(job_path.read_text(encoding="utf-8"))
    spec = job["spec"]
    cache_dir = Path(job["cache_dir"])
    out_dir = Path(job["out_dir"])
    bridge_url = str(job["bridge_url"])
    seed = int(job["seed"])
    idle_power_w = float(job["idle_power_w"])

    probs, _ = _load_or_fetch_problems(job["split_kind"], cache_dir=cache_dir, bridge_url=bridge_url)
    evaluate_single_jetson_spec(
        spec=spec,
        problems=probs,
        tokenizer=None,
        cache_dir=cache_dir,
        out_dir=out_dir,
        idle_power_w=idle_power_w,
        active_fns=[],
        lib_module_src="",
        bridge_url=bridge_url,
        seed=seed,
        tracker=True,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode-job", type=str, required=True)
    args = ap.parse_args()
    _worker_mode_job(Path(args.mode_job))

