"""Cross-platform process, container cgroup, and host RAM helpers (zero third-party dependencies)."""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Any, Optional

try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]


def _read_int_file(path: str) -> Optional[int]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
        if not raw or raw == "max":
            return None
        val = int(raw)
        # Ignore cgroup v1 sentinel "unlimited" (~2^63)
        if val >= (1 << 60):
            return None
        return val
    except (OSError, ValueError):
        return None


def _windows_process_memory() -> tuple[int, int]:
    """Return (working_set_bytes, peak_working_set_bytes) on Windows via psapi."""
    try:
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    except Exception:
        pass
    return 0, 0


def get_process_memory_bytes() -> int:
    """Return current resident set size (RSS / working set) in bytes."""
    if sys.platform == "win32":
        rss, _ = _windows_process_memory()
        return rss

    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            parts = f.read().split()
        if len(parts) >= 2:
            return int(parts[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        pass

    return get_peak_memory_bytes()


def get_peak_memory_bytes() -> int:
    """Return process peak RSS in bytes (best-effort across Linux, macOS, and Windows)."""
    if sys.platform == "win32":
        _, peak = _windows_process_memory()
        return peak

    if resource is not None:
        try:
            ru_max = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            # macOS returns bytes; Linux returns KiB.
            return ru_max if sys.platform == "darwin" else ru_max * 1024
        except Exception:
            pass
    return 0


def get_cgroup_memory_info() -> dict[str, Optional[int]]:
    """Return Linux container cgroup memory usage/limits if available."""
    if sys.platform == "win32":
        return {"current_bytes": None, "peak_bytes": None, "limit_bytes": None}

    # cgroup v2 first, then cgroup v1 fallback
    cur = _read_int_file("/sys/fs/cgroup/memory.current")
    peak = _read_int_file("/sys/fs/cgroup/memory.peak")
    limit = _read_int_file("/sys/fs/cgroup/memory.max")
    if cur is None:
        cur = _read_int_file("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if peak is None:
        peak = _read_int_file("/sys/fs/cgroup/memory/memory.max_usage_in_bytes")
    if limit is None:
        limit = _read_int_file("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    return {"current_bytes": cur, "peak_bytes": peak, "limit_bytes": limit}


def get_host_memory_info() -> dict[str, Optional[int]]:
    """Return host physical total & available RAM in bytes."""
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return {"total_bytes": int(stat.ullTotalPhys), "available_bytes": int(stat.ullAvailPhys)}
        except Exception:
            return {"total_bytes": None, "available_bytes": None}

    total_kb = None
    avail_kb = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb is not None and avail_kb is not None:
                    break
    except (OSError, ValueError, IndexError):
        pass
    return {
        "total_bytes": total_kb * 1024 if total_kb is not None else None,
        "available_bytes": avail_kb * 1024 if avail_kb is not None else None,
    }


def _to_mb(val: Optional[int]) -> Optional[float]:
    if val is None or val <= 0:
        return None
    return round(val / (1024 * 1024), 2)


def runtime_memory_snapshot() -> dict[str, Any]:
    """Return compact MB snapshot of current process, container cgroup, and host memory."""
    rss = get_process_memory_bytes()
    peak_rss = get_peak_memory_bytes()
    cgroup = get_cgroup_memory_info()
    host = get_host_memory_info()
    return {
        "process_rss_mb": _to_mb(rss) or 0.0,
        "process_peak_rss_mb": _to_mb(peak_rss) or 0.0,
        "cgroup_current_mb": _to_mb(cgroup["current_bytes"]),
        "cgroup_peak_mb": _to_mb(cgroup["peak_bytes"]),
        "cgroup_limit_mb": _to_mb(cgroup["limit_bytes"]),
        "host_total_mb": _to_mb(host["total_bytes"]),
        "host_available_mb": _to_mb(host["available_bytes"]),
    }
