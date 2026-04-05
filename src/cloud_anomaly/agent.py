from __future__ import annotations

import csv
import ctypes
import json
import os
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib import error, request


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _cpu_percent() -> float:
    if os.name == "nt":
        output = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average",
            ],
            text=True,
        )
        return _safe_float(output.strip(), 0.0)

    if hasattr(os, "getloadavg"):
        return min(100.0, (os.getloadavg()[0] / max(os.cpu_count() or 1, 1)) * 100.0)
    return 0.0


def _memory_percent() -> float:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("avail_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("avail_virtual", ctypes.c_ulonglong),
                ("avail_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return float(status.memory_load)

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        totals: dict[str, float] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", maxsplit=1)
            totals[key] = _safe_float(value.strip().split()[0], 0.0)
        total = totals.get("MemTotal", 0.0)
        available = totals.get("MemAvailable", totals.get("MemFree", 0.0))
        if total:
            return (1 - (available / total)) * 100.0
    return 0.0


def _network_bytes() -> tuple[float, float]:
    if os.name == "nt":
        output = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "$stats = Get-NetAdapterStatistics | Where-Object { $_.ReceivedBytes -ne $null }; "
                "$rx = ($stats | Measure-Object -Property ReceivedBytes -Sum).Sum; "
                "$tx = ($stats | Measure-Object -Property SentBytes -Sum).Sum; "
                "[pscustomobject]@{rx=$rx;tx=$tx} | ConvertTo-Json -Compress",
            ],
            text=True,
        )
        payload = json.loads(output)
        return _safe_float(payload.get("rx")), _safe_float(payload.get("tx"))

    netdev = Path("/proc/net/dev")
    if netdev.exists():
        rx_total = 0.0
        tx_total = 0.0
        for line in netdev.read_text(encoding="utf-8").splitlines()[2:]:
            interface, counters = line.split(":", maxsplit=1)
            if interface.strip() == "lo":
                continue
            values = counters.split()
            rx_total += _safe_float(values[0])
            tx_total += _safe_float(values[8])
        return rx_total, tx_total
    return 0.0, 0.0


def _probe_service(probe_url: str | None, timeout: int = 5) -> tuple[float, float]:
    if not probe_url:
        return 0.0, 0.0

    started = perf_counter()
    try:
        with request.urlopen(probe_url, timeout=timeout) as response:
            response.read(64)
        latency_ms = (perf_counter() - started) * 1000.0
        return latency_ms, 0.0
    except (error.URLError, TimeoutError, OSError):
        return timeout * 1000.0, 1.0


@dataclass(slots=True)
class MonitoringAgent:
    output_path: Path
    instance_id: str = socket.gethostname()
    region: str = "unknown-region"
    probe_url: str | None = None

    def collect_once(self) -> dict[str, float | str]:
        disk_usage = shutil.disk_usage(Path.cwd())
        disk_percent = (disk_usage.used / disk_usage.total) * 100.0 if disk_usage.total else 0.0
        network_in, network_out = _network_bytes()
        latency_ms, error_rate = _probe_service(self.probe_url)
        cpu = _cpu_percent()
        memory = _memory_percent()
        resource_stress = min(
            100.0,
            0.34 * cpu + 0.28 * memory + 0.18 * disk_percent + 0.18 * min(latency_ms, 300) / 3.0 + 16 * error_rate,
        )
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "instance_id": self.instance_id,
            "region": self.region,
            "cpu_utilization": round(cpu, 3),
            "memory_utilization": round(memory, 3),
            "disk_utilization": round(disk_percent, 3),
            "network_in": round(network_in, 3),
            "network_out": round(network_out, 3),
            "error_rate": round(error_rate, 3),
            "latency_ms": round(latency_ms, 3),
            "resource_stress": round(resource_stress, 3),
            "is_anomaly": 0,
            "impending_failure": 0,
            "failure_event": 0,
        }

    def write_record(self, record: dict[str, float | str]) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = self.output_path.exists()
        with self.output_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(record.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)

    def run(self, interval_seconds: int = 60, iterations: int = 1) -> None:
        for iteration in range(iterations):
            self.write_record(self.collect_once())
            if iteration < iterations - 1:
                time.sleep(interval_seconds)
