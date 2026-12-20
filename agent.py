#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import logging
import math 
import os
import re
import signal
import socket
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import psutil
import pynvml
from nvitop import Device, GpuProcess

from opentelemetry.metrics import Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    ConsoleMetricExporter,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource

__version__ = "2.0.0"


# ==========================================================
# Config (全部可由环境变量覆盖)
# ==========================================================

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


METRICS_EXPORTER = os.getenv("OTEL_METRICS_EXPORTER", "otlp").lower()  # otlp|console
OTLP_PROTOCOL = os.getenv(
    "OTEL_EXPORTER_OTLP_PROTOCOL",
    "grpc",
).lower()  # grpc|http/protobuf
_DEFAULT_ENDPOINT = (
    "http://localhost:4318" if OTLP_PROTOCOL.startswith("http") else "localhost:4317"
)
OTLP_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", _DEFAULT_ENDPOINT)
EXPORT_INTERVAL_MS = _env_int("OTEL_EXPORT_INTERVAL_MS", 5000)
SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "gpu-agent")

SCRAPE_INTERVAL_SEC = _env_float("GPU_POLL_INTERVAL_SEC", 2)
LLM_POLL_INTERVAL_SEC = _env_float("LLM_POLL_INTERVAL_SEC", 5)
HOST_POLL_INTERVAL_SEC = _env_float("HOST_POLL_INTERVAL_SEC", 5)

ENABLE_PROCESS_METRICS = _env_bool("GPU_ENABLE_PROCESS_METRICS", True)
PROC_TOP_N = _env_int("GPU_PROC_TOP_N", 50)  # 每块 GPU 最多上报多少个进程序列
ENABLE_HOST_METRICS = _env_bool("HOST_METRICS", True)

# 推理服务探测:
#   不设置            -> 自动探测 localhost 上的 ollama/vllm/tgi 默认端口
#   LLM_TARGETS=""    -> 关闭
#   LLM_TARGETS="ollama=http://127.0.0.1:11434,vllm=http://10.0.0.5:8000,
#   sglang=http://x:30000"
LLM_HTTP_TIMEOUT = _env_float("LLM_HTTP_TIMEOUT_SEC", 2.0)

# 告警阈值
TEMP_WARN_C = _env_float("GPU_TEMP_WARN_C", 85)
MEM_WARN_PERCENT = _env_float("GPU_MEM_WARN_PERCENT", 95)
ALERT_COOLDOWN_SEC = _env_float("GPU_ALERT_COOLDOWN_SEC", 300)

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
HOSTNAME = socket.gethostname()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s [%(threadName)s] %(message)s",
)
log = logging.getLogger("gpu-agent")

stop_event = threading.Event()


# ==========================================================
# Metric registry (名称 -> 定义)
#   带 legacy 标记的是 v1 就有的指标，名称/单位保持不变
# ==========================================================

@dataclass(frozen=True)
class MetricDef:
    name: str
    description: str
    unit: str = ""
    kind: str = "gauge"  # gauge | counter (累计值)


METRICS: List[MetricDef] = [
    # ---- GPU: legacy ----
    MetricDef("gpu.utilization.percent", "GPU utilization percentage"),
    MetricDef("gpu.memory.used.mb", "GPU memory used MB"),
    MetricDef("gpu.memory.total.mb", "GPU memory total MB"),
    MetricDef("gpu.temperature.celsius", "GPU temperature"),
    MetricDef("gpu.power.watts", "GPU power draw"),
    MetricDef("gpu.process.count", "GPU attached process count"),
    MetricDef("process.gpu.memory.mb", "Per-process GPU memory usage MB"),
    # ---- GPU: new ----
    MetricDef("gpu.memory.free.mb", "GPU memory free MB"),
    MetricDef("gpu.memory.utilization.percent", "GPU memory used / total percent"),
    MetricDef(
        "gpu.memory.controller.utilization.percent",
        "GPU memory controller (bandwidth) utilization",
    ),
    MetricDef("gpu.fan.speed.percent", "GPU fan speed percent"),
    MetricDef(
        "gpu.temperature.slowdown.celsius",
        "Temperature at which the GPU starts to slow down",
        "Cel",
    ),
    MetricDef("gpu.power.limit.watts", "Enforced power limit", "W"),
    MetricDef(
        "gpu.energy.joules",
        "Total energy consumed since driver load",
        "J",
        "counter",
    ),
    MetricDef("gpu.clock.sm.mhz", "Current SM clock", "MHz"),
    MetricDef("gpu.clock.memory.mhz", "Current memory clock", "MHz"),
    MetricDef("gpu.clock.sm.max.mhz", "Maximum SM clock", "MHz"),
    MetricDef("gpu.clock.memory.max.mhz", "Maximum memory clock", "MHz"),
    MetricDef("gpu.encoder.utilization.percent", "Video encoder utilization"),
    MetricDef("gpu.decoder.utilization.percent", "Video decoder utilization"),
    MetricDef("gpu.pcie.tx.bytes_per_second", "PCIe transmit throughput", "By/s"),
    MetricDef("gpu.pcie.rx.bytes_per_second", "PCIe receive throughput", "By/s"),
    MetricDef("gpu.pcie.link.generation", "Current PCIe link generation"),
    MetricDef("gpu.pcie.link.width", "Current PCIe link width"),
    MetricDef("gpu.performance.state", "Performance state P0(max)..P15(min)"),
    MetricDef("gpu.throttle.reasons.bitmask", "Active clock throttle reasons bitmask"),
    MetricDef("gpu.throttle.active", "1 if the given throttle reason is active"),
    MetricDef("gpu.ecc.errors", "ECC error count (attrs: type, scope)"),
    MetricDef("gpu.alert.active", "1 if the given alert condition is active"),
    # ---- Process / service ----
    MetricDef("process.gpu.sm.utilization.percent", "Per-process GPU SM utilization"),
    MetricDef("process.host.cpu.percent", "Per-process host CPU percent"),
    MetricDef("process.host.memory.rss.mb", "Per-process host RSS MB"),
    MetricDef(
        "gpu.service.memory.used.mb",
        "GPU memory aggregated by (gpu, service, model)",
    ),
    # ---- LLM serving ----
    MetricDef("llm.target.up", "1 if the inference server endpoint is reachable"),
    MetricDef("llm.model.vram.mb", "VRAM used by a loaded model (Ollama)"),
    MetricDef("llm.model.size.mb", "Model size (Ollama)"),
    MetricDef("llm.requests.running", "Requests currently being processed"),
    MetricDef("llm.requests.waiting", "Requests waiting in queue"),
    MetricDef("llm.kv_cache.usage.ratio", "KV cache usage 0..1"),
    MetricDef("llm.tokens.prompt", "Prompt tokens processed", "{token}", "counter"),
    MetricDef("llm.tokens.generated", "Tokens generated", "{token}", "counter"),
    MetricDef("llm.requests.total", "Total requests", "{request}", "counter"),
    # ---- Host ----
    MetricDef("host.cpu.utilization.percent", "Host CPU utilization"),
    MetricDef("host.memory.used.mb", "Host memory used MB"),
    MetricDef("host.memory.utilization.percent", "Host memory utilization"),
    MetricDef("host.load.average.1m", "Host 1-minute load average"),
    # ---- Agent self ----
    MetricDef(
        "agent.last_success.timestamp",
        "Unix time of the last successful collection",
        "s",
    ),
]
METRIC_NAMES = {m.name for m in METRICS}

Attrs = Dict[str, str]
Series = Dict[str, List[Tuple[float, Attrs]]]


class SeriesBuilder:
    """一次采集周期的结果容器：metric name -> [(value, attrs)]"""

    def __init__(self) -> None:
        self.data: Series = defaultdict(list)

    def add(self, name: str, value: Optional[float], attrs: Attrs) -> None:
        if value is None:
            return
        if name not in METRIC_NAMES:  # 防止拼写错误
            raise KeyError(f"unregistered metric: {name}")
        self.data[name].append((float(value), attrs))


class Store:
    """线程安全的缓存。回调只读缓存，不做任何 I/O。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sources: Dict[str, Series] = {}

    def update(self, source: str, series: Series) -> None:
        with self._lock:
            self._sources[source] = dict(series)

    def observe(self, name: str) -> List[Observation]:
        with self._lock:
            sources = list(self._sources.values())
        out: List[Observation] = []
        for s in sources:
            for value, attrs in s.get(name, ()):
                out.append(Observation(value, attrs))
        return out


store = Store()


# ==========================================================
# Helpers
# ==========================================================

def num(v: Any) -> Optional[float]:
    """把 NVML / nvitop 返回值规整成 float；N/A、NaN、字符串一律视为 None。"""
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    return None


def nvml(fn: Callable, *args: Any) -> Any:
    """调用 NVML；不支持/失败返回 None。"""
    try:
        return fn(*args)
    except Exception:
        return None


def txt(v: Any) -> str:
    if v is None:
        return "unknown"
    return v.decode(errors="replace") if isinstance(v, bytes) else str(v)


MB = 1024 * 1024

# (service, 关键字)；按顺序匹配
SERVICE_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("ollama", ("ollama",)),
    ("vllm", ("vllm",)),
    ("sglang", ("sglang",)),
    ("tgi", ("text-generation-launcher", "text-generation-server")),
    ("triton", ("tritonserver",)),
    ("llama.cpp", ("llama-server", "llama.cpp", "llama_cpp", "llama-cli")),
    ("lmdeploy", ("lmdeploy",)),
    ("comfyui", ("comfyui",)),
    ("jupyter", ("jupyter", "ipykernel")),
    ("training", ("torchrun", "deepspeed", "accelerate launch", "torch.distributed")),
    ("xorg", ("xorg", "gnome-shell", "xwayland")),
]


def detect_service(cmdline: str) -> str:
    c = cmdline.lower()
    for service, needles in SERVICE_RULES:
        if any(n in c for n in needles):
            return service
    if "python" in c and "openai" in c:
        return "openai-compatible"
    return "unknown"


_MODEL_RE = re.compile(
    r"(?:--model(?:[-_](?:id|path|name))?|--served-model-name|--hf-repo)[=\s]+([^\s]+)",
)
_MODEL_RE_SHORT = re.compile(r"(?:^|\s)-m\s+([^\s]+)")
_OLLAMA_RUN_RE = re.compile(r"ollama\s+run\s+([^\s]+)")


def detect_model(cmdline: str, service: str = "unknown") -> str:
    """
    尽力从启动参数解析模型名。
    注意: `python -m vllm...` 里的 -m 是模块名，只对 llama.cpp 这类才把 -m 当模型。
    """
    m = _OLLAMA_RUN_RE.search(cmdline) or _MODEL_RE.search(cmdline)
    if not m and service in ("llama.cpp",):
        m = _MODEL_RE_SHORT.search(cmdline)
    if not m:
        return "unknown"
    model = m.group(1).strip("\"'")
    if model.startswith(("/", "./", "../")):  # 本地路径只保留文件名
        model = os.path.basename(model.rstrip("/")) or model
    return model


_CID_RE = re.compile(r"[0-9a-f]{64}")


def detect_container(pid: int) -> str:
    """从 /proc/<pid>/cgroup 取容器 ID 前 12 位；不在容器里返回 none。"""
    try:
        with open(f"/proc/{pid}/cgroup", "r") as f:
            m = _CID_RE.search(f.read())
        return m.group(0)[:12] if m else "none"
    except Exception:
        return "none"


# ==========================================================
# 进程信息缓存
# ==========================================================

class ProcInfoCache:
    """缓存 psutil.Process，cmdline/用户名/服务识别只在进程首次出现时解析。"""

    def __init__(self) -> None:
        self._procs: Dict[int, psutil.Process] = {}
        self._static: Dict[int, Dict[str, str]] = {}
        self._seen: set = set()

    def lookup(self, pid: int) -> Dict[str, Any]:
        self._seen.add(pid)
        proc = self._procs.get(pid)
        try:
            if proc is None or not proc.is_running():
                proc = psutil.Process(pid)
                self._procs[pid] = proc
                self._static.pop(pid, None)
        except Exception:
            proc = None

        if pid not in self._static:
            cmd, user = "", "unknown"
            if proc is not None:
                try:
                    cmd = " ".join(proc.cmdline())
                except Exception:
                    pass
                try:
                    user = proc.username()
                except Exception:
                    pass
            service = detect_service(cmd)
            self._static[pid] = {
                "user": user,
                "service": service,
                "model": detect_model(cmd, service),
                "container": detect_container(pid),
            }

        info: Dict[str, Any] = dict(self._static[pid])
        info["cpu"], info["rss_mb"] = None, None
        if proc is not None:
            try:
                info["cpu"] = proc.cpu_percent(None)  # 与上次调用的间隔内的 CPU%
                info["rss_mb"] = proc.memory_info().rss / MB
            except Exception:
                pass
        return info

    def end_cycle(self) -> None:
        for pid in list(self._procs):
            if pid not in self._seen:
                self._procs.pop(pid, None)
                self._static.pop(pid, None)
        self._seen.clear()


# ==========================================================
# 告警
# ==========================================================

class AlertTracker:
    def __init__(self) -> None:
        self._last: Dict[Tuple[str, str], float] = {}

    def evaluate(
        self,
        sb: SeriesBuilder,
        attrs: Attrs,
        name: str,
        active: bool,
        msg: str,
    ) -> None:
        sb.add("gpu.alert.active", 1.0 if active else 0.0, {**attrs, "alert": name})
        key = (attrs["gpu"], name)
        if active:
            now = time.monotonic()
            if now - self._last.get(key, -1e18) >= ALERT_COOLDOWN_SEC:
                log.warning("ALERT %s gpu=%s %s", name, attrs["gpu"], msg)
                self._last[key] = now
        else:
            self._last.pop(key, None)


# ==========================================================
# GPU Collector
# ==========================================================

THROTTLE_REASONS = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
}
THERMAL_MASK = 0x20 | 0x40
POWER_MASK = 0x4 | 0x80

# NVML 枚举常量 (硬编码以兼容不同版本的 nvidia-ml-py)
NVML_CLOCK_SM, NVML_CLOCK_MEM = 1, 2
NVML_TEMP_GPU, NVML_TEMP_THRESHOLD_SLOWDOWN = 0, 1
NVML_PCIE_TX, NVML_PCIE_RX = 0, 1
ECC_TYPES = {0: "corrected", 1: "uncorrected"}
ECC_SCOPES = {0: "volatile", 1: "aggregate"}


def _throttle_reasons(handle: Any) -> Optional[int]:
    for fn_name in (
            "nvmlDeviceGetCurrentClocksEventReasons",
            "nvmlDeviceGetCurrentClocksThrottleReasons",
    ):
        fn = getattr(pynvml, fn_name, None)
        if fn is not None:
            v = nvml(fn, handle)
            if v is not None:
                return int(v)
    return None


class GpuCollector:
    def __init__(self) -> None:
        self.devices: List[Device] = Device.all()
        self.procs = ProcInfoCache()
        self.alerts = AlertTracker()
        log.info("detected %d GPU(s)", len(self.devices))

    def _refresh_devices(self) -> None:
        try:
            if pynvml.nvmlDeviceGetCount() != len(self.devices):
                self.devices = Device.all()
                log.info("GPU count changed, now %d", len(self.devices))
        except Exception:
            pass

    # ---------------- per device ----------------
    def _collect_device(self, d: Device, sb: SeriesBuilder) -> Attrs:
        h = d.handle
        idx = str(d.index)
        attrs: Attrs = {
            "gpu": idx,
            "gpu_uuid": txt(nvml(pynvml.nvmlDeviceGetUUID, h)),
            "gpu_name": txt(nvml(pynvml.nvmlDeviceGetName, h)),
        }

        util = nvml(pynvml.nvmlDeviceGetUtilizationRates, h)
        if util is not None:
            sb.add("gpu.utilization.percent", num(util.gpu), attrs)
            sb.add("gpu.memory.controller.utilization.percent", num(util.memory), attrs)

        mem = nvml(pynvml.nvmlDeviceGetMemoryInfo, h)
        mem_pct = None
        if mem is not None:
            sb.add("gpu.memory.used.mb", mem.used / MB, attrs)
            sb.add("gpu.memory.total.mb", mem.total / MB, attrs)
            sb.add("gpu.memory.free.mb", mem.free / MB, attrs)
            if mem.total:
                mem_pct = mem.used * 100.0 / mem.total
                sb.add("gpu.memory.utilization.percent", mem_pct, attrs)

        temp = num(nvml(pynvml.nvmlDeviceGetTemperature, h, NVML_TEMP_GPU))
        sb.add("gpu.temperature.celsius", temp, attrs)
        sb.add(
            "gpu.temperature.slowdown.celsius",
            num(
                nvml(
                    pynvml.nvmlDeviceGetTemperatureThreshold,
                    h,
                    NVML_TEMP_THRESHOLD_SLOWDOWN,
                ),
            ), attrs,
        )

        # NVML 功耗单位为毫瓦 (v1 版本把 mW 当 W 上报，这里修正)
        p = num(nvml(pynvml.nvmlDeviceGetPowerUsage, h))
        sb.add("gpu.power.watts", p / 1000 if p is not None else None, attrs)
        pl = num(nvml(pynvml.nvmlDeviceGetEnforcedPowerLimit, h))
        sb.add("gpu.power.limit.watts", pl / 1000 if pl is not None else None, attrs)
        e = num(nvml(pynvml.nvmlDeviceGetTotalEnergyConsumption, h))
        sb.add("gpu.energy.joules", e / 1000 if e is not None else None, attrs)

        sb.add(
            "gpu.fan.speed.percent",
            num(nvml(pynvml.nvmlDeviceGetFanSpeed, h)),
            attrs,
        )

        # clocks
        sb.add(
            "gpu.clock.sm.mhz",
            num(nvml(pynvml.nvmlDeviceGetClockInfo, h, NVML_CLOCK_SM)),
            attrs,
        )
        sb.add(
            "gpu.clock.memory.mhz",
            num(nvml(pynvml.nvmlDeviceGetClockInfo, h, NVML_CLOCK_MEM)),
            attrs,
        )
        sb.add(
            "gpu.clock.sm.max.mhz",
            num(nvml(pynvml.nvmlDeviceGetMaxClockInfo, h, NVML_CLOCK_SM)),
            attrs,
        )
        sb.add(
            "gpu.clock.memory.max.mhz",
            num(nvml(pynvml.nvmlDeviceGetMaxClockInfo, h, NVML_CLOCK_MEM)),
            attrs,
        )

        # video engines
        enc = nvml(pynvml.nvmlDeviceGetEncoderUtilization, h)
        dec = nvml(pynvml.nvmlDeviceGetDecoderUtilization, h)
        sb.add("gpu.encoder.utilization.percent", num(enc[0]) if enc else None, attrs)
        sb.add("gpu.decoder.utilization.percent", num(dec[0]) if dec else None, attrs)

        # PCIe (NVML 返回 KB/s)
        for name, kind in (("tx", NVML_PCIE_TX), ("rx", NVML_PCIE_RX)):
            v = num(nvml(pynvml.nvmlDeviceGetPcieThroughput, h, kind))
            sb.add(
                f"gpu.pcie.{name}.bytes_per_second",
                v * 1024 if v is not None else None,
                attrs,
            )
        sb.add(
            "gpu.pcie.link.generation",
            num(nvml(pynvml.nvmlDeviceGetCurrPcieLinkGeneration, h)),
            attrs,
        )
        sb.add(
            "gpu.pcie.link.width",
            num(nvml(pynvml.nvmlDeviceGetCurrPcieLinkWidth, h)),
            attrs,
        )
        sb.add(
            "gpu.performance.state",
            num(nvml(pynvml.nvmlDeviceGetPerformanceState, h)),
            attrs,
        )

        # throttle reasons
        reasons = _throttle_reasons(h)
        if reasons is not None:
            sb.add("gpu.throttle.reasons.bitmask", reasons, attrs)
            for bit, name in THROTTLE_REASONS.items():
                sb.add(
                    "gpu.throttle.active",
                    1.0 if reasons & bit else 0.0,
                    {**attrs, "reason": name},
                )

        # ECC
        ecc_uncorrected_volatile = 0.0
        for t, tname in ECC_TYPES.items():
            for s, sname in ECC_SCOPES.items():
                v = num(nvml(pynvml.nvmlDeviceGetTotalEccErrors, h, t, s))
                sb.add("gpu.ecc.errors", v, {**attrs, "type": tname, "scope": sname})
                if v is not None and t == 1 and s == 0:
                    ecc_uncorrected_volatile = v

        # 告警
        if temp is not None:
            self.alerts.evaluate(
                sb, attrs, "temperature_high", temp >= TEMP_WARN_C,
                f"temperature={temp:.0f}C >= {TEMP_WARN_C:.0f}C",
            )
        if mem_pct is not None:
            self.alerts.evaluate(
                sb, attrs, "memory_high", mem_pct >= MEM_WARN_PERCENT,
                f"memory={mem_pct:.1f}% >= {MEM_WARN_PERCENT:.0f}%",
            )
        if reasons is not None:
            self.alerts.evaluate(
                sb, attrs, "thermal_throttle", bool(reasons & THERMAL_MASK),
                f"throttle bitmask=0x{reasons:x}",
            )
            self.alerts.evaluate(
                sb, attrs, "power_throttle", bool(reasons & POWER_MASK),
                f"throttle bitmask=0x{reasons:x}",
            )
        self.alerts.evaluate(
            sb, attrs, "ecc_uncorrected", ecc_uncorrected_volatile > 0,
            f"uncorrected ECC errors={ecc_uncorrected_volatile:.0f}",
        )
        return attrs

    # ---------------- per process ----------------
    def _collect_processes(
        self,
        d: Device,
        gpu_attrs: Attrs,
        sb: SeriesBuilder,
    ) -> None:
        idx = gpu_attrs["gpu"]
        snapshots = GpuProcess.take_snapshots(
            list(d.processes().values()),
            failsafe=True,
        )

        rows: List[Dict[str, Any]] = []
        for snap in snapshots:
            pid = int(snap.pid)
            info = self.procs.lookup(pid)
            mem = num(getattr(snap, "gpu_memory", None))
            rows.append({
                "attrs": {
                    "gpu": idx,
                    "pid": str(pid),
                    "user": info["user"],
                    "service": info["service"],
                    "model": info["model"],
                    "container": info["container"],
                },
                "mem_mb": (mem / MB) if mem is not None else 0.0,
                "sm": num(getattr(snap, "gpu_sm_utilization", None)),
                "cpu": info["cpu"],
                "rss_mb": info["rss_mb"],
            })

        # 进程数 (不受 top-N 限制)
        sb.add("gpu.process.count", len(rows), {"gpu": idx})

        # (gpu, service, model) 聚合: 低基数
        agg: Dict[Tuple[str, str], float] = defaultdict(float)
        for r in rows:
            agg[(r["attrs"]["service"], r["attrs"]["model"])] += r["mem_mb"]
        for (service, model), mb in agg.items():
            sb.add(
                "gpu.service.memory.used.mb",
                mb,
                {"gpu": idx, "service": service, "model": model},
            )

        # 进程明细: 按显存取 top-N 控制基数
        rows.sort(key=lambda r: r["mem_mb"], reverse=True)
        for r in rows[:PROC_TOP_N]:
            a = r["attrs"]
            sb.add("process.gpu.memory.mb", r["mem_mb"], a)
            sb.add("process.gpu.sm.utilization.percent", r["sm"], a)
            sb.add("process.host.cpu.percent", r["cpu"], a)
            sb.add("process.host.memory.rss.mb", r["rss_mb"], a)

    # ---------------- cycle ----------------
    def collect(self) -> None:
        self._refresh_devices()
        sb = SeriesBuilder()
        for d in self.devices:
            try:
                gpu_attrs = self._collect_device(d, sb)
            except Exception as e:
                log.warning("GPU collect failed gpu=%s err=%s", d.index, e)
                continue
            if ENABLE_PROCESS_METRICS:
                try:
                    self._collect_processes(d, gpu_attrs, sb)
                except Exception as e:
                    log.warning("Process collect failed gpu=%s err=%s", d.index, e)
        if ENABLE_PROCESS_METRICS:
            self.procs.end_cycle()
        store.update("gpu", sb.data)


# ==========================================================
# LLM serving collector (Ollama / vLLM / TGI / SGLang)
# ==========================================================

LLM_DEFAULT_TARGETS = {
    "ollama": "http://localhost:11434",
    "vllm": "http://localhost:8000",
    "tgi": "http://localhost:8080",
}

# service -> {prometheus 指标名: otel 指标名}
PROM_MAPS: Dict[str, Dict[str, str]] = {
    "vllm": {
        "vllm:num_requests_running": "llm.requests.running",
        "vllm:num_requests_waiting": "llm.requests.waiting",
        "vllm:gpu_cache_usage_perc": "llm.kv_cache.usage.ratio",
        "vllm:kv_cache_usage_perc": "llm.kv_cache.usage.ratio",
        "vllm:prompt_tokens_total": "llm.tokens.prompt",
        "vllm:generation_tokens_total": "llm.tokens.generated",
    },
    "tgi": {
        "tgi_queue_size": "llm.requests.waiting",
        "tgi_batch_current_size": "llm.requests.running",
        "tgi_request_count": "llm.requests.total",
    },
    "sglang": {
        "sglang:num_running_reqs": "llm.requests.running",
        "sglang:num_queue_reqs": "llm.requests.waiting",
        "sglang:token_usage": "llm.kv_cache.usage.ratio",
    },
}

_PROM_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+([-+0-9.eE]+|NaN|[+-]?Inf)",
)
_PROM_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_prometheus(text: str, wanted: Dict[str, str]):
    """极简 Prometheus 文本解析，只取 wanted 里的指标。yield (otel_name, labels, value)"""
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = _PROM_LINE.match(line)
        if not m or m.group(1) not in wanted:
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        labels = dict(_PROM_LABEL.findall(m.group(2) or ""))
        yield wanted[m.group(1)], labels, value


def http_get(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"gpu-agent/{__version__}"},
    )
    with urllib.request.urlopen(req, timeout=LLM_HTTP_TIMEOUT) as r:
        return r.read(8_000_000).decode("utf-8", "replace")


@dataclass
class LlmTarget:
    service: str
    url: str
    explicit: bool
    fails: int = 0
    next_try: float = 0.0
    ever_up: bool = False


def parse_llm_targets() -> List[LlmTarget]:
    raw = os.getenv("LLM_TARGETS")
    if raw is None:
        return [LlmTarget(s, u, False) for s, u in LLM_DEFAULT_TARGETS.items()]
    targets: List[LlmTarget] = []
    for item in raw.split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        svc, url = item.split("=", 1)
        targets.append(LlmTarget(svc.strip().lower(), url.strip().rstrip("/"), True))
    return targets


class LlmCollector:
    def __init__(self) -> None:
        self.targets = parse_llm_targets()
        log.info(
            "LLM targets: %s",
            [(t.service, t.url, "explicit" if t.explicit else "auto") for t in
                self.targets],
        )

    def _scrape(self, t: LlmTarget, sb: SeriesBuilder) -> None:
        base = {"service": t.service, "endpoint": t.url}
        if t.service == "ollama":
            data = json.loads(http_get(t.url + "/api/ps"))
            for m in data.get("models", []):
                a = {
                    "service": "ollama",
                    "model": str(m.get("name") or m.get("model") or "unknown"),
                }
                sb.add("llm.model.vram.mb", (m.get("size_vram") or 0) / MB, a)
                sb.add("llm.model.size.mb", (m.get("size") or 0) / MB, a)
        elif t.service in PROM_MAPS:
            text = http_get(t.url + "/metrics")
            for name, labels, value in parse_prometheus(text, PROM_MAPS[t.service]):
                a = {
                    "service": t.service,
                    "model": labels.get("model_name") or labels.get(
                        "model_id",
                    ) or "unknown",
                    "engine": labels.get("engine", "0"),
                }
                sb.add(name, value, a)
        else:
            raise ValueError(f"unsupported LLM service '{t.service}'")
        t.ever_up = True
        sb.add("llm.target.up", 1.0, base)

    def collect(self) -> None:
        sb = SeriesBuilder()
        now = time.monotonic()
        for t in self.targets:
            if now < t.next_try:
                if t.explicit or t.ever_up:
                    sb.add(
                        "llm.target.up",
                        0.0,
                        {"service": t.service, "endpoint": t.url},
                    )
                continue
            try:
                self._scrape(t, sb)
                t.fails = 0
            except ValueError as e:
                log.error("%s", e)
                t.next_try = float("inf")
            except Exception as e:
                t.fails += 1
                # 指数退避，最长 60s，避免对未启动的服务刷屏
                t.next_try = now + min(
                    60.0,
                    LLM_POLL_INTERVAL_SEC * (2 ** min(t.fails, 6)),
                )
                if t.explicit or t.ever_up:
                    sb.add(
                        "llm.target.up",
                        0.0,
                        {"service": t.service, "endpoint": t.url},
                    )
                    if t.fails in (1, 10):
                        log.warning(
                            "LLM target %s (%s) unreachable: %s",
                            t.service,
                            t.url,
                            e,
                        )
        store.update("llm", sb.data)


# ==========================================================
# Host collector
# ==========================================================

class HostCollector:
    def __init__(self) -> None:
        psutil.cpu_percent(None)  # 预热

    def collect(self) -> None:
        sb = SeriesBuilder()
        a: Attrs = {"host": HOSTNAME}
        sb.add("host.cpu.utilization.percent", psutil.cpu_percent(None), a)
        vm = psutil.virtual_memory()
        sb.add("host.memory.used.mb", vm.used / MB, a)
        sb.add("host.memory.utilization.percent", vm.percent, a)
        try:
            sb.add("host.load.average.1m", os.getloadavg()[0], a)
        except (AttributeError, OSError):
            pass
        store.update("host", sb.data)


# ==========================================================
# Periodic runner + agent self metrics
# ==========================================================

collect_duration = None  # histogram, set in setup_telemetry
collect_errors = None  # counter


def run_periodic(name: str, fn: Callable[[], None], interval: float) -> None:
    log.info("collector '%s' started interval=%ss", name, interval)
    while not stop_event.is_set():
        start = time.monotonic()
        ok = True
        try:
            fn()
        except Exception as e:
            ok = False
            log.exception("collector '%s' failed: %s", name, e)
            if collect_errors is not None:
                collect_errors.add(1, {"source": name})
        elapsed = time.monotonic() - start
        if collect_duration is not None:
            collect_duration.record(elapsed, {"source": name})
        if ok:
            sb = SeriesBuilder()
            sb.add("agent.last_success.timestamp", time.time(), {"source": name})
            store.update(f"meta:{name}", sb.data)
        stop_event.wait(max(0.2, interval - elapsed))


# ==========================================================
# OpenTelemetry setup
# ==========================================================

def build_resource() -> Resource:
    attrs: Dict[str, Any] = {
        "service.name": SERVICE_NAME,
        "service.namespace": "ai-observability",
        "service.version": __version__,
        "host.name": HOSTNAME,
    }
    node = os.getenv("NODE_NAME") or os.getenv("K8S_NODE_NAME")
    if node:
        attrs["k8s.node.name"] = node
    try:
        attrs["gpu.driver.version"] = txt(pynvml.nvmlSystemGetDriverVersion())
        attrs["gpu.count"] = int(pynvml.nvmlDeviceGetCount())
        cuda = pynvml.nvmlSystemGetCudaDriverVersion()
        attrs["gpu.cuda.driver.version"] = f"{cuda // 1000}.{(cuda % 1000) // 10}"
    except Exception:
        pass
    # Resource.create 会自动合并 OTEL_RESOURCE_ATTRIBUTES
    return Resource.create(attrs)


def build_exporter():
    if METRICS_EXPORTER == "console":
        return ConsoleMetricExporter()

    if OTLP_PROTOCOL.startswith("http"):
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import \
            OTLPMetricExporter
        endpoint = OTLP_ENDPOINT
        if not endpoint.startswith("http"):
            endpoint = "http://" + endpoint
        if not endpoint.rstrip("/").endswith("/v1/metrics"):
            endpoint = endpoint.rstrip("/") + "/v1/metrics"
        return OTLPMetricExporter(
            endpoint=endpoint,
        )  # headers 由 OTEL_EXPORTER_OTLP_HEADERS 提供

    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import \
        OTLPMetricExporter
    insecure_default = not OTLP_ENDPOINT.startswith("https://")
    insecure = _env_bool("OTEL_EXPORTER_OTLP_INSECURE", insecure_default)
    return OTLPMetricExporter(endpoint=OTLP_ENDPOINT, insecure=insecure)


def _make_callback(name: str):
    def cb(options):
        return store.observe(name)

    return cb


def setup_telemetry() -> MeterProvider:
    global collect_duration, collect_errors

    reader = PeriodicExportingMetricReader(
        build_exporter(), export_interval_millis=EXPORT_INTERVAL_MS,
    )
    provider = MeterProvider(resource=build_resource(), metric_readers=[reader])
    meter = provider.get_meter("gpu-agent", __version__)

    for m in METRICS:
        cbs = [_make_callback(m.name)]
        if m.kind == "counter":
            meter.create_observable_counter(
                m.name,
                callbacks=cbs,
                unit=m.unit,
                description=m.description,
            )
        else:
            meter.create_observable_gauge(
                m.name,
                callbacks=cbs,
                unit=m.unit,
                description=m.description,
            )

    collect_duration = meter.create_histogram(
        "agent.collect.duration", unit="s", description="Collector cycle duration",
    )
    collect_errors = meter.create_counter(
        "agent.collect.errors", description="Collector cycle failures",
    )
    return provider


# ==========================================================
# Main
# ==========================================================

def _on_signal(signum, frame):
    log.info("signal=%s shutting down...", signum)
    stop_event.set()


def main() -> int:
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    log.info(
        "GPU Agent v%s starting exporter=%s protocol=%s endpoint=%s",
        __version__, METRICS_EXPORTER, OTLP_PROTOCOL, OTLP_ENDPOINT,
    )

    try:
        pynvml.nvmlInit()
    except Exception as e:
        log.error("NVML init failed (no NVIDIA driver / GPU?): %s", e)
        return 1

    provider = setup_telemetry()

    collectors: List[Tuple[str, Callable[[], None], float]] = [
        ("gpu", GpuCollector().collect, SCRAPE_INTERVAL_SEC),
    ]
    if ENABLE_HOST_METRICS:
        collectors.append(("host", HostCollector().collect, HOST_POLL_INTERVAL_SEC))
    llm = LlmCollector()
    if llm.targets:
        collectors.append(("llm", llm.collect, LLM_POLL_INTERVAL_SEC))

    threads = [
        threading.Thread(
            target=run_periodic,
            args=(n, fn, iv),
            daemon=True,
            name=f"collector-{n}",
        )
        for n, fn, iv in collectors
    ]
    for t in threads:
        t.start()

    try:
        while not stop_event.is_set():
            stop_event.wait(1)
    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=5)
        try:
            provider.force_flush()
            provider.shutdown()
        except Exception as e:
            log.warning("telemetry shutdown error: %s", e)
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass
        log.info("GPU Agent stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
