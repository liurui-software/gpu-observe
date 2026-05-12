#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
AI GPU Observability Agent (Production Edition)
----------------------------------------------
Features:
- Python 3.12+
- OpenTelemetry Metrics (latest stable API style)
- Multi-GPU
- nvitop / NVML-backed collection
- Per-process GPU memory
- Ollama / vLLM / TGI auto-detection
- Background cache collector thread
- Callback reads cache only (fast / safe)
- Prometheus via OTel Collector compatible
- Graceful shutdown
- Structured logging

Recommended:
    pip install nvitop psutil \
        opentelemetry-api \
        opentelemetry-sdk \
        opentelemetry-exporter-otlp-proto-grpc
"""

import os
import re
import time
import signal
import socket
import threading
import logging
from typing import Dict, List, Any

import psutil
from nvitop import Device, GpuProcess

from opentelemetry.metrics import Observation, get_meter_provider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
    OTLPMetricExporter,
)

# ==========================================================
# Config
# ==========================================================

OTLP_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "localhost:4317")
EXPORT_INTERVAL_MS = int(os.getenv("OTEL_EXPORT_INTERVAL_MS", "5000"))
SCRAPE_INTERVAL_SEC = int(os.getenv("GPU_POLL_INTERVAL_SEC", "2"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

HOSTNAME = socket.gethostname()

# ==========================================================
# Logging
# ==========================================================

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("gpu-agent")

# ==========================================================
# Shared Cache
# ==========================================================

cache_lock = threading.Lock()

gpu_cache: Dict[str, Dict[str, float]] = {}
proc_cache: List[Dict[str, Any]] = []

running = True

# ==========================================================
# Helpers
# ==========================================================


def detect_service(cmdline: str) -> str:
    c = cmdline.lower()

    if "ollama" in c:
        return "ollama"

    if "vllm" in c:
        return "vllm"

    if "text-generation-launcher" in c:
        return "tgi"

    if "python" in c and "openai" in c:
        return "openai-compatible"

    return "unknown"


def detect_model(cmdline: str) -> str:
    """
    Best effort parse model name from common launch patterns.
    """

    patterns = [
        r"--model\s+([^\s]+)",
        r"-m\s+([^\s]+)",
        r"ollama run ([^\s]+)",
    ]

    for p in patterns:
        m = re.search(p, cmdline)
        if m:
            return m.group(1)

    return "unknown"


# ==========================================================
# Collector Thread
# ==========================================================


def collect_once():
    global gpu_cache, proc_cache

    new_gpu = {}
    new_proc = []

    devices = Device.all()

    for d in devices:
        idx = str(d.index)

        try:
            new_gpu[idx] = {
                "util": float(d.gpu_utilization() or 0.0),
                "mem_used_mb": float(d.memory_used() / 1024 / 1024),
                "mem_total_mb": float(d.memory_total() / 1024 / 1024),
                "temp": float(d.temperature() or 0.0),
                "power_w": float(d.power_usage() or 0.0),
                "fan_percent": float(d.fan_speed() or 0.0),
            }
        except Exception as e:
            log.warning("GPU collect failed gpu=%s err=%s", idx, e)
            continue

        # Per-process
        try:
            snapshots = GpuProcess.take_snapshots(
                d.processes().values()
            )

            for p in snapshots:
                pid = int(p.pid)

                cmd = ""
                username = "unknown"

                try:
                    proc = psutil.Process(pid)
                    cmd = " ".join(proc.cmdline())
                    username = proc.username()
                except Exception:
                    pass

                service = detect_service(cmd)
                model = detect_model(cmd)

                try:
                    mem_mb = float(
                        p.gpu_memory() / 1024 / 1024
                    )
                except Exception:
                    mem_mb = 0.0

                new_proc.append(
                    {
                        "gpu": idx,
                        "pid": str(pid),
                        "user": username,
                        "service": service,
                        "model": model,
                        "gpu_mem_mb": mem_mb,
                    }
                )

        except Exception as e:
            log.warning("Process collect failed gpu=%s err=%s", idx, e)

    with cache_lock:
        gpu_cache = new_gpu
        proc_cache = new_proc


def collector_loop():
    log.info("collector thread started interval=%ss", SCRAPE_INTERVAL_SEC)

    while running:
        start = time.time()

        try:
            collect_once()
        except Exception as e:
            log.exception("collect_once failed: %s", e)

        elapsed = time.time() - start
        sleep_time = max(0.5, SCRAPE_INTERVAL_SEC - elapsed)
        time.sleep(sleep_time)


# ==========================================================
# OpenTelemetry Setup
# ==========================================================

resource = Resource.create(
    {
        "service.name": "gpu-agent",
        "service.namespace": "ai-observability",
        "host.name": HOSTNAME,
    }
)

exporter = OTLPMetricExporter(
    endpoint=OTLP_ENDPOINT,
    insecure=True,
)

reader = PeriodicExportingMetricReader(
    exporter,
    export_interval_millis=EXPORT_INTERVAL_MS,
)

provider = MeterProvider(
    resource=resource,
    metric_readers=[reader],
)

meter = provider.get_meter("gpu-agent", "1.0.0")


# ==========================================================
# Metric Callbacks (READ CACHE ONLY)
# ==========================================================

def gpu_util_callback(options):
    with cache_lock:
        return [
            Observation(
                v["util"],
                {"gpu": gpu}
            )
            for gpu, v in gpu_cache.items()
        ]


def gpu_mem_used_callback(options):
    with cache_lock:
        return [
            Observation(
                v["mem_used_mb"],
                {"gpu": gpu}
            )
            for gpu, v in gpu_cache.items()
        ]


def gpu_mem_total_callback(options):
    with cache_lock:
        return [
            Observation(
                v["mem_total_mb"],
                {"gpu": gpu}
            )
            for gpu, v in gpu_cache.items()
        ]


def gpu_temp_callback(options):
    with cache_lock:
        return [
            Observation(
                v["temp"],
                {"gpu": gpu}
            )
            for gpu, v in gpu_cache.items()
        ]


def gpu_power_callback(options):
    with cache_lock:
        return [
            Observation(
                v["power_w"],
                {"gpu": gpu}
            )
            for gpu, v in gpu_cache.items()
        ]


def proc_gpu_mem_callback(options):
    with cache_lock:
        return [
            Observation(
                p["gpu_mem_mb"],
                {
                    "gpu": p["gpu"],
                    "pid": p["pid"],
                    "user": p["user"],
                    "service": p["service"],
                    "model": p["model"],
                }
            )
            for p in proc_cache
        ]


def proc_count_callback(options):
    with cache_lock:
        counts = {}

        for p in proc_cache:
            gpu = p["gpu"]
            counts[gpu] = counts.get(gpu, 0) + 1

        return [
            Observation(
                count,
                {"gpu": gpu}
            )
            for gpu, count in counts.items()
        ]


# ==========================================================
# Register Metrics
# ==========================================================

meter.create_observable_gauge(
    "gpu.utilization.percent",
    callbacks=[gpu_util_callback],
    description="GPU utilization percentage",
)

meter.create_observable_gauge(
    "gpu.memory.used.mb",
    callbacks=[gpu_mem_used_callback],
    description="GPU memory used MB",
)

meter.create_observable_gauge(
    "gpu.memory.total.mb",
    callbacks=[gpu_mem_total_callback],
    description="GPU memory total MB",
)

meter.create_observable_gauge(
    "gpu.temperature.celsius",
    callbacks=[gpu_temp_callback],
    description="GPU temperature",
)

meter.create_observable_gauge(
    "gpu.power.watts",
    callbacks=[gpu_power_callback],
    description="GPU power draw",
)

meter.create_observable_gauge(
    "gpu.process.count",
    callbacks=[proc_count_callback],
    description="GPU attached process count",
)

meter.create_observable_gauge(
    "process.gpu.memory.mb",
    callbacks=[proc_gpu_mem_callback],
    description="Per-process GPU memory usage MB",
)

# ==========================================================
# Shutdown
# ==========================================================


def shutdown(signum, frame):
    global running
    log.info("signal=%s shutting down...", signum)
    running = False


signal.signal(signal.SIGINT, shutdown)
signal.signal(signal.SIGTERM, shutdown)

# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":
    log.info("GPU Agent starting")
    log.info("OTLP endpoint=%s", OTLP_ENDPOINT)

    t = threading.Thread(
        target=collector_loop,
        daemon=True,
        name="gpu-collector",
    )
    t.start()

    try:
        while running:
            time.sleep(1)

    finally:
        log.info("GPU Agent stopped")