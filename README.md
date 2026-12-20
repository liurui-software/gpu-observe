## Using OpenTelemetry to Monitor NVIDIA GPUs

If you want to use OpenTelemetry to monitor NVIDIA GPUs, the common approach is to use DCGM Exporter. However, DCGM Exporter seems to have some compatibility issues, with rather strict requirements on hardware, software, and driver versions. It also cannot run properly on platforms such as Windows WSL2.

In contrast, lightweight tools such as nvitop have consistently worked well. nvitop itself is based on NVML (NVIDIA Management Library). Therefore, following the approach used by nvitop, I wrote a small application that simply collects metrics and sends them to OpenTelemetry. This utility is very small and lightweight. At present, it consists of only one source file (agent.py) and can be run directly.

Before running the application, install the required Python packages:
```script
pip install -r requirements.txt
```

You can configure environment variables to send monitoring data via the OTLP/gRPC protocol to any backend that supports OpenTelemetry, or to an OpenTelemetry Collector.

By default, the metrics are sent to an OpenTelemetry Collector or backend application listening on port 4317 on the local machine using GRPC protocol. Simply run:
```script
python agent.py
```

Refer to following table of environment variables for different protocols and addresses according to OpenTelemetry standard (the first sample value is the efault value):

|Environment variable       | Sample value      | Note                 |
|---------------------------|-------------------|----------------------|
|OTEL_METRICS_EXPORTER      |otlp               |to otlp backend       |
|                           |console            |to console            |
|OTEL_EXPORTER_OTLP_PROTOCOL|grpc               |grpc protocol         |
|                           |http/protobuf      |http/protobuf protocol|
|OTEL_EXPORTER_OTLP_ENDPOINT|http://1.2.3.4:4317|                      |
|                           |http://1.2.3.4:4318|                      |
|OTEL_EXPORT_INTERVAL_MS    |5000               |in milliseconds       |
|OTEL_SERVICE_NAME          |gpu-agent          |OTel service name     |
|GPU_POLL_INTERVAL_SEC      |2                  |                      |
|LLM_POLL_INTERVAL_SEC      |5                  |                      |
|HOST_POLL_INTERVAL_SEC     |5                  |                      |
|GPU_ENABLE_PROCESS_METRICS |True               |                      |
|GPU_PROC_TOP_N             |50                 |                      |
|HOST_METRICS               |True               |                      |
|LLM_HTTP_TIMEOUT_SEC       |2.0                |                      |
|GPU_TEMP_WARN_C            |85                 |                      |
|GPU_MEM_WARN_PERCENT       |95                 |                      |
|GPU_ALERT_COOLDOWN_SEC     |300                |                      |
|LOG_LEVEL                  |INFO               |                      |


I have also prepared a Grafana Dashboard configuration (see gpu-observability-dashboard.json) that includes the following charts:
- Overview
- Alerts & Health
- Compute
- Memory
- Power & Thermal
- PCle
- Processes & Services
- LLM Servicing
- Agent Host & Agent

