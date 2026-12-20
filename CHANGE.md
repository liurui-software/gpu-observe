# Changelog

## AI GPU Observability Agent  v0.1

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

## AI GPU Observability Agent  v0.2

在原版基础上的主要升级：

### GPU 指标
  * 基于 NVML 的全面采集：显存利用率、风扇、时钟、编解码器、PCIe 吞吐/链路、
    性能状态(P-state)、功耗上限、累计能耗、温度降频阈值
  * 降频原因(throttle reasons)、ECC 错误计数
  * 单个 NVML 查询不支持(N/A)时只跳过该指标，不再丢弃整块 GPU
  * 修复：功耗单位为毫瓦，已正确换算为瓦

### 进程 / 服务
  * 每进程：显存、SM 利用率、宿主 CPU%、RSS、容器 ID
  * 进程元数据缓存(cmdline 只解析一次)，降低开销
  * 更多服务识别：ollama / vllm / sglang / tgi / triton / llama.cpp / lmdeploy /
    comfyui / jupyter / training(torchrun,deepspeed...)
  * 修复 `python -m xxx` 被误识别为模型名
  * 按 (gpu, service, model) 聚合显存，低基数，适合做看板
  * 进程序列数量上限(PROC_TOP_N)，避免高基数

### 推理服务指标(可选，自动探测)
  * Ollama：/api/ps 已加载模型及其显存
  * vLLM / TGI / SGLang：解析 /metrics 的排队、运行请求数、KV cache、token 计数

### 主机与 Agent 自监控
  * 主机 CPU / 内存 / 负载
  * 采集耗时直方图、错误计数、最后一次成功时间戳
  * 阈值告警指标 gpu.alert.active + 带冷却的日志告警

### 工程化
  * OTLP gRPC / HTTP 可选，支持 console 导出器用于调试
  * 兼容标准 OTEL_* 环境变量，支持 OTEL_RESOURCE_ATTRIBUTES、K8s NODE_NAME
  * 多采集线程互不阻塞；优雅退出并 flush 指标
  * 原有指标名称全部保留，升级不会破坏已有看板

### 依赖：
    pip install nvitop nvidia-ml-py psutil \
        opentelemetry-api opentelemetry-sdk \
        opentelemetry-exporter-otlp-proto-grpc \
        opentelemetry-exporter-otlp-proto-http   # 仅使用 HTTP 协议时需要