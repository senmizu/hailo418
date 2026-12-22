# hailo418

基于 **HailoRT 4.18.0** 的目标检测推理服务，以 ZMQ REQ/REP 协议对外提供推理。独立运行，不依赖任何客户端；协议与 Frigate 的 `zmq` 检测器兼容。

- 平台：`linux/amd64`，Hailo-8 / Hailo-8L（PCIe）
- 宿主机要求：已加载 `hailo_pci` 驱动 4.18.x（本镜像不包含驱动）
- HailoRT：从 `hailo-ai/hailort` 标签 `v4.18.0` 源码编译

## 目录

```
app/                  服务源码
  server.py           ZMQ 协议与主循环
  backend.py          HailoRT 推理与 NMS 结果整理
  health.py           状态、健康检查、宿主机驱动版本检查
  notifier.py         可选 MQTT 状态上报
tests/                无硬件测试
tools/probe_client.py 参考客户端：发送一张图片，打印检测结果与延迟
Dockerfile            多阶段构建
.github/workflows/    测试、构建、发布到 GHCR、版本提升
```

## 协议

| 请求 | 帧 | 回复 |
|---|---|---|
| 握手 | `{"model_request": true, "model_name": "<HEF 文件名>"}` | `{"model_available": bool, "model_loaded": bool}` |
| 推理 | `{"shape": [1,H,W,3], "dtype": "uint8"}` + 原始 RGB 字节 | `float32[20,6]`，每行 `class_id, score, ymin, xmin, ymax, xmax`（相对输入归一化，按分数降序，不足补零） |
| 模型上传 | `{"model_data": ...}` | 拒绝 |
| 错误 | — | `{"error": "..."}` |

`H`、`W` 由 HEF 决定，启动日志 `ready: ... input=(1, H, W, 3)` 会给出。

## 模型要求

HEF 需满足：单个 NHWC RGB `uint8` 输入；单个片上 NMS 输出（按类别分组）。原始 YOLO 输出头需要在 `backend.py` 中补充解码。

## 构建

```bash
docker build -t hailo418:dev .
```

| 构建参数 | 默认值 | 说明 |
|---|---|---|
| `HAILORT_REF` | `v4.18.0` | 上游发布标签 |
| `HAILORT_COMMIT` | 空 | 可选；填完整 SHA 后，标签所指 commit 不一致则构建失败 |
| `HAILORT_VERSION` | `4.18.0` | 校验 `libhailort.so.<版本>` 与 `hailortcli --version` |

实际使用的标签与 commit 记录在镜像内 `/usr/local/share/hailo418/hailort-source`。

## 运行

```bash
docker run -d --name hailo418 \
  --device /dev/hailo0:/dev/hailo0 \
  -v /path/to/models:/models:ro \
  ghcr.io/<owner>/hailo418:<tag> \
  --hef /models/camera.hef --bind 'tcp://*:5555'
```

| 参数 / 环境变量 | 默认值 | 说明 |
|---|---|---|
| `--hef` | `/models/camera.hef` | 模型文件；握手时比对其文件名 |
| `--bind` | `tcp://*:5555` | ZMQ 监听地址 |
| `--max-inference-failures` | `20` | 连续推理失败达到该数即退出，交由容器重启策略恢复 |
| `HAILO418_EXPECTED_DRIVER` | `4.18.` | 宿主机驱动版本前缀；不匹配则不打开设备、不监听，保持 `error` 状态；设为空关闭检查 |
| `LOG_LEVEL` | `INFO` | 日志级别 |
| `MQTT_HOST` / `MQTT_PORT` / `MQTT_USER` / `MQTT_PASSWORD` / `MQTT_TOPIC_PREFIX` | 空 / `1883` / 空 / 空 / `hailo418` | 设置 `MQTT_HOST` 后发布 `<prefix>/availability` 与 `<prefix>/status` |

## 健康检查

镜像内置 `HEALTHCHECK`（`python /app/health.py --check`）。以下情况判为 unhealthy：未就绪、心跳超过 30 s 未更新、单个请求卡住超过 10 s、连续 5 次失败。

```bash
docker exec hailo418 python /app/health.py --print     # 状态 JSON：计数、p50/p95 延迟、驱动版本、最后错误
```

## 参考客户端

```bash
pip install opencv-python-headless numpy pyzmq
python tools/probe_client.py --endpoint tcp://127.0.0.1:5555 \
  --image sample.jpg --out sample-boxes.jpg --labels labels.txt
```

## 测试

```bash
pip install -r requirements.txt
PYTHONPATH=app python -m unittest discover -s tests -v
```

## 镜像标签（GitHub Actions）

| 标签 | 触发 | 说明 |
|---|---|---|
| `sha-<40位commit>` | push 到 `main` | 每次构建的不可变标签 |
| `ci` | push 到 `main` | 最新构建 |
| `v4.18.0-N` | push git tag `v4.18.0-N` | 将该 commit 的 `sha-` 镜像原样提升（同一 digest，不重新构建） |
