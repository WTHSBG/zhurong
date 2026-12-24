# ZhuRong（祝融）

ZhuRong 是一个面向 [SGLang](https://github.com/sgl-project/sglang) 推理服务的动态 GPU 压测工具。

它把压测请求作为可抢占的低优先级后台任务：集群空闲时自动提升压力；真实请求出现时，由 SGLang 原生优先级调度立即让路，外层控制器随后停止并取消压测请求；真实请求消失并持续空闲后，再逐级恢复压力。

## 特性

- 使用 OpenAI 兼容的 `/v1/chat/completions` 接口
- 支持 SGLang 原生请求优先级与抢占
- 通过 `/metrics` 区分真实请求和压测请求
- 真实负载出现时按 `rid` 精确取消压测请求
- 指标不可用时保护性停止压测
- 支持空闲静默期和阶梯恢复
- 自动采集本地或多节点 NVIDIA GPU 利用率
- 提供 1～10 级可校准压力配置
- 仅依赖 Python 标准库

## 可选：SPF 单流快速恢复

默认仍使用下面的原生优先级模式。若后端使用 `shortest-prefill-first`、关闭原生优先级并开启指标，可显式选择这一模式。它依靠客户端观察业务并取消自己的请求，**不提供服务端抢占保证**。只直连一个受信任的副本，不经过负载均衡器。需要能读取 `/get_server_info`、`/metrics`、单行 `/v1/loads`，并事先验证后端支持按 `rid` 精确取消。每个副本仅运行一个控制器，各自使用独立目录。

```bash
export ZHURONG_API_ENDPOINT=http://127.0.0.1:30000
export ZHURONG_FAST_IDLE=http
export ZHURONG_IDLE_GRACE=1
export ZHURONG_METRICS_INTERVAL=0.5
bash start.sh 1
```

- `http`：使用 `/generate`，要求后端返回同一 `rid` 的流式元数据，并按路径提供 POST 累计和活跃计数。仅当有输出且收到 `[DONE]`、未取消、累计计数完全匹配、调度器连续两次空闲时，才允许在本地判断中扣除一条已结束的 HTTP 计数，最多 2.8 秒。不修改后端指标。
- `labels`：使用 `/v1/chat/completions`。需额外设置独占的 `ZHURONG_NATIVE_SCOPE`，后端允许通过 `x-custom-labels` 写入 `zhurong_scope`，且已有非自有首 Token 指标。业务计数变化（包括重置）、排队、待预填充或指标异常均会撤销许可。

仅支持强度 1、单流、最多 2048 token，不使用校准档位。连续空闲确认默认 1 秒，可设为 3 秒。每 0.5 秒检查一次，许可有效期 0.9 秒；只取消当前进程登记的唯一请求。取消失败后需确认排空再计时。`status.json` 和 `events.jsonl` 仅用于本地诊断。停用时先 `bash stop.sh`，再清除以上快速模式变量；仅在后端重新满足原生优先级要求时才启动默认模式。

## 默认模式工作原理

```text
真实请求（默认 priority=0） ─┐
                              ├─> SGLang 调度器 ─> GPU 集群
ZhuRong（priority=-100）──────┘          ↑
                                         │ /metrics
                                  ZhuRong 控制器
                                         │
                           降档、停止提交、按 rid 取消
```

### 第一层：SGLang 原生抢占

SGLang 服务需要启用：

```bash
--schedule-policy fcfs \
--enable-priority-scheduling \
--default-priority-value 0 \
--priority-scheduling-preemption-threshold 10 \
--enable-metrics
```

ZhuRong 的请求固定使用 `priority=-100`。普通调用方不传 `priority` 时，服务端用 `--default-priority-value 0` 补齐。数值更大的真实请求优先调度，优先级差超过阈值后可以抢占正在运行的低优先级请求。

### 第二层：动态控制器

控制器轮询以下指标：

```text
sglang:num_running_reqs
sglang:num_queue_reqs
```

分类规则：

- `priority=-100`：ZhuRong 请求
- 其他非空 priority：真实请求
- `priority=""`：总计序列，不重复计数

发现真实请求后，控制器会：

1. 将活动强度降为 0
2. 停止创建新的压测请求
3. 为活动请求设置取消标志
4. 调用 `/abort_request`，按自己的 `rid` 精确取消
5. 不使用全局 `abort_all`

## 状态机

| 状态 | 含义 | 压测行为 |
|---|---|---|
| `starting` | 等待首次可信指标 | 不发送请求 |
| `metrics_error` | 指标超时、缺失或格式异常 | 强度 0 |
| `real_busy` | 存在真实运行或排队请求 | 强度 0，并取消压测请求 |
| `cooldown` | 真实请求刚清空 | 连续空闲期间保持强度 0 |
| `ramp` | 静默期结束，正在逐级恢复 | 1 → 3 → 5 → 7 → 目标 |
| `bake` | 达到目标强度 | 保持目标压力并持续监控 |

默认参数：

```text
指标轮询：1 秒
空闲静默期：60 秒
升档间隔：15 秒
```

任何状态下发现真实请求，都会立即回到 `real_busy`。

## 环境要求

- Python 3.10+
- Bash
- SGLang 服务开放 OpenAI 兼容接口和 `/metrics`
- GPU 节点安装 `nvidia-smi`
- 多节点采集时，运行 ZhuRong 的机器能通过免交互 SSH 登录 GPU 节点

## 配置

ZhuRong 使用环境变量配置，不在仓库中保存具体集群地址。

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `ZHURONG_API_ENDPOINT` | `http://127.0.0.1:30000` | SGLang HTTP 地址 |
| `ZHURONG_MODEL` | `MODEL` | `/v1/models` 失败时使用的模型 ID |
| `ZHURONG_GPU_HOSTS` | `localhost` | 逗号分隔的 GPU 节点 |
| `ZHURONG_EXPECTED_GPU_COUNT` | 节点数 × 8 | 状态页期望 GPU 总数 |
| `ZHURONG_METRICS_INTERVAL` | `1` | 指标轮询秒数 |
| `ZHURONG_IDLE_GRACE` | `60` | 恢复压测前的连续空闲秒数 |
| `ZHURONG_RAMP_INTERVAL` | `15` | 升档间隔秒数 |

单机示例：

```bash
export ZHURONG_API_ENDPOINT=http://127.0.0.1:30000
export ZHURONG_MODEL=/models/MODEL
export ZHURONG_GPU_HOSTS=localhost
export ZHURONG_EXPECTED_GPU_COUNT=8
```

多节点示例：

```bash
export ZHURONG_API_ENDPOINT=http://SGLANG_HOST:30000
export ZHURONG_MODEL=/models/MODEL
export ZHURONG_GPU_HOSTS=gpu-node-01,gpu-node-02,gpu-node-03,gpu-node-04
export ZHURONG_EXPECTED_GPU_COUNT=32
```

## 快速开始

```bash
git clone https://github.com/WTHSBG/zhurong.git
cd zhurong

export ZHURONG_API_ENDPOINT=http://SGLANG_HOST:30000
export ZHURONG_MODEL=MODEL
export ZHURONG_GPU_HOSTS=gpu-node-01,gpu-node-02
export ZHURONG_EXPECTED_GPU_COUNT=16

bash start.sh 5
```

启动参数 `1～10` 表示集群空闲时允许达到的最高强度，不代表程序始终固定运行在该强度。

查看状态：

```bash
cat status.txt
python3 -m json.tool state.json
tail -f zhurong.log
```

停止：

```bash
bash stop.sh
```

## 请求结构

ZhuRong 使用流式请求：

```json
{
  "model": "MODEL",
  "messages": [
    {"role": "user", "content": "PRESSURE_PROMPT"}
  ],
  "max_tokens": 2048,
  "temperature": 0.9,
  "stream": true,
  "priority": -100,
  "rid": "zhurong-PID-WORKER-UUID"
}
```

流式请求便于持续制造 decode 压力，并在真实负载出现时精确终止。因让路而取消的请求记入 `cancelled`，不会计入 `errors`。

## 强度等级

每个强度配置由三项组成：

```text
concurrency
input_tokens
max_tokens
```

默认内置配置用于首次启动。校准完成后，程序优先读取本地生成的 `calibration.json`。

最大并发限制为 8，与常见的 `--max-running-requests 8` 配置对齐。如果服务使用其他请求上限，请根据实际部署调整代码上限并重新校准。

恢复序列会根据目标自动裁剪：

```text
目标 1：1
目标 5：1 → 3 → 5
目标 8：1 → 3 → 5 → 7 → 8
目标 10：1 → 3 → 5 → 7 → 10
```

## 校准

首次部署或以下条件变化后建议重新校准：

- 模型或权重变化
- SGLang 版本或启动参数变化
- GPU 型号、节点数量或网络拓扑变化
- 最大运行请求数变化
- 上下文长度变化

执行：

```bash
python3 -u calibrate.py | tee calibration.log
```

校准会从轻到重测试候选配置，采集 GPU 利用率、请求成功率和延迟，并生成 `calibration.json`。校准用于寻找压力上限，不使用动态让路状态机，因此应在没有真实业务时运行。

## 状态文件

运行时会生成：

- `state.json`：完整机读状态
- `status.txt`：紧凑人读状态
- `zhurong.log`：生命周期和状态切换日志
- `zhurong.pid`：Worker PID

典型状态：

```text
动态压测 mode=bake target=5 active=5 source=calibration \
gpu=91% cards=32/32 concurrency=8 input≈32768 max_tokens=4096 \
done=12 err=0 cancelled=3 lat=65.4s
  scheduler metrics_ok=True real=0/0 burner=4/0 error=None
```

关键字段：

| 字段 | 含义 |
|---|---|
| `target` | 启动时指定的最高强度 |
| `active` | 当前实际强度，0 表示正在让路 |
| `real=A/B` | 真实请求 running/queued |
| `burner=A/B` | ZhuRong 请求 running/queued |
| `cancelled` | 因让路或停止而取消的请求数 |
| `cards=A/B` | 实际采样 GPU 数/期望 GPU 数 |

## GPU 采集

当 `ZHURONG_GPU_HOSTS=localhost` 时，程序直接运行本机 `nvidia-smi`。

多节点模式通过 SSH 并行执行：

```bash
nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits
```

SSH 使用 BatchMode，并设置连接超时。单个节点采集失败不会阻止其他节点写入状态，但 `cards=A/B` 会显示缺失数量。

## 故障排查

### 一直是 `metrics_error`

```bash
curl -v "$ZHURONG_API_ENDPOINT/metrics"
```

确认 SGLang 使用了 `--enable-metrics`，并且指标中存在 `num_running_reqs` 和 `num_queue_reqs`。

### 一直是 `cooldown`

程序启动后或真实请求结束后，需要连续空闲达到 `ZHURONG_IDLE_GRACE`。期间任何真实请求都会重置计时。

### `inflight` 大于 `burner_running`

`inflight` 是客户端活动 HTTP 数；`burner_running` 是进入 SGLang 调度器的请求数。部分请求可能位于 HTTP、tokenizer 或调度器前置阶段，两者无需完全相等。

### GPU 数量不完整

检查：

```bash
ssh gpu-node-01 nvidia-smi
```

确认主机名、SSH 密钥、BatchMode 和 `nvidia-smi` 均可用。

### GPU 利用率低于预期

检查当前状态是否为 `ramp`、`cooldown` 或 `real_busy`，确认 `active` 已达到目标；如果部署参数已经变化，重新运行校准。

## 测试

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
python3 -m py_compile zhurong_worker.py calibrate.py
bash -n start.sh stop.sh
```

测试覆盖：

- 强度配置和边界裁剪
- GPU 主机配置与利用率解析
- GPU 聚合
- 低优先级流式请求结构
- Prometheus 指标分类
- 指标故障保护
- 真实负载立即让路
- 空闲静默期和阶梯恢复
- 让路期间迟到请求的重复取消判定

## 文件结构

```text
.
├── README.md
├── LICENSE
├── calibrate.py
├── start.sh
├── stop.sh
├── zhurong_worker.py
└── tests
    └── test_zhurong_worker.py
```

运行产物和校准数据通过 `.gitignore` 排除，不应提交真实集群的地址、主机名、日志或测量数据。

## 运行原则

1. 压测请求使用独立低优先级。
2. 只取消 ZhuRong 自己登记的 `rid`。
3. 指标异常时停止压测。
4. GPU 利用率用于衡量压力效果，不用于识别真实业务。
5. 真实业务以 SGLang 按 priority 分类的请求指标为准。
6. 校准用于寻找上限，日常运行使用动态 Worker。
7. 仅在你有权管理和压测的集群上运行。

## License

[MIT](LICENSE)
