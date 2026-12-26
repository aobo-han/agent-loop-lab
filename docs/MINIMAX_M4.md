# MiniMax-M4：V0.11 真实模型实验

V0.11 验证的问题是：保留现有 agent loop、工具校验、执行预算和记忆结构，
能否通过另一个 API 协议完成真实的工具调用闭环？

原有 `openai_model.py` 使用 `/v1/responses`；MiniMax 网关提供的是
`/v1/chat/completions`。只替换 Base URL 无法解决协议差异，因此新增
`chat_model.py`，通过 `AGENT_MODEL_API=chat_completions` 选择。

## 复现

输入密钥前，请把下方占位地址替换为可信服务商提供的 HTTPS 接口地址。
这个实验脚本需要网关同时支持 Chat Completions 和 `/token/usage` 配额查询扩展。

```powershell
python -m pip install -e ".[api,dev]"
$env:OPENAI_BASE_URL = "https://gateway.example.invalid/v1"
$env:OPENAI_MODEL = "MiniMax-M4"
$env:AGENT_MODEL_API = "chat_completions"
# PowerShell 7；输入内容不显示，也不会作为命令写入历史。
$env:OPENAI_API_KEY = Read-Host "MiniMax API key" -MaskInput

python examples/minimax_demo.py --usage-only
python examples/minimax_demo.py --case all --output artifacts/minimax-report.json
```

如果你在本机 18080 端口运行自己的中转服务，可改为 `http://127.0.0.1:18080/v1`。配置文件示例不自动加载，
必须设置环境变量。项目不附带实际密钥，生成的本地报告默认位于 Git 忽略的
`artifacts/` 目录；`--output` 可另行指定路径。

`--usage-only` 仅联网查询 `/v1/token/usage`，不调用模型；不带参数默认只跑计算器案例。
`--case all` 顺序运行三个案例，每个最多 3 次模型请求、4 次工具执行。
每次模型调用超时为 120 秒，案例墙钟预算为 180 秒。沿用现有 loop 的预算检查：
墙钟预算在步骤边界检查，正在运行的步骤仍受各自超时约束。
脚本返回码为 0 表示全部所选案例通过，1 表示失败。

## 协议边界

| 项目 | 处理方式 |
| --- | --- |
| 工具 schema | 将扁平 Responses 定义包装为 Chat 的 `type=function, function={...}` |
| 调用与观察 | 保留 call ID，工具结果写入 `role=tool` 的 `tool_call_id` |
| 批量工具 | 解析完整 `tool_calls`，交给已有 `AsyncAgent` 并行执行 |
| 历史重放 | 相邻 assistant 工具消息可合并；交错 call/result 保序，不猜测原始批次 |
| 推理正文 | 不打印、不保存、不作为最终回答，也不回传 `reasoning_content` |
| 空回复/截断 | 无公开正文且无工具调用、或 `finish_reason=length` 时显式失败 |
| 重试/输出上限 | Chat SDK 自动重试为 0，不传 `max_tokens` |
| 用量 | 每个适配器提供 `last_usage`、`total_usage`、`request_count` |

现有历史契约没有原始模型批次标记，所以重放时不能保证还原原批次形状。
这不影响当前响应中的独立工具并行执行；实测双工具结果成功回传并得到最终回答。

`reasoning_tokens` 是 `completion_tokens` 的子集，不能再加进 `total_tokens`。
未返回的 usage 字段记为 0，含义是未知；网络失败后没有收到 usage 的请求也可能
已被网关计费。本地统计只描述收到的响应，共享令牌剩余额度以网关查询为准。

## 2026-12-15 首轮 V0.11 验证记录

环境：Windows、Python 3.11.9、OpenAI SDK 2.54.0；模型 `MiniMax-M4`。
完整可公开报告见 [minimax-m4-2026-12-15.json](experiments/minimax-m4-2026-12-15.json)。

| 案例 | 结果 | 模型请求数 | 工具批次数组 | 总 Token | 耗时 |
| --- | --- | ---: | --- | ---: | ---: |
| 直接回复 | `收到`，未调用工具 | 1 | `[0]` | 514 | 4.984 s |
| 计算器 | 实际执行 `6 * 7` 并回答 `42` | 2 | `[1, 0]` | 1,210 | 3.787 s |
| 两个工具 | 同轮请求计算器与词数工具，得到 `42` 和 `3` | 2 | `[2, 0]` | 1,456 | 5.234 s |

三个案例全部通过，共 5 次模型请求，消耗 **3,180 Token**。
数组中的每个数字表示一轮模型响应请求的工具个数，0 表示直接输出答案。
双工具案例评分要求两项工具观察正确、最终答案包含结果；允许模型分轮请求，
是否实际批量请求由数组单独记录。本次观察到了同轮两个工具。

按任务要求启动的子代理还使用同一 MiniMax 接口完成了一次工具探测和一次
协议设计审查，分别消耗 484 和 4,647 Token。审查建议涉及批次重放、截断拒绝、
空推理用量及传输失败计数，已由相应测试覆盖或记入限制。

首轮 V0.11 验证结束时网关累计 **7 次请求 / 8,311 Token**；当时状态为 `active`，
剩余 **9,991,689 / 10,000,000 Token**。这是当时快照，后续调用会改变数值。
报告只保留公开答案、工具结果和数值用量，不包含令牌或推理正文。

离线验证命令：

```powershell
python -m unittest discover -s tests -v
python examples/demo.py
python examples/run_evals.py
```

真实实验不加入 CI；CI 使用模拟模型和 HTTP 客户端，测试协议转换、单/双工具往返、
FastAPI 适配器选择、非法输出、用量统计、配额查询和评分规则。
三个简单案例只能证明这些交互可用，不能据此推断模型的总体能力或长期稳定性。

## 配额与错误处理

首轮 V0.11 实验的令牌只允许 MiniMax-M4，总额度 1,000 万 Token；当时网关限制为
60 RPM、最大并发 8，令牌耗尽后永久销毁。实际限制以你的服务商为准。
脚本在运行前检查额度，但不预留额度、不做跨进程限流。
请避免多个程序同时大量使用同一令牌。

| 状态 | 常见原因 | 操作 |
| --- | --- | --- |
| 401 | 缺失或错误的密钥 | 检查当前进程的 `OPENAI_API_KEY` |
| 403 `model_not_allowed` | 模型不在授权范围 | 使用 `MiniMax-M4` |
| 403 `token_destroyed` | 配额耗尽，令牌已销毁 | 停止重试，申请新令牌 |
| 429 | RPM 或并发超限 | 降低调用速度和并发后再运行 |
| 连接失败 | 未接入相应网络或中转服务不可达 | 先确认网络和地址 |
| 空正文或截断 | 只有推理、输出预算不足或上游异常 | 检查上游 token 限制；适配器自身不设输出上限 |

这是实验服务，尚未新增 streaming、全局速率限制、令牌预算预留或生产身份认证。
