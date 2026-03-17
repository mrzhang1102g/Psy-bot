# 模拟测试结果目录说明

本文档说明自动模拟测试的运行方式，以及 `data/runtime/simulator-runs` 目录下各类产物的含义。

## 启动方式

项目根目录已提供脚本：

```bash
./run-simulated-tests.sh batch
./run-simulated-tests.sh single u005_busy_but_grounded
```

常用环境变量：

```bash
RUNS=1
MAX_TURNS=20
PARALLEL_WORKERS=10
SEED=42
PYTHON_BIN=python
```

批量测试示例：

```bash
PARALLEL_WORKERS=10 ./run-simulated-tests.sh batch
```

单场景测试示例：

```bash
./run-simulated-tests.sh single u008_tired_single_parent
```

## 输出目录结构

自动测试结果统一输出到：

```text
data/runtime/simulator-runs/
```

每次批量测试会生成一个批次目录，例如：

```text
data/runtime/simulator-runs/20260317-012916_batch-01/
```

批次目录下通常包含：

- `batch-summary.json`
  - 批量汇总结果，适合程序读取。
- `batch-report.md`
  - 批量可读报告，适合人工快速查看。
- `*/`
  - 每个场景对应一个独立子目录。

每个场景子目录通常包含：

- `summary.json`
  - 单场景总结，包含目标等级、观测等级、作答分布、检索统计等。
- `transcript.md`
  - 人类可读的完整对话转录。
- `show-tool-calls.jsonl`
  - Studio 风格的工具调用过程，便于追踪每轮触发了哪些关键节点。
- `turn-states.jsonl`
  - 每轮内部状态快照，适合排查评测推进和检索决策问题。
- `run.log`
  - 单场景日志，适合定位执行异常和模型链路问题。
- `sandbox/`
  - 当前场景运行时使用的隔离数据目录。

## 如何看结果

如果你只想快速看总体结果，优先打开：

- `batch-report.md`
- `batch-summary.json`

如果你要分析某个场景，优先查看：

1. `summary.json`
2. `transcript.md`
3. `show-tool-calls.jsonl`
4. `run.log`

## 与手工测试的关系

`simulator-runs` 是自动测试专用目录，和手工 `langgraph dev` 的运行态目录分开。

手工测试主要使用：

- `data/profiles/dynamic`
- `data/runtime/threads`
- `data/runtime/users`
- `data/runtime/logs`
- `data/runtime/xhs-cache`
- `.langgraph_api`

自动测试使用场景沙箱，不依赖你当前手工会话的数据。

## 备注

- 脚本默认启用 UTF-8 环境变量，减少中文乱码问题。
- 批量模式支持并行执行，默认并行度为 `10`。
- 如果本机资源不足，可以把 `PARALLEL_WORKERS` 降到 `4` 或更低。
