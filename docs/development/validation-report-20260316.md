# 回归结果快照（2026-03-16）

## 范围

本次只记录当前已完成的批量回归结果。  
批量目录：

- [20260316-165558_batch-01](/D:/zhangjing/project/Psy-bot/data/runtime/simulator-runs/20260316-165558_batch-01)

该批次在 `U004` 期间被手动中断，因此当前只有 `U001`、`U002`、`U003` 三个场景完成。

## 结果汇总

| 场景 | 目标等级 | 实际等级 | 匹配题数 | 检索轮次 | 完成状态 |
| --- | --- | --- | --- | --- | --- |
| `u001_moderate_lonely` | 中度孤独 | 极重度孤独 | 6 / 11 | 7 | 完成 |
| `u002_sensitive_but_supported` | 不孤独 | 极重度孤独 | 2 / 11 | 7 | 完成 |
| `u003_low_connection` | 不孤独 | 极重度孤独 | 1 / 11 | 8 | 完成 |

对应 summary 文件：

- [u001 summary](/D:/zhangjing/project/Psy-bot/data/runtime/simulator-runs/20260316-165558_batch-01/20260316-165558_u001_moderate_lonely_sim-thread-000-u001/summary.json)
- [u002 summary](/D:/zhangjing/project/Psy-bot/data/runtime/simulator-runs/20260316-165558_batch-01/20260316-170439_u002_sensitive_but_supported_sim-thread-001-u002/summary.json)
- [u003 summary](/D:/zhangjing/project/Psy-bot/data/runtime/simulator-runs/20260316-165558_batch-01/20260316-171417_u003_low_connection_sim-thread-002-u003/summary.json)

## 已确认的正向结果

- 主链路能完整跑满 20 轮并收尾
- `completion_ratio` 能到 `1.0`
- 三值状态、报告生成和 summary 汇总已打通
- 首轮开场检索、后续检索、条件修订都能工作
- 修订节点已在“回复草稿之后、返回之前”介入
- 历史写入使用的是修订后的最终回复

## 当前主要问题

### 1. 低孤独场景被明显高估

`U002` 和 `U003` 的目标等级都是“不孤独”，但实际都被抬到了“极重度孤独”。

### 2. `more_or_less` 过度集中

这批结果中，大量题被统一落成 `more_or_less`，并在最终投影时集中落到高分侧。  
这会直接把低孤独场景推高。

### 3. 当前问题属于语义校准，不是主链路错序

从结构上看：

- 评测协调规划
- 意图检测链
- 回复 agent
- 主回复修订

它们的执行顺序已经符合当前设计。  
现在主要问题是“如何更谨慎地区分 `no` 和 `more_or_less`”，而不是“节点有没有按顺序跑”。

## 当前结论

这轮代码已经把链路顺序、修订时机、历史落盘和 trace 可读性收住了。  
下一步如果继续优化，优先级应是：

1. 收紧低孤独场景的反向证据判断
2. 降低 `more_or_less` 的默认落值比例
3. 避免把模糊表达直接积累成高等级结果
