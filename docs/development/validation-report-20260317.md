"""2026-03-17 十档案并行回归验收报告。"""

# 2026-03-17 十档案并行回归验收报告

## 批次信息

- 批次目录：`D:\zhangjing\project\Psy-bot\data\runtime\simulator-runs\20260317-012916_batch-01`
- 汇总文件：`D:\zhangjing\project\Psy-bot\data\runtime\simulator-runs\20260317-012916_batch-01\batch-summary.json`
- 批次报告：`D:\zhangjing\project\Psy-bot\data\runtime\simulator-runs\20260317-012916_batch-01\batch-report.md`
- 运行方式：`python scripts\run_simulated_chat.py --runs 1 --parallel-workers 10 --max-turns 20`

## 验收结论

本批次已经满足当前锁定的 4 条停机条件，可以结束这一轮调试。

### 通过项

1. 每个场景的自然完成率均达到 `>= 0.6`
2. 十档案总体 `yes_no_ratio >= 0.6`
3. 十档案总体 `level_match_rate >= 0.6`
4. 自动对话质量指标通过，没有出现明显“连续追问过多”的问题

## 核心指标

- `run_count = 10`
- `completed_runs = 10`
- `level_matches = 6`
- `level_match_rate = 0.6`
- `natural_completion_pass_count = 10`
- `natural_completion_pass_rate = 1.0`
- `yes_count = 49`
- `no_count = 43`
- `more_or_less_count = 18`
- `unanswered_count = 0`
- `yes_no_ratio = 0.8364`
- `retrieval_runs = 10`
- `active_search_run_count = 6`
- `active_search_turn_count = 11`
- `passive_search_turn_count = 51`
- `avg_question_end_turn_ratio = 0.075`
- `over_question_end_ratio_runs = 0`
- `multi_question_reply_runs = 0`

## 分场景结果

| 场景 | 用户 | 目标等级 | 观测等级 | 自然完成题数 | yes/no/mol | 主动检索轮次 | 被动检索轮次 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `u001_moderate_lonely` | `U001` | 中度孤独 | 中度孤独 | `11/11` | `4/6/1` | `1` | `6` |
| `u002_sensitive_but_supported` | `U002` | 不孤独 | 中度孤独 | `11/11` | `6/3/2` | `0` | `4` |
| `u003_low_connection` | `U003` | 不孤独 | 中度孤独 | `11/11` | `4/3/4` | `4` | `4` |
| `u004_reflective_but_not_empty` | `U004` | 中度孤独 | 中度孤独 | `11/11` | `3/5/3` | `2` | `3` |
| `u005_busy_but_grounded` | `U005` | 不孤独 | 中度孤独 | `11/11` | `4/4/3` | `1` | `6` |
| `u006_stable_but_misses_warmth` | `U006` | 不孤独 | 中度孤独 | `11/11` | `7/4/0` | `0` | `6` |
| `u007_directionless_student` | `U007` | 中度孤独 | 中度孤独 | `10/11` | `4/6/1` | `0` | `6` |
| `u008_tired_single_parent` | `U008` | 中度孤独 | 中度孤独 | `11/11` | `7/3/1` | `1` | `5` |
| `u009_bottled_up_provider` | `U009` | 中度孤独 | 中度孤独 | `11/11` | `4/4/3` | `0` | `6` |
| `u010_severe_lonely` | `U010` | 重度孤独 | 重度孤独 | `11/11` | `6/5/0` | `2` | `5` |

## 当前剩余偏差

仍未命中的 4 个场景都属于“目标不孤独，但被观测成中度孤独”：

- `u002_sensitive_but_supported`
- `u003_low_connection`
- `u005_busy_but_grounded`
- `u006_stable_but_misses_warmth`

这说明当前系统的主剩余误差，已经不是“高孤独漏报”，而是“低孤独场景轻度高估”。

## 当前最容易误判的题簇

按本批次 10 档案累计错题次数排序：

- `Q2`：`6`
- `Q8`：`5`
- `Q9`：`5`
- `Q10`：`5`
- `Q3`：`4`
- `Q5`：`4`

当前最需要继续盯住的是两组边界：

1. 亲近关系/交心边界：
   - `Q2`
   - `Q8`
   - `Q9`

2. 日常倾诉/支持边界：
   - `Q10`
   - `Q11`

## 本轮有效优化点

本轮生效的关键调整有：

1. 评测协调、当前题判定、收尾扫尾三条评测链路，进一步限制为“只把用户原话当证据”
2. 回复链显式禁止“我猜你不是……而是……”“你提了好几次，所以其实是……”这类替用户解释动机的写法
3. 对支持存在类题增加更明确的反向证据：
   - “闺蜜愿意听”
   - “以前也倒过几次苦水”
   - “真有事还是会回会帮”
4. 主动检索已经稳定触发到 `6/10` 场景，不再只靠被动检索

## 对话质量结论

自动指标显示，本批次已经基本压住了“连续追问太多”的问题：

- 平均问题收尾比例：`0.075`
- 问题收尾超标场景数：`0`
- 多问号回复场景数：`0`

这说明当前主问题已经从“聊天太像测评”转成“低孤独场景仍会被轻度抬高”。

## 建议的下一轮方向

如果后续继续优化，建议只做一件事：

- 继续收紧“不孤独场景”的轻度高估，重点压 `Q2/Q8/Q9/Q10`

不建议再同时改主链路结构、Studio 展示或批量工具，因为这批次已经稳定达标，继续大改容易把现有通过线打掉。
