# Studio Tool Calls 说明

本文档描述 `LangGraph Studio -> Chat -> Show tool calls` 中会看到的节点。

规则只有两条：

- 只显示本轮真实触发的节点
- 未触发节点不显示

## 首轮常见节点

- `读取静态档案`
- `读取动态档案`
- `开场检索`
- `写入历史`

首轮不应出现：

- `评测协调规划`
- `主回复修订`

## 非首轮常见节点

- `评测协调规划`
- `意图识别`
- `query 重写`
- `执行检索`
- `整理检索结果`
- `主回复修订`
- `更新档案`
- `写入历史`

## 显示名与内部 key

| Studio 显示名 | 内部 key |
| --- | --- |
| 读取静态档案 | `get_user_profile` |
| 读取动态档案 | `get_dynamic_profile` |
| 评测协调规划 | `assessment_coordinator` |
| 意图识别 | `intent_classification` |
| query 重写 | `query_rewrite` |
| 开场检索 | `opening_retrieval` |
| 主动检索 | `active_content_retrieval` |
| 被动检索 | `passive_content_retrieval` |
| 帖子详情 | `get_xhs_note_info` |
| 帖子评论 | `get_xhs_note_comments` |
| 主回复修订 | `coach_reply_revision` |
| 更新档案 | `dynamic_profile_post_update` |
| 写入历史 | `conversation_persist` |
| 保存评测结果 | `save_loneliness_result` |
| 生成简要报告 | `generate_loneliness_report` |

## 节点说明

### 评测协调规划

这是评测主控节点，负责：

- 当前题落值
- 当前题是否关闭
- 下一题规划
- 推进节奏
- 回复阶段的评测融合要求

Studio 中只展示摘要，不展示整包结构。当前摘要字段包括：

- `turn_phase`
- `current_question_id`
- `current_focus`
- `current_answer_choice`
- `current_value`
- `progressed`
- `completion_ratio`
- `next_question_id`
- `next_question_signal`
- `should_run_coach_revision`
- `failure_reason`

完整细节保留在日志和原始 `tool_trace` 中。

### 意图识别

表示本轮是否需要检索，以及优先属于：

- `direct`
- `active_search`
- `passive_search`

### query 重写

表示模型已经把本轮检索词做过整理。只有实际发生重写时才显示。

### 执行检索

可能是：

- 开场检索
- 主动检索
- 被动检索

如果只使用了列表摘要，不会额外显示详情或评论。

### 帖子详情 / 帖子评论

仅当模型明确要求进一步展开时才显示。  
如果详情失败，会降级，不再打断整轮流程。

### 主回复修订

这是条件节点，不是每轮都会运行。

触发条件：

- 连续两轮完成率未上涨
- 本轮应推进评测

执行顺序：

1. 回复 agent 先生成草稿
2. 主回复修订检查并做必要的局部修改
3. 修订后的最终回复返回给用户
4. 写入历史时使用修订后的最终回复

Studio 中这里显示的是摘要，不再展开整段重写内容。

## 排查建议

1. 首轮如果出现 `评测协调规划`，说明首轮门控异常。
2. 非首轮如果完全没有 `评测协调规划`，优先检查回合号和线程状态。
3. 需要检索却没有 `意图识别 / query 重写 / 执行检索`，优先看意图链输出。
4. `主回复修订` 如果长期每轮都触发，说明停滞判断或修订门控偏紧。
