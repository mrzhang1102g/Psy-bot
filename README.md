# Psy-bot

Psy-bot 是一个以 `LangGraph Studio Chat` 为主入口的陪伴式对话 demo。  
目标是在自然聊天中完成轻量孤独评测、内容检索辅助、结果沉淀和报告生成。

## 当前主链路

### 首轮

1. 读取静态档案
2. 读取动态档案
3. 固定执行一次开场检索
4. 回复 agent 生成首条回复
5. 写入历史和后处理

说明：

- 首轮不触发评测协调规划
- 首轮不触发主回复修订
- 首轮允许带话题，但不做评测探测

### 第 2 轮及以后

1. 构建共享上下文快照
2. 并行执行两条分支
   - 评测协调规划 agent
   - 意图检测链
3. merge 为统一 `ReplyInputBundle`
4. 回复 agent 生成主回复草稿
5. 如果连续两轮完成率未上涨，且本轮应推进评测，则触发主回复修订
6. 返回最终回复
7. 写入动态档案、记忆、历史和运行日志

## 三个核心决策单元

### 评测协调规划 agent

职责：

- 当前题落值
- 当前题继续还是关闭
- 加权选题
- 下一题规划
- 推进节奏
- 给回复阶段的评测融合策略

不负责：

- 意图识别
- query 重写
- 检索执行

### 回复 agent

职责：

- 面向用户自然表达
- 融合当前话题、检索素材和评测规划
- 默认优先陪伴聊天、内容分享和轻探

不负责：

- 自行决定评测方向
- 自行决定检索策略
- 直接调用 XHS 详情或评论工具

### 主回复修订 agent

这是条件触发的第三个决策单元，不是每轮运行。

触发条件：

- 连续两轮完成率没有上涨
- 本轮按评测规划应推进评测

职责：

- 在回复草稿生成后、返回用户前做轻修订
- 保留原回复的具体话题、事实和语气
- 仅在必要时补足评测推进、去重问法、清理后台词

当前约定：

- 持久化历史使用修订后的最终回复
- 不使用修订前草稿作为最终会话记录

## 评测规则

- 内部题目状态使用 `unanswered / yes / no / more_or_less`
- `completion_ratio` 按非 `unanswered` 题数计算
- 同题最多融合 3 次
- 第 3 次仍无法明确判定时，题目记为 `more_or_less` 并关闭，不再继续安排
- 达到 `ASSESSMENT_MAX_TURNS` 后，剩余 `unanswered` 统一转为 `more_or_less`
- 最终得分按正式量表规则计算，报告和总结基于正式结果生成

## 检索策略

- 首轮固定执行开场检索
- 后续检索由意图检测链独立决定
- 连续两轮 `direct` 后，第 3 轮优先触发一次被动检索
- 被动检索优先围绕用户兴趣点、最近主题和最近检索标题展开
- 详情和评论只在模型明确要求时才继续展开
- XHS 详情失败时降级，不打断主流程

## Show Tool Calls

`Show tool calls` 只显示本轮真实触发的关键节点，未触发节点不显示。

常见节点：

- `读取静态档案`
- `读取动态档案`
- `开场检索`
- `评测协调规划`
- `意图识别`
- `query 重写`
- `执行检索`
- `整理检索结果`
- `主回复修订`
- `更新档案`
- `写入历史`

其中 `评测协调规划` 在 Studio 里只显示摘要，完整细节保留在日志和原始 `tool_trace` 中。

## 数据目录

- `data/profiles/static`：静态档案
- `data/profiles/dynamic`：动态档案
- `data/runtime/threads`：线程状态
- `data/runtime/users`：按用户落盘的历史与记忆
- `data/runtime/logs`：运行日志
- `data/runtime/xhs-cache`：XHS 缓存
- `data/runtime/simulator-runs`：模拟测试产物

## 运行方式

```powershell
conda activate lc1
.\start-langgraph.cmd
```

可选隧道模式：

```powershell
.\start-langgraph.cmd 2024 tunnel
```

常用地址：

- API Docs: [http://127.0.0.1:2024/docs](http://127.0.0.1:2024/docs)
- Studio: [https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024](https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024)

## 最小环境变量

参见 [.env.example](/D:/zhangjing/project/Psy-bot/.env.example)，至少配置：

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL`
- `MODEL_NAME`
- `ASSESSMENT_MAX_TURNS`
- `XHS_COOKIES`

## 模拟测试

模拟测试用于让“测试用户 agent”自动扮演指定档案，与系统多轮交互。

运行时控制台会输出：

- `Turn`
- `User`
- `Assistant`
- `Tools`
- `Progress`

其中 `Tools` 在控制台只显示名字，完整内容会写入每次 run 目录下的文件。

## 当前已知风险

- 低孤独场景仍存在被高估的问题
- `more_or_less` 使用偏多时，会把多个题投影到高分侧
- 这类问题当前属于评测语义校准问题，不是主链路执行顺序问题
