# 项目结构说明

## 当前推荐结构

```text
Psy-bot/
|-- data/
|   |-- profiles/
|   |   |-- static/
|   |   `-- dynamic/
|   `-- runtime/
|       |-- logs/
|       |-- threads/
|       |-- users/
|       `-- xhs-cache/
|-- docs/
|   |-- architecture/
|   `-- development/
|-- skills/
|   `-- xhs-services/
|-- src/
|   `-- psybot/
|       |-- agents/
|       |-- config/
|       |-- domain/
|       |-- integrations/
|       |-- interfaces/
|       |-- prompts/
|       |-- repositories/
|       |-- tools/
|       |-- utils/
|       `-- workflows/
`-- tests/
```

## 目录职责

- `data/profiles/static/`
  - 静态用户种子档案
- `data/profiles/dynamic/`
  - 运行过程中逐步沉淀的动态档案
- `data/runtime/threads/`
  - 线程级会话状态和 thread cache
- `data/runtime/users/`
  - 对话历史、记忆、评测结果、报告、推荐等按用户沉淀的数据
- `data/runtime/logs/`
  - `loguru` 输出的运行日志
- `data/runtime/xhs-cache/`
  - 小红书相关缓存
- `src/psybot/agents/`
  - `create_agent` 工厂和主聊天 Agent 入口
- `src/psybot/workflows/`
  - 回合分析、异步后处理、评测、报告等业务流程
- `src/psybot/interfaces/`
  - LangGraph Studio 入口和调试辅助
- `src/psybot/repositories/`
  - 本地 JSON / JSONL 持久化实现
- `src/psybot/integrations/xhs/`
  - 小红书真实调用实现
- `skills/xhs-services/`
  - skill 协议外壳，不承载主运行逻辑

## 当前精简原则

- 业务数据只保留一套根目录：`data/`
- 运行态产物默认不纳入仓库长期内容
- `Chat` 是主入口，`Graph` 只做辅助调试
- 控制层集中在 `interfaces + workflows`
- skill 只做协议封装，主逻辑只依赖 `src/`
