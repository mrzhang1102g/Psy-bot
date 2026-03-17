---
name: xhs-services
description: 小红书 PC API 服务封装，委托项目内的 psybot XHS 集成实现，支持首页推荐、笔记搜索、笔记详情、评论和频道列表读取。
---

# XHS Services

## Overview

`xhs-services` 是 Psy-bot 项目内的小红书服务 skill 外壳。它不再单独维护业务逻辑，而是直接调用 `psybot.integrations.xhs.XhsService`，保证 skill 和应用内工具使用同一套真实实现。

## Quick Start

1. 在项目根目录 `.env` 中配置：
   - `XHS_COOKIES=...`
2. 确保本机可用：
   - `Node.js 18+`
   - `PyExecJS`
   - `requests`
3. 通过 skill 命令调用：
   - 获取首页推荐
   - 搜索笔记
   - 获取笔记详情
   - 获取笔记评论
   - 获取频道列表

## Commands

- `get_homefeed_recommend`
- `search_note`
- `get_note_info`
- `get_note_comments`
- `get_channels`

## Implementation

- 真正的请求签名、请求头、API 访问都在 `src/psybot/integrations/xhs/`
- `scripts/xhs_skill.py` 只做协议适配与结果透传
- skill 与 Agent 工具层共享同一个 `XhsService`
