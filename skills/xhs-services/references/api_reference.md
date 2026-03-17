# 小红书API接口文档

## 1. 获取主页所有频道

**函数名称**: `get_homefeed_all_channel`

**参数**:
- 无

**返回值**:
- `success`: bool - 是否成功
- `msg`: str - 消息
- `result`: list - 频道列表，每个频道包含id和name

**示例返回**:
```python
[
    {"id": "homefeed.fashion_v3", "name": "穿搭"},
    {"id": "homefeed.food_v3", "name": "美食"},
    ...
]
```

## 2. 获取主页推荐笔记

**函数名称**: `get_homefeed_recommend_by_num`

**参数**:
- `category`: str - 频道ID，为空表示所有频道
- `require_num`: int - 需要的笔记数量

**返回值**:
- `success`: bool - 是否成功
- `msg`: str - 消息
- `result`: list - 推荐笔记列表

**示例返回**:
```python
[
    {
        "note_card": {
            "display_title": "春季穿搭指南",
            "desc": "春天来了，分享几套温柔风穿搭...",
            "time": 1773302419000,
            "ip_location": "上海"
        },
        "user": {
            "nickname": "时尚达人"
        },
        "interact_info": {
            "liked_count": "1234",
            "comment_count": "56"
        }
    },
    ...
]
```

## 3. 获取笔记详细内容

**函数名称**: `get_note_info`

**参数**:
- `url`: str - 笔记的URL

**返回值**:
- `success`: bool - 是否成功
- `msg`: str - 消息
- `result`: dict - 笔记详细信息

**示例返回**:
```python
{
    "id": "69b27293000000001b01755a",
    "title": "腾讯回应OpenClaw创始人的“抄袭”指责",
    "desc": "财联社3月12日电，近日，腾讯的SkillHub正式上线...",
    "time": 1773302419000,
    "ip_location": "上海",
    "user": {
        "id": "63009005000000000f004b6e",
        "nickname": "财联社",
        "avatar": "https://sns-avatar-qc.xhscdn.com/avatar/1040g2jo31t843bn2l6605oo0i02joiresavklo0"
    },
    "interact_info": {
        "liked_count": "23",
        "comment_count": "19",
        "collected_count": "4",
        "share_count": "29"
    },
    "image_list": [...],
    "tag_list": [...]
}
```

## 4. 搜索笔记

**函数名称**: `search_some_note`

**参数**:
- `query`: str - 搜索关键词
- `require_num`: int - 需要的笔记数量
- `sort_type_choice`: int - 排序方式，0综合排序, 1最新, 2最多点赞, 3最多评论, 4最多收藏

**返回值**:
- `success`: bool - 是否成功
- `msg`: str - 消息
- `result`: list - 搜索到的笔记列表

**示例返回**:
```python
[
    {
        "note_card": {
            "display_title": "OpenClaw使用指南",
            "desc": "OpenClaw是一个强大的工具，今天分享如何使用...",
            "time": 1773302419000,
            "ip_location": "北京"
        },
        "user": {
            "nickname": "技术达人"
        },
        "interact_info": {
            "liked_count": "567",
            "comment_count": "89"
        }
    },
    ...
]
```

## 5. 获取笔记评论

**函数名称**: `get_note_all_comment`

**参数**:
- `url`: str - 笔记的URL

**返回值**:
- `success`: bool - 是否成功
- `msg`: str - 消息
- `result`: list - 评论列表

**示例返回**:
```python
[
    {
        "content": "支持腾讯，SkillHub确实很实用",
        "user": {
            "nickname": "用户1"
        },
        "create_time": 1773302419000
    },
    {
        "content": "OpenClaw也不错，各有特色",
        "user": {
            "nickname": "用户2"
        },
        "create_time": 1773302419000
    },
    ...
]
```

## 错误处理

当API调用失败时，返回的结果格式如下:

```python
(success=False, msg="错误消息", result=None)
```

常见的错误消息包括:
- "请在.env文件中设置xhs_cookies"
- "获取失败: 无效的cookie"
- "获取失败: 网络连接错误"
- "获取失败: 笔记不存在"
- "获取失败: 无效的笔记URL"
