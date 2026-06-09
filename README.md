# Multi-Agent Story Video MVP

这是一个“文本到视频多 Agent 创意生产系统”的第一版可运行 MVP。

当前版本默认可用本地 mock 跑通完整闭环，也可以配置 GPT-Image-2、DeepSeek / OpenAI H5 时间线和 ffmpeg 生成真实图片与 MP4：

```text
输入故事文本
 -> 拆分事件流，解析人物、背景、时间、氛围、动作
 -> 生成人物设定和背景设定
 -> 生成三镜头分镜（景别、运镜、时长、构图）
 -> 生成角色资产和分镜背景图
 -> 合成最终 MP4
```

## 项目结构

```text
multi_agent_story_video/
  backend/
    app/
      agents.py
      asset_generator.py
      main.py
      schemas.py
      service.py
    tests/
      test_api.py
      test_story_pipeline.py
    requirements.txt
    pytest.ini
  frontend/
    index.html
    styles.css
    app.js
```

## 环境准备

在 `backend` 目录创建并使用虚拟环境：

```bash
cd multi_agent_story_video/backend
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

依赖会安装到：

```text
multi_agent_story_video/backend/.venv
```

## 运行测试

```bash
cd multi_agent_story_video/backend
.venv/bin/python -m pytest -q
```

## 启动应用

```bash
cd multi_agent_story_video/backend
.venv/bin/python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

打开：

```text
http://127.0.0.1:8000
```

## 使用 OpenAI 图片中转站

默认模式是本地 mock：

```bash
IMAGE_PROVIDER=mock
```

如果中转站兼容 OpenAI Images API，可以用环境变量切换：

```bash
cd multi_agent_story_video/backend
IMAGE_PROVIDER=openai \
OPENAI_API_KEY=你的中转站Key \
OPENAI_BASE_URL=https://你的中转站地址/v1 \
OPENAI_IMAGE_MODEL=gpt-image-2 \
OPENAI_IMAGE_SIZE=1024x1024 \
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

也可以复制一份本地配置文件：

```bash
cd multi_agent_story_video/backend
cp .env.example .env
```

然后编辑 `.env`，取消 OpenAI 配置注释并填入真实值。服务启动时会自动读取 `backend/.env`。

检查当前服务实际读取到的配置：

```text
GET /api/runtime-config
```

这个接口只返回是否配置了 Key，不返回 Key 原文。

说明：

- `OPENAI_BASE_URL` 指向中转站的 OpenAI 兼容地址，通常以 `/v1` 结尾。
- `IMAGE_PROVIDER=openai` 默认会请求 `${OPENAI_BASE_URL}/images/generations`。
- 默认请求体只包含 `model`、`prompt`、`size`，匹配常见中转站的 GPT-Image-2 调用方式。
- 如果中转站支持 `quality` 或 `output_format`，可以额外配置 `OPENAI_IMAGE_QUALITY`、`OPENAI_IMAGE_OUTPUT_FORMAT`，后端会原样追加到请求体。
- 如果直连 OpenAI 官方接口，需要把模型名换成官方支持的图片模型名。
- 故事解析默认使用本地规则；配置 `STORY_ANALYSIS_PROVIDER=deepseek` 后，会先用大模型提取人物、背景、时间、动作、风格，并输出推荐视频时长。
- 视频生成可以使用 DeepSeek 生成 Remotion-style H5 时间线，再用本地 ffmpeg 合成 MP4。

## 使用千问图片 + DeepSeek/H5 视频生成

如果希望图片走千问 / DashScope，视频走 DeepSeek + H5/Remotion-style 本地渲染，在 `backend/.env` 中使用：

```env
IMAGE_PROVIDER=dashscope
DASHSCOPE_API_KEY=你的DashScopeKey
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com
DASHSCOPE_IMAGE_MODEL=qwen-image
DASHSCOPE_IMAGE_SIZE=1024*1024

STORY_ANALYSIS_PROVIDER=deepseek
STORY_ANALYSIS_API_KEY=你的DeepSeekKey
STORY_ANALYSIS_BASE_URL=https://api.deepseek.com
STORY_ANALYSIS_MODEL=deepseek-v4-flash
STORY_ANALYSIS_MAX_DURATION_SECONDS=15

VIDEO_PROVIDER=deepseek-remotion
DEEPSEEK_API_KEY=你的DeepSeekKey
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
VIDEO_DURATION_SECONDS=12
```

`VIDEO_DURATION_SECONDS` 只作为视频适配器 fallback；正常任务的最终时长来自故事分析阶段返回的 `recommended_duration_seconds`。`STORY_ANALYSIS_MAX_DURATION_SECONDS` 是短视频保护上限，避免大模型把任务规划成过长视频。

启动命令不变：

```bash
cd multi_agent_story_video/backend
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

检查配置：

```text
GET /api/runtime-config
```

期望看到：

```json
{
  "story_analysis_provider": "deepseek",
  "story_analysis_model": "deepseek-v4-flash",
  "image_provider": "dashscope",
  "image_model": "qwen-image",
  "video_provider": "deepseek-remotion",
  "video_model": "deepseek-v4-flash",
  "asset_file_extension": "png",
  "video_file_extension": "mp4",
  "story_analysis_api_key_configured": true,
  "dashscope_api_key_configured": true,
  "deepseek_api_key_configured": true
}
```

生成视频会调用 DeepSeek 生成时间线 JSON，然后本地用 ffmpeg 把图片资产合成为：

```text
backend/generated_assets/<task_id>/final_video.mp4
```

## API

健康检查：

```text
GET /health
```

创建创意任务：

```text
POST /api/creative-tasks
```

请求体：

```json
{
  "user_prompt": "黄昏的赛博城市里，女侦探林岚穿着灰色风衣，追踪一个戴银色面具的神秘人。"
}
```

查询任务：

```text
GET /api/creative-tasks/{task_id}
```

重试任务：

```text
POST /api/creative-tasks/{task_id}/retry
```

基于创意任务生成视频：

```text
POST /api/creative-tasks/{task_id}/generate-video
```

直接创建视频任务：

```text
POST /api/video-tasks
```

重试直接视频任务：

```text
POST /api/video-tasks/{task_id}/retry
```

## 当前边界

- 默认图片资产是本地生成的 mock SVG；配置 `IMAGE_PROVIDER=openai` 后会通过 OpenAI 兼容 Images API 调用 GPT-Image-2，配置 `IMAGE_PROVIDER=dashscope` 后会通过千问 / DashScope 生成 PNG。
- 默认视频是本地 mock MP4；配置 `VIDEO_PROVIDER=deepseek-remotion` 后会通过 DeepSeek 规划时间线并用 ffmpeg 合成真实 MP4。
- 任务存储是内存字典，服务重启后任务会丢失。
- H5/Remotion-style 方案不是视频模型直接生成动态内容，而是用图片资产、时间线和本地渲染合成视频。
