# Story2Video AI Director - PRD

## 1. 产品目标

用户输入一个故事、小说章节、剧本或创意想法，系统自动生成可预览的视频资产链路：

```text
故事文本
 -> 事件流分析
 -> 角色设定
 -> 场景设定
 -> 分镜设计
 -> GPT-Image-2 图片提示词
 -> 镜头图片
 -> 图片运镜视频
```

最终输出：

- MP4 视频文件
- 分镜 JSON
- 角色 JSON
- 场景 JSON
- 镜头图片资产

目标用户：

- 短视频创作者
- AI 动画创作者
- 小说推文作者
- 自媒体团队
- 广告创意团队

## 2. MVP 范围

### 输入

MVP 输入是一段故事文本，例如：

> 一个年轻的剑客来到雪山寻找失踪的师父。

### 输出

1. **事件流**：故事中的关键事件、顺序、动作目标。
2. **角色卡**：角色名称、身份、外观、服装、性格、标志物。
3. **场景卡**：场景名称、地点、时间、天气、光线、风格。
4. **分镜**：镜头编号、景别、运镜、时长、构图、行动描述。
5. **图片**：由 GPT-Image-2 生成的镜头图或镜头背景图。
6. **视频**：FFmpeg / MoviePy 将图片、运镜、转场合成为 MP4。

### 当前 MVP 边界

- 优先完成 6-15 秒、3 个镜头的短视频闭环。
- 第一阶段最多抽取 2 个主要可视角色。
- 每个直接视频任务生成角色资产和 3 张分镜背景图，再合成最终视频。
- 默认本地 mock 可跑通完整流程；真实图片使用 OpenAI 兼容 `/images/generations` 接口调用 GPT-Image-2。

### 非目标

- AI 配音
- AI 音乐
- 角色 LoRA / DreamBooth 一致性训练
- 多分钟长视频或电影级生成
- 复杂多场景长篇剧情编排

## 3. 成功指标

- 单段故事输入后，MVP 在 5 分钟内完成 6-15 秒视频生成。
- 生成任务至少包含 3 个分镜。
- 每个分镜都有景别、运镜、时长、构图和图片 Prompt。
- 角色、场景、分镜、图片、视频均能在 API 响应中追踪到来源字段。
- 用户对首版视频结果满意度达到 4/5。

## 4. Agent 架构

```text
Story
  │
  ▼
Story Analyst
  │
  ▼
Character Agent
  │
  ▼
Scene Agent
  │
  ▼
Storyboard Agent
  │
  ▼
Prompt Agent
  │
  ▼
Image Agent
  │
  ▼
Video Builder
```

## 5. Agent 职责

| Agent | 核心职责 | 输入 | 输出 |
| --- | --- | --- | --- |
| Story Analyst | 拆分事件流，识别主要人物、场景、时间、情绪、核心动作和推荐时长。 | 故事文本 | 事件 JSON / 故事事实 JSON |
| Character Agent | 固定角色描述，生成后续图片和视频都应遵守的角色设定。 | 故事事实 JSON | 角色 JSON |
| Scene Agent | 提取场景信息，固定地点、时间、天气、光线、色彩和关键环境元素。 | 故事事实 JSON | 场景 JSON |
| Storyboard Agent | 生成分镜，明确景别、运镜、时长、构图、动作和引用资产。 | 故事事实、角色 JSON、场景 JSON | 分镜 JSON |
| Prompt Agent | 将分镜转换为 GPT-Image-2 可用 Prompt，并补充负面约束。 | 分镜 JSON、角色 JSON、场景 JSON | 图片 Prompt JSON |
| Image Agent | 调用 GPT-Image-2 生成镜头图片或镜头背景图，并记录模型和文件路径。 | 图片 Prompt JSON | 图片资产 JSON |
| Video Builder | 使用 FFmpeg / MoviePy 将图片、运镜和转场合成为视频。 | 分镜 JSON、图片资产 JSON | MP4 视频资产 JSON |

## 6. 输出数据契约

### Story Analyst 输出

```json
{
  "events": [
    {
      "event_id": "event_001",
      "order": 1,
      "summary": "主角进入雪山",
      "characters": ["主角"],
      "location": "雪山",
      "action": "寻找师父"
    }
  ],
  "characters": [
    {
      "name": "年轻剑客",
      "role": "主角",
      "traits": ["年轻", "执着"]
    }
  ],
  "background": "雪山",
  "time_of_day": "未明确",
  "weather": "雪",
  "mood": "孤独、紧张",
  "core_action": "寻找失踪的师父",
  "visual_style": "cinematic concept art",
  "recommended_duration_seconds": 12
}
```

### Character Agent 输出

```json
{
  "character_id": "char_001",
  "name": "年轻剑客",
  "role": "主角",
  "appearance": "清晰可辨的主角轮廓",
  "outfit": "符合雪山环境的剑客服装",
  "signature_props": ["长剑"],
  "personality": "执着、警觉",
  "visual_style": "cinematic concept art",
  "negative_prompt": "extra limbs, inconsistent face, different outfit"
}
```

### Scene Agent 输出

```json
{
  "environment_id": "env_001",
  "name": "雪山",
  "location": "雪山山道",
  "time_of_day": "未明确",
  "weather": "雪",
  "lighting": "冷色自然光",
  "palette": ["mist gray", "snow white", "cold blue"],
  "key_elements": ["山道", "积雪", "远处山峰"],
  "visual_style": "cinematic concept art"
}
```

### Storyboard Agent 输出

```json
{
  "shot_id": "shot_001",
  "order": 1,
  "title": "进入雪山",
  "duration_seconds": 4,
  "shot_size": "wide shot",
  "camera": "slow tracking shot",
  "composition": "主角位于画面三分线，远处雪山压迫感强",
  "characters": ["char_001"],
  "environment_id": "env_001",
  "action": "年轻剑客走入雪山山道",
  "mood": "孤独、紧张",
  "reference_assets": []
}
```

### Prompt Agent 输出

```json
{
  "prompt_id": "prompt_shot_001",
  "target_type": "shot_background",
  "shot_id": "shot_001",
  "prompt": "Wide cinematic background plate for shot 1...",
  "negative_prompt": "characters, people, readable text, subtitles"
}
```

### Image Agent 输出

```json
{
  "asset_id": "asset_001",
  "asset_type": "shot_background",
  "file_path": "task_xxx/asset_001.png",
  "url": "/generated-assets/task_xxx/asset_001.png",
  "model_provider": "openai",
  "model_name": "gpt-image-2",
  "qa_status": "passed"
}
```

### Video Builder 输出

```json
{
  "title": "Story Video",
  "duration_seconds": 12,
  "file_path": "task_xxx/final_video.mp4",
  "url": "/generated-assets/task_xxx/final_video.mp4",
  "model_provider": "openai-h5",
  "model_name": "gpt-4.1-mini"
}
```

## 7. 当前实现映射

当前代码已经覆盖以下能力：

- `POST /api/creative-tasks`：生成故事事实、角色、场景、图片资产，不立即生成最终视频。
- `POST /api/creative-tasks/{task_id}/generate-video`：基于已生成图片资产继续生成最终视频。
- `POST /api/video-tasks`：直接执行故事分析、2.5D 图片资产生成和最终视频合成。
- `POST /api/video-tasks/{task_id}/retry`：重试直接视频任务。
- `GET /api/runtime-config`：查看运行时 provider 和模型配置，不暴露 API Key。

当前 provider 边界：

- 图片：`mock`、`openai`、`openai-chat`、`dashscope`。
- 故事分析：`heuristic`、`openai`、`deepseek`。
- 视频：`mock`、`openai-h5`、`deepseek-remotion`、`dashscope`。

当前实现状态：

- `StoryFacts` 已包含可追踪 `events` 字段，Story Analyst 输出事件流 JSON。
- `Shot` 已包含 `shot_size` 和 `composition` 字段，Storyboard Agent 输出景别和构图。
- `PromptSpec` 已包含 `shot_id` 字段，Prompt Agent 能按分镜粒度追踪图片 Prompt。
- Video Builder 当前以 FFmpeg / H5 时间线方式合成 MP4；MoviePy 是可选实现路径，不是当前默认路径。

## 8. 验收标准

- 输入空故事文本时返回校验错误。
- 创建图片任务时至少返回故事事实、角色设定、场景设定和图片资产。
- 创建直接视频任务时返回 3 个分镜、图片资产、视频片段和最终 MP4。
- 每个 Agent 的输出可序列化为 JSON，且下游 Agent 不依赖自然语言说明继续工作。
- Story Analyst 必须输出可追踪事件流 JSON。
- Storyboard Agent 必须输出景别、运镜、时长和构图字段。
- GPT-Image-2 请求必须走 OpenAI 兼容 `/images/generations`，默认请求体包含 `model`、`prompt`、`size`；`quality` 和 `output_format` 仅在中转站支持且环境变量显式配置时追加。
- 运行时配置接口不得返回任何 API Key 原文。

## 9. 风险和待确认问题

- **角色一致性**：MVP 通过角色 JSON 和 Prompt 约束维持一致性，不做模型训练。
- **镜头连续性**：当前以同一角色卡、场景卡和分镜引用资产控制连续性，后续需要增加自动视觉 QA。
- **真实视频质量**：FFmpeg / MoviePy 的图片运镜适合 MVP，复杂动作需要接入更强的视频生成模型。
- **长视频扩展**：3-5 分钟视频不属于当前 MVP，需要先解决多段剧情规划、角色一致性和任务队列。
