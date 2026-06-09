# Story2Video Context

Story2Video 将故事文本转成结构化创作规划、图片资产和短视频。这个词汇表固定 PRD、后端 schema 和后续规划文档中的产品语言。

## Language

**Story**:
用户输入的叙事源文本，用来生成视觉资产和视频。
_Avoid_: input copy, script text, prompt text

**Event Flow**:
从 Story 中抽取出的关键事件序列。
_Avoid_: plot list, beats, story outline

**Story Facts**:
从 Story 中归一化出的事实集合，包括角色、背景、时间、天气、情绪、核心动作、视觉风格和目标时长。
_Avoid_: analysis result, parsed story

**Character**:
需要在生成资产中保持一致的可视人物或角色。
_Avoid_: actor, persona, figure

**Character Card**:
Character 的稳定视觉和行为描述。
_Avoid_: character bible, role profile

**Scene**:
Story 或 Shot 发生的物理环境。
_Avoid_: background, location card

**Scene Card**:
Scene 的稳定描述，包括地点、时间、天气、光线、色彩和关键环境元素。
_Avoid_: environment bible, background card

**Shot**:
一个计划中的视频单元，包含时长、动作、运镜、构图、情绪和资产引用。
_Avoid_: frame, clip, storyboard item

**Storyboard**:
用于生成最终视频的有序 Shot 集合。
_Avoid_: shot list, script

**Image Prompt**:
用于生成特定 Image Asset 的模型可用提示词。
_Avoid_: prompt text, generation instruction

**Image Asset**:
Storyboard 或 Final Video 使用的已生成视觉文件。
_Avoid_: picture, still, render

**Final Video**:
由 Shot 和 Image Asset 合成出的 MP4 输出。
_Avoid_: reel, movie, preview
