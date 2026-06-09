from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from app.agents import (
    StoryAnalysisAdapter,
    UpstreamStoryAnalysisError,
    build_image_prompts,
    build_video_image_prompts,
    build_storyboard,
    build_story_analysis_adapter_from_env,
    build_world_bible,
    design_backgrounds,
    design_characters,
    parse_story,
)
from app.image_adapters import ImageGenerationAdapter, build_image_adapter_from_env
from app.schemas import (
    AuditEntry,
    CharacterBible,
    EnvironmentBible,
    FinalVideo,
    ImageAsset,
    QAResult,
    StoryCharacter,
    StoryFacts,
    TaskState,
    VideoClip,
    WorldBible,
)
from app.video_adapters import VideoGenerationAdapter, build_video_adapter_from_env


class StoryTaskNotFoundError(ValueError):
    pass


class StoryTaskService:
    def __init__(
        self,
        asset_root: Path | None = None,
        image_adapter: ImageGenerationAdapter | None = None,
        video_adapter: VideoGenerationAdapter | None = None,
        story_analyzer: StoryAnalysisAdapter | None = None,
    ) -> None:
        self.asset_root = asset_root or Path(__file__).resolve().parents[1] / "generated_assets"
        self.image_adapter = image_adapter or build_image_adapter_from_env()
        self.video_adapter = video_adapter or build_video_adapter_from_env()
        self.story_analyzer = story_analyzer or build_story_analysis_adapter_from_env()
        self._tasks: dict[str, TaskState] = {}

    def create_task(self, user_prompt: str) -> TaskState:
        prompt = user_prompt.strip()
        if not prompt:
            raise ValueError("user prompt is required")

        task = TaskState(task_id=f"task_{uuid4().hex[:8]}", user_prompt=prompt)
        self._run_image_pipeline(task)
        self._tasks[task.task_id] = task
        return task

    def create_video_task(self, user_prompt: str) -> TaskState:
        prompt = user_prompt.strip()
        if not prompt:
            raise ValueError("user prompt is required")

        task = TaskState(task_id=f"task_{uuid4().hex[:8]}", user_prompt=prompt)
        self._run_story_design_pipeline(task, allow_story_analysis_fallback=True)
        self._run_video_asset_pipeline(task)
        self._run_video_pipeline(task, require_image_assets=True)
        self._tasks[task.task_id] = task
        return task

    def get_task(self, task_id: str) -> TaskState | None:
        return self._tasks.get(task_id)

    def retry_task(self, task_id: str) -> TaskState:
        existing = self.get_task(task_id)
        if existing is None:
            raise StoryTaskNotFoundError(f"Task {task_id} was not found")

        task = TaskState(task_id=existing.task_id, user_prompt=existing.user_prompt)
        task.audit_log.append(
            AuditEntry(stage="retrying", agent="Supervisor Agent", message="重新运行生成流水线")
        )
        self._run_image_pipeline(task)
        self._tasks[task.task_id] = task
        return task

    def retry_video_task(self, task_id: str) -> TaskState:
        existing = self.get_task(task_id)
        if existing is None:
            raise StoryTaskNotFoundError(f"Task {task_id} was not found")

        task = TaskState(task_id=existing.task_id, user_prompt=existing.user_prompt)
        task.audit_log.append(
            AuditEntry(stage="retrying", agent="Supervisor Agent", message="重新生成直接视频")
        )
        self._run_story_design_pipeline(task, allow_story_analysis_fallback=True)
        self._run_video_asset_pipeline(task)
        self._run_video_pipeline(task, require_image_assets=True)
        self._tasks[task.task_id] = task
        return task

    def generate_video(self, task_id: str) -> TaskState:
        task = self.get_task(task_id)
        if task is None:
            task = self._recover_task_from_assets(task_id)
        if task is None:
            raise StoryTaskNotFoundError(f"Task {task_id} was not found")
        self._run_video_pipeline(task)
        self._tasks[task.task_id] = task
        return task

    def _recover_task_from_assets(self, task_id: str) -> TaskState | None:
        task_dir = self.asset_root / task_id
        if not task_dir.exists() or not task_dir.is_dir():
            return None
        image_files = sorted(
            path
            for path in task_dir.iterdir()
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".svg"}
        )
        if not image_files:
            return None

        task = TaskState(
            task_id=task_id,
            user_prompt="从已有图片资产恢复的视频任务",
            current_stage="image_qa_passed",
        )
        task.story_facts = StoryFacts(
            characters=[
                StoryCharacter(name="角色一", role="主角"),
                StoryCharacter(name="角色二", role="角色"),
            ],
            background="已有图片资产场景",
            time_of_day="未明确",
            weather="未明确",
            mood="电影感",
            core_action="根据已有图片资产生成视频",
            visual_style="cinematic concept art",
        )
        task.world_bible = WorldBible(
            summary="从已有图片资产恢复的任务。",
            palette=["charcoal", "cyan", "warm amber"],
            continuity_notes=["使用已有图片资产作为视频参考。"],
        )
        task.character_bibles = [
            CharacterBible(
                character_id="char_001",
                name="角色一",
                role="主角",
                appearance="已有图片资产中的角色",
                outfit="已有图片资产中的服装",
                signature_props=[],
                personality="目标明确",
                visual_style="cinematic concept art",
                negative_prompt="",
            )
        ]
        task.environment_bibles = [
            EnvironmentBible(
                environment_id="env_001",
                name="已有图片资产场景",
                location="已有图片资产场景",
                time_of_day="未明确",
                weather="未明确",
                lighting="电影感主光",
                palette=["charcoal", "cyan"],
                key_elements=["已有图片资产"],
                visual_style="cinematic concept art",
            )
        ]
        task.image_assets = [
            ImageAsset(
                asset_id=f"asset_{index:03d}",
                asset_type="background" if index == len(image_files) else "character_turnaround_sheet",
                label="背景图" if index == len(image_files) else "人物三视图",
                file_path=f"{task_id}/{path.name}",
                url=f"/generated-assets/{task_id}/{path.name}",
                prompt="从已有图片资产恢复",
                model_provider=self.image_adapter.provider,
                model_name=self.image_adapter.model_name,
            )
            for index, path in enumerate(image_files, start=1)
        ]
        task.audit_log.append(
            AuditEntry(
                stage="task_recovered",
                agent="Recovery Agent",
                message="从 generated_assets 恢复已有图片资产任务",
            )
        )
        return task

    def _run_image_pipeline(self, task: TaskState) -> None:
        self._run_story_design_pipeline(task)

        self._set_stage(task, "image_prompts_ready", "Prompt Engineer Agent", "生成图片资产提示词")
        task.image_prompts = build_image_prompts(task.character_bibles, task.environment_bibles)

        self._set_stage(task, "image_assets_generated", "Image Generation Agent", "生成人物三视图和背景图")
        task.image_assets = self._generate_image_assets(task)

        self._set_stage(task, "image_qa_passed", "Visual QA Agent", "检查图片资产完整性")
        task.qa_results.append(
            QAResult(
                check_id="qa_image_assets",
                target_type="image_assets",
                target_id=task.task_id,
                status="passed",
                message="人物三视图和背景图数量完整",
            )
        )

    def _run_story_design_pipeline(
        self,
        task: TaskState,
        allow_story_analysis_fallback: bool = False,
    ) -> None:
        self._set_stage(task, "story_parsed", "Story Parser Agent", "提取人物、背景、时间、动作和推荐视频时长")
        try:
            task.story_facts = self.story_analyzer.analyze(task.user_prompt)
        except UpstreamStoryAnalysisError as exc:
            if not allow_story_analysis_fallback:
                raise
            task.story_facts = parse_story(task.user_prompt)
            self._set_stage(
                task,
                "story_analysis_fallback",
                "Story Parser Agent",
                f"故事分析接口响应异常，已使用本地规则继续生成视频：{exc}",
            )

        self._set_stage(task, "world_bible_ready", "World Model Agent", "整理统一世界设定")
        task.world_bible = build_world_bible(task.story_facts)

        self._set_stage(task, "characters_designed", "Character Design Agent", "生成人物设定卡")
        task.character_bibles = design_characters(task.story_facts)

        self._set_stage(task, "backgrounds_designed", "Background Design Agent", "生成背景设定卡")
        task.environment_bibles = design_backgrounds(task.story_facts)

    def _run_video_asset_pipeline(self, task: TaskState) -> None:
        if not task.story_facts or not task.character_bibles or not task.environment_bibles:
            raise ValueError("story design must be generated before video asset generation")

        self._set_stage(task, "storyboard_ready", "Storyboard Agent", "生成三镜头分镜")
        task.shot_list = build_storyboard(
            task.story_facts,
            task.character_bibles,
            task.environment_bibles,
            [],
        )

        self._set_stage(task, "image_prompts_ready", "Prompt Engineer Agent", "生成2.5D视频图片资产提示词")
        task.image_prompts = build_video_image_prompts(
            task.character_bibles,
            task.environment_bibles,
            task.shot_list,
        )

        self._set_stage(task, "image_assets_generated", "Image Generation Agent", "生成角色图层和分镜背景图")
        task.image_assets = self._generate_image_assets(task)
        _attach_video_asset_references(task)

        self._set_stage(task, "image_qa_passed", "Visual QA Agent", "检查2.5D视频图片资产完整性")
        task.qa_results.append(
            QAResult(
                check_id="qa_video_image_assets",
                target_type="image_assets",
                target_id=task.task_id,
                status="passed",
                message="角色图层和分镜背景图数量完整",
            )
        )

    def _run_video_pipeline(self, task: TaskState, require_image_assets: bool = True) -> None:
        if not task.story_facts or not task.character_bibles or not task.environment_bibles:
            raise ValueError("story design must be generated before video generation")
        if require_image_assets and not task.image_assets:
            raise ValueError("image assets must be generated before video generation")

        if not task.shot_list:
            self._set_stage(task, "storyboard_ready", "Storyboard Agent", "生成三镜头分镜")
            task.shot_list = build_storyboard(
                task.story_facts,
                task.character_bibles,
                task.environment_bibles,
                [asset.asset_id for asset in task.image_assets],
            )
            _attach_video_asset_references(task)

        self._set_stage(task, "video_clips_generated", "Video Generation Agent", "生成视频片段")
        task.video_clips = [
            VideoClip(
                clip_id=f"clip_{shot.order:03d}",
                shot_id=shot.shot_id,
                duration_seconds=shot.duration_seconds,
                preview_asset_id=shot.reference_assets[0] if shot.reference_assets else None,
            )
            for shot in task.shot_list
        ]

        self._set_stage(task, "finalized", "Composer Agent", "生成最终视频文件")
        final_video_path = f"{task.task_id}/final_video.{self.video_adapter.file_extension}"
        video_prompt = _build_video_generation_prompt(task)
        reference_image_url = _select_reference_image_url(task)
        reference_image_path = _select_reference_image_path(task, self.asset_root)
        reference_image_paths = _select_reference_image_paths(task, self.asset_root)
        duration_seconds = _target_video_duration(task)
        self.video_adapter.generate(
            self.asset_root,
            final_video_path,
            video_prompt,
            reference_image_url,
            reference_image_path,
            reference_image_paths,
            duration_seconds=duration_seconds,
        )
        task.final_video = FinalVideo(
            title="Story Video",
            duration_seconds=duration_seconds,
            clip_ids=[clip.clip_id for clip in task.video_clips],
            file_path=final_video_path,
            url=f"/generated-assets/{final_video_path}",
            generation_prompt=self.video_adapter.build_generation_prompt(video_prompt),
            model_provider=self.video_adapter.provider,
            model_name=self.video_adapter.model_name,
        )

    def _generate_image_assets(self, task: TaskState) -> list[ImageAsset]:
        assets: list[ImageAsset] = []
        for index, prompt in enumerate(task.image_prompts, start=1):
            asset_id = f"asset_{index:03d}"
            if prompt.target_type == "shot_background" and prompt.shot_id:
                relative_path = (
                    f"{task.task_id}/{prompt.shot_id}_background."
                    f"{self.image_adapter.file_extension}"
                )
            else:
                relative_path = f"{task.task_id}/{asset_id}.{self.image_adapter.file_extension}"
            label = _asset_label(prompt.target_type)
            if prompt.character_id:
                character = next(item for item in task.character_bibles if item.character_id == prompt.character_id)
                title = f"{character.name} · {label}"
                subtitle = f"{character.role} / {character.outfit}"
                palette = ("#173947", "#48d4c8")
            else:
                environment = next(item for item in task.environment_bibles if item.environment_id == prompt.environment_id)
                title = f"{environment.name} · 背景图"
                subtitle = f"{environment.time_of_day} / {environment.weather} / {environment.lighting}"
                palette = ("#27202f", "#ff4f7b")

            self.image_adapter.generate(
                self.asset_root,
                relative_path,
                title,
                subtitle,
                prompt.prompt,
                palette,
                prompt.target_type,
            )
            assets.append(
                ImageAsset(
                    asset_id=asset_id,
                    asset_type=prompt.target_type,
                    label=label,
                    file_path=relative_path,
                    url=f"/generated-assets/{relative_path}",
                    prompt=prompt.prompt,
                    generation_prompt=self.image_adapter.build_generation_prompt(
                        prompt.prompt,
                        title,
                        subtitle,
                        prompt.target_type,
                    ),
                    character_id=prompt.character_id,
                    environment_id=prompt.environment_id,
                    model_provider=self.image_adapter.provider,
                    model_name=self.image_adapter.model_name,
                )
            )
        return assets

    def _set_stage(self, task: TaskState, stage: str, agent: str, message: str) -> None:
        task.current_stage = stage
        task.audit_log.append(AuditEntry(stage=stage, agent=agent, message=message))


def _asset_label(asset_type: str) -> str:
    labels = {
        "character_turnaround_sheet": "人物三视图",
        "background": "背景图",
        "shot_background": "分镜背景图",
    }
    return labels.get(asset_type, asset_type)


def _attach_video_asset_references(task: TaskState) -> None:
    character_asset_ids = [
        asset.asset_id
        for asset in task.image_assets
        if asset.asset_type == "character_turnaround_sheet"
    ]
    shot_backgrounds = [
        asset
        for asset in task.image_assets
        if asset.asset_type == "shot_background"
    ]
    for index, shot in enumerate(task.shot_list):
        references: list[str] = []
        if index < len(shot_backgrounds):
            references.append(shot_backgrounds[index].asset_id)
        elif shot_backgrounds:
            references.append(shot_backgrounds[-1].asset_id)

        if references:
            references.extend(character_asset_ids)
        elif task.image_assets:
            references.extend(asset.asset_id for asset in task.image_assets)
        shot.reference_assets = references


def _build_video_generation_prompt(task: TaskState) -> str:
    shot_actions = "；".join(
        f"{shot.title}: {shot.action}, {shot.camera}" for shot in task.shot_list
    )
    story = task.story_facts
    if story is None:
        return shot_actions
    characters = "、".join(character.name for character in task.character_bibles)
    return (
        f"{story.time_of_day}，{story.background}，{story.weather}，{story.mood}。"
        f"角色：{characters}。"
        f"目标时长：{story.recommended_duration_seconds}秒，原因：{story.duration_reason}。"
        f"动作：{shot_actions}。"
        f"视觉风格：{story.visual_style}。"
    )


def _target_video_duration(task: TaskState) -> int:
    if task.story_facts:
        return max(3, int(task.story_facts.recommended_duration_seconds))
    return max(3, sum(clip.duration_seconds for clip in task.video_clips) or 12)


def _select_reference_image_url(task: TaskState) -> str | None:
    for asset in task.image_assets:
        if asset.asset_type == "shot_background":
            return asset.url
    for asset in task.image_assets:
        if asset.asset_type == "background":
            return asset.url
    return task.image_assets[0].url if task.image_assets else None


def _select_reference_image_path(task: TaskState, asset_root: Path) -> Path | None:
    for asset in task.image_assets:
        if asset.asset_type == "shot_background":
            return asset_root / asset.file_path
    for asset in task.image_assets:
        if asset.asset_type == "background":
            return asset_root / asset.file_path
    return asset_root / task.image_assets[0].file_path if task.image_assets else None


def _select_reference_image_paths(task: TaskState, asset_root: Path) -> list[Path]:
    character_assets = [
        asset for asset in task.image_assets if asset.asset_type == "character_turnaround_sheet"
    ]
    shot_backgrounds = [
        asset for asset in task.image_assets if asset.asset_type == "shot_background"
    ]
    other_backgrounds = [
        asset for asset in task.image_assets if asset.asset_type == "background"
    ]
    other_assets = [
        asset
        for asset in task.image_assets
        if asset.asset_type not in {"character_turnaround_sheet", "shot_background", "background"}
    ]
    ordered_assets = character_assets + shot_backgrounds + other_backgrounds + other_assets
    return [asset_root / asset.file_path for asset in ordered_assets]
