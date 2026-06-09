from pathlib import Path

import pytest

from app.agents import UpstreamStoryAnalysisError
from app.image_adapters import MockImageGenerationAdapter
from app.schemas import StoryCharacter, StoryEvent, StoryFacts
from app.service import StoryTaskService
from app.video_adapters import MockVideoGenerationAdapter


class FakeStoryAnalysisAdapter:
    provider = "fake"
    model_name = "unit-test-story-analyzer"

    def analyze(self, user_prompt: str) -> StoryFacts:
        return StoryFacts(
            events=[
                StoryEvent(
                    event_id="event_001",
                    order=1,
                    summary="林岚进入雨夜赛博城市街道",
                    characters=["林岚"],
                    location="雨夜赛博城市街道",
                    action="进入场景",
                ),
                StoryEvent(
                    event_id="event_002",
                    order=2,
                    summary="林岚发现神秘人的踪迹",
                    characters=["林岚", "神秘人"],
                    location="雨夜赛博城市街道",
                    action="发现目标",
                ),
                StoryEvent(
                    event_id="event_003",
                    order=3,
                    summary="林岚继续追踪神秘人",
                    characters=["林岚", "神秘人"],
                    location="雨夜赛博城市街道",
                    action="林岚穿过街道并追踪神秘人",
                ),
            ],
            characters=[
                StoryCharacter(name="林岚", role="女侦探", traits=["灰色风衣"]),
                StoryCharacter(name="神秘人", role="神秘人", traits=["银色面具"]),
            ],
            background="雨夜赛博城市街道",
            time_of_day="雨夜",
            weather="雨",
            mood="悬疑危险",
            core_action="林岚穿过街道并追踪神秘人",
            visual_style="cinematic cyberpunk",
            recommended_duration_seconds=17,
            duration_reason="两名角色、追踪动作和三个节奏节点需要 17 秒。",
        )


class CapturingVideoAdapter(MockVideoGenerationAdapter):
    def __init__(self) -> None:
        self.calls: list[dict[str, int | None | str | list[Path] | None]] = []

    def generate(
        self,
        asset_root: Path,
        relative_path: str,
        prompt: str,
        reference_image_url: str | None = None,
        reference_image_path: Path | None = None,
        reference_image_paths: list[Path] | None = None,
        duration_seconds: int | None = None,
    ) -> None:
        self.calls.append(
            {
                "duration_seconds": duration_seconds,
                "prompt": prompt,
                "reference_image_path": reference_image_path,
                "reference_image_paths": reference_image_paths,
            }
        )
        super().generate(
            asset_root,
            relative_path,
            prompt,
            reference_image_url,
            reference_image_path,
            reference_image_paths,
            duration_seconds=duration_seconds,
        )


class FailingStoryAnalysisAdapter:
    provider = "fake"
    model_name = "failing-story-analyzer"

    def analyze(self, user_prompt: str) -> StoryFacts:
        raise UpstreamStoryAnalysisError("Story analysis response did not include choices")


def test_create_story_task_generates_structured_assets(tmp_path: Path) -> None:
    service = StoryTaskService(
        asset_root=tmp_path,
        image_adapter=MockImageGenerationAdapter(),
        video_adapter=MockVideoGenerationAdapter(),
    )

    task = service.create_task(
        "黄昏的赛博城市里，女侦探林岚穿着灰色风衣，"
        "追踪一个戴银色面具的神秘人。雨水打在霓虹灯牌上，街道空旷而危险。"
    )

    assert task.current_stage == "image_qa_passed"
    assert task.story_facts is not None
    assert task.story_facts.time_of_day == "黄昏"
    assert task.story_facts.events
    assert task.story_facts.events[0].event_id == "event_001"
    assert task.story_facts.events[0].order == 1
    assert task.story_facts.events[0].action
    assert task.story_facts.characters[0].name == "林岚"
    assert task.story_facts.characters[0].role == "女侦探"
    assert len(task.character_bibles) == 2
    assert len(task.environment_bibles) == 1

    turnaround_assets = [
        asset for asset in task.image_assets if asset.asset_type == "character_turnaround_sheet"
    ]
    assert len(turnaround_assets) == 2
    assert "front view, side view, back view in one image" in turnaround_assets[0].prompt
    assert "{character.visual_style}" not in turnaround_assets[0].prompt
    assert "cinematic cyberpunk" in turnaround_assets[0].prompt
    assert any(asset.asset_type == "background" for asset in task.image_assets)
    assert all((tmp_path / asset.file_path).exists() for asset in task.image_assets)

    assert task.shot_list == []
    assert task.final_video is None
    assert task.need_human_review is False
    assert task.audit_log[-1].stage == "image_qa_passed"

    video_task = service.generate_video(task.task_id)

    assert len(video_task.shot_list) == 3
    assert video_task.final_video is not None
    assert video_task.final_video.duration_seconds == 12
    assert video_task.final_video.url == f"/generated-assets/{task.task_id}/final_video.mp4"
    assert video_task.final_video.file_path == f"{task.task_id}/final_video.mp4"
    assert video_task.final_video.model_provider == "mock"
    assert video_task.final_video.model_name == "local-mock-video"
    reel_file = tmp_path / video_task.final_video.file_path
    assert reel_file.exists()
    assert reel_file.read_bytes() == b"mock video bytes"
    assert video_task.audit_log[-1].stage == "finalized"


def test_story_analyzer_duration_drives_storyboard_and_final_video(tmp_path: Path) -> None:
    video_adapter = CapturingVideoAdapter()
    service = StoryTaskService(
        asset_root=tmp_path,
        image_adapter=MockImageGenerationAdapter(),
        video_adapter=video_adapter,
        story_analyzer=FakeStoryAnalysisAdapter(),
    )

    task = service.create_task("林岚在雨夜赛博城市追踪神秘人。")
    video_task = service.generate_video(task.task_id)

    assert video_task.story_facts is not None
    assert video_task.story_facts.recommended_duration_seconds == 17
    assert video_task.story_facts.duration_reason.startswith("两名角色")
    assert [shot.duration_seconds for shot in video_task.shot_list] == [6, 6, 5]
    assert all(shot.shot_size for shot in video_task.shot_list)
    assert all(shot.composition for shot in video_task.shot_list)
    assert video_adapter.calls[0]["duration_seconds"] == 17
    assert video_task.final_video is not None
    assert video_task.final_video.duration_seconds == 17


def test_create_video_task_generates_2_5d_assets_and_final_video(tmp_path: Path) -> None:
    video_adapter = CapturingVideoAdapter()
    service = StoryTaskService(
        asset_root=tmp_path,
        image_adapter=MockImageGenerationAdapter(),
        video_adapter=video_adapter,
        story_analyzer=FakeStoryAnalysisAdapter(),
    )

    task = service.create_video_task("林岚在雨夜赛博城市追踪神秘人。")

    assert task.current_stage == "finalized"
    assert task.story_facts is not None
    assert len(task.image_assets) >= 5
    assert len(task.image_prompts) >= 5
    shot_backgrounds = [
        asset for asset in task.image_assets if asset.asset_type == "shot_background"
    ]
    assert len(shot_backgrounds) == 3
    assert all(asset.file_path.startswith(f"{task.task_id}/shot_") for asset in shot_backgrounds)
    assert len(task.shot_list) == 3
    assert task.shot_list[0].shot_size == "medium shot"
    assert task.shot_list[0].composition
    shot_prompts = [
        prompt for prompt in task.image_prompts if prompt.target_type == "shot_background"
    ]
    assert [prompt.shot_id for prompt in shot_prompts] == [
        shot.shot_id for shot in task.shot_list
    ]
    assert [prompt.prompt_id for prompt in shot_prompts] == [
        f"prompt_{shot.shot_id}" for shot in task.shot_list
    ]
    assert task.video_clips[0].preview_asset_id == shot_backgrounds[0].asset_id
    assert video_adapter.calls[0]["duration_seconds"] == 17
    assert video_adapter.calls[0]["reference_image_path"] == tmp_path / shot_backgrounds[0].file_path
    assert video_adapter.calls[0]["reference_image_paths"]
    assert len(video_adapter.calls[0]["reference_image_paths"]) == len(task.image_assets)
    assert "林岚" in str(video_adapter.calls[0]["prompt"])
    assert task.final_video is not None
    assert task.final_video.file_path == f"{task.task_id}/final_video.mp4"
    assert (tmp_path / task.final_video.file_path).read_bytes() == b"mock video bytes"


def test_create_video_task_falls_back_when_story_analysis_response_is_malformed(
    tmp_path: Path,
) -> None:
    video_adapter = CapturingVideoAdapter()
    service = StoryTaskService(
        asset_root=tmp_path,
        image_adapter=MockImageGenerationAdapter(),
        video_adapter=video_adapter,
        story_analyzer=FailingStoryAnalysisAdapter(),
    )

    task = service.create_video_task("黄昏的城市里，主角穿过空旷街道。")

    assert task.current_stage == "finalized"
    assert task.story_facts is not None
    assert task.story_facts.background == "城市街道"
    assert task.audit_log[1].stage == "story_analysis_fallback"
    assert "本地规则" in task.audit_log[1].message
    assert task.final_video is not None
    assert len(task.image_assets) == len(task.character_bibles) + 3
    assert len([asset for asset in task.image_assets if asset.asset_type == "shot_background"]) == 3


def test_create_story_task_rejects_empty_prompt(tmp_path: Path) -> None:
    service = StoryTaskService(asset_root=tmp_path, image_adapter=MockImageGenerationAdapter())

    with pytest.raises(ValueError, match="user prompt is required"):
        service.create_task("   ")


def test_generate_video_recovers_task_from_existing_assets(tmp_path: Path) -> None:
    task_id = "task_existing"
    task_dir = tmp_path / task_id
    task_dir.mkdir()
    for index in range(1, 4):
        (task_dir / f"asset_{index:03d}.png").write_bytes(b"png bytes")
    service = StoryTaskService(
        asset_root=tmp_path,
        image_adapter=MockImageGenerationAdapter(),
        video_adapter=MockVideoGenerationAdapter(),
    )

    task = service.generate_video(task_id)

    assert task.task_id == task_id
    assert len(task.image_assets) == 3
    assert task.final_video is not None
    assert task.final_video.file_path == f"{task_id}/final_video.mp4"
