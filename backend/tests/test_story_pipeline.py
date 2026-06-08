from pathlib import Path

import pytest

from app.image_adapters import MockImageGenerationAdapter
from app.schemas import StoryCharacter, StoryFacts
from app.service import StoryTaskService
from app.video_adapters import MockVideoGenerationAdapter


class FakeStoryAnalysisAdapter:
    provider = "fake"
    model_name = "unit-test-story-analyzer"

    def analyze(self, user_prompt: str) -> StoryFacts:
        return StoryFacts(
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
        self.calls: list[dict[str, int | None]] = []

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
        self.calls.append({"duration_seconds": duration_seconds})
        super().generate(
            asset_root,
            relative_path,
            prompt,
            reference_image_url,
            reference_image_path,
            reference_image_paths,
            duration_seconds=duration_seconds,
        )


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
    assert video_adapter.calls[0]["duration_seconds"] == 17
    assert video_task.final_video is not None
    assert video_task.final_video.duration_seconds == 17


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
