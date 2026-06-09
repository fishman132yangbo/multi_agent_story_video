import os

os.environ["DISABLE_LOCAL_ENV"] = "1"
for key in (
    "IMAGE_PROVIDER",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_IMAGE_ENDPOINT",
    "OPENAI_IMAGE_MODEL",
    "OPENAI_IMAGE_SIZE",
    "OPENAI_STORY_MODEL",
    "OPENAI_VIDEO_API_KEY",
    "OPENAI_VIDEO_BASE_URL",
    "OPENAI_VIDEO_MODEL",
    "VIDEO_PROVIDER",
    "STORY_ANALYSIS_PROVIDER",
    "STORY_ANALYSIS_API_KEY",
    "STORY_ANALYSIS_BASE_URL",
    "STORY_ANALYSIS_MODEL",
    "STORY_ANALYSIS_MAX_DURATION_SECONDS",
    "DASHSCOPE_VIDEO_MODEL",
    "DASHSCOPE_VIDEO_RESOLUTION",
    "DASHSCOPE_VIDEO_DURATION",
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_MODEL",
    "VIDEO_DURATION_SECONDS",
):
    os.environ.pop(key, None)

from fastapi.testclient import TestClient

from app.main import app, load_local_env, story_service


client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_runtime_config_endpoint_does_not_expose_secret_values() -> None:
    response = client.get("/api/runtime-config")

    assert response.status_code == 200
    payload = response.json()
    assert payload["image_provider"] == "mock"
    assert payload["image_model"] == "local-svg"
    assert payload["video_provider"] == "mock"
    assert payload["video_model"] == "local-mock-video"
    assert payload["story_analysis_provider"] == "heuristic"
    assert payload["story_analysis_model"] == "local-rules"
    assert payload["story_analysis_max_duration_seconds"] == 12
    assert payload["story_analysis_api_key_configured"] is False
    assert payload["deepseek_api_key_configured"] is False
    assert payload["openai_api_key_configured"] is False
    assert "api_key" not in payload


def test_load_local_env_overrides_previous_project_environment(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://sharedchat.cc/v1")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "IMAGE_PROVIDER=openai",
                "OPENAI_API_KEY=test-key",
                "OPENAI_IMAGE_ENDPOINT=chat_completions",
                "OPENAI_IMAGE_MODEL=gpt-image-2",
                "OPENAI_STORY_MODEL=gpt-4.1-mini",
            ]
        ),
        encoding="utf-8",
    )

    load_local_env(env_file)

    assert "OPENAI_BASE_URL" not in os.environ
    assert os.environ["IMAGE_PROVIDER"] == "openai"
    assert os.environ["OPENAI_API_KEY"] == "test-key"
    assert os.environ["OPENAI_IMAGE_ENDPOINT"] == "chat_completions"
    assert os.environ["OPENAI_STORY_MODEL"] == "gpt-4.1-mini"


def test_create_and_get_creative_task() -> None:
    create_response = client.post(
        "/api/creative-tasks",
        json={
            "user_prompt": "黄昏的赛博城市里，女侦探林岚穿着灰色风衣，追踪一个戴银色面具的神秘人。"
        },
    )

    assert create_response.status_code == 200
    created = create_response.json()
    assert created["task_id"].startswith("task_")
    assert created["current_stage"] == "image_qa_passed"
    assert created["story_facts"]["characters"][0]["name"] == "林岚"
    assert created["story_facts"]["events"][0]["event_id"] == "event_001"
    assert created["story_facts"]["events"][0]["action"]
    assert len(created["image_assets"]) == 3
    assert created["final_video"] is None

    get_response = client.get(f"/api/creative-tasks/{created['task_id']}")

    assert get_response.status_code == 200
    assert get_response.json()["task_id"] == created["task_id"]


def test_generate_video_for_creative_task() -> None:
    create_response = client.post(
        "/api/creative-tasks",
        json={
            "user_prompt": "黄昏的赛博城市里，女侦探林岚穿着灰色风衣，追踪一个戴银色面具的神秘人。"
        },
    )
    task_id = create_response.json()["task_id"]

    video_response = client.post(f"/api/creative-tasks/{task_id}/generate-video")

    assert video_response.status_code == 200
    payload = video_response.json()
    assert payload["current_stage"] == "finalized"
    assert len(payload["shot_list"]) == 3
    assert payload["shot_list"][0]["shot_size"]
    assert payload["shot_list"][0]["composition"]
    assert len(payload["video_clips"]) == 3
    assert payload["final_video"]["duration_seconds"] == 12
    assert payload["final_video"]["url"].endswith("/final_video.mp4")
    assert payload["final_video"]["model_provider"] == "mock"

    reel_response = client.get(payload["final_video"]["url"])

    assert reel_response.status_code == 200
    assert reel_response.content == b"mock video bytes"


def test_create_direct_video_task() -> None:
    response = client.post(
        "/api/video-tasks",
        json={
            "user_prompt": "黄昏的赛博城市里，女侦探林岚穿着灰色风衣，追踪一个戴银色面具的神秘人。"
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["current_stage"] == "finalized"
    assert len(payload["image_assets"]) >= 5
    assert len(payload["image_prompts"]) >= 5
    assert len([asset for asset in payload["image_assets"] if asset["asset_type"] == "shot_background"]) == 3
    assert len(payload["shot_list"]) == 3
    shot_background_prompts = [
        prompt for prompt in payload["image_prompts"] if prompt["target_type"] == "shot_background"
    ]
    assert [prompt["shot_id"] for prompt in shot_background_prompts] == [
        shot["shot_id"] for shot in payload["shot_list"]
    ]
    assert payload["shot_list"][0]["shot_size"]
    assert payload["shot_list"][0]["composition"]
    assert len(payload["video_clips"]) == 3
    assert payload["video_clips"][0]["preview_asset_id"] is not None
    assert payload["final_video"]["url"].endswith("/final_video.mp4")

    reel_response = client.get(payload["final_video"]["url"])

    assert reel_response.status_code == 200
    assert reel_response.content == b"mock video bytes"


def test_retry_direct_video_task_does_not_generate_image_assets() -> None:
    create_response = client.post(
        "/api/video-tasks",
        json={"user_prompt": "雨夜的城市里，神秘人穿过空旷街道。"},
    )
    task_id = create_response.json()["task_id"]

    retry_response = client.post(f"/api/video-tasks/{task_id}/retry")

    assert retry_response.status_code == 200
    retried = retry_response.json()
    assert retried["task_id"] == task_id
    assert retried["current_stage"] == "finalized"
    assert len(retried["image_assets"]) == len(retried["character_bibles"]) + 3
    assert len(retried["image_prompts"]) == len(retried["character_bibles"]) + 3
    assert len([asset for asset in retried["image_assets"] if asset["asset_type"] == "shot_background"]) == 3
    assert retried["audit_log"][0]["stage"] == "retrying"


def test_generate_video_returns_502_for_upstream_failure(monkeypatch) -> None:
    create_response = client.post(
        "/api/creative-tasks",
        json={
            "user_prompt": "黄昏的赛博城市里，女侦探林岚穿着灰色风衣，追踪一个戴银色面具的神秘人。"
        },
    )
    task_id = create_response.json()["task_id"]

    def fail_generate_video(task_id: str):
        raise RuntimeError("DashScope video task failed: invalid media")

    monkeypatch.setattr(story_service, "generate_video", fail_generate_video)

    response = client.post(f"/api/creative-tasks/{task_id}/generate-video")

    assert response.status_code == 502
    assert response.json()["detail"] == (
        "Video generation failed: DashScope video task failed: invalid media"
    )


def test_retry_creative_task() -> None:
    create_response = client.post(
        "/api/creative-tasks",
        json={"user_prompt": "雨夜的城市里，神秘人穿过空旷街道。"},
    )
    task_id = create_response.json()["task_id"]

    retry_response = client.post(f"/api/creative-tasks/{task_id}/retry")

    assert retry_response.status_code == 200
    retried = retry_response.json()
    assert retried["task_id"] == task_id
    assert retried["current_stage"] == "image_qa_passed"
    assert retried["audit_log"][0]["stage"] == "retrying"


def test_get_missing_creative_task_returns_404() -> None:
    response = client.get("/api/creative-tasks/task_missing")

    assert response.status_code == 404
    assert response.json()["detail"] == "Creative task not found"
