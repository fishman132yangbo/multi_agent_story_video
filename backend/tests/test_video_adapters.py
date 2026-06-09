from base64 import b64decode
from pathlib import Path
import shutil

import httpx
import pytest

from app.video_adapters import (
    DashScopeVideoGenerationAdapter,
    DeepSeekTimelinePlanner,
    H5RemotionVideoGenerationAdapter,
    LocalTimelinePlanner,
    MockVideoGenerationAdapter,
    OpenAITimelinePlanner,
    UpstreamVideoGenerationError,
    build_video_adapter_from_env,
    _extract_dashscope_video_task_id,
    _extract_dashscope_video_url,
    _build_layered_scene_filter,
    _normalize_timeline,
    _resolve_ffmpeg_path,
    _validate_video_bytes,
)


TINY_PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def test_build_video_adapter_from_env_supports_dashscope(monkeypatch) -> None:
    monkeypatch.setenv("VIDEO_PROVIDER", "dashscope")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dashscope-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com")
    monkeypatch.setenv("DASHSCOPE_VIDEO_MODEL", "wan2.7-i2v-2026-04-25")
    monkeypatch.setenv("DASHSCOPE_VIDEO_RESOLUTION", "720P")
    monkeypatch.setenv("DASHSCOPE_VIDEO_DURATION", "5")

    adapter = build_video_adapter_from_env()

    assert isinstance(adapter, DashScopeVideoGenerationAdapter)
    assert adapter.provider == "dashscope"
    assert adapter.model_name == "wan2.7-i2v-2026-04-25"
    assert adapter.file_extension == "mp4"
    assert adapter.resolution == "720P"
    assert adapter.duration == 5


def test_build_video_adapter_from_env_supports_deepseek_remotion(monkeypatch) -> None:
    monkeypatch.setenv("VIDEO_PROVIDER", "deepseek-remotion")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4-flash")

    adapter = build_video_adapter_from_env()

    assert isinstance(adapter, H5RemotionVideoGenerationAdapter)
    assert adapter.provider == "deepseek-remotion"
    assert adapter.model_name == "deepseek-v4-flash"
    assert adapter.file_extension == "mp4"


def test_build_video_adapter_from_env_supports_openai_h5(monkeypatch) -> None:
    monkeypatch.setenv("VIDEO_PROVIDER", "openai-h5")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.example.com/v1")
    monkeypatch.setenv("OPENAI_VIDEO_MODEL", "gpt-5.5")
    monkeypatch.setenv("VIDEO_DURATION_SECONDS", "9")

    adapter = build_video_adapter_from_env()

    assert isinstance(adapter, H5RemotionVideoGenerationAdapter)
    assert adapter.provider == "openai-h5"
    assert adapter.model_name == "gpt-5.5"
    assert adapter.file_extension == "mp4"
    assert adapter.duration_seconds == 9


def test_build_video_adapter_from_env_defaults_to_mock(monkeypatch) -> None:
    monkeypatch.delenv("VIDEO_PROVIDER", raising=False)

    adapter = build_video_adapter_from_env()

    assert isinstance(adapter, MockVideoGenerationAdapter)


def test_resolve_ffmpeg_path_uses_configured_executable(monkeypatch, tmp_path: Path) -> None:
    ffmpeg = tmp_path / "ffmpeg.exe"
    ffmpeg.write_bytes(b"")
    monkeypatch.setenv("FFMPEG_PATH", str(ffmpeg))

    assert _resolve_ffmpeg_path() == str(ffmpeg)


def test_resolve_ffmpeg_path_reports_missing_configured_executable(monkeypatch) -> None:
    monkeypatch.setenv("FFMPEG_PATH", "C:\\missing\\ffmpeg.exe")

    with pytest.raises(UpstreamVideoGenerationError, match="FFMPEG_PATH"):
        _resolve_ffmpeg_path()


def test_dashscope_video_prompt_requires_environment_integration() -> None:
    adapter = DashScopeVideoGenerationAdapter(api_key="dashscope-key")

    prompt = adapter.build_generation_prompt("林岚走入雨夜赛博城市，电影感镜头")

    assert "角色必须真实站在场景中" in prompt
    assert "环境光照" in prompt
    assert "接触阴影" in prompt
    assert "不要纯色背景" in prompt
    assert "不要贴纸感" in prompt


def test_dashscope_text_only_video_prompt_does_not_require_reference_image() -> None:
    adapter = DashScopeVideoGenerationAdapter(api_key="dashscope-key")

    prompt = adapter.build_generation_prompt(
        "夜晚的月光森林里，精灵弓手艾拉寻找古老遗迹。",
        has_reference_image=False,
    )

    assert "text-to-video" in prompt
    assert "直接根据故事生成完整画面" in prompt
    assert "保持参考图片" not in prompt


def test_dashscope_video_adapter_supports_text_only_generation(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if str(request.url).endswith("/api/v1/services/aigc/video-generation/video-synthesis"):
            return httpx.Response(200, json={"output": {"task_id": "task-video-456"}})
        if str(request.url).endswith("/api/v1/tasks/task-video-456"):
            return httpx.Response(
                200,
                json={
                    "output": {
                        "task_status": "SUCCEEDED",
                        "video_url": "https://example.com/text-video.mp4",
                    }
                },
            )
        if str(request.url) == "https://example.com/text-video.mp4":
            return httpx.Response(200, content=mp4_bytes)
        return httpx.Response(404)

    adapter = DashScopeVideoGenerationAdapter(
        api_key="dashscope-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_interval_seconds=0,
    )

    adapter.generate(
        asset_root=tmp_path,
        relative_path="task_123/final_video.mp4",
        prompt="夜晚的月光森林里，精灵弓手艾拉寻找古老遗迹。",
        duration_seconds=8,
    )

    submit_request = requests[0]
    assert (tmp_path / "task_123/final_video.mp4").read_bytes() == mp4_bytes
    assert b"wan2.6-t2v" in submit_request.content
    assert b'"media"' not in submit_request.content
    assert b'"prompt"' in submit_request.content
    assert b'"size":"1280*720"' in submit_request.content
    assert b'"resolution"' not in submit_request.content
    assert b'"duration":8' in submit_request.content


def test_dashscope_video_adapter_rejects_i2v_model_without_reference_image(
    tmp_path: Path,
) -> None:
    adapter = DashScopeVideoGenerationAdapter(
        api_key="dashscope-key",
        model_name="wan2.7-i2v-2026-04-25",
    )

    with pytest.raises(UpstreamVideoGenerationError, match="requires input.media"):
        adapter.generate(
            asset_root=tmp_path,
            relative_path="task_123/final_video.mp4",
            prompt="夜晚的月光森林里，精灵弓手艾拉寻找古老遗迹。",
            duration_seconds=8,
        )


def test_deepseek_timeline_planner_calls_chat_completion() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"scenes":[{"title":"开场","caption":"林岚进入雨夜街道",'
                                '"duration_seconds":4,"asset_index":0,"motion":"slow_zoom"}]}'
                            )
                        }
                    }
                ]
            },
        )

    planner = DeepSeekTimelinePlanner(
        api_key="deepseek-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    timeline = planner.plan(
        prompt="黄昏赛博城市，林岚追踪神秘人",
        asset_names=["asset_001.png"],
        duration_seconds=4,
    )

    assert timeline["scenes"][0]["title"] == "开场"
    assert timeline["scenes"][0]["asset_index"] == 0
    assert requests[0].headers["Authorization"] == "Bearer deepseek-key"
    assert str(requests[0].url) == "https://api.deepseek.com/chat/completions"


def test_openai_timeline_planner_calls_chat_completion() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"scenes":[{"title":"开场","caption":"林岚进入雨夜街道",'
                                '"duration_seconds":4,"asset_index":0,"motion":"slow_zoom"}]}'
                            )
                        }
                    }
                ]
            },
        )

    planner = OpenAITimelinePlanner(
        api_key="openai-key",
        base_url="https://relay.example.com/v1",
        model_name="gpt-5.5",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    timeline = planner.plan(
        prompt="黄昏赛博城市，林岚追踪神秘人",
        asset_names=[],
        duration_seconds=4,
    )

    assert timeline["scenes"][0]["title"] == "开场"
    assert timeline["scenes"][0]["asset_index"] == 0
    submit_request = requests[0]
    assert submit_request.headers["Authorization"] == "Bearer openai-key"
    assert str(submit_request.url) == "https://relay.example.com/v1/chat/completions"
    assert b'"model":"gpt-5.5"' in submit_request.content
    assert b'"response_format":{"type":"json_object"}' in submit_request.content


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
def test_h5_remotion_adapter_renders_valid_mp4_and_html(tmp_path: Path) -> None:
    image_a = tmp_path / "asset_001.png"
    image_b = tmp_path / "asset_002.png"
    image_a.write_bytes(TINY_PNG)
    image_b.write_bytes(TINY_PNG)
    adapter = H5RemotionVideoGenerationAdapter(
        timeline_planner=LocalTimelinePlanner(),
        duration_seconds=2,
    )

    adapter.generate(
        asset_root=tmp_path,
        relative_path="task_123/final_video.mp4",
        prompt="林岚走入雨夜赛博城市，电影感镜头",
        reference_image_paths=[image_a, image_b],
    )

    target = tmp_path / "task_123/final_video.mp4"
    composition = tmp_path / "task_123/final_video.html"
    assert target.exists()
    assert target.stat().st_size > 1000
    assert target.read_bytes()[4:8] == b"ftyp"
    assert composition.exists()
    composition_html = composition.read_text(encoding="utf-8")
    assert "Remotion-style H5 composition" in composition_html
    assert 'class="background"' in composition_html
    assert "character character-1" in composition_html
    assert "walk-one" in composition_html


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
def test_h5_remotion_adapter_renders_text_only_valid_mp4_and_html(tmp_path: Path) -> None:
    adapter = H5RemotionVideoGenerationAdapter(
        timeline_planner=LocalTimelinePlanner(),
        provider="openai-h5",
        duration_seconds=2,
    )

    adapter.generate(
        asset_root=tmp_path,
        relative_path="task_123/final_video.mp4",
        prompt="林岚走入雨夜赛博城市，电影感镜头",
    )

    target = tmp_path / "task_123/final_video.mp4"
    composition = tmp_path / "task_123/final_video.html"
    assert target.exists()
    assert target.stat().st_size > 1000
    assert target.read_bytes()[4:8] == b"ftyp"
    assert composition.exists()
    composition_html = composition.read_text(encoding="utf-8")
    assert "Remotion-style H5 composition" in composition_html
    assert "synthetic-background" in composition_html
    assert "kinetic-shape" in composition_html


def test_layered_scene_filter_keys_out_studio_background_and_adds_shadow() -> None:
    filter_text = _build_layered_scene_filter(
        scene_index=0,
        background_input_index=2,
        character_input_indices=[0, 1],
        width=1280,
        height=720,
    )

    assert "crop=iw/3:ih:0:0" in filter_text
    assert "colorkey=0xFFFFFF" in filter_text
    assert "lutrgb=r=0:g=0:b=0" in filter_text
    assert "boxblur=" in filter_text
    assert "eq=brightness=-0.035:saturation=0.86:contrast=1.04" in filter_text
    assert "overlay=x='80+220*t/4'" in filter_text
    assert "overlay=x='900-180*t/4'" in filter_text
    assert "overlay=x='(80+220*t/4)+18'" in filter_text
    assert "overlay=x='(900-180*t/4)+18'" in filter_text
    assert "y='288+12*sin(t*4)'" in filter_text
    assert "y='282+10*sin(t*3.5)'" in filter_text


def test_normalize_timeline_respects_target_duration_seconds() -> None:
    timeline = _normalize_timeline(
        {
            "scenes": [
                {"title": "一", "duration_seconds": 4, "asset_index": 0, "motion": "slow_zoom"},
                {"title": "二", "duration_seconds": 4, "asset_index": 1, "motion": "pan_left"},
                {"title": "三", "duration_seconds": 4, "asset_index": 2, "motion": "pan_right"},
            ]
        },
        asset_count=3,
        duration_seconds=17,
    )

    assert [scene["duration_seconds"] for scene in timeline["scenes"]] == [6, 6, 5]


def test_dashscope_video_adapter_downloads_result(tmp_path: Path) -> None:
    requests: list[httpx.Request] = []
    reference_image = tmp_path / "first_frame.png"
    reference_image.write_bytes(b"png bytes")
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if str(request.url).endswith("/api/v1/services/aigc/video-generation/video-synthesis"):
            return httpx.Response(200, json={"output": {"task_id": "task-video-123"}})
        if str(request.url).endswith("/api/v1/tasks/task-video-123"):
            return httpx.Response(
                200,
                json={
                    "output": {
                        "task_status": "SUCCEEDED",
                        "video_url": "https://example.com/generated.mp4",
                    }
                },
            )
        if str(request.url) == "https://example.com/generated.mp4":
            return httpx.Response(200, content=mp4_bytes)
        return httpx.Response(404)

    adapter = DashScopeVideoGenerationAdapter(
        api_key="dashscope-key",
        model_name="wan2.7-i2v-2026-04-25",
        resolution="720P",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_interval_seconds=0,
    )

    adapter.generate(
        asset_root=tmp_path,
        relative_path="task_123/final_video.mp4",
        prompt="林岚走入雨夜赛博城市，电影感镜头",
        reference_image_path=reference_image,
        duration_seconds=9,
    )

    target = tmp_path / "task_123/final_video.mp4"
    assert target.read_bytes() == mp4_bytes
    submit_request = requests[0]
    assert submit_request.headers["X-DashScope-Async"] == "enable"
    assert submit_request.headers["Authorization"] == "Bearer dashscope-key"
    assert b"wan2.7-i2v-2026-04-25" in submit_request.content
    assert b'"media"' in submit_request.content
    assert b'"first_frame"' in submit_request.content
    assert b'"type":"first_frame"' in submit_request.content
    assert b'"url":"data:image/png;base64,' in submit_request.content
    assert b"data:image/png;base64," in submit_request.content
    assert b'"img_url"' not in submit_request.content
    assert b'"resolution":"720P"' in submit_request.content
    assert b'"duration":9' in submit_request.content


def test_dashscope_video_adapter_prefers_composed_reference_frame(
    monkeypatch,
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    original_reference = tmp_path / "first_frame.png"
    original_reference.write_bytes(b"original")
    background = tmp_path / "background.png"
    background.write_bytes(b"background")
    composed_reference = tmp_path / "composed_reference.png"
    composed_reference.write_bytes(b"composed")
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"

    def compose_reference(**_kwargs):
        return composed_reference

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if str(request.url).endswith("/api/v1/services/aigc/video-generation/video-synthesis"):
            return httpx.Response(200, json={"output": {"task_id": "task-video-123"}})
        if str(request.url).endswith("/api/v1/tasks/task-video-123"):
            return httpx.Response(
                200,
                json={
                    "output": {
                        "task_status": "SUCCEEDED",
                        "video_url": "https://example.com/generated.mp4",
                    }
                },
            )
        if str(request.url) == "https://example.com/generated.mp4":
            return httpx.Response(200, content=mp4_bytes)
        return httpx.Response(404)

    monkeypatch.setattr(
        "app.video_adapters._compose_video_reference_frame",
        compose_reference,
    )
    adapter = DashScopeVideoGenerationAdapter(
        api_key="dashscope-key",
        model_name="wan2.7-i2v-2026-04-25",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_interval_seconds=0,
    )

    adapter.generate(
        asset_root=tmp_path,
        relative_path="task_123/final_video.mp4",
        prompt="cinematic shot",
        reference_image_path=original_reference,
        reference_image_paths=[original_reference, background],
        duration_seconds=5,
    )

    submit_request = requests[0]
    assert b"Y29tcG9zZWQ=" in submit_request.content
    assert b"b3JpZ2luYWw=" not in submit_request.content


def test_extract_dashscope_video_task_id_and_url() -> None:
    assert _extract_dashscope_video_task_id({"output": {"task_id": "task-1"}}) == "task-1"
    assert (
        _extract_dashscope_video_url(
            {"output": {"results": [{"url": "https://example.com/video.mp4"}]}}
        )
        == "https://example.com/video.mp4"
    )
    assert (
        _extract_dashscope_video_url({"output": {"video_url": "https://example.com/video.mp4"}})
        == "https://example.com/video.mp4"
    )


def test_validate_video_bytes_rejects_non_video_payload() -> None:
    for payload in (b"", b"mock video bytes", b'{"error":"bad"}', b"<!doctype html>"):
        try:
            _validate_video_bytes(payload)
        except UpstreamVideoGenerationError as exc:
            assert "Downloaded video is not a valid MP4" in str(exc)
        else:
            raise AssertionError("expected invalid video payload to be rejected")


def test_validate_video_bytes_accepts_mp4_signature() -> None:
    _validate_video_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
