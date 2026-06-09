from __future__ import annotations

import os
import json
import re
import shutil
import subprocess
import time
from base64 import b64encode
from html import escape
from pathlib import Path
from typing import Any, Protocol

import httpx

from app.image_adapters import (
    AdapterConfigurationError,
    normalize_upstream_error,
    raise_for_dashscope_error,
)


class UpstreamVideoGenerationError(RuntimeError):
    pass


class VideoGenerationAdapter(Protocol):
    provider: str
    model_name: str
    file_extension: str

    def build_generation_prompt(self, prompt: str) -> str:
        pass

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
        pass


class MockVideoGenerationAdapter:
    provider = "mock"
    model_name = "local-mock-video"
    file_extension = "mp4"

    def build_generation_prompt(self, prompt: str) -> str:
        return prompt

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
        target = asset_root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"mock video bytes")


class TimelinePlanner(Protocol):
    model_name: str

    def plan(
        self,
        prompt: str,
        asset_names: list[str],
        duration_seconds: int,
    ) -> dict[str, Any]:
        pass


class LocalTimelinePlanner:
    model_name = "local-timeline"

    def plan(
        self,
        prompt: str,
        asset_names: list[str],
        duration_seconds: int,
    ) -> dict[str, Any]:
        if not asset_names:
            asset_names = ["asset_001.png"]
        per_scene = max(1, duration_seconds // max(len(asset_names), 1))
        scenes = []
        for index, asset_name in enumerate(asset_names[:3]):
            scenes.append(
                {
                    "title": f"镜头 {index + 1}",
                    "caption": prompt[:80],
                    "duration_seconds": per_scene,
                    "asset_index": index,
                    "motion": ("slow_zoom", "pan_left", "pan_right")[index % 3],
                }
            )
        return {"scenes": scenes}


class DeepSeekTimelinePlanner:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model_name: str = "deepseek-v4-flash",
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.client = client or httpx.Client(timeout=120)

    def plan(
        self,
        prompt: str,
        asset_names: list[str],
        duration_seconds: int,
    ) -> dict[str, Any]:
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "messages": _timeline_messages(prompt, asset_names, duration_seconds),
                "temperature": 0.4,
            },
        )
        if response.status_code >= 400:
            raise UpstreamVideoGenerationError(
                f"DeepSeek timeline request failed with {response.status_code}: {response.text[:1000]}"
            )
        data = response.json()
        content = _extract_chat_completion_content(data)
        return _parse_timeline_json(content)


class OpenAITimelinePlanner:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model_name: str = "gpt-4.1-mini",
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.client = client or httpx.Client(timeout=120)

    def plan(
        self,
        prompt: str,
        asset_names: list[str],
        duration_seconds: int,
    ) -> dict[str, Any]:
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "messages": _timeline_messages(prompt, asset_names, duration_seconds),
                "temperature": 0.4,
                "response_format": {"type": "json_object"},
            },
        )
        if response.status_code >= 400:
            raise UpstreamVideoGenerationError(
                f"OpenAI H5 timeline request failed with {response.status_code}: {response.text[:1000]}"
            )
        data = response.json()
        content = _extract_chat_completion_content(data)
        return _parse_timeline_json(content)


class H5RemotionVideoGenerationAdapter:
    file_extension = "mp4"

    def __init__(
        self,
        timeline_planner: TimelinePlanner,
        provider: str = "deepseek-remotion",
        duration_seconds: int = 12,
        fps: int = 30,
        width: int = 1280,
        height: int = 720,
    ) -> None:
        self.provider = provider
        self.timeline_planner = timeline_planner
        self.model_name = timeline_planner.model_name
        self.duration_seconds = duration_seconds
        self.fps = fps
        self.width = width
        self.height = height

    def build_generation_prompt(self, prompt: str) -> str:
        return (
            f"{self.provider} 生成 Remotion/H5 时间线 JSON，本地 ffmpeg 渲染 MP4。"
            f"{prompt}"
        )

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
        target = asset_root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        assets = reference_image_paths or ([reference_image_path] if reference_image_path else [])
        target_duration_seconds = duration_seconds or self.duration_seconds

        timeline = self.timeline_planner.plan(
            prompt=prompt,
            asset_names=[asset.name for asset in assets],
            duration_seconds=target_duration_seconds,
        )
        timeline = _normalize_timeline(timeline, max(len(assets), 1), target_duration_seconds)
        html_path = target.with_suffix(".html")
        timeline_path = target.with_suffix(".timeline.json")
        if assets:
            _write_h5_composition(html_path, timeline, assets, prompt)
        else:
            _write_text_only_h5_composition(html_path, timeline, prompt)
        timeline_path.write_text(
            json.dumps(timeline, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if assets:
            _render_timeline_with_ffmpeg(
                target=target,
                timeline=timeline,
                assets=assets,
                width=self.width,
                height=self.height,
                fps=self.fps,
            )
        else:
            _render_text_only_timeline_with_ffmpeg(
                target=target,
                timeline=timeline,
                width=self.width,
                height=self.height,
                fps=self.fps,
            )
        _validate_video_bytes(target.read_bytes())


class DashScopeVideoGenerationAdapter:
    provider = "dashscope"
    file_extension = "mp4"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://dashscope.aliyuncs.com",
        model_name: str = "wan2.6-t2v",
        resolution: str = "1280*720",
        duration: int = 5,
        client: httpx.Client | None = None,
        poll_interval_seconds: float = 2,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.resolution = resolution
        self.duration = duration
        self.client = client or httpx.Client(timeout=120)
        self.poll_interval_seconds = poll_interval_seconds

    def build_generation_prompt(self, prompt: str, has_reference_image: bool = True) -> str:
        reference_guidance = (
            "Create a cohesive cinematic image-to-video shot with smooth camera movement, "
            "natural character motion, stable identities, coherent lighting, realistic depth, "
            "and no subtitles, captions, logos, watermarks, or UI text. "
            "电影感短视频，保持参考图片中的角色和场景一致，动作自然，镜头稳定，"
            "角色必须真实站在场景中，匹配环境光照、色温、透视和接触阴影，"
            "不要纯色背景，不要绿幕/蓝幕/白底，不要贴纸感，不要抠图边缘，"
            "不要文字，不要水印，不要畸变。"
        )
        text_only_guidance = (
            "Create a cohesive cinematic text-to-video shot with smooth camera movement, "
            "natural character motion, stable identities, coherent lighting, realistic depth, "
            "and no subtitles, captions, logos, watermarks, or UI text. "
            "电影感短视频，直接根据故事生成完整画面，角色、场景、动作和镜头运动都必须清晰，"
            "不要纯色背景，不要绿幕/蓝幕/白底，不要文字，不要水印，不要畸变。"
        )
        return f"{reference_guidance if has_reference_image else text_only_guidance}{prompt}"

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
        target = asset_root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)

        image_reference = reference_image_url
        reference_frame_path = reference_image_path
        if reference_image_paths and len(reference_image_paths) > 1:
            composed_reference = _compose_video_reference_frame(
                target=target.with_suffix(".reference.png"),
                assets=reference_image_paths,
                width=1280,
                height=720,
            )
            if composed_reference:
                reference_frame_path = composed_reference
                image_reference = None
        if reference_frame_path:
            image_reference = _encode_image_data_url(reference_frame_path)
        target_duration_seconds = duration_seconds or self.duration
        requires_media = _dashscope_video_model_requires_media(self.model_name)
        accepts_text_only = _dashscope_video_model_accepts_text_only(self.model_name)
        if not image_reference and requires_media:
            raise UpstreamVideoGenerationError(
                f"DashScope model {self.model_name} requires input.media; "
                "use a text-to-video model such as wan2.6-t2v for direct video mode."
            )
        include_image_reference = bool(image_reference) and not accepts_text_only
        text_only_mode = not include_image_reference
        has_reference_image = include_image_reference

        payload = {
            "model": self.model_name,
            "input": {
                "prompt": self.build_generation_prompt(prompt, has_reference_image),
            },
            "parameters": {
                "duration": target_duration_seconds,
            },
        }
        if text_only_mode:
            payload["parameters"]["size"] = self.resolution
        else:
            payload["parameters"]["resolution"] = self.resolution
        if include_image_reference:
            payload["input"]["media"] = [
                {
                    "type": "first_frame",
                    "url": image_reference,
                }
            ]

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }
        try:
            response = self.client.post(
                f"{self.base_url}/api/v1/services/aigc/video-generation/video-synthesis",
                headers=headers,
                json=payload,
                timeout=120,
            )
            raise_for_dashscope_error(response)
            task_id = _extract_dashscope_video_task_id(response.json())
            result = _poll_dashscope_video_task(
                self.client,
                self.base_url,
                headers,
                task_id,
                self.poll_interval_seconds,
            )
            video_url = _extract_dashscope_video_url(result)
            video_bytes = _fetch_video_url(self.client, video_url)
            _validate_video_bytes(video_bytes)
            target.write_bytes(video_bytes)
        except Exception as exc:
            raise normalize_upstream_error(exc) from exc


def _dashscope_video_model_requires_media(model_name: str) -> bool:
    return "i2v" in model_name.lower()


def _dashscope_video_model_accepts_text_only(model_name: str) -> bool:
    normalized = model_name.lower()
    return "t2v" in normalized or "txt2video" in normalized or "text-to-video" in normalized


def build_video_adapter_from_env() -> VideoGenerationAdapter:
    provider = os.getenv("VIDEO_PROVIDER", "mock").strip().lower()

    if provider in ("", "mock", "local"):
        return MockVideoGenerationAdapter()

    if provider in ("dashscope", "qianwen", "qwen"):
        api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            raise AdapterConfigurationError(
                "DASHSCOPE_API_KEY is required when VIDEO_PROVIDER=dashscope"
            )
        base_url = os.getenv(
            "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com"
        ).strip()
        model_name = os.getenv("DASHSCOPE_VIDEO_MODEL", "wan2.6-t2v").strip()
        resolution = os.getenv("DASHSCOPE_VIDEO_RESOLUTION", "1280*720").strip()
        duration = int(os.getenv("DASHSCOPE_VIDEO_DURATION", "5").strip())
        return DashScopeVideoGenerationAdapter(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            resolution=resolution,
            duration=duration,
        )

    if provider in ("deepseek-remotion", "deepseek", "remotion", "h5"):
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise AdapterConfigurationError(
                "DEEPSEEK_API_KEY is required when VIDEO_PROVIDER=deepseek-remotion"
            )
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        model_name = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash").strip()
        duration = int(os.getenv("VIDEO_DURATION_SECONDS", "12").strip())
        return H5RemotionVideoGenerationAdapter(
            timeline_planner=DeepSeekTimelinePlanner(
                api_key=api_key,
                base_url=base_url,
                model_name=model_name,
            ),
            provider="deepseek-remotion",
            duration_seconds=duration,
        )

    if provider in ("openai-h5", "openai-remotion", "openai"):
        api_key = (
            os.getenv("OPENAI_VIDEO_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
        )
        if not api_key:
            raise AdapterConfigurationError(
                "OPENAI_VIDEO_API_KEY or OPENAI_API_KEY is required when VIDEO_PROVIDER=openai-h5"
            )
        base_url = (
            os.getenv("OPENAI_VIDEO_BASE_URL", "").strip()
            or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        )
        model_name = (
            os.getenv("OPENAI_VIDEO_MODEL", "").strip()
            or os.getenv("OPENAI_STORY_MODEL", "gpt-4.1-mini").strip()
        )
        duration = int(os.getenv("VIDEO_DURATION_SECONDS", "12").strip())
        return H5RemotionVideoGenerationAdapter(
            timeline_planner=OpenAITimelinePlanner(
                api_key=api_key,
                base_url=base_url,
                model_name=model_name,
            ),
            provider="openai-h5",
            duration_seconds=duration,
        )

    raise AdapterConfigurationError(f"Unsupported VIDEO_PROVIDER: {provider}")


def _extract_dashscope_video_task_id(data: dict) -> str:
    output = data.get("output") or {}
    task_id = output.get("task_id")
    if task_id:
        return task_id
    raise RuntimeError(f"DashScope video response did not include task_id: {data}")


def _poll_dashscope_video_task(
    client: httpx.Client,
    base_url: str,
    headers: dict[str, str],
    task_id: str,
    poll_interval_seconds: float,
) -> dict:
    poll_headers = {
        key: value
        for key, value in headers.items()
        if key.lower() != "x-dashscope-async"
    }
    url = f"{base_url}/api/v1/tasks/{task_id}"
    for _ in range(120):
        response = client.get(url, headers=poll_headers, timeout=120)
        raise_for_dashscope_error(response)
        data = response.json()
        status = (data.get("output") or {}).get("task_status")
        if status == "SUCCEEDED":
            return data
        if status in {"FAILED", "UNKNOWN"}:
            raise RuntimeError(f"DashScope video task failed: {data}")
        time.sleep(poll_interval_seconds)
    raise RuntimeError(f"DashScope video task timed out: {task_id}")


def _extract_dashscope_video_url(data: dict) -> str:
    output = data.get("output") or {}
    results = output.get("results") or []
    if results and results[0].get("url"):
        return results[0]["url"]
    for key in ("video_url", "url"):
        if output.get(key):
            return output[key]
    raise RuntimeError(f"DashScope video response did not include video URL: {data}")


def _fetch_video_url(client: httpx.Client, url: str) -> bytes:
    response = client.get(
        url,
        timeout=120,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; StoryVideoAgent/1.0)",
            "Accept": "video/mp4,video/*,*/*",
        },
    )
    if response.status_code >= 400:
        body = response.text[:500]
        raise UpstreamVideoGenerationError(
            f"Video URL download failed with {response.status_code}: {body}"
        )
    return response.content


def _extract_chat_completion_content(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        message = first_choice.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
        text = first_choice.get("text")
        if isinstance(text, str) and text.strip():
            return text

    error = data.get("error")
    if isinstance(error, dict):
        detail = error.get("message") or error.get("code") or str(error)
    else:
        detail = str(error or data)[:500]
    raise UpstreamVideoGenerationError(
        f"Timeline response did not include choices content: {detail}"
    )


def _validate_video_bytes(payload: bytes) -> None:
    if len(payload) < 12 or payload[4:8] != b"ftyp":
        preview = payload[:80].decode("utf-8", errors="replace")
        raise UpstreamVideoGenerationError(
            "Downloaded video is not a valid MP4. "
            f"Received {len(payload)} bytes. Preview: {preview}"
        )


def _encode_image_data_url(path: Path) -> str:
    suffix = path.suffix.lower()
    media_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(suffix, "image/png")
    return f"data:{media_type};base64,{b64encode(path.read_bytes()).decode('ascii')}"


def _parse_timeline_json(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _timeline_messages(
    prompt: str,
    asset_names: list[str],
    duration_seconds: int,
) -> list[dict[str, str]]:
    asset_instruction = (
        f"可用图片资产：{', '.join(asset_names)}。asset_index 必须指向这些资产。"
        if asset_names
        else "没有图片资产。请规划动态图形、文字节奏、镜头运动和色彩层次。asset_index 固定为 0。"
    )
    return [
        {
            "role": "system",
            "content": (
                "你是 Remotion/H5 视频导演。只返回 JSON，不要 markdown。"
                "JSON schema: {\"scenes\":[{\"title\":string,"
                "\"caption\":string,\"duration_seconds\":number,"
                "\"asset_index\":number,\"motion\":\"slow_zoom|pan_left|pan_right\"}]}。"
                "生成 3 到 6 个镜头，caption 适合显示在短视频上，"
                "不要输出额外字段，不要输出解释文字。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"视频总时长约 {duration_seconds} 秒。"
                f"{asset_instruction}"
                f"故事与镜头要求：{prompt}"
            ),
        },
    ]


def _normalize_timeline(
    timeline: dict[str, Any],
    asset_count: int,
    duration_seconds: int,
) -> dict[str, Any]:
    raw_scenes = timeline.get("scenes") or []
    if not raw_scenes:
        raw_scenes = LocalTimelinePlanner().plan("", ["asset_001.png"], duration_seconds)["scenes"]
    normalized_raw_scenes = raw_scenes[:6]
    target_durations = _timeline_durations_for_target(
        normalized_raw_scenes,
        duration_seconds,
    )
    scenes = []
    for index, scene in enumerate(normalized_raw_scenes):
        duration = target_durations[index]
        scenes.append(
            {
                "title": str(scene.get("title") or f"镜头 {index + 1}")[:40],
                "caption": str(scene.get("caption") or "")[:120],
                "duration_seconds": max(1, min(duration, duration_seconds)),
                "asset_index": max(0, min(int(scene.get("asset_index") or index), asset_count - 1)),
                "motion": scene.get("motion")
                if scene.get("motion") in {"slow_zoom", "pan_left", "pan_right"}
                else "slow_zoom",
            }
        )
    return {"scenes": scenes}


def _timeline_durations_for_target(
    raw_scenes: list[dict[str, Any]],
    duration_seconds: int,
) -> list[int]:
    scene_count = max(1, len(raw_scenes))
    raw_durations = []
    for scene in raw_scenes:
        try:
            raw_durations.append(max(1, int(scene.get("duration_seconds") or 0)))
        except (TypeError, ValueError):
            raw_durations.append(1)
    if sum(raw_durations) == duration_seconds:
        return raw_durations
    base = max(scene_count, int(duration_seconds)) // scene_count
    remainder = max(scene_count, int(duration_seconds)) % scene_count
    return [base + (1 if index < remainder else 0) for index in range(scene_count)]


def _write_h5_composition(
    target: Path,
    timeline: dict[str, Any],
    assets: list[Path],
    prompt: str,
) -> None:
    slides = []
    background_asset = assets[-1]
    character_assets = assets[:-1]
    for scene in timeline["scenes"]:
        character_layers = []
        for index, character_asset in enumerate(character_assets[:2]):
            character_layers.append(
                f'<img class="character character-{index + 1}" src="{escape(character_asset.name, quote=True)}" '
                f'alt="character layer {index + 1}" />'
            )
        slides.append(
            f"""
            <section class="scene {escape(scene['motion'])}">
              <img class="background" src="{escape(background_asset.name, quote=True)}" alt="background layer" />
              {''.join(character_layers)}
              <div class="caption">
                <strong>{escape(scene['title'])}</strong>
                <span>{escape(scene['caption'])}</span>
              </div>
            </section>
            """
        )
    target.write_text(
        f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Remotion-style H5 composition</title>
  <style>
    body {{ margin: 0; background: #10161b; color: #fffaf0; font-family: sans-serif; }}
    .scene {{ width: 1280px; height: 720px; position: relative; overflow: hidden; background: #10161b; }}
    .background {{ width: 100%; height: 100%; object-fit: cover; transform: scale(1.05); }}
    .character {{ position: absolute; width: 300px; height: 520px; object-fit: cover; object-position: left center; opacity: .92; mix-blend-mode: multiply; filter: saturate(.86) contrast(1.04) drop-shadow(18px 24px 18px rgba(0,0,0,.42)); }}
    .character-1 {{ left: 80px; bottom: 60px; animation: walk-one 4s ease-in-out infinite alternate; }}
    .character-2 {{ right: 120px; bottom: 54px; animation: walk-two 4s ease-in-out infinite alternate; }}
    .caption {{ position: absolute; left: 48px; right: 48px; bottom: 42px; padding: 18px 22px; background: rgba(16,22,27,.72); border: 1px solid rgba(255,255,255,.18); }}
    strong {{ display: block; font-size: 34px; margin-bottom: 8px; }}
    span {{ font-size: 20px; }}
    @keyframes walk-one {{ from {{ transform: translateX(0) translateY(0); }} to {{ transform: translateX(220px) translateY(-12px); }} }}
    @keyframes walk-two {{ from {{ transform: translateX(0) translateY(0); }} to {{ transform: translateX(-180px) translateY(-10px); }} }}
  </style>
</head>
<body>
  <main aria-label="Remotion-style H5 composition" data-prompt="{escape(prompt, quote=True)}">
    {''.join(slides)}
  </main>
</body>
</html>
""",
        encoding="utf-8",
    )


def _write_text_only_h5_composition(
    target: Path,
    timeline: dict[str, Any],
    prompt: str,
) -> None:
    slides = []
    palette = [
        ("#182533", "#f4b95f", "#5dd4c8"),
        ("#251a30", "#ff6f91", "#7bdff2"),
        ("#102a2c", "#c4f970", "#ffbe0b"),
        ("#271d1f", "#f28482", "#84a59d"),
        ("#151925", "#9b5de5", "#00bbf9"),
        ("#1d2d24", "#f15bb5", "#fee440"),
    ]
    for index, scene in enumerate(timeline["scenes"]):
        background, accent, secondary = palette[index % len(palette)]
        slides.append(
            f"""
            <section class="scene synthetic-background {escape(scene['motion'])}"
              style="--bg:{background};--accent:{accent};--secondary:{secondary};">
              <div class="kinetic-shape shape-a"></div>
              <div class="kinetic-shape shape-b"></div>
              <div class="kinetic-shape shape-c"></div>
              <div class="caption">
                <strong>{escape(scene['title'])}</strong>
                <span>{escape(scene['caption'])}</span>
              </div>
            </section>
            """
        )
    target.write_text(
        f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Remotion-style H5 composition</title>
  <style>
    body {{ margin: 0; background: #10161b; color: #fffaf0; font-family: sans-serif; }}
    .scene {{ width: 1280px; height: 720px; position: relative; overflow: hidden; background: var(--bg); }}
    .scene::before {{ content: ""; position: absolute; inset: 0; background: linear-gradient(120deg, rgba(255,255,255,.10), transparent 48%, rgba(0,0,0,.22)); }}
    .kinetic-shape {{ position: absolute; opacity: .86; filter: blur(.2px); }}
    .shape-a {{ width: 420px; height: 420px; left: 120px; top: 118px; background: var(--accent); animation: drift-a 4s ease-in-out infinite alternate; }}
    .shape-b {{ width: 310px; height: 310px; right: 168px; top: 92px; border: 24px solid var(--secondary); animation: drift-b 4s ease-in-out infinite alternate; }}
    .shape-c {{ width: 780px; height: 8px; left: 260px; bottom: 188px; background: rgba(255,255,255,.72); animation: sweep 3s ease-in-out infinite alternate; }}
    .caption {{ position: absolute; left: 48px; right: 48px; bottom: 42px; padding: 18px 22px; background: rgba(16,22,27,.72); border: 1px solid rgba(255,255,255,.18); }}
    strong {{ display: block; font-size: 34px; margin-bottom: 8px; }}
    span {{ font-size: 20px; }}
    @keyframes drift-a {{ from {{ transform: translateX(0) scale(1); }} to {{ transform: translateX(190px) scale(1.12); }} }}
    @keyframes drift-b {{ from {{ transform: translateX(0) rotate(0deg); }} to {{ transform: translateX(-160px) rotate(12deg); }} }}
    @keyframes sweep {{ from {{ transform: translateX(-90px); }} to {{ transform: translateX(90px); }} }}
  </style>
</head>
<body>
  <main aria-label="Remotion-style H5 composition" data-prompt="{escape(prompt, quote=True)}">
    {''.join(slides)}
  </main>
</body>
</html>
""",
        encoding="utf-8",
    )


def _compose_video_reference_frame(
    target: Path,
    assets: list[Path],
    width: int,
    height: int,
) -> Path | None:
    if len(assets) < 2:
        return None

    try:
        ffmpeg = _resolve_ffmpeg_path()
    except UpstreamVideoGenerationError:
        return None

    target.parent.mkdir(parents=True, exist_ok=True)
    background_asset = assets[-1]
    character_assets = assets[:-1][:2]
    command_inputs = ["-i", str(background_asset)]
    for asset in character_assets:
        command_inputs.extend(["-i", str(asset)])

    filters = [
        f"[0:v]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height},setsar=1,format=rgba[base]"
    ]
    current = "base"
    character_height = int(height * 0.64)
    for index, _asset in enumerate(character_assets):
        input_index = index + 1
        visible_label = f"refchar{index}_visible"
        shadow_source_label = f"refchar{index}_shadow_source"
        shadow_label = f"refchar{index}_shadow"
        shadow_mix_label = f"refshadowmix{index}"
        output_label = f"refmix{index}"
        x_position = int(width * 0.12) if index == 0 else int(width * 0.68)
        y_position = height - character_height - int(height * 0.08)
        filters.append(
            f"[{input_index}:v]scale=960:-1:flags=lanczos,crop=iw/3:ih:0:0,"
            f"scale=-1:{character_height}:flags=lanczos,format=rgba,"
            f"colorkey=0xFFFFFF:0.22:0.08,"
            f"eq=brightness=-0.035:saturation=0.92:contrast=1.06,"
            f"colorchannelmixer=aa=0.97,split[{visible_label}][{shadow_source_label}]"
        )
        filters.append(
            f"[{shadow_source_label}]lutrgb=r=0:g=0:b=0,"
            f"colorchannelmixer=aa=0.34,boxblur=18:2[{shadow_label}]"
        )
        filters.append(
            f"[{current}][{shadow_label}]overlay=x={x_position + 22}:"
            f"y={y_position + 34}[{shadow_mix_label}]"
        )
        filters.append(
            f"[{shadow_mix_label}][{visible_label}]overlay=x={x_position}:"
            f"y={y_position}[{output_label}]"
        )
        current = output_label
    filters.append(f"[{current}]format=rgb24[out]")

    command = [
        ffmpeg,
        "-y",
        *command_inputs,
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[out]",
        "-frames:v",
        "1",
        str(target),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not target.exists():
        return None
    return target


def _render_timeline_with_ffmpeg(
    target: Path,
    timeline: dict[str, Any],
    assets: list[Path],
    width: int,
    height: int,
    fps: int,
) -> None:
    ffmpeg = _resolve_ffmpeg_path()

    inputs: list[str] = []
    filters: list[str] = []
    concat_inputs = ""
    input_count = 0
    for index, scene in enumerate(timeline["scenes"]):
        duration = int(scene["duration_seconds"])
        background_index = len(assets) - 1
        character_indices = [asset_index for asset_index in range(len(assets) - 1)]
        scene_input_start = input_count
        ordered_assets = [assets[background_index], *[assets[item] for item in character_indices[:2]]]
        for asset in ordered_assets:
            inputs.extend(["-loop", "1", "-t", str(duration), "-i", str(asset)])
            input_count += 1
        filters.append(
            _build_layered_scene_filter(
                scene_index=index,
                background_input_index=scene_input_start,
                character_input_indices=list(
                    range(scene_input_start + 1, scene_input_start + len(ordered_assets))
                ),
                width=width,
                height=height,
            )
        )
        concat_inputs += f"[v{index}]"
    filters.append(f"{concat_inputs}concat=n={len(timeline['scenes'])}:v=1:a=0[outv]")
    command = [
        ffmpeg,
        "-y",
        *inputs,
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[outv]",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise UpstreamVideoGenerationError(
            f"ffmpeg render failed: {result.stderr[-1000:]}"
        )


def _render_text_only_timeline_with_ffmpeg(
    target: Path,
    timeline: dict[str, Any],
    width: int,
    height: int,
    fps: int,
) -> None:
    ffmpeg = _resolve_ffmpeg_path()
    palette = [
        ("182533", "f4b95f", "5dd4c8"),
        ("251a30", "ff6f91", "7bdff2"),
        ("102a2c", "c4f970", "ffbe0b"),
        ("271d1f", "f28482", "84a59d"),
        ("151925", "9b5de5", "00bbf9"),
        ("1d2d24", "f15bb5", "fee440"),
    ]

    inputs: list[str] = []
    filters: list[str] = []
    concat_inputs = ""
    for index, scene in enumerate(timeline["scenes"]):
        duration = int(scene["duration_seconds"])
        background, accent, secondary = palette[index % len(palette)]
        inputs.extend(
            [
                "-f",
                "lavfi",
                "-t",
                str(duration),
                "-i",
                f"color=c=0x{background}:s={width}x{height}:r={fps}",
            ]
        )
        filters.append(
            f"[{index}:v]format=rgba,"
            f"drawbox=x='70+180*sin(t*1.2+{index})':y='86+42*cos(t*1.1)':"
            f"w={width // 3}:h={height // 3}:color=0x{accent}@0.78:t=fill,"
            f"drawbox=x='{width - 430}-160*sin(t*1.0+{index})':y='112+38*sin(t*1.4)':"
            f"w={width // 4}:h={height // 4}:color=0x{secondary}@0.64:t=24,"
            f"drawbox=x='220+240*sin(t*.8)':y='{height - 190}':"
            f"w={width // 2}:h=8:color=0xffffff@0.68:t=fill,"
            f"eq=contrast=1.05:saturation=1.12,format=yuv420p[v{index}]"
        )
        concat_inputs += f"[v{index}]"
    filters.append(f"{concat_inputs}concat=n={len(timeline['scenes'])}:v=1:a=0[outv]")
    command = [
        ffmpeg,
        "-y",
        *inputs,
        "-filter_complex",
        ";".join(filters),
        "-map",
        "[outv]",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise UpstreamVideoGenerationError(
            f"ffmpeg text-only render failed: {result.stderr[-1000:]}"
        )


def _resolve_ffmpeg_path() -> str:
    configured_path = os.getenv("FFMPEG_PATH", "").strip().strip('"').strip("'")
    if configured_path:
        expanded_path = Path(
            os.path.expandvars(os.path.expanduser(configured_path))
        )
        if expanded_path.is_file():
            return str(expanded_path)

        resolved_from_path = shutil.which(configured_path)
        if resolved_from_path:
            return resolved_from_path

        raise UpstreamVideoGenerationError(
            "FFMPEG_PATH does not point to an existing ffmpeg executable: "
            f"{configured_path}"
        )

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg

    raise UpstreamVideoGenerationError(
        "ffmpeg is required for H5/Remotion rendering. Install ffmpeg and add it "
        "to PATH, or set FFMPEG_PATH to the full path of ffmpeg.exe."
    )


def _build_layered_scene_filter(
    scene_index: int,
    background_input_index: int,
    character_input_indices: list[int],
    width: int,
    height: int,
) -> str:
    filters = [
        f"[{background_input_index}:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,format=rgba[bg{scene_index}]"
    ]
    current = f"bg{scene_index}"
    for index, input_index in enumerate(character_input_indices[:2]):
        character_label = f"char{scene_index}_{index}"
        visible_label = f"{character_label}_visible"
        shadow_source_label = f"{character_label}_shadow_source"
        shadow_label = f"{character_label}_shadow"
        shadow_mix_label = f"shadowmix{scene_index}_{index}"
        output_label = f"mix{scene_index}_{index}"
        x_expression = "80+220*t/4" if index == 0 else "900-180*t/4"
        base_y = height - (height // 2) - (72 if index == 0 else 78)
        y_expression = (
            f"{base_y}+12*sin(t*4)"
            if index == 0
            else f"{base_y}+10*sin(t*3.5)"
        )
        filters.append(
            f"[{input_index}:v]scale=900:-1,crop=iw/3:ih:0:0,"
            f"scale=-1:{height // 2},format=rgba,colorkey=0xFFFFFF:0.22:0.08,"
            f"eq=brightness=-0.035:saturation=0.86:contrast=1.04,"
            f"colorchannelmixer=aa=0.96,split[{visible_label}][{shadow_source_label}]"
        )
        filters.append(
            f"[{shadow_source_label}]lutrgb=r=0:g=0:b=0,"
            f"colorchannelmixer=aa=0.34,boxblur=14:2[{shadow_label}]"
        )
        filters.append(
            f"[{current}][{shadow_label}]overlay=x='({x_expression})+18':"
            f"y='({y_expression})+28'[{shadow_mix_label}]"
        )
        filters.append(
            f"[{shadow_mix_label}][{visible_label}]overlay=x='{x_expression}':"
            f"y='{y_expression}'[{output_label}]"
        )
        current = output_label
    filters.append(f"[{current}]format=yuv420p[v{scene_index}]")
    return ";".join(filters)
