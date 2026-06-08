from __future__ import annotations

import os
import re
import time
from base64 import b64decode
from pathlib import Path
from typing import Callable, Protocol

import httpx

from app.asset_generator import write_svg_asset


class ImageGenerationAdapter(Protocol):
    provider: str
    model_name: str
    file_extension: str

    def build_generation_prompt(
        self,
        prompt: str,
        title: str,
        subtitle: str,
        asset_type: str,
    ) -> str:
        pass

    def generate(
        self,
        asset_root: Path,
        relative_path: str,
        title: str,
        subtitle: str,
        prompt: str,
        palette: tuple[str, str],
        asset_type: str = "",
    ) -> None:
        pass


class AdapterConfigurationError(ValueError):
    pass


class UpstreamImageGenerationError(RuntimeError):
    pass


class MockImageGenerationAdapter:
    provider = "mock"
    model_name = "local-svg"
    file_extension = "svg"

    def build_generation_prompt(
        self,
        prompt: str,
        title: str,
        subtitle: str,
        asset_type: str,
    ) -> str:
        return prompt

    def generate(
        self,
        asset_root: Path,
        relative_path: str,
        title: str,
        subtitle: str,
        prompt: str,
        palette: tuple[str, str],
        asset_type: str = "",
    ) -> None:
        write_svg_asset(asset_root, relative_path, title, subtitle, palette)


class OpenAIImageGenerationAdapter:
    provider = "openai"
    file_extension = "png"

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        model_name: str = "gpt-image-2",
        size: str = "1024x1024",
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model_name = model_name
        self.size = size

    def build_generation_prompt(
        self,
        prompt: str,
        title: str,
        subtitle: str,
        asset_type: str,
    ) -> str:
        return build_safe_image_prompt(prompt)

    def generate(
        self,
        asset_root: Path,
        relative_path: str,
        title: str,
        subtitle: str,
        prompt: str,
        palette: tuple[str, str],
        asset_type: str = "",
    ) -> None:
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "openai package is required when IMAGE_PROVIDER=openai. "
                "Install backend requirements inside the project .venv."
            ) from exc

        client_kwargs = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        client = OpenAI(**client_kwargs)

        try:
            response = client.images.generate(
                model=self.model_name,
                prompt=self.build_generation_prompt(
                    prompt, title, subtitle, asset_type
                ),
                size=self.size,
            )
        except Exception as exc:
            raise normalize_upstream_error(exc) from exc
        if not response.data:
            raise RuntimeError("OpenAI image response did not include image data")

        target = asset_root / relative_path
        write_openai_image_data(response.data[0], target)


class DashScopeImageGenerationAdapter:
    provider = "dashscope"
    file_extension = "png"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://dashscope.aliyuncs.com",
        model_name: str = "qwen-image",
        size: str = "1024*1024",
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.size = size

    def build_generation_prompt(
        self,
        prompt: str,
        title: str,
        subtitle: str,
        asset_type: str,
    ) -> str:
        return build_dashscope_image_prompt(
            prompt,
            title=title,
            subtitle=subtitle,
            asset_type=asset_type,
        )

    def generate(
        self,
        asset_root: Path,
        relative_path: str,
        title: str,
        subtitle: str,
        prompt: str,
        palette: tuple[str, str],
        asset_type: str = "",
    ) -> None:
        payload = {
            "model": self.model_name,
            "input": {
                "prompt": self.build_generation_prompt(
                    prompt, title, subtitle, asset_type
                )
            },
            "parameters": {"size": self.size, "n": 1},
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-DashScope-Async": "enable",
        }
        try:
            response = httpx.post(
                f"{self.base_url}/api/v1/services/aigc/text2image/image-synthesis",
                headers=headers,
                json=payload,
                timeout=120,
            )
            raise_for_dashscope_error(response)
            task_id = _extract_dashscope_task_id(response.json())
            result = _poll_dashscope_task(self.base_url, headers, task_id)
            image_url = _extract_dashscope_image_url(result)
            target = asset_root / relative_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_fetch_image_url(image_url))
        except Exception as exc:
            raise normalize_upstream_error(exc) from exc


def build_image_adapter_from_env() -> ImageGenerationAdapter:
    provider = os.getenv("IMAGE_PROVIDER", "mock").strip().lower()
    if provider in ("", "mock", "local", "svg"):
        return MockImageGenerationAdapter()

    if provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise AdapterConfigurationError(
                "OPENAI_API_KEY is required when IMAGE_PROVIDER=openai"
            )
        base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
        model_name = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2").strip()
        size = os.getenv("OPENAI_IMAGE_SIZE", "1024x1024").strip()
        return OpenAIImageGenerationAdapter(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            size=size,
        )

    if provider in ("dashscope", "qianwen", "qwen"):
        api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            raise AdapterConfigurationError(
                "DASHSCOPE_API_KEY is required when IMAGE_PROVIDER=dashscope"
            )
        base_url = os.getenv(
            "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com"
        ).strip()
        model_name = os.getenv("DASHSCOPE_IMAGE_MODEL", "qwen-image").strip()
        size = os.getenv("DASHSCOPE_IMAGE_SIZE", "1024*1024").strip()
        return DashScopeImageGenerationAdapter(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            size=size,
        )

    raise AdapterConfigurationError(f"Unsupported IMAGE_PROVIDER: {provider}")


def build_safe_image_prompt(prompt: str) -> str:
    lower_prompt = prompt.lower()
    is_turnaround_sheet = (
        "turnaround sheet" in lower_prompt
        or "front view, side view, back view in one image" in lower_prompt
        or "character_turnaround_sheet" in lower_prompt
    )
    view = "front"
    if "side view" in lower_prompt:
        view = "side"
    elif "back view" in lower_prompt:
        view = "back"

    if "wide establishing background" in lower_prompt or "background" in lower_prompt:
        return (
            "safe PG-rated fictional concept art, empty neon city street background, "
            "evening atmosphere, rainy reflections on pavement, cinematic lighting, "
            "clean environment design, no readable text, no people, wide establishing view"
        )

    if "神秘人" in prompt or "silver mask" in lower_prompt or "银色面具" in prompt:
        if is_turnaround_sheet:
            return (
                "safe PG-rated fictional concept art, one horizontal character turnaround sheet, "
                "three clearly separated full-body columns: front view, side view, back view, "
                "same original secondary character in every column, long dark coat, black gloves, "
                "silver decorative face accessory, neutral standing pose, calm expression, "
                "clean white studio background, consistent outfit, no readable text"
            )
        return (
            f"safe PG-rated fictional concept art, full body {view} view, "
            "original secondary character, long dark coat, silver decorative face accessory, "
            "neutral standing pose, calm expression, clean white studio background, "
            "character design sheet, consistent outfit"
        )

    if is_turnaround_sheet:
        return (
            "safe PG-rated fictional concept art, one horizontal character turnaround sheet, "
            "three clearly separated full-body columns: front view, side view, back view, "
            "same original main character in every column, gray long coat, dark shirt, black boots, "
            "neutral standing pose, calm expression, clean white studio background, "
            "consistent outfit, no readable text"
        )

    return (
        f"safe PG-rated fictional concept art, full body {view} view, "
        "original main character, gray long coat, dark shirt, black boots, "
        "neutral standing pose, calm expression, clean white studio background, "
        "character design sheet, consistent outfit"
    )


def build_dashscope_image_prompt(
    prompt: str,
    title: str = "",
    subtitle: str = "",
    asset_type: str = "",
) -> str:
    if asset_type == "background":
        return (
            "电影概念设计背景图，赛博城市街道，黄昏雨天，湿润路面反射霓虹灯光，"
            "街道空旷，远处高楼和灯牌，冷色调，宽幅远景，无人物，无文字，"
            "高质量场景设定图。"
        )

    if (
        "神秘人" in title
        or "神秘人" in subtitle
        or "神秘人" in prompt
        or "银色面具" in prompt
    ):
        return (
            "一张横向角色设定图，画面分成三列，正面、侧面、背面三个全身视图。"
            "同一个原创角色：神秘人，修长身形，深色长外套，黑色手套，银色装饰面具。"
            "三个视图必须服装一致、比例一致、站姿中性，从头到脚完整可见。"
            "白色背景，角色设定图风格，不要街景，不要建筑，不要多人，不要裁切，不要文字。"
        )

    return (
        "一张横向角色设定图，画面分成三列，正面、侧面、背面三个全身视图。"
        "同一个原创角色：林岚，年轻女性，短黑发，冷静眼神，灰色长风衣，"
        "深色衬衫，黑色短靴，银色怀表小道具。三个视图必须服装一致、比例一致、"
        "站姿中性，从头到脚完整可见。白色背景，角色设定图风格，"
        "不要街景，不要建筑，不要多人，不要裁切，不要文字。"
    )


def normalize_upstream_error(exc: Exception) -> UpstreamImageGenerationError:
    message = str(exc)
    if "Cloudflare" in message or "Sorry, you have been blocked" in message:
        host_match = re.search(
            r"unable to access</span>\s*([^<\s]+)", message, re.IGNORECASE
        )
        if not host_match:
            host_match = re.search(
                r"unable to access\s+([^<\s]+)", message, re.IGNORECASE
            )
        ray_match = re.search(
            r"Cloudflare Ray ID:\s*<[^>]+>([^<]+)<", message, re.IGNORECASE
        )
        if not ray_match:
            ray_match = re.search(
                r"Cloudflare Ray ID:\s*([a-zA-Z0-9]+)", message, re.IGNORECASE
            )
        host = host_match.group(1).strip() if host_match else "unknown"
        ray_id = ray_match.group(1).strip() if ray_match else "unknown"
        return UpstreamImageGenerationError(
            "Image relay was blocked by Cloudflare before reaching the model. "
            f"Host: {host}. Ray ID: {ray_id}."
        )

    return UpstreamImageGenerationError(message)


def write_openai_image_data(
    data_item: object,
    target: Path,
    fetch_url: Callable[[str], bytes] | None = None,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    b64_json = getattr(data_item, "b64_json", None)
    if b64_json:
        target.write_bytes(b64decode(b64_json))
        return

    url = getattr(data_item, "url", None)
    if url:
        target.write_bytes((fetch_url or _fetch_image_url)(url))
        return

    raise RuntimeError("OpenAI image response did not include b64_json or url")


def _fetch_image_url(url: str) -> bytes:
    response = httpx.get(
        url,
        timeout=60,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; StoryVideoAgent/1.0)",
            "Accept": "image/avif,image/webp,image/png,image/jpeg,*/*",
        },
    )
    if response.status_code >= 400:
        body = response.text[:500]
        raise UpstreamImageGenerationError(
            f"Image URL download failed with {response.status_code}: {body}"
        )
    return response.content


def raise_for_dashscope_error(response: object) -> None:
    if getattr(response, "status_code", 200) < 400:
        return
    status_code = getattr(response, "status_code", "unknown")
    body = getattr(response, "text", "")
    raise UpstreamImageGenerationError(
        f"DashScope request failed with {status_code}: {str(body)[:1000]}"
    )


def _extract_dashscope_task_id(data: dict) -> str:
    output = data.get("output") or {}
    task_id = output.get("task_id")
    if task_id:
        return task_id
    raise RuntimeError(f"DashScope image response did not include task_id: {data}")


def _poll_dashscope_task(base_url: str, headers: dict[str, str], task_id: str) -> dict:
    poll_headers = {
        key: value
        for key, value in headers.items()
        if key.lower() != "x-dashscope-async"
    }
    url = f"{base_url}/api/v1/tasks/{task_id}"
    for _ in range(60):
        response = httpx.get(url, headers=poll_headers, timeout=60)
        raise_for_dashscope_error(response)
        data = response.json()
        status = (data.get("output") or {}).get("task_status")
        if status == "SUCCEEDED":
            return data
        if status in {"FAILED", "UNKNOWN"}:
            raise RuntimeError(f"DashScope task failed: {data}")
        time.sleep(2)
    raise RuntimeError(f"DashScope task timed out: {task_id}")


def _extract_dashscope_image_url(data: dict) -> str:
    output = data.get("output") or {}
    results = output.get("results") or []
    if results and results[0].get("url"):
        return results[0]["url"]
    if output.get("url"):
        return output["url"]
    raise RuntimeError(f"DashScope image response did not include image URL: {data}")
