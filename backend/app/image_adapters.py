from __future__ import annotations

import json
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
        quality: str | None = None,
        output_format: str | None = None,
        timeout_seconds: float = 300,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/") if base_url else None
        self.model_name = model_name
        self.size = size
        self.quality = quality
        self.output_format = output_format
        self.timeout_seconds = timeout_seconds
        self.client = client or httpx.Client(timeout=timeout_seconds)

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
        generation_prompt = self.build_generation_prompt(
            prompt, title, subtitle, asset_type
        )
        payload = {
            "model": self.model_name,
            "prompt": generation_prompt,
            "size": self.size,
        }
        if self.quality:
            payload["quality"] = self.quality
        if self.output_format:
            payload["output_format"] = self.output_format
        try:
            response = self.client.post(
                f"{self.base_url or 'https://api.openai.com/v1'}/images/generations",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if response.status_code >= 400:
                raise UpstreamImageGenerationError(
                    f"OpenAI image request failed with {response.status_code}: {response.text[:1000]}"
                )
            data = response.json().get("data") or []
        except Exception as exc:
            raise normalize_upstream_error(exc) from exc
        if not data:
            raise RuntimeError("OpenAI image response did not include image data")

        target = asset_root / relative_path
        write_openai_image_data(data[0], target)


class OpenAIChatImageGenerationAdapter:
    provider = "openai-chat"
    file_extension = "png"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model_name: str = "gpt-image-2",
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.client = client or httpx.Client(timeout=120)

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
        generation_prompt = self.build_generation_prompt(
            prompt,
            title,
            subtitle,
            asset_type,
        )
        try:
            response = self.client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "你是图片生成接口。只返回图片，优先返回 JSON："
                                "{\"b64_json\": string} 或 {\"url\": string}，不要解释。"
                            ),
                        },
                        {
                            "role": "user",
                            "content": generation_prompt,
                        },
                    ],
                    "temperature": 0.2,
                },
            )
            if response.status_code >= 400:
                raise UpstreamImageGenerationError(
                    f"OpenAI chat image request failed with {response.status_code}: {response.text[:1000]}"
                )
            image_payload = _extract_chat_image_payload(response.json())
            target = asset_root / relative_path
            write_chat_image_payload(image_payload, target)
        except Exception as exc:
            raise normalize_upstream_error(exc) from exc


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
        quality = os.getenv("OPENAI_IMAGE_QUALITY", "").strip() or None
        output_format = os.getenv("OPENAI_IMAGE_OUTPUT_FORMAT", "").strip() or None
        timeout_seconds = float(os.getenv("OPENAI_IMAGE_TIMEOUT_SECONDS", "300").strip())
        endpoint = os.getenv("OPENAI_IMAGE_ENDPOINT", "").strip().lower()
        if (
            endpoint in {"chat", "chat_completions", "chat-completions"}
            and model_name != "gpt-image-2"
        ):
            return OpenAIChatImageGenerationAdapter(
                api_key=api_key,
                base_url=base_url or "https://api.openai.com/v1",
                model_name=model_name,
            )
        return OpenAIImageGenerationAdapter(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            size=size,
            quality=quality,
            output_format=output_format,
            timeout_seconds=timeout_seconds,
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
    character_label = (
        "secondary character"
        if "神秘人" in prompt or "silver mask" in lower_prompt or "银色面具" in prompt
        else "character"
    )

    if "wide establishing background" in lower_prompt or "background" in lower_prompt:
        return (
            "safe PG-rated fictional concept art, empty environment background, "
            f"{_sanitize_prompt_detail(prompt)}, cinematic lighting, clean environment design, "
            "no readable text, no people, wide establishing view"
        )

    if is_turnaround_sheet:
        return (
            "safe PG-rated fictional concept art, one horizontal character turnaround sheet, "
            "three clearly separated full-body columns: front view, side view, back view, "
            f"same original {character_label} in every column, {_sanitize_prompt_detail(prompt)}, "
            "neutral standing pose, calm expression, clean white studio background, "
            "consistent outfit, no readable text"
        )

    return (
        f"safe PG-rated fictional concept art, full body {view} view, "
        f"original {character_label}, {_sanitize_prompt_detail(prompt)}, "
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
            f"电影概念设计背景图，{_clean_chinese_detail(title, '故事主要场景')}，"
            f"{_clean_chinese_detail(subtitle, '电影感主光')}，"
            f"{_extract_key_elements(prompt)}，宽幅远景，无人物，无文字，高质量场景设定图。"
        )

    return (
        "一张横向角色设定图，画面分成三列，正面、侧面、背面三个全身视图。"
        f"同一个原创角色：{_clean_chinese_detail(title, '主角')}，"
        f"{_clean_chinese_detail(subtitle, '符合故事背景的服装')}，"
        f"{_extract_character_detail(prompt)}。三个视图必须服装一致、比例一致、"
        "站姿中性，从头到脚完整可见。白色背景，角色设定图风格，"
        "不要街景，不要建筑，不要多人，不要裁切，不要文字。"
    )


def _sanitize_prompt_detail(prompt: str) -> str:
    detail = re.sub(r"\s+", " ", prompt).strip()
    replacements = {
        "危险": "dramatic",
        "追踪": "following a visual clue",
        "面部被银色面具遮挡": "silver decorative face accessory",
        "神秘人": "secondary character",
        "mask": "decorative face accessory",
        "weapon": "prop",
        "blood": "red accent",
        "law": "official",
    }
    for unsafe, safe in replacements.items():
        detail = re.sub(re.escape(unsafe), safe, detail, flags=re.IGNORECASE)
    return detail[:700]


def _clean_chinese_detail(value: str, fallback: str) -> str:
    detail = re.sub(r"\s+", " ", value).strip(" ，。,.")
    return detail or fallback


def _extract_key_elements(prompt: str) -> str:
    match = re.search(r"key elements:\s*([^,，。]+(?:[,，]\s*[^,，。]+)*)", prompt)
    if match:
        return _clean_chinese_detail(match.group(1), "主场景，环境光，空间层次")
    return _clean_chinese_detail(prompt, "主场景，环境光，空间层次")


def _extract_character_detail(prompt: str) -> str:
    detail = re.sub(r"^Character turnaround sheet of\s*", "", prompt, flags=re.IGNORECASE)
    detail = re.sub(
        r"front view, side view, back view in one image,?\s*same character,?\s*",
        "",
        detail,
        flags=re.IGNORECASE,
    )
    detail = detail.replace("wearing", "服装")
    return _clean_chinese_detail(detail, "清晰可辨的外观特征")


def normalize_upstream_error(exc: Exception) -> UpstreamImageGenerationError:
    message = str(exc)
    if "524" in message and "A timeout occurred" in message:
        host_match = re.search(r"<title>\s*([^|\s<]+)\s*\|\s*524:", message)
        host = host_match.group(1).strip() if host_match else "unknown"
        return UpstreamImageGenerationError(
            "Image relay timed out behind Cloudflare while generating the image. "
            f"Host: {host}. Status: 524."
        )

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
    b64_json = _read_image_data_field(data_item, "b64_json")
    if b64_json:
        target.write_bytes(b64decode(b64_json))
        return

    url = _read_image_data_field(data_item, "url")
    if url:
        target.write_bytes((fetch_url or _fetch_image_url)(url))
        return

    raise RuntimeError("OpenAI image response did not include b64_json or url")


def _read_image_data_field(data_item: object, key: str) -> str | None:
    if isinstance(data_item, dict):
        value = data_item.get(key)
    else:
        value = getattr(data_item, key, None)
    return value if isinstance(value, str) and value.strip() else None


def write_chat_image_payload(
    image_payload: dict[str, str],
    target: Path,
    fetch_url: Callable[[str], bytes] | None = None,
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    b64_json = image_payload.get("b64_json") or image_payload.get("image_base64")
    if b64_json:
        if b64_json.startswith("data:"):
            b64_json = b64_json.split(",", 1)[1]
        target.write_bytes(b64decode(b64_json))
        return

    url = image_payload.get("url") or image_payload.get("image_url")
    if url:
        if url.startswith("data:"):
            target.write_bytes(b64decode(url.split(",", 1)[1]))
            return
        target.write_bytes((fetch_url or _fetch_image_url)(url))
        return

    raise RuntimeError("OpenAI chat image response did not include b64_json or url")


def _extract_chat_image_payload(data: dict) -> dict[str, str]:
    choices = data.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                image_url = item.get("image_url")
                if isinstance(image_url, dict) and image_url.get("url"):
                    return {"url": image_url["url"]}
                if item.get("type") in {"image_url", "output_image"} and item.get("url"):
                    return {"url": item["url"]}
                if item.get("b64_json"):
                    return {"b64_json": item["b64_json"]}
        if isinstance(content, str):
            return _parse_chat_image_content(content)

    for key in ("b64_json", "image_base64", "url", "image_url"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return {key: value.strip()}

    raise RuntimeError("OpenAI chat image response did not include image data")


def _parse_chat_image_content(content: str) -> dict[str, str]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        for key in ("b64_json", "image_base64", "url", "image_url"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return {key: value.strip()}

    data_url_match = re.search(r"data:image/[^;]+;base64,[A-Za-z0-9+/=\s]+", text)
    if data_url_match:
        return {"url": re.sub(r"\s+", "", data_url_match.group(0))}

    url_match = re.search(r"https?://\S+", text)
    if url_match:
        return {"url": url_match.group(0).rstrip(").,，。")}

    b64_match = re.search(r"[A-Za-z0-9+/]{80,}={0,2}", text)
    if b64_match:
        return {"b64_json": b64_match.group(0)}

    raise RuntimeError("OpenAI chat image response did not include image data")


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
