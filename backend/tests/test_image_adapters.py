import json
from base64 import b64encode
from pathlib import Path
from types import SimpleNamespace

import httpx

from app.image_adapters import (
    DashScopeImageGenerationAdapter,
    UpstreamImageGenerationError,
    OpenAIChatImageGenerationAdapter,
    OpenAIImageGenerationAdapter,
    build_image_adapter_from_env,
    build_dashscope_image_prompt,
    build_safe_image_prompt,
    normalize_upstream_error,
    raise_for_dashscope_error,
    write_openai_image_data,
    _extract_dashscope_task_id,
    _extract_dashscope_image_url,
)
from app.service import StoryTaskService


class FakeImageAdapter:
    provider = "fake"
    model_name = "unit-test-image"
    file_extension = "png"

    def build_generation_prompt(
        self,
        prompt: str,
        title: str,
        subtitle: str,
        asset_type: str,
    ) -> str:
        return f"generated::{asset_type}::{title}"

    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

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
        self.calls.append(
            {
                "relative_path": relative_path,
                "title": title,
                "subtitle": subtitle,
                "prompt": prompt,
                "palette": ",".join(palette),
                "asset_type": asset_type,
            }
        )
        target = asset_root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake image bytes")


class FakeDashScopeAdapter(DashScopeImageGenerationAdapter):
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
        target = asset_root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake dashscope image")


def test_story_service_uses_injected_image_adapter(tmp_path: Path) -> None:
    adapter = FakeImageAdapter()
    service = StoryTaskService(asset_root=tmp_path, image_adapter=adapter)

    task = service.create_task("黄昏的赛博城市里，女侦探林岚追踪神秘人。")

    assert len(adapter.calls) == 3
    assert all(asset.file_path.endswith(".png") for asset in task.image_assets)
    assert all(asset.model_provider == "fake" for asset in task.image_assets)
    assert all(asset.model_name == "unit-test-image" for asset in task.image_assets)
    assert task.image_assets[0].generation_prompt == "generated::character_turnaround_sheet::林岚 · 人物三视图"
    assert all((tmp_path / asset.file_path).exists() for asset in task.image_assets)
    assert "Character turnaround sheet" in adapter.calls[0]["prompt"]
    assert "front view, side view, back view in one image" in adapter.calls[0]["prompt"]


def test_dashscope_generation_prompts_are_distinct_in_pipeline(tmp_path: Path) -> None:
    adapter = FakeDashScopeAdapter(api_key="test-key")
    service = StoryTaskService(asset_root=tmp_path, image_adapter=adapter)

    task = service.create_task("黄昏的赛博城市里，女侦探林岚穿着灰色风衣，追踪一个戴银色面具的神秘人。")

    sheet_prompts = [
        asset.generation_prompt
        for asset in task.image_assets
        if asset.asset_type == "character_turnaround_sheet"
    ]
    assert len(sheet_prompts) == 2
    assert all("正面、侧面、背面" in prompt for prompt in sheet_prompts)
    assert any("神秘人" in asset.generation_prompt for asset in task.image_assets)
    assert any("无人物" in asset.generation_prompt for asset in task.image_assets)
    assert len({asset.generation_prompt for asset in task.image_assets}) == 3


def test_build_openai_adapter_from_env_supports_base_url(monkeypatch) -> None:
    monkeypatch.setenv("IMAGE_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "relay-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.example.com/v1")
    monkeypatch.setenv("OPENAI_IMAGE_MODEL", "gpt-image-2")
    monkeypatch.setenv("OPENAI_IMAGE_SIZE", "1024x1024")
    monkeypatch.setenv("OPENAI_IMAGE_QUALITY", "high")
    monkeypatch.setenv("OPENAI_IMAGE_OUTPUT_FORMAT", "png")
    monkeypatch.setenv("OPENAI_IMAGE_TIMEOUT_SECONDS", "300")
    monkeypatch.delenv("OPENAI_IMAGE_ENDPOINT", raising=False)

    adapter = build_image_adapter_from_env()

    assert isinstance(adapter, OpenAIImageGenerationAdapter)
    assert adapter.api_key == "relay-key"
    assert adapter.base_url == "https://relay.example.com/v1"
    assert adapter.model_name == "gpt-image-2"
    assert adapter.size == "1024x1024"
    assert adapter.quality == "high"
    assert adapter.output_format == "png"
    assert adapter.timeout_seconds == 300


def test_openai_image_adapter_posts_to_images_generations_and_saves_b64(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    image_bytes = b"png bytes"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "b64_json": b64encode(image_bytes).decode("ascii"),
                    }
                ]
            },
        )

    adapter = OpenAIImageGenerationAdapter(
        api_key="relay-key",
        base_url="https://relay.example.com/v1",
        model_name="gpt-image-2",
        size="1024x1024",
        quality="high",
        output_format="png",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    adapter.generate(
        asset_root=tmp_path,
        relative_path="task_123/asset_001.png",
        title="赛博猫 · 图片",
        subtitle="霓虹街道",
        prompt="生成一张赛博朋克风格的猫，霓虹灯街道，电影感，高细节",
        palette=("#000", "#fff"),
        asset_type="background",
    )

    assert (tmp_path / "task_123/asset_001.png").read_bytes() == image_bytes
    assert str(requests[0].url) == "https://relay.example.com/v1/images/generations"
    assert requests[0].headers["Authorization"] == "Bearer relay-key"
    request_body = requests[0].content.decode("utf-8")
    assert '"model":"gpt-image-2"' in request_body
    assert '"size":"1024x1024"' in request_body
    assert '"quality":"high"' in request_body
    assert '"output_format":"png"' in request_body


def test_openai_image_adapter_uses_minimal_generation_payload_by_default(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    image_bytes = b"png bytes"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "b64_json": b64encode(image_bytes).decode("ascii"),
                    }
                ]
            },
        )

    adapter = OpenAIImageGenerationAdapter(
        api_key="relay-key",
        base_url="https://yuansan.qzz.io/v1",
        model_name="gpt-image-2",
        size="1024x1024",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    adapter.generate(
        asset_root=tmp_path,
        relative_path="task_123/asset_001.png",
        title="长沙宣传图",
        subtitle="城市宣传",
        prompt="生成长沙的宣传图",
        palette=("#000", "#fff"),
        asset_type="background",
    )

    assert str(requests[0].url) == "https://yuansan.qzz.io/v1/images/generations"
    assert json.loads(requests[0].content) == {
        "model": "gpt-image-2",
        "prompt": adapter.build_generation_prompt(
            "生成长沙的宣传图",
            "长沙宣传图",
            "城市宣传",
            "background",
        ),
        "size": "1024x1024",
    }
    assert (tmp_path / "task_123/asset_001.png").read_bytes() == image_bytes


def test_build_openai_adapter_from_env_supports_chat_completions_image_endpoint(monkeypatch) -> None:
    monkeypatch.setenv("IMAGE_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "relay-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.example.com/v1")
    monkeypatch.setenv("OPENAI_IMAGE_MODEL", "gpt-4o")
    monkeypatch.setenv("OPENAI_IMAGE_ENDPOINT", "chat_completions")

    adapter = build_image_adapter_from_env()

    assert isinstance(adapter, OpenAIChatImageGenerationAdapter)
    assert adapter.api_key == "relay-key"
    assert adapter.base_url == "https://relay.example.com/v1"
    assert adapter.model_name == "gpt-4o"


def test_build_openai_adapter_from_env_uses_images_api_for_gpt_image_2_even_with_stale_chat_endpoint(monkeypatch) -> None:
    monkeypatch.setenv("IMAGE_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "relay-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.example.com/v1")
    monkeypatch.setenv("OPENAI_IMAGE_MODEL", "gpt-image-2")
    monkeypatch.setenv("OPENAI_IMAGE_ENDPOINT", "chat_completions")

    adapter = build_image_adapter_from_env()

    assert isinstance(adapter, OpenAIImageGenerationAdapter)
    assert adapter.base_url == "https://relay.example.com/v1"
    assert adapter.model_name == "gpt-image-2"


def test_openai_chat_image_adapter_posts_to_chat_completions_and_saves_b64(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []
    image_bytes = b"png bytes"

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"b64_json":"'
                                + b64encode(image_bytes).decode("ascii")
                                + '"}'
                            )
                        }
                    }
                ]
            },
        )

    adapter = OpenAIChatImageGenerationAdapter(
        api_key="relay-key",
        base_url="https://relay.example.com/v1",
        model_name="gpt-image-2",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    adapter.generate(
        asset_root=tmp_path,
        relative_path="task_123/asset_001.png",
        title="艾拉 · 人物三视图",
        subtitle="精灵弓手 / 皮甲、长弓",
        prompt="Character turnaround sheet of 艾拉, 精灵弓手, wearing 皮甲、长弓",
        palette=("#000", "#fff"),
        asset_type="character_turnaround_sheet",
    )

    assert (tmp_path / "task_123/asset_001.png").read_bytes() == image_bytes
    assert str(requests[0].url) == "https://relay.example.com/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer relay-key"
    request_body = requests[0].content.decode("utf-8")
    assert '"model":"gpt-image-2"' in request_body
    assert "只返回图片" in request_body


def test_build_dashscope_adapter_from_env(monkeypatch) -> None:
    monkeypatch.setenv("IMAGE_PROVIDER", "dashscope")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dashscope-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com")
    monkeypatch.setenv("DASHSCOPE_IMAGE_MODEL", "qwen-image")
    monkeypatch.setenv("DASHSCOPE_IMAGE_SIZE", "1024*1024")

    adapter = build_image_adapter_from_env()

    assert isinstance(adapter, DashScopeImageGenerationAdapter)
    assert adapter.api_key == "dashscope-key"
    assert adapter.base_url == "https://dashscope.aliyuncs.com"
    assert adapter.model_name == "qwen-image"
    assert adapter.size == "1024*1024"


def test_extract_dashscope_task_id_and_image_url() -> None:
    task_response = {"output": {"task_id": "task-123"}}
    result_response = {"output": {"task_status": "SUCCEEDED", "results": [{"url": "https://example.com/a.png"}]}}

    assert _extract_dashscope_task_id(task_response) == "task-123"
    assert _extract_dashscope_image_url(result_response) == "https://example.com/a.png"


def test_raise_for_dashscope_error_includes_response_body() -> None:
    class Response:
        status_code = 403
        text = '{"code":"InvalidApiKey","message":"forbidden"}'

        def raise_for_status(self):
            import httpx

            raise httpx.HTTPStatusError("403", request=None, response=self)

    try:
        raise_for_dashscope_error(Response())
    except UpstreamImageGenerationError as exc:
        assert "DashScope request failed with 403" in str(exc)
        assert "InvalidApiKey" in str(exc)
    else:
        raise AssertionError("expected UpstreamImageGenerationError")


def test_write_openai_image_data_accepts_b64_json(tmp_path: Path) -> None:
    target = tmp_path / "asset.png"
    data_item = SimpleNamespace(b64_json=b64encode(b"png bytes").decode("ascii"), url=None)

    write_openai_image_data(data_item, target)

    assert target.read_bytes() == b"png bytes"


def test_write_openai_image_data_accepts_url_response(tmp_path: Path) -> None:
    target = tmp_path / "asset.png"
    data_item = SimpleNamespace(b64_json=None, url="https://relay.example.com/generated.png")

    write_openai_image_data(
        data_item,
        target,
        fetch_url=lambda url: b"downloaded png bytes" if url == data_item.url else b"",
    )

    assert target.read_bytes() == b"downloaded png bytes"


def test_build_safe_image_prompt_rewrites_block_prone_terms() -> None:
    prompt = (
        "Character turnaround sheet of 危险的神秘人，面部被银色面具遮挡，追踪目标，"
        "front view, side view, back view in one image, dark suspense scene"
    )

    safe_prompt = build_safe_image_prompt(prompt)

    assert "safe PG-rated fictional concept art" in safe_prompt
    assert "one horizontal character turnaround sheet" in safe_prompt
    assert "front view, side view, back view" in safe_prompt
    assert "same original secondary character" in safe_prompt
    assert "neutral standing pose" in safe_prompt
    assert "危险" not in safe_prompt
    assert "追踪" not in safe_prompt
    assert "面部被银色面具遮挡" not in safe_prompt
    assert "神秘人" not in safe_prompt
    assert "mask" not in safe_prompt.lower()
    assert "weapon" not in safe_prompt.lower()
    assert "blood" not in safe_prompt.lower()
    assert "law" not in safe_prompt.lower()


def test_build_dashscope_image_prompt_keeps_assets_distinct() -> None:
    linlan_sheet = build_dashscope_image_prompt(
        "Character turnaround sheet of 林岚, 女侦探, 短黑发，冷静眼神, wearing 灰色长风衣、深色衬衫、黑色短靴",
        title="林岚 · 人物三视图",
        subtitle="女侦探 / 灰色长风衣、深色衬衫、黑色短靴",
        asset_type="character_turnaround_sheet",
    )
    mystery_sheet = build_dashscope_image_prompt(
        "Character turnaround sheet of 神秘人, 神秘人, 身形修长，面部被银色面具遮挡, wearing 深色长外套、银色面具、黑色手套",
        title="神秘人 · 人物三视图",
        subtitle="神秘人 / 深色长外套、银色面具、黑色手套",
        asset_type="character_turnaround_sheet",
    )
    background = build_dashscope_image_prompt(
        "Wide establishing background of 赛博城市街道, 黄昏, 雨, 霓虹反光与冷色雨光",
        title="赛博城市街道 · 背景图",
        subtitle="黄昏 / 雨 / 霓虹反光与冷色雨光",
        asset_type="background",
    )

    assert "正面、侧面、背面" in linlan_sheet
    assert "正面、侧面、背面" in mystery_sheet
    assert "赛博城市街道" in background
    assert "一张横向角色设定图" in linlan_sheet
    assert "林岚" in linlan_sheet
    assert "神秘人" in mystery_sheet
    assert "白色背景" in mystery_sheet
    assert "无人物" in background
    assert len({linlan_sheet, mystery_sheet, background}) == 3


def test_dashscope_image_prompt_uses_current_story_details() -> None:
    hero_sheet = build_dashscope_image_prompt(
        "Character turnaround sheet of 艾拉, 精灵弓手, 银发尖耳、绿色斗篷, wearing 皮甲、长弓, "
        "front view, side view, back view in one image, same character, cinematic fantasy",
        title="艾拉 · 人物三视图",
        subtitle="精灵弓手 / 皮甲、长弓",
        asset_type="character_turnaround_sheet",
    )
    forest_background = build_dashscope_image_prompt(
        "Wide establishing background of 月光森林, 夜晚, 薄雾, 银色月光穿过树冠, "
        "key elements: 古树, 溪流, 萤火虫, cinematic fantasy",
        title="月光森林 · 背景图",
        subtitle="夜晚 / 薄雾 / 银色月光穿过树冠",
        asset_type="background",
    )

    assert "艾拉" in hero_sheet
    assert "精灵弓手" in hero_sheet
    assert "皮甲、长弓" in hero_sheet
    assert "林岚" not in hero_sheet
    assert "神秘人" not in hero_sheet
    assert "赛博城市街道" not in forest_background
    assert "月光森林" in forest_background
    assert "古树, 溪流, 萤火虫" in forest_background
    assert "夜晚 / 薄雾 / 银色月光穿过树冠" in forest_background


def test_normalize_upstream_error_summarizes_cloudflare_html() -> None:
    html_error = """
    <!DOCTYPE html>
    <html><head><title>Attention Required! | Cloudflare</title></head>
    <body><h1>Sorry, you have been blocked</h1>
    <h2>You are unable to access sharedchat.cc</h2>
    <strong>Cloudflare Ray ID: a0848ad0a89e2f20</strong></body></html>
    """

    error = normalize_upstream_error(Exception(html_error))

    assert isinstance(error, UpstreamImageGenerationError)
    assert str(error) == (
        "Image relay was blocked by Cloudflare before reaching the model. "
        "Host: sharedchat.cc. Ray ID: a0848ad0a89e2f20."
    )


def test_normalize_upstream_error_summarizes_cloudflare_timeout() -> None:
    error = normalize_upstream_error(
        RuntimeError(
            "OpenAI image request failed with 524: "
            "<title>yuansan.qzz.io | 524: A timeout occurred</title>"
        )
    )

    assert isinstance(error, UpstreamImageGenerationError)
    assert str(error) == (
        "Image relay timed out behind Cloudflare while generating the image. "
        "Host: yuansan.qzz.io. Status: 524."
    )
