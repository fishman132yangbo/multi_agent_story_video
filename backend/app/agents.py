from __future__ import annotations

import json
import os
import re
from typing import Any, Protocol

import httpx

from app.schemas import (
    CharacterBible,
    EnvironmentBible,
    PromptSpec,
    Shot,
    StoryCharacter,
    StoryEvent,
    StoryFacts,
    WorldBible,
)


class UpstreamStoryAnalysisError(RuntimeError):
    pass


class StoryAnalysisAdapter(Protocol):
    provider: str
    model_name: str

    def analyze(self, user_prompt: str) -> StoryFacts:
        pass


class HeuristicStoryAnalysisAdapter:
    provider = "heuristic"
    model_name = "local-rules"

    def analyze(self, user_prompt: str) -> StoryFacts:
        return parse_story(user_prompt)


def _story_analysis_messages(user_prompt: str, max_duration_seconds: int) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "你是短视频故事分析 Agent。只返回 JSON，不要 markdown。"
                "JSON schema: {\"events\":[{\"event_id\":string,\"order\":number,"
                "\"summary\":string,\"characters\":[string],\"location\":string,"
                "\"action\":string}],\"characters\":[{\"name\":string,"
                "\"role\":string,\"traits\":[string]}],\"background\":string,"
                "\"time_of_day\":string,\"weather\":string,\"mood\":string,"
                "\"core_action\":string,\"visual_style\":string,"
                "\"recommended_duration_seconds\":number,"
                "\"duration_reason\":string}。"
                "characters 只返回故事中需要生成可视形象的主要人物，最多 2 个，"
                "不要把道具、无人机、建筑、路人、群众或背景元素当成人物。"
                "recommended_duration_seconds 必须由故事复杂度、人物数量、动作节奏和镜头需求决定，"
                f"但这是短视频，时长必须在 3 到 {max_duration_seconds} 秒之间，"
                "单句短提示词通常推荐 6 到 10 秒，只有明确包含多场景、多动作或复杂转折时才接近上限，"
                "不要固定为某个默认值。"
            ),
        },
        {
            "role": "user",
            "content": f"请分析这个视频提示词并给出推荐视频时长：{user_prompt}",
        },
    ]


class OpenAIStoryAnalysisAdapter:
    provider = "openai"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model_name: str = "gpt-4.1-mini",
        client: httpx.Client | None = None,
        max_duration_seconds: int = 15,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.client = client or httpx.Client(timeout=120)
        self.max_duration_seconds = max(3, max_duration_seconds)

    def analyze(self, user_prompt: str) -> StoryFacts:
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "messages": _story_analysis_messages(
                    user_prompt,
                    self.max_duration_seconds,
                ),
                "temperature": 0.2,
                "response_format": {"type": "json_object"},
            },
        )
        if response.status_code >= 400:
            raise UpstreamStoryAnalysisError(
                f"Story analysis request failed with {response.status_code}: {response.text[:1000]}"
            )
        data = response.json()
        content = _extract_chat_completion_content(data)
        return _coerce_story_facts(
            _parse_story_analysis_json(content),
            user_prompt,
            self.max_duration_seconds,
        )


class DeepSeekStoryAnalysisAdapter:
    provider = "deepseek"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model_name: str = "deepseek-v4-flash",
        client: httpx.Client | None = None,
        max_duration_seconds: int = 15,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.client = client or httpx.Client(timeout=120)
        self.max_duration_seconds = max(3, max_duration_seconds)

    def analyze(self, user_prompt: str) -> StoryFacts:
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "messages": _story_analysis_messages(
                    user_prompt,
                    self.max_duration_seconds,
                ),
                "temperature": 0.2,
            },
        )
        if response.status_code >= 400:
            raise UpstreamStoryAnalysisError(
                f"Story analysis request failed with {response.status_code}: {response.text[:1000]}"
            )
        data = response.json()
        content = _extract_chat_completion_content(data)
        return _coerce_story_facts(
            _parse_story_analysis_json(content),
            user_prompt,
            self.max_duration_seconds,
        )


def build_story_analysis_adapter_from_env() -> StoryAnalysisAdapter:
    provider = os.getenv("STORY_ANALYSIS_PROVIDER", "").strip().lower()
    if not provider:
        provider = (
            "deepseek"
            if os.getenv("STORY_ANALYSIS_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
            else "heuristic"
        )

    if provider in ("", "heuristic", "mock", "local", "rules"):
        return HeuristicStoryAnalysisAdapter()

    if provider in ("openai", "gpt"):
        api_key = (
            os.getenv("STORY_ANALYSIS_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
        )
        if not api_key:
            raise ValueError(
                "STORY_ANALYSIS_API_KEY or OPENAI_API_KEY is required when STORY_ANALYSIS_PROVIDER=openai"
            )
        base_url = (
            os.getenv("STORY_ANALYSIS_BASE_URL", "").strip()
            or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
        )
        model_name = (
            os.getenv("STORY_ANALYSIS_MODEL", "").strip()
            or os.getenv("OPENAI_STORY_MODEL", "gpt-4.1-mini").strip()
        )
        max_duration_seconds = int(
            os.getenv("STORY_ANALYSIS_MAX_DURATION_SECONDS", "15").strip()
        )
        return OpenAIStoryAnalysisAdapter(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            max_duration_seconds=max_duration_seconds,
        )

    if provider in ("deepseek", "llm"):
        api_key = (
            os.getenv("STORY_ANALYSIS_API_KEY", "").strip()
            or os.getenv("DEEPSEEK_API_KEY", "").strip()
        )
        if not api_key:
            raise ValueError(
                "STORY_ANALYSIS_API_KEY or DEEPSEEK_API_KEY is required when STORY_ANALYSIS_PROVIDER=deepseek"
            )
        base_url = (
            os.getenv("STORY_ANALYSIS_BASE_URL", "").strip()
            or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
        )
        model_name = (
            os.getenv("STORY_ANALYSIS_MODEL", "").strip()
            or os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash").strip()
        )
        max_duration_seconds = int(
            os.getenv("STORY_ANALYSIS_MAX_DURATION_SECONDS", "15").strip()
        )
        return DeepSeekStoryAnalysisAdapter(
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
            max_duration_seconds=max_duration_seconds,
        )

    raise ValueError(f"Unsupported STORY_ANALYSIS_PROVIDER: {provider}")


def _extract_chat_completion_content(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
        text = choices[0].get("text") if isinstance(choices[0], dict) else None
        if isinstance(text, str) and text.strip():
            return text

    error = data.get("error")
    if isinstance(error, dict):
        detail = error.get("message") or error.get("code") or str(error)
    else:
        detail = str(error or data)[:500]
    raise UpstreamStoryAnalysisError(
        f"Story analysis response did not include choices content: {detail}"
    )


def parse_story(user_prompt: str) -> StoryFacts:
    characters = _extract_characters(user_prompt)
    background = _extract_background(user_prompt)
    time_of_day = _extract_time(user_prompt)
    weather = "雨" if any(token in user_prompt for token in ("雨", "雨水", "雨夜")) else "未明确"
    mood = "悬疑危险" if any(token in user_prompt for token in ("追踪", "危险", "神秘")) else "电影感"
    core_action = "追踪神秘人" if "追踪" in user_prompt else "推进故事动作"
    visual_style = "cinematic cyberpunk" if any(token in user_prompt for token in ("赛博", "霓虹")) else "cinematic concept art"

    return StoryFacts(
        events=_build_event_flow(
            characters=characters,
            background=background,
            core_action=core_action,
        ),
        characters=characters,
        background=background,
        time_of_day=time_of_day,
        weather=weather,
        mood=mood,
        core_action=core_action,
        visual_style=visual_style,
        recommended_duration_seconds=12,
        duration_reason="本地规则解析兜底时长。",
    )


def build_world_bible(story_facts: StoryFacts) -> WorldBible:
    return WorldBible(
        summary=f"{story_facts.time_of_day}的{story_facts.background}，氛围为{story_facts.mood}。",
        palette=["deep teal", "neon red", "rain blue"]
        if "cyberpunk" in story_facts.visual_style
        else ["charcoal", "warm amber", "mist gray"],
        continuity_notes=[
            "角色服装、发型和标志物在所有资产中保持一致。",
            "视频镜头优先引用已通过 QA 的人物和背景资产。",
        ],
    )


def design_characters(story_facts: StoryFacts) -> list[CharacterBible]:
    bibles: list[CharacterBible] = []
    for index, character in enumerate(story_facts.characters, start=1):
        character_id = f"char_{index:03d}"
        if character.name == "林岚":
            appearance = "短黑发，冷静眼神，右眼下有一颗小痣"
            outfit = "灰色长风衣、深色衬衫、黑色短靴"
            props = ["银色怀表", "侦探证件"]
            personality = "克制、敏锐、警觉"
        elif character.role == "神秘人":
            appearance = "身形修长，面部被银色面具遮挡"
            outfit = "深色长外套、银色面具、黑色手套"
            props = ["银色面具"]
            personality = "沉默、危险、难以预测"
        else:
            appearance = "清晰可辨的主角轮廓"
            outfit = "符合故事背景的标志性服装"
            props = ["关键道具"]
            personality = "目标明确"

        bibles.append(
            CharacterBible(
                character_id=character_id,
                name=character.name,
                role=character.role,
                appearance=appearance,
                outfit=outfit,
                signature_props=props,
                personality=personality,
                visual_style=story_facts.visual_style,
                negative_prompt="extra limbs, inconsistent face, different outfit, blurry details",
            )
        )
    return bibles


def design_backgrounds(story_facts: StoryFacts) -> list[EnvironmentBible]:
    key_elements = ["霓虹灯牌", "湿润街面", "空旷街道"] if "赛博" in story_facts.background else ["主场景", "环境光", "空间层次"]
    return [
        EnvironmentBible(
            environment_id="env_001",
            name=story_facts.background,
            location=story_facts.background,
            time_of_day=story_facts.time_of_day,
            weather=story_facts.weather,
            lighting="霓虹反光与冷色雨光" if "赛博" in story_facts.background else "电影感主光",
            palette=["neon cyan", "signal red", "wet asphalt"] if "赛博" in story_facts.background else ["warm gray", "soft gold"],
            key_elements=key_elements,
            visual_style=story_facts.visual_style,
        )
    ]


def build_image_prompts(
    character_bibles: list[CharacterBible],
    environment_bibles: list[EnvironmentBible],
) -> list[PromptSpec]:
    prompts: list[PromptSpec] = []
    for character in character_bibles:
        prompts.append(
            PromptSpec(
                prompt_id=f"prompt_{character.character_id}_turnaround_sheet",
                target_type="character_turnaround_sheet",
                character_id=character.character_id,
                prompt=(
                    f"Character turnaround sheet of {character.name}, {character.role}, "
                    f"{character.appearance}, wearing {character.outfit}, "
                    "front view, side view, back view in one image, same character, "
                    f"consistent outfit, neutral pose, plain background, {character.visual_style}"
                ),
                negative_prompt=character.negative_prompt,
            )
        )

    for environment in environment_bibles:
        prompts.append(
            PromptSpec(
                prompt_id=f"prompt_{environment.environment_id}_background",
                target_type="background",
                environment_id=environment.environment_id,
                prompt=(
                    f"Wide establishing background of {environment.location}, "
                    f"{environment.time_of_day}, {environment.weather}, {environment.lighting}, "
                    f"key elements: {', '.join(environment.key_elements)}, {environment.visual_style}"
                ),
                negative_prompt="characters, unreadable text, distorted perspective",
            )
        )
    return prompts


def build_video_image_prompts(
    character_bibles: list[CharacterBible],
    environment_bibles: list[EnvironmentBible],
    shot_list: list[Shot],
) -> list[PromptSpec]:
    prompts: list[PromptSpec] = []
    for character in character_bibles[:2]:
        prompts.append(
            PromptSpec(
                prompt_id=f"prompt_video_{character.character_id}_layer",
                target_type="character_turnaround_sheet",
                character_id=character.character_id,
                prompt=(
                    f"Full body character sheet for 2.5D video compositing of {character.name}, "
                    f"{character.role}, {character.appearance}, wearing {character.outfit}, "
                    "front view, side view, back view in one image, same character identity, "
                    "clean plain light background, strong silhouette, full body visible, "
                    f"consistent outfit, cinematic production art, {character.visual_style}"
                ),
                negative_prompt=character.negative_prompt,
            )
        )

    environment = environment_bibles[0]
    for shot in shot_list:
        prompts.append(
            PromptSpec(
                prompt_id=f"prompt_{shot.shot_id}",
                target_type="shot_background",
                shot_id=shot.shot_id,
                environment_id=environment.environment_id,
                prompt=(
                    f"Wide cinematic background plate for shot {shot.order}: {shot.title}. "
                    f"Location: {environment.location}. Time: {environment.time_of_day}. "
                    f"Weather: {environment.weather}. Lighting: {environment.lighting}. "
                    f"Action context: {shot.action}. Camera: {shot.camera}. Mood: {shot.mood}. "
                    f"Key elements: {', '.join(environment.key_elements)}. "
                    f"{environment.visual_style}. Background only, no characters, no text, "
                    "deep perspective, layered foreground/midground/background, 16:9 composition."
                ),
                negative_prompt="characters, people, readable text, subtitles, distorted perspective",
            )
        )
    return prompts


def build_storyboard(
    story_facts: StoryFacts,
    character_bibles: list[CharacterBible],
    environment_bibles: list[EnvironmentBible],
    reference_asset_ids: list[str],
) -> list[Shot]:
    character_ids = [character.character_id for character in character_bibles]
    environment_id = environment_bibles[0].environment_id
    first_character_name = character_bibles[0].name
    second_character_name = character_bibles[1].name if len(character_bibles) > 1 else "目标人物"
    durations = _split_duration_seconds(story_facts.recommended_duration_seconds, 3)

    return [
        Shot(
            shot_id="shot_001",
            order=1,
            title="进入场景",
            duration_seconds=durations[0],
            shot_size="medium shot",
            composition=(
                f"{first_character_name}位于画面三分线，{story_facts.background}作为纵深背景，"
                "前景留出运动方向。"
            ),
            characters=[character_ids[0]],
            environment_id=environment_id,
            action=f"{first_character_name}走入{story_facts.background}",
            camera="medium shot, slow tracking shot",
            mood=story_facts.mood,
            reference_assets=reference_asset_ids[:2],
            prompt=f"{first_character_name} enters the scene, {story_facts.background}, {story_facts.visual_style}",
        ),
        Shot(
            shot_id="shot_002",
            order=2,
            title="发现目标",
            duration_seconds=durations[1],
            shot_size="close shot",
            composition=(
                f"{first_character_name}占据前景，{second_character_name}的线索位于画面边缘，"
                "雨水或环境反光强化悬疑焦点。"
            ),
            characters=character_ids[:2],
            environment_id=environment_id,
            action=f"{first_character_name}发现{second_character_name}的踪迹",
            camera="close shot, rain reflections, suspense pause",
            mood=story_facts.mood,
            reference_assets=reference_asset_ids[:4],
            prompt=f"{first_character_name} notices {second_character_name}, tense rain scene, {story_facts.visual_style}",
        ),
        Shot(
            shot_id="shot_003",
            order=3,
            title="追踪继续",
            duration_seconds=durations[2],
            shot_size="wide shot",
            composition=(
                f"角色沿{story_facts.background}的空间纵深移动，主体从画面一侧离开，"
                "背景保留延展空间用于慢速摇镜。"
            ),
            characters=character_ids,
            environment_id=environment_id,
            action=story_facts.core_action,
            camera="wide shot, subject exits frame, slow pan",
            mood=story_facts.mood,
            reference_assets=reference_asset_ids,
            prompt=f"{story_facts.core_action}, cinematic ending beat, {story_facts.visual_style}",
        ),
    ]


def _parse_story_analysis_json(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _coerce_story_facts(
    data: dict[str, Any],
    user_prompt: str,
    max_duration_seconds: int = 15,
) -> StoryFacts:
    fallback = parse_story(user_prompt)
    characters = _select_story_characters(
        _coerce_story_characters(data.get("characters")),
        fallback.characters,
    )
    return StoryFacts(
        events=_select_story_events(
            _coerce_story_events(data.get("events")),
            fallback.events,
            characters,
            str(data.get("background") or fallback.background),
            str(data.get("core_action") or fallback.core_action),
        ),
        characters=characters,
        background=str(data.get("background") or fallback.background),
        time_of_day=str(data.get("time_of_day") or fallback.time_of_day),
        weather=str(data.get("weather") or fallback.weather),
        mood=str(data.get("mood") or fallback.mood),
        core_action=str(data.get("core_action") or fallback.core_action),
        visual_style=str(data.get("visual_style") or fallback.visual_style),
        recommended_duration_seconds=_normalize_duration_seconds(
            data.get("recommended_duration_seconds"),
            fallback.recommended_duration_seconds,
            max_duration_seconds,
        ),
        duration_reason=str(data.get("duration_reason") or fallback.duration_reason),
    )


def _build_event_flow(
    characters: list[StoryCharacter],
    background: str,
    core_action: str,
) -> list[StoryEvent]:
    first_character = characters[0].name if characters else "主角"
    second_character = characters[1].name if len(characters) > 1 else "目标人物"
    return [
        StoryEvent(
            event_id="event_001",
            order=1,
            summary=f"{first_character}进入{background}",
            characters=[first_character],
            location=background,
            action="进入场景",
        ),
        StoryEvent(
            event_id="event_002",
            order=2,
            summary=f"{first_character}发现{second_character}的线索",
            characters=[first_character] + ([second_character] if len(characters) > 1 else []),
            location=background,
            action="发现目标",
        ),
        StoryEvent(
            event_id="event_003",
            order=3,
            summary=core_action,
            characters=[character.name for character in characters],
            location=background,
            action=core_action,
        ),
    ]


def _select_story_events(
    model_events: list[StoryEvent],
    fallback_events: list[StoryEvent],
    characters: list[StoryCharacter],
    background: str,
    core_action: str,
) -> list[StoryEvent]:
    events = model_events or fallback_events
    if events:
        return events[:5]
    return _build_event_flow(characters, background, core_action)


def _coerce_story_events(value: Any) -> list[StoryEvent]:
    if not isinstance(value, list):
        return []
    events: list[StoryEvent] = []
    for index, item in enumerate(value[:5], start=1):
        if not isinstance(item, dict):
            continue
        summary = str(item.get("summary") or "").strip()
        action = str(item.get("action") or summary).strip()
        location = str(item.get("location") or "").strip()
        if not summary and not action:
            continue
        raw_characters = item.get("characters") or []
        characters = (
            [str(character).strip() for character in raw_characters if str(character).strip()]
            if isinstance(raw_characters, list)
            else []
        )
        events.append(
            StoryEvent(
                event_id=str(item.get("event_id") or f"event_{index:03d}").strip(),
                order=_coerce_positive_int(item.get("order"), index),
                summary=summary or action,
                characters=characters,
                location=location or "故事主要场景",
                action=action or summary,
            )
        )
    return events


def _coerce_positive_int(value: Any, fallback: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return fallback
    return number if number > 0 else fallback


def _select_story_characters(
    model_characters: list[StoryCharacter],
    fallback_characters: list[StoryCharacter],
) -> list[StoryCharacter]:
    if len(fallback_characters) > 1:
        selected: list[StoryCharacter] = []
        for fallback in fallback_characters[:2]:
            match = next(
                (character for character in model_characters if character.name == fallback.name),
                None,
            )
            selected.append(match or fallback)
        return selected
    return (model_characters or fallback_characters)[:2]


def _coerce_story_characters(value: Any) -> list[StoryCharacter]:
    if not isinstance(value, list):
        return []
    characters: list[StoryCharacter] = []
    for item in value[:8]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        role = str(item.get("role") or "角色").strip()
        raw_traits = item.get("traits") or []
        traits = [str(trait).strip() for trait in raw_traits if str(trait).strip()] if isinstance(raw_traits, list) else []
        characters.append(StoryCharacter(name=name, role=role, traits=traits))
    return characters


def _normalize_duration_seconds(value: Any, fallback: int, max_duration_seconds: int) -> int:
    try:
        duration = int(round(float(value)))
    except (TypeError, ValueError):
        return min(max(3, fallback), max_duration_seconds)
    if duration < 3:
        return min(max(3, fallback), max_duration_seconds)
    return min(duration, max_duration_seconds)


def _split_duration_seconds(total_seconds: int, parts: int) -> list[int]:
    total = max(parts, int(total_seconds))
    base = total // parts
    remainder = total % parts
    return [base + (1 if index < remainder else 0) for index in range(parts)]


def _extract_characters(user_prompt: str) -> list[StoryCharacter]:
    characters: list[StoryCharacter] = []
    if "林岚" in user_prompt:
        characters.append(StoryCharacter(name="林岚", role="女侦探", traits=["灰色风衣", "冷静"]))
    elif "女侦探" in user_prompt:
        characters.append(StoryCharacter(name="女侦探", role="女侦探", traits=["侦探"]))

    if "神秘人" in user_prompt:
        characters.append(StoryCharacter(name="神秘人", role="神秘人", traits=["银色面具"]))

    if not characters:
        characters.append(StoryCharacter(name="主角", role="主角", traits=["故事核心人物"]))

    return characters[:2]


def _extract_background(user_prompt: str) -> str:
    if any(token in user_prompt for token in ("赛博", "霓虹")):
        return "赛博城市街道"
    if "森林" in user_prompt:
        return "森林"
    if "宫殿" in user_prompt:
        return "宫殿"
    if "城市" in user_prompt:
        return "城市街道"
    return "故事主要场景"


def _extract_time(user_prompt: str) -> str:
    for token in ("黄昏", "夜晚", "雨夜", "清晨", "黎明", "正午"):
        if token in user_prompt:
            return token
    return "未明确"
