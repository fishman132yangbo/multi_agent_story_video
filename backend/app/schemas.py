from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class StoryCharacter(BaseModel):
    name: str
    role: str
    traits: list[str] = Field(default_factory=list)


class StoryEvent(BaseModel):
    event_id: str
    order: int
    summary: str
    characters: list[str] = Field(default_factory=list)
    location: str
    action: str


class StoryFacts(BaseModel):
    events: list[StoryEvent] = Field(default_factory=list)
    characters: list[StoryCharacter]
    background: str
    time_of_day: str
    weather: str
    mood: str
    core_action: str
    visual_style: str
    recommended_duration_seconds: int = 12
    duration_reason: str = ""


class WorldBible(BaseModel):
    summary: str
    palette: list[str]
    continuity_notes: list[str]


class CharacterBible(BaseModel):
    character_id: str
    name: str
    role: str
    appearance: str
    outfit: str
    signature_props: list[str]
    personality: str
    visual_style: str
    negative_prompt: str


class EnvironmentBible(BaseModel):
    environment_id: str
    name: str
    location: str
    time_of_day: str
    weather: str
    lighting: str
    palette: list[str]
    key_elements: list[str]
    visual_style: str


class PromptSpec(BaseModel):
    prompt_id: str
    target_type: str
    prompt: str
    negative_prompt: str = ""
    shot_id: str | None = None
    character_id: str | None = None
    environment_id: str | None = None


class ImageAsset(BaseModel):
    asset_id: str
    asset_type: str
    label: str
    file_path: str
    url: str
    prompt: str
    generation_prompt: str | None = None
    character_id: str | None = None
    environment_id: str | None = None
    model_provider: str = "mock"
    model_name: str = "local-svg"
    status: Literal["generated", "failed"] = "generated"
    qa_status: Literal["pending", "passed", "failed"] = "passed"


class Shot(BaseModel):
    shot_id: str
    order: int
    title: str
    duration_seconds: int
    shot_size: str
    composition: str
    characters: list[str]
    environment_id: str
    action: str
    camera: str
    mood: str
    reference_assets: list[str]
    prompt: str
    status: Literal["planned", "generated"] = "planned"


class VideoClip(BaseModel):
    clip_id: str
    shot_id: str
    duration_seconds: int
    status: Literal["mock_generated", "failed"] = "mock_generated"
    preview_asset_id: str | None = None


class FinalVideo(BaseModel):
    title: str
    duration_seconds: int
    status: Literal["mock_ready", "failed"] = "mock_ready"
    clip_ids: list[str]
    preview_type: str = "storyboard_reel"
    file_path: str | None = None
    url: str | None = None
    generation_prompt: str | None = None
    model_provider: str = "mock"
    model_name: str = "local-mock-video"


class QAResult(BaseModel):
    check_id: str
    target_type: str
    target_id: str
    status: Literal["passed", "failed", "needs_human_review"]
    message: str


class AuditEntry(BaseModel):
    stage: str
    agent: str
    message: str


class TaskState(BaseModel):
    task_id: str
    user_prompt: str
    current_stage: str = "created"
    story_facts: StoryFacts | None = None
    missing_story_fields: list[str] = Field(default_factory=list)
    world_bible: WorldBible | None = None
    character_bibles: list[CharacterBible] = Field(default_factory=list)
    environment_bibles: list[EnvironmentBible] = Field(default_factory=list)
    image_prompts: list[PromptSpec] = Field(default_factory=list)
    video_prompts: list[PromptSpec] = Field(default_factory=list)
    image_assets: list[ImageAsset] = Field(default_factory=list)
    shot_list: list[Shot] = Field(default_factory=list)
    video_clips: list[VideoClip] = Field(default_factory=list)
    final_video: FinalVideo | None = None
    qa_results: list[QAResult] = Field(default_factory=list)
    need_human_review: bool = False
    human_review_reasons: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    audit_log: list[AuditEntry] = Field(default_factory=list)


class CreativeTaskRequest(BaseModel):
    user_prompt: str
