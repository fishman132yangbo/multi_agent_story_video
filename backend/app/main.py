from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.schemas import CreativeTaskRequest, TaskState
from app.service import StoryTaskNotFoundError, StoryTaskService


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_ROOT = PROJECT_ROOT / "frontend"
ASSET_ROOT = BACKEND_ROOT / "generated_assets"
ASSET_ROOT.mkdir(parents=True, exist_ok=True)

MANAGED_ENV_KEYS = {
    "IMAGE_PROVIDER",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_IMAGE_ENDPOINT",
    "OPENAI_IMAGE_MODEL",
    "OPENAI_IMAGE_SIZE",
    "OPENAI_IMAGE_QUALITY",
    "OPENAI_IMAGE_OUTPUT_FORMAT",
    "OPENAI_IMAGE_TIMEOUT_SECONDS",
    "OPENAI_STORY_MODEL",
    "OPENAI_VIDEO_API_KEY",
    "OPENAI_VIDEO_BASE_URL",
    "OPENAI_VIDEO_MODEL",
    "DASHSCOPE_API_KEY",
    "DASHSCOPE_BASE_URL",
    "DASHSCOPE_IMAGE_MODEL",
    "DASHSCOPE_IMAGE_SIZE",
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
    "FFMPEG_PATH",
}


def load_local_env(path: Path) -> None:
    if not path.exists():
        return
    for key in MANAGED_ENV_KEYS:
        os.environ.pop(key, None)
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key in MANAGED_ENV_KEYS:
            os.environ[key] = value.strip().strip('"').strip("'")


if os.getenv("DISABLE_LOCAL_ENV") != "1":
    load_local_env(BACKEND_ROOT / ".env")

story_service = StoryTaskService(asset_root=ASSET_ROOT)

app = FastAPI(title="Multi-Agent Story Video MVP")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/runtime-config")
def runtime_config() -> dict[str, str | bool | int]:
    adapter = story_service.image_adapter
    video_adapter = story_service.video_adapter
    story_analyzer = story_service.story_analyzer
    base_url = getattr(adapter, "base_url", "") or ""
    story_base_url = getattr(story_analyzer, "base_url", "") or ""
    return {
        "story_analysis_provider": story_analyzer.provider,
        "story_analysis_model": story_analyzer.model_name,
        "story_analysis_max_duration_seconds": getattr(story_analyzer, "max_duration_seconds", 12),
        "image_provider": adapter.provider,
        "image_model": adapter.model_name,
        "video_provider": video_adapter.provider,
        "video_model": video_adapter.model_name,
        "asset_file_extension": adapter.file_extension,
        "video_file_extension": video_adapter.file_extension,
        "openai_api_key_configured": bool(getattr(adapter, "api_key", "")),
        "openai_base_url_configured": bool(base_url),
        "openai_base_url_host": urlparse(base_url).netloc if base_url else "official",
        "story_analysis_api_key_configured": bool(getattr(story_analyzer, "api_key", "")),
        "story_analysis_base_url_configured": bool(story_base_url),
        "story_analysis_base_url_host": urlparse(story_base_url).netloc if story_base_url else "local",
        "dashscope_api_key_configured": adapter.provider == "dashscope"
        and bool(getattr(adapter, "api_key", "")),
        "dashscope_video_configured": video_adapter.provider == "dashscope"
        and bool(getattr(video_adapter, "api_key", "")),
        "deepseek_api_key_configured": video_adapter.provider == "deepseek-remotion"
        and bool(getattr(getattr(video_adapter, "timeline_planner", None), "api_key", "")),
    }


@app.post("/api/creative-tasks", response_model=TaskState)
def create_creative_task(payload: CreativeTaskRequest) -> TaskState:
    try:
        return story_service.create_task(payload.user_prompt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Image generation failed: {exc}") from exc


@app.post("/api/video-tasks", response_model=TaskState)
def create_video_task(payload: CreativeTaskRequest) -> TaskState:
    try:
        return story_service.create_video_task(payload.user_prompt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Video generation failed: {exc}") from exc


@app.post("/api/video-tasks/{task_id}/retry", response_model=TaskState)
def retry_video_task(task_id: str) -> TaskState:
    try:
        return story_service.retry_video_task(task_id)
    except StoryTaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Creative task not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Video generation failed: {exc}") from exc


@app.get("/api/creative-tasks/{task_id}", response_model=TaskState)
def get_creative_task(task_id: str) -> TaskState:
    task = story_service.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Creative task not found")
    return task


@app.post("/api/creative-tasks/{task_id}/retry", response_model=TaskState)
def retry_creative_task(task_id: str) -> TaskState:
    try:
        return story_service.retry_task(task_id)
    except StoryTaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Creative task not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Image generation failed: {exc}") from exc


@app.post("/api/creative-tasks/{task_id}/generate-video", response_model=TaskState)
def generate_video_endpoint(task_id: str) -> TaskState:
    try:
        return story_service.generate_video(task_id)
    except StoryTaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Creative task not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Video generation failed: {exc}") from exc


app.mount("/generated-assets", StaticFiles(directory=ASSET_ROOT), name="generated-assets")

if FRONTEND_ROOT.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_ROOT, html=True), name="frontend")
