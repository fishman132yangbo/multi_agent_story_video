const promptInput = document.querySelector("#story-prompt");
const runButton = document.querySelector("#run-button");
const videoButton = document.querySelector("#video-button");
const retryButton = document.querySelector("#retry-button");
const apiStatus = document.querySelector("#api-status");
const stageBadge = document.querySelector("#stage-badge");
const timeline = document.querySelector("#agent-timeline");
const factsGrid = document.querySelector("#facts-grid");
const assetGallery = document.querySelector("#asset-gallery");
const storyboardList = document.querySelector("#storyboard-list");
const reelPreview = document.querySelector("#reel-preview");
const videoDuration = document.querySelector("#video-duration");
const metricCharacters = document.querySelector("#metric-characters");
const metricAssets = document.querySelector("#metric-assets");
const metricShots = document.querySelector("#metric-shots");

let currentTask = null;

runButton.addEventListener("click", () => createTask());
videoButton.addEventListener("click", () => generateVideo());
retryButton.addEventListener("click", () => retryTask());

async function createTask() {
  const userPrompt = promptInput.value.trim();
  if (!userPrompt) {
    showError("请输入一段故事或场景描述。");
    return;
  }

  setBusy(true, "生成图片中");
  try {
    const response = await fetch("/api/creative-tasks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_prompt: userPrompt }),
    });
    currentTask = await readJson(response);
    renderTask(currentTask);
    apiStatus.textContent = "Task Ready";
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false, "API Ready");
  }
}

async function retryTask() {
  if (!currentTask) return;

  setBusy(true, "重试中");
  try {
    const response = await fetch(`/api/creative-tasks/${currentTask.task_id}/retry`, {
      method: "POST",
    });
    currentTask = await readJson(response);
    renderTask(currentTask);
    apiStatus.textContent = "Retry Ready";
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false, "API Ready");
  }
}

async function generateVideo() {
  if (!currentTask) return;

  setBusy(true, "生成视频中");
  try {
    const response = await fetch(`/api/creative-tasks/${currentTask.task_id}/generate-video`, {
      method: "POST",
    });
    currentTask = await readJson(response);
    renderTask(currentTask);
    apiStatus.textContent = "Video Ready";
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false, "API Ready");
  }
}

async function readJson(response) {
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.detail || "请求失败");
  }
  return payload;
}

function setBusy(isBusy, label) {
  runButton.disabled = isBusy;
  videoButton.disabled = isBusy || !currentTask || !currentTask.image_assets?.length;
  retryButton.disabled = isBusy || !currentTask;
  apiStatus.textContent = label;
}

function renderTask(task) {
  stageBadge.textContent = stageLabel(task.current_stage);
  retryButton.disabled = false;
  videoButton.disabled = !task.image_assets.length;
  metricCharacters.textContent = task.character_bibles.length;
  metricAssets.textContent = task.image_assets.length;
  metricShots.textContent = task.shot_list.length;
  renderTimeline(task.audit_log);
  renderFacts(task);
  renderAssets(task);
  renderStoryboard(task);
  renderReel(task);
}

function renderTimeline(auditLog) {
  timeline.innerHTML = auditLog
    .map(
      (entry, index) => `
        <li class="agent-step">
          <span class="agent-index">${index + 1}</span>
          <div>
            <p class="agent-name">${escapeHtml(entry.agent)}</p>
            <p class="agent-message">${escapeHtml(entry.message)}</p>
          </div>
          <span class="agent-state">${escapeHtml(stageLabel(entry.stage))}</span>
        </li>
      `,
    )
    .join("");
}

function renderFacts(task) {
  const facts = task.story_facts;
  if (!facts) {
    factsGrid.className = "facts-grid empty-state";
    factsGrid.textContent = "等待生成结果。";
    return;
  }

  factsGrid.className = "facts-grid";
  factsGrid.innerHTML = [
    factItem("人物", facts.characters.map((item) => item.name).join(" / ")),
    factItem("背景", facts.background),
    factItem("时间", facts.time_of_day),
    factItem("天气", facts.weather),
    factItem("氛围", facts.mood),
    factItem("动作", facts.core_action),
    factItem("推荐时长", `${facts.recommended_duration_seconds || "--"} 秒`),
    factItem("时长原因", facts.duration_reason),
  ].join("");
}

function factItem(label, value) {
  return `<div class="fact-item"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value || "--")}</strong></div>`;
}

function renderAssets(task) {
  if (!task.image_assets.length) {
    assetGallery.className = "asset-gallery empty-state";
    assetGallery.textContent = "生成后展示 mock 图片资产。";
    return;
  }

  assetGallery.className = "asset-gallery";
  assetGallery.innerHTML = task.image_assets
    .map((asset) => {
      const owner = asset.character_id || asset.environment_id || "asset";
      return `
        <article class="asset-card">
          <img src="${escapeAttribute(asset.url)}" alt="${escapeAttribute(asset.label)}" />
          <div class="asset-copy">
            <span class="asset-type">${escapeHtml(asset.label)}</span>
            <h3>${escapeHtml(owner)}</h3>
            <p>${escapeHtml(asset.model_provider)} / ${escapeHtml(asset.model_name)}</p>
            <p>${escapeHtml(trimPrompt(asset.generation_prompt || asset.prompt))}</p>
            <p>${escapeHtml(trimPrompt(asset.prompt))}</p>
          </div>
        </article>
      `;
    })
    .join("");
}

function renderStoryboard(task) {
  if (!task.shot_list.length) {
    storyboardList.className = "storyboard-list empty-state";
    storyboardList.textContent = "等待分镜生成。";
    return;
  }

  storyboardList.className = "storyboard-list";
  storyboardList.innerHTML = task.shot_list
    .map(
      (shot) => `
        <article class="shot-card">
          <div class="shot-number">${String(shot.order).padStart(2, "0")}</div>
          <div>
            <h3>${escapeHtml(shot.title)} · ${shot.duration_seconds}s</h3>
            <p>${escapeHtml(shot.action)}</p>
            <p>${escapeHtml(shot.camera)}</p>
          </div>
        </article>
      `,
    )
    .join("");
}

function renderReel(task) {
  if (!task.final_video) {
    reelPreview.className = "reel-preview empty-state";
    reelPreview.textContent = "最终预览会使用分镜和参考资产展示。";
    videoDuration.textContent = "-- 秒";
    return;
  }

  const assetById = new Map(task.image_assets.map((asset) => [asset.asset_id, asset]));
  videoDuration.textContent = `${task.final_video.duration_seconds} 秒`;
  reelPreview.className = "reel-preview";
  if (task.final_video.url) {
    reelPreview.innerHTML = `
      <div class="video-player-shell">
        <video src="${escapeAttribute(task.final_video.url)}" controls playsinline></video>
        <div class="video-meta">
          <h3>${escapeHtml(task.final_video.title || "Story Video")}</h3>
          <p>${escapeHtml(task.final_video.model_provider || "mock")} / ${escapeHtml(task.final_video.model_name || "local-mock-video")}</p>
          <a href="${escapeAttribute(task.final_video.url)}" target="_blank" rel="noopener">打开视频文件</a>
        </div>
      </div>
      ${renderReelCards(task, assetById)}
    `;
    return;
  }

  reelPreview.innerHTML = renderReelCards(task, assetById);
}

function renderReelCards(task, assetById) {
  return task.video_clips
    .map((clip) => {
      const shot = task.shot_list.find((item) => item.shot_id === clip.shot_id);
      const previewAsset = assetById.get(clip.preview_asset_id);
      return `
        <article class="reel-card">
          ${
            previewAsset
              ? `<img src="${escapeAttribute(previewAsset.url)}" alt="${escapeAttribute(shot?.title || clip.clip_id)}" />`
              : ""
          }
          <div>
            <h3>${escapeHtml(shot?.title || clip.clip_id)}</h3>
            <p>${escapeHtml(shot?.prompt || "video clip")}</p>
          </div>
        </article>
      `;
    })
    .join("");
}

function showError(message) {
  apiStatus.textContent = "Error";
  const existing = document.querySelector(".error-banner");
  if (existing) existing.remove();
  const banner = document.createElement("div");
  banner.className = "error-banner";
  banner.textContent = message;
  document.querySelector(".input-panel").appendChild(banner);
}

function stageLabel(stage) {
  const labels = {
    story_parsed: "故事解析",
    world_bible_ready: "世界设定",
    characters_designed: "人物设定",
    backgrounds_designed: "背景设定",
    image_prompts_ready: "图片提示词",
    image_assets_generated: "图片资产",
    image_qa_passed: "视觉 QA",
    storyboard_ready: "分镜完成",
    video_clips_generated: "视频片段",
    finalized: "已完成",
    retrying: "重试",
  };
  return labels[stage] || stage || "未开始";
}

function trimPrompt(prompt) {
  if (!prompt) return "";
  return prompt.length > 112 ? `${prompt.slice(0, 112)}...` : prompt;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function escapeAttribute(value) {
  return escapeHtml(value).replaceAll("`", "&#096;");
}
