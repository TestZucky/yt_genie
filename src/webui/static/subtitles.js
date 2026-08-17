const SUBTITLES_STAGE_PROGRESS = {
  transcribing: 40,
  ready: 60,
  rendering: 85,
  done: 100,
};

const subtitlesDrop = document.getElementById("subtitles-drop");
const subtitlesInput = document.getElementById("subtitles-input");
const subtitlesFilename = document.getElementById("subtitles-filename");
const subtitlesStylePanel = document.getElementById("subtitles-style-panel");
const subtitlesBgColor = document.getElementById("subtitles-bg-color");
const subtitlesTextColor = document.getElementById("subtitles-text-color");
const subtitlesBgOpacity = document.getElementById("subtitles-bg-opacity");
const subtitlesFontSize = document.getElementById("subtitles-font-size");
const subtitlesWordsText = document.getElementById("subtitles-words-text");
const subtitlesRenderBtn = document.getElementById("subtitles-render-btn");
const subtitlesStatusBlock = document.getElementById("subtitles-status-block");
const subtitlesStatusMessage = document.getElementById("subtitles-status-message");
const subtitlesStatusBarFill = document.getElementById("subtitles-status-bar-fill");
const subtitlesSpinner = document.getElementById("subtitles-status-spinner");
const subtitlesErrorBlock = document.getElementById("subtitles-error-block");
const subtitlesEmptyState = document.getElementById("subtitles-empty-state");
const subtitlesPreviewWrap = document.getElementById("subtitles-preview-wrap");
const subtitlesPreviewVideo = document.getElementById("subtitles-preview-video");
const subtitlesDragBox = document.getElementById("subtitles-drag-box");
const subtitlesResult = document.getElementById("subtitles-result");
const subtitlesResultVideo = document.getElementById("subtitles-result-video");
const subtitlesDownload = document.getElementById("subtitles-download");

let subtitlesPollHandle = null;
let subtitlesPosition = { xPct: 0.5, yPct: 0.82 };
let subtitlesOriginalWordCount = 0;
let subtitlesDragging = false;

// --- Upload dropzone ---

subtitlesInput.addEventListener("change", () => uploadSubtitlesVideo(subtitlesInput.files[0]));

subtitlesDrop.addEventListener("dragover", (e) => {
  e.preventDefault();
  subtitlesDrop.classList.add("dropzone-active");
});
subtitlesDrop.addEventListener("dragleave", () => subtitlesDrop.classList.remove("dropzone-active"));
subtitlesDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  subtitlesDrop.classList.remove("dropzone-active");
  if (e.dataTransfer.files.length) uploadSubtitlesVideo(e.dataTransfer.files[0]);
});

async function uploadSubtitlesVideo(file) {
  if (!file) return;

  clearSubtitlesError();
  subtitlesFilename.textContent = file.name;
  subtitlesDrop.classList.add("dropzone-filled");
  subtitlesStylePanel.classList.add("hidden");
  subtitlesPreviewWrap.classList.add("hidden");
  subtitlesResult.classList.add("hidden");
  subtitlesEmptyState.classList.add("hidden");
  setSubtitlesProgress("transcribing", "Uploading video...");

  const formData = new FormData();
  formData.append("video", file);

  try {
    const res = await fetch("/api/subtitles/upload", { method: "POST", body: formData });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Request failed (${res.status})`);
    }
  } catch (err) {
    showSubtitlesError(err.message);
    return;
  }

  subtitlesPollHandle = setInterval(pollSubtitles, 1200);
  pollSubtitles();
}

// --- Progress / error helpers ---

function setSubtitlesProgress(stage, message) {
  subtitlesStatusBlock.classList.remove("hidden");
  subtitlesStatusMessage.textContent = message || stage;
  const pct = SUBTITLES_STAGE_PROGRESS[stage] ?? 10;
  subtitlesStatusBarFill.style.width = `${pct}%`;
}

function showSubtitlesError(message) {
  subtitlesErrorBlock.textContent = message;
  subtitlesErrorBlock.classList.remove("hidden");
  subtitlesStatusBlock.classList.add("hidden");
}

function clearSubtitlesError() {
  subtitlesErrorBlock.classList.add("hidden");
  subtitlesErrorBlock.textContent = "";
}

// --- Style panel: live preview of color/opacity/size/position on the drag box ---

function applyDragBoxStyle() {
  subtitlesDragBox.style.backgroundColor = subtitlesBgColor.value;
  subtitlesDragBox.style.opacity = subtitlesBgOpacity.value;
  subtitlesDragBox.style.color = subtitlesTextColor.value;
  subtitlesDragBox.style.fontSize = `${Math.round(Number(subtitlesFontSize.value) * 0.4)}px`;
  subtitlesDragBox.style.left = `${subtitlesPosition.xPct * 100}%`;
  subtitlesDragBox.style.top = `${subtitlesPosition.yPct * 100}%`;
}

[subtitlesBgColor, subtitlesTextColor, subtitlesBgOpacity, subtitlesFontSize].forEach((el) => {
  el.addEventListener("input", applyDragBoxStyle);
});

// --- Draggable caption box: position stored as a fraction of the preview's
// own width/height, matching how the server anchors cues on the real video
// resolution (see subtitle_studio.py DEFAULT_STYLE x_pct/y_pct). ---

function clampPct(value) {
  return Math.max(0.03, Math.min(0.97, value));
}

function setPositionFromPointer(clientX, clientY) {
  const rect = subtitlesPreviewWrap.getBoundingClientRect();
  subtitlesPosition = {
    xPct: clampPct((clientX - rect.left) / rect.width),
    yPct: clampPct((clientY - rect.top) / rect.height),
  };
  applyDragBoxStyle();
}

subtitlesDragBox.addEventListener("pointerdown", (e) => {
  subtitlesDragging = true;
  subtitlesDragBox.setPointerCapture(e.pointerId);
  e.preventDefault();
});
subtitlesDragBox.addEventListener("pointermove", (e) => {
  if (!subtitlesDragging) return;
  setPositionFromPointer(e.clientX, e.clientY);
});
subtitlesDragBox.addEventListener("pointerup", (e) => {
  subtitlesDragging = false;
  subtitlesDragBox.releasePointerCapture(e.pointerId);
});

// --- Result rendering ---

function renderSubtitlesReady(job) {
  subtitlesEmptyState.classList.add("hidden");
  subtitlesPreviewWrap.classList.remove("hidden");
  subtitlesStylePanel.classList.remove("hidden");

  if (subtitlesPreviewVideo.getAttribute("src") !== job.video_url) {
    subtitlesPreviewVideo.src = job.video_url;
  }
  if (job.width && job.height) {
    subtitlesPreviewWrap.style.aspectRatio = `${job.width} / ${job.height}`;
  }

  const style = job.last_style && Object.keys(job.last_style).length ? job.last_style : job.default_style;
  if (style) {
    subtitlesBgColor.value = style.background_color || "#000000";
    subtitlesTextColor.value = style.font_color || "#ffffff";
    subtitlesBgOpacity.value = style.background_opacity ?? 0.65;
    subtitlesFontSize.value = style.font_size ?? 54;
    subtitlesPosition = { xPct: style.x_pct ?? 0.5, yPct: style.y_pct ?? 0.82 };
  }
  applyDragBoxStyle();

  if (!subtitlesWordsText.dataset.loaded) {
    subtitlesWordsText.value = (job.words || []).map((w) => w.text).join(" ");
    subtitlesOriginalWordCount = (job.words || []).length;
    subtitlesWordsText.dataset.loaded = "1";
  }
}

function renderSubtitlesResult(job) {
  subtitlesResult.classList.remove("hidden");
  subtitlesResultVideo.src = job.output_url;
  subtitlesDownload.href = job.output_url.split("?")[0];
}

// --- Render button ---

subtitlesRenderBtn.addEventListener("click", async () => {
  clearSubtitlesError();

  const words = subtitlesWordsText.value.trim().split(/\s+/).filter(Boolean);
  if (subtitlesOriginalWordCount && words.length !== subtitlesOriginalWordCount) {
    showSubtitlesError(
      `Word count changed (${words.length} vs original ${subtitlesOriginalWordCount}) — edit words in place, don't add or remove any.`
    );
    return;
  }

  subtitlesRenderBtn.disabled = true;
  subtitlesRenderBtn.textContent = "Rendering…";
  subtitlesResult.classList.add("hidden");
  setSubtitlesProgress("rendering", "Rendering subtitled video…");

  const payload = {
    words,
    style: {
      background_color: subtitlesBgColor.value,
      font_color: subtitlesTextColor.value,
      background_opacity: Number(subtitlesBgOpacity.value),
      font_size: Number(subtitlesFontSize.value),
      x_pct: subtitlesPosition.xPct,
      y_pct: subtitlesPosition.yPct,
    },
  };

  try {
    const res = await fetch("/api/subtitles/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Request failed (${res.status})`);
    }
  } catch (err) {
    subtitlesRenderBtn.disabled = false;
    subtitlesRenderBtn.textContent = "Render Subtitled Video";
    showSubtitlesError(err.message);
    return;
  }

  subtitlesPollHandle = setInterval(pollSubtitles, 1200);
  pollSubtitles();
});

// --- Polling ---

async function pollSubtitles() {
  const res = await fetch("/api/subtitles/status");
  const job = await res.json();

  if (job.status === "transcribing") {
    subtitlesSpinner.classList.remove("hidden");
    setSubtitlesProgress("transcribing", job.message);
  } else if (job.status === "ready") {
    clearInterval(subtitlesPollHandle);
    subtitlesSpinner.classList.add("hidden");
    setSubtitlesProgress("ready", job.message);
    subtitlesRenderBtn.disabled = false;
    subtitlesRenderBtn.textContent = "Render Subtitled Video";
    renderSubtitlesReady(job);
  } else if (job.status === "rendering") {
    subtitlesSpinner.classList.remove("hidden");
    setSubtitlesProgress("rendering", job.message);
  } else if (job.status === "done") {
    clearInterval(subtitlesPollHandle);
    subtitlesSpinner.classList.add("hidden");
    setSubtitlesProgress("done", job.message);
    subtitlesRenderBtn.disabled = false;
    subtitlesRenderBtn.textContent = "Render Subtitled Video";
    renderSubtitlesReady(job);
    renderSubtitlesResult(job);
  } else if (job.status === "error") {
    clearInterval(subtitlesPollHandle);
    subtitlesSpinner.classList.add("hidden");
    subtitlesRenderBtn.disabled = false;
    subtitlesRenderBtn.textContent = "Render Subtitled Video";
    if (job.width) renderSubtitlesReady(job);
    showSubtitlesError(job.error || "Subtitle Studio failed with an unknown error.");
  }
}

async function restoreSubtitlesState() {
  const res = await fetch("/api/subtitles/status");
  const job = await res.json();

  if (job.status === "idle") return;

  if (job.status === "transcribing" || job.status === "rendering") {
    setSubtitlesProgress(job.status, job.message);
    subtitlesSpinner.classList.remove("hidden");
    subtitlesPollHandle = setInterval(pollSubtitles, 1200);
    return;
  }

  if (job.status === "ready" || job.status === "done") {
    setSubtitlesProgress(job.status, job.message);
    renderSubtitlesReady(job);
    if (job.status === "done") renderSubtitlesResult(job);
  } else if (job.status === "error") {
    if (job.width) renderSubtitlesReady(job);
    showSubtitlesError(job.error || "Subtitle Studio failed with an unknown error.");
  }
}

restoreSubtitlesState();
