const STAGE_PROGRESS = {
  validating: 5,
  syncing: 12,
  transcribing: 35,
  selecting_clips: 55,
  clips_selected: 62,
  rendering: 75,
  done: 100,
};

const form = document.getElementById("run-form");
const runBtn = document.getElementById("run-btn");
const statusBlock = document.getElementById("status-block");
const statusMessage = document.getElementById("status-message");
const statusBarFill = document.getElementById("status-bar-fill");
const spinner = document.getElementById("status-spinner");
const errorBlock = document.getElementById("error-block");
const emptyState = document.getElementById("empty-state");
const resultsGrid = document.getElementById("results-grid");

let pollHandle = null;

// --- Upload dropzones (screen/camera required, audio optional) ---

const DROPZONES = ["screen", "camera", "audio"];

function wireDropzone(name) {
  const input = document.getElementById(`${name}-input`);
  const drop = document.getElementById(`${name}-drop`);
  const label = document.getElementById(`${name}-filename`);

  const setFile = (file) => {
    if (file) {
      label.textContent = file.name;
      drop.classList.add("dropzone-filled");
    } else {
      label.textContent = "Click or drag a file here";
      drop.classList.remove("dropzone-filled");
    }
    updateRunButtonState();
  };

  input.addEventListener("change", () => setFile(input.files[0] || null));

  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("dropzone-active");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("dropzone-active"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("dropzone-active");
    if (e.dataTransfer.files.length) {
      input.files = e.dataTransfer.files;
      setFile(input.files[0]);
    }
  });
}

function updateRunButtonState() {
  const screenFile = document.getElementById("screen-input").files[0];
  const cameraFile = document.getElementById("camera-input").files[0];
  runBtn.disabled = !(screenFile && cameraFile);
}

DROPZONES.forEach(wireDropzone);

// --- Config summary ---

async function loadConfigSummary() {
  const res = await fetch("/api/config-summary");
  const cfg = await res.json();

  document.getElementById("cfg-model").textContent = `${cfg.llm_provider} · ${cfg.llm_model}`;
  document.getElementById("cfg-whisper").textContent = `faster-whisper · ${cfg.whisper_model}`;
  document.getElementById("cfg-num-shorts").textContent = cfg.num_shorts;
  runBtn.textContent = `Generate ${cfg.num_shorts} Shorts`;
}

// --- Progress / results rendering ---

function setProgress(stage, message) {
  statusBlock.classList.remove("hidden");
  statusMessage.textContent = message || stage;
  const pct = STAGE_PROGRESS[stage] ?? 10;
  statusBarFill.style.width = `${pct}%`;
}

function showError(message) {
  errorBlock.textContent = message;
  errorBlock.classList.remove("hidden");
  statusBlock.classList.add("hidden");
}

function clearError() {
  errorBlock.classList.add("hidden");
  errorBlock.textContent = "";
}

function renderResults(job) {
  emptyState.classList.add("hidden");
  resultsGrid.classList.remove("hidden");
  resultsGrid.innerHTML = "";

  job.clips.forEach((clip, i) => {
    const outputPath = job.output_paths[i];
    if (!outputPath) return;
    const filename = outputPath.split("/").pop();
    const clipIndex = i + 1;

    const card = document.createElement("div");
    card.className = "short-card";
    card.innerHTML = `
      <video controls preload="metadata" src="/outputs/${filename}"></video>
      <div class="short-card-body">
        <p class="short-card-title">${escapeHtml(clip.title || `Short ${clipIndex}`)}</p>
        <p class="short-card-hook">${escapeHtml(clip.hook || clip.reason || "")}</p>
        <div class="short-card-meta">
          <span>${Math.round(clip.duration)}s</span>
          <a class="short-card-download" href="/download/${filename}" download>Download</a>
          <button type="button" class="btn-edit-captions" data-clip="${clipIndex}">Edit captions</button>
        </div>
        <div class="caption-editor hidden" data-clip-editor="${clipIndex}">
          <p class="caption-editor-hint">Fix misheard words — keep the same word count, just correct the text.</p>
          <textarea class="caption-editor-text" rows="3"></textarea>
          <div class="caption-editor-actions">
            <button type="button" class="btn-secondary btn-cancel-captions">Cancel</button>
            <button type="button" class="btn-primary btn-save-captions">Save &amp; re-render</button>
          </div>
          <p class="caption-editor-status"></p>
        </div>
      </div>
    `;
    resultsGrid.appendChild(card);
  });

  if (job.failed_clips && job.failed_clips.length) {
    const note = document.createElement("div");
    note.className = "failed-note";
    note.textContent = `${job.failed_clips.length} clip(s) failed to render: ` +
      job.failed_clips.map((f) => `#${f.index} ${f.title} (${f.error})`).join("; ");
    resultsGrid.appendChild(note);
  }

  wireCaptionEditors();
}

function wireCaptionEditors() {
  resultsGrid.querySelectorAll(".btn-edit-captions").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const clipIndex = btn.dataset.clip;
      const panel = resultsGrid.querySelector(`[data-clip-editor="${clipIndex}"]`);
      const textarea = panel.querySelector(".caption-editor-text");
      const status = panel.querySelector(".caption-editor-status");
      const opening = panel.classList.contains("hidden");
      panel.classList.toggle("hidden");
      if (!opening) return;

      status.textContent = "";
      if (!textarea.dataset.loaded) {
        textarea.disabled = true;
        status.textContent = "Loading words…";
        try {
          const res = await fetch(`/api/clips/${clipIndex}/words`);
          if (!res.ok) throw new Error(`Request failed (${res.status})`);
          const data = await res.json();
          textarea.value = data.words.join(" ");
          textarea.dataset.loaded = "1";
          textarea.dataset.originalCount = String(data.words.length);
          status.textContent = "";
        } catch (err) {
          status.textContent = `Couldn't load words for this clip: ${err.message}`;
        } finally {
          textarea.disabled = false;
        }
      }
    });
  });

  resultsGrid.querySelectorAll(".btn-cancel-captions").forEach((btn) => {
    btn.addEventListener("click", () => {
      btn.closest(".caption-editor").classList.add("hidden");
    });
  });

  resultsGrid.querySelectorAll(".btn-save-captions").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const panel = btn.closest(".caption-editor");
      const clipIndex = panel.dataset.clipEditor;
      const textarea = panel.querySelector(".caption-editor-text");
      const status = panel.querySelector(".caption-editor-status");

      const words = textarea.value.trim().split(/\s+/).filter(Boolean);
      const expected = Number(textarea.dataset.originalCount);
      if (words.length !== expected) {
        status.textContent = `Word count changed (${words.length} vs original ${expected}) — edit words in place, don't add or remove any.`;
        return;
      }

      btn.disabled = true;
      status.textContent = "Re-rendering… this re-encodes the clip, so it can take a minute.";
      try {
        const res = await fetch(`/api/clips/${clipIndex}/captions`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ words }),
        });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);

        status.textContent = "Done — video updated.";
        const video = panel.closest(".short-card").querySelector("video");
        video.src = `/outputs/${body.output_filename}?t=${body.cache_bust}`;
        video.load();
      } catch (err) {
        status.textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    });
  });
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

async function poll() {
  const res = await fetch("/api/status");
  const job = await res.json();

  if (job.status === "running") {
    spinner.classList.remove("hidden");
    setProgress(job.stage, job.message);
  } else if (job.status === "done") {
    clearInterval(pollHandle);
    spinner.classList.add("hidden");
    setProgress("done", job.message);
    updateRunButtonState();
    runBtn.textContent = "Generate Shorts";
    renderResults(job);
  } else if (job.status === "error") {
    clearInterval(pollHandle);
    spinner.classList.add("hidden");
    updateRunButtonState();
    runBtn.textContent = "Generate Shorts";
    showError(job.error || "Pipeline failed with an unknown error.");
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  clearError();

  const screenFile = document.getElementById("screen-input").files[0];
  const cameraFile = document.getElementById("camera-input").files[0];
  const audioFile = document.getElementById("audio-input").files[0];

  if (!screenFile || !cameraFile) {
    showError("Please choose both a screen capture and a webcam file.");
    return;
  }

  const formData = new FormData();
  formData.append("screen", screenFile);
  formData.append("camera", cameraFile);
  if (audioFile) formData.append("audio", audioFile);

  runBtn.disabled = true;
  runBtn.textContent = "Uploading…";
  resultsGrid.classList.add("hidden");
  emptyState.classList.add("hidden");
  setProgress("validating", "Uploading files...");

  try {
    const res = await fetch("/api/run", { method: "POST", body: formData });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Request failed (${res.status})`);
    }
  } catch (err) {
    updateRunButtonState();
    runBtn.textContent = "Generate Shorts";
    showError(err.message);
    return;
  }

  runBtn.textContent = "Working…";
  pollHandle = setInterval(poll, 1200);
  poll();
});

async function restoreState() {
  const res = await fetch("/api/status");
  const job = await res.json();

  if (job.status === "running") {
    runBtn.disabled = true;
    runBtn.textContent = "Working…";
    setProgress(job.stage, job.message);
    pollHandle = setInterval(poll, 1200);
  } else if (job.status === "done") {
    setProgress("done", job.message);
    renderResults(job);
  } else if (job.status === "error") {
    showError(job.error || "Pipeline failed with an unknown error.");
  }
}

loadConfigSummary();
restoreState();
