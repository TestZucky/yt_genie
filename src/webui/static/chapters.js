const CHAPTERS_STAGE_PROGRESS = {
  validating: 5,
  fetching_captions: 20,
  downloading_audio: 35,
  transcribing: 60,
  generating_chapters: 85,
  done: 100,
};

const chaptersForm = document.getElementById("chapters-form");
const chaptersUrlInput = document.getElementById("chapters-url-input");
const chaptersRunBtn = document.getElementById("chapters-run-btn");
const chaptersStatusBlock = document.getElementById("chapters-status-block");
const chaptersStatusMessage = document.getElementById("chapters-status-message");
const chaptersStatusBarFill = document.getElementById("chapters-status-bar-fill");
const chaptersSpinner = document.getElementById("chapters-status-spinner");
const chaptersErrorBlock = document.getElementById("chapters-error-block");
const chaptersEmptyState = document.getElementById("chapters-empty-state");
const chaptersResults = document.getElementById("chapters-results");
const chaptersVideoTitle = document.getElementById("chapters-video-title");
const chaptersFormattedText = document.getElementById("chapters-formatted-text");
const chaptersList = document.getElementById("chapters-list");
const chaptersCopyBtn = document.getElementById("chapters-copy-btn");

let chaptersPollHandle = null;

// --- Config summary ---

async function loadChaptersConfigSummary() {
  const res = await fetch("/api/config-summary");
  const cfg = await res.json();

  document.getElementById("cfg-chapters-model").textContent = `${cfg.llm_provider} · ${cfg.llm_model}`;
  document.getElementById("cfg-chapters-range").textContent = `${cfg.chapters_min}–${cfg.chapters_max}`;
}

// --- Progress / results rendering ---

function setChaptersProgress(stage, message) {
  chaptersStatusBlock.classList.remove("hidden");
  chaptersStatusMessage.textContent = message || stage;
  const pct = CHAPTERS_STAGE_PROGRESS[stage] ?? 10;
  chaptersStatusBarFill.style.width = `${pct}%`;
}

function showChaptersError(message) {
  chaptersErrorBlock.textContent = message;
  chaptersErrorBlock.classList.remove("hidden");
  chaptersStatusBlock.classList.add("hidden");
}

function clearChaptersError() {
  chaptersErrorBlock.classList.add("hidden");
  chaptersErrorBlock.textContent = "";
}

function formatTimestamp(seconds) {
  const total = Math.round(seconds);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = h ? String(m).padStart(2, "0") : String(m);
  const ss = String(s).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

function renderChaptersResults(job) {
  chaptersEmptyState.classList.add("hidden");
  chaptersResults.classList.remove("hidden");

  chaptersVideoTitle.textContent = job.video_title || "";
  chaptersVideoTitle.classList.toggle("hidden", !job.video_title);
  chaptersFormattedText.textContent = job.formatted_text || "";

  chaptersList.innerHTML = "";
  (job.chapters || []).forEach((chapter) => {
    const li = document.createElement("li");
    li.innerHTML = `
      <span class="chapters-list-time">${formatTimestamp(chapter.start_time)}</span>
      <span>${escapeChaptersHtml(chapter.title)}</span>
    `;
    chaptersList.appendChild(li);
  });
}

function escapeChaptersHtml(str) {
  const div = document.createElement("div");
  div.textContent = str;
  return div.innerHTML;
}

async function pollChapters() {
  const res = await fetch("/api/chapters/status");
  const job = await res.json();

  if (job.status === "running") {
    chaptersSpinner.classList.remove("hidden");
    setChaptersProgress(job.stage, job.message);
  } else if (job.status === "done") {
    clearInterval(chaptersPollHandle);
    chaptersSpinner.classList.add("hidden");
    setChaptersProgress("done", job.message);
    chaptersRunBtn.disabled = false;
    chaptersRunBtn.textContent = "Generate Chapters";
    renderChaptersResults(job);
  } else if (job.status === "error") {
    clearInterval(chaptersPollHandle);
    chaptersSpinner.classList.add("hidden");
    chaptersRunBtn.disabled = false;
    chaptersRunBtn.textContent = "Generate Chapters";
    showChaptersError(job.error || "Chapter generation failed with an unknown error.");
  }
}

chaptersForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  clearChaptersError();

  const youtubeUrl = chaptersUrlInput.value.trim();
  if (!youtubeUrl) {
    showChaptersError("Please paste a YouTube video URL.");
    return;
  }

  chaptersRunBtn.disabled = true;
  chaptersRunBtn.textContent = "Working…";
  chaptersResults.classList.add("hidden");
  chaptersEmptyState.classList.add("hidden");
  setChaptersProgress("validating", "Starting...");

  try {
    const res = await fetch("/api/chapters/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ youtube_url: youtubeUrl }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Request failed (${res.status})`);
    }
  } catch (err) {
    chaptersRunBtn.disabled = false;
    chaptersRunBtn.textContent = "Generate Chapters";
    showChaptersError(err.message);
    return;
  }

  chaptersPollHandle = setInterval(pollChapters, 1200);
  pollChapters();
});

chaptersCopyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(chaptersFormattedText.textContent);
    const original = chaptersCopyBtn.textContent;
    chaptersCopyBtn.textContent = "Copied!";
    setTimeout(() => { chaptersCopyBtn.textContent = original; }, 1500);
  } catch (err) {
    showChaptersError("Couldn't copy to clipboard — select and copy the text manually.");
  }
});

async function restoreChaptersState() {
  const res = await fetch("/api/chapters/status");
  const job = await res.json();

  if (job.status === "running") {
    chaptersRunBtn.disabled = true;
    chaptersRunBtn.textContent = "Working…";
    setChaptersProgress(job.stage, job.message);
    chaptersPollHandle = setInterval(pollChapters, 1200);
  } else if (job.status === "done") {
    setChaptersProgress("done", job.message);
    renderChaptersResults(job);
  } else if (job.status === "error") {
    showChaptersError(job.error || "Chapter generation failed with an unknown error.");
  }
}

loadChaptersConfigSummary();
restoreChaptersState();
