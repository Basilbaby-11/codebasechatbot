/**
 * CodeRAG — Frontend Chat Interface
 * Handles file upload, GitHub cloning, chat interactions,
 * streaming responses, and source reference display.
 */

/* ── State ──────────────────────────────────────────────────────── */
const state = {
  sessionId: null,
  chatHistory: [],         // [{ role, content, sources }]
  isLoading: false,
  selectedFile: null,
};

const API_BASE = "";      // Same-origin; set to "http://localhost:8000" for dev

/* ── DOM Refs ───────────────────────────────────────────────────── */
const $ = (id) => document.getElementById(id);
const el = {
  messages:         $("messages"),
  welcomeScreen:    $("welcome-screen"),
  questionInput:    $("question-input"),
  sendBtn:          $("send-btn"),
  clearBtn:         $("clear-btn"),
  dropZone:         $("drop-zone"),
  fileInput:        $("file-input"),
  filePreview:      $("file-preview"),
  fileNameDisplay:  $("file-name-display"),
  uploadZipBtn:     $("upload-zip-btn"),
  uploadGithubBtn:  $("upload-github-btn"),
  githubUrl:        $("github-url"),
  progressContainer:$("progress-container"),
  progressBar:      $("progress-bar"),
  progressLabel:    $("progress-label"),
  indexStats:       $("index-stats"),
  statFiles:        $("stat-files"),
  statChunks:       $("stat-chunks"),
  llmStatus:        $("llm-status"),
  sessionBadge:     $("session-badge"),
  modelHint:        $("model-hint"),
  suggestionsPanel: $("suggestions-panel"),
  suggestionList:   $("suggestion-list"),
  toast:            $("toast"),
  modalOverlay:     $("modal-overlay"),
  modalBody:        $("modal-body"),
  modalClose:       $("modal-close"),
};

/* ── Suggested Questions ─────────────────────────────────────────── */
const SUGGESTIONS = [
  "What is the main entry point of this codebase?",
  "What dependencies does this project use?",
  "Are there any API endpoints defined?",
  "How is authentication handled?",
  "Find likely bugs or risky code paths.",
  "What database or storage is used?",
  "Explain the overall architecture.",
  "What test frameworks are used?",
  "List all environment variables needed.",
];

/* ═══════════════════════════════════════════════════════════════════
   INIT
════════════════════════════════════════════════════════════════════ */
async function init() {
  bindEvents();
  autoResizeTextarea();
  await checkHealth();
  loadSuggestions();
}

/* ── Health Check ───────────────────────────────────────────────── */
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error("API unreachable");
    const data = await res.json();

    if (data.ollama_available) {
      setStatus(el.llmStatus, "online", "ok");
      el.modelHint.textContent = `Model: ${data.llm_model || "mistral"}`;
    } else {
      setStatus(el.llmStatus, "offline — run ollama", "warn");
      el.modelHint.textContent = "⚠ Ollama not running";
    }
  } catch {
    setStatus(el.llmStatus, "API unreachable", "error");
    el.modelHint.textContent = "⚠ API not connected";
  }
}

function setStatus(badge, text, type) {
  badge.textContent = text;
  badge.className = "status-badge";
  if (type) badge.classList.add(`status-${type}`);
}

/* ── Suggestions ────────────────────────────────────────────────── */
function loadSuggestions() {
  const shuffled = [...SUGGESTIONS].sort(() => Math.random() - 0.5).slice(0, 4);
  el.suggestionList.innerHTML = shuffled.map(q =>
    `<button class="suggestion-chip" onclick="useSuggestion(this)">${q}</button>`
  ).join("");
}

function useSuggestion(btn) {
  if (!state.sessionId) { showToast("Upload a codebase first", "error"); return; }
  el.questionInput.value = btn.textContent;
  sendMessage();
}

/* ════════════════════════════════════════════════════════════════════
   EVENT BINDING
════════════════════════════════════════════════════════════════════ */
function bindEvents() {
  // Tab toggle
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const tab = btn.dataset.tab;
      document.querySelectorAll(".tab-content").forEach(c => c.classList.add("hidden"));
      $(`tab-${tab}`).classList.remove("hidden");
    });
  });

  // Drop zone
  el.dropZone.addEventListener("click", () => el.fileInput.click());
  el.dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.dropZone.classList.add("drag-over");
  });
  el.dropZone.addEventListener("dragleave", () => el.dropZone.classList.remove("drag-over"));
  el.dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    el.dropZone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (file) handleFileSelect(file);
  });
  el.fileInput.addEventListener("change", () => {
    if (el.fileInput.files[0]) handleFileSelect(el.fileInput.files[0]);
  });

  // Upload buttons
  el.uploadZipBtn.addEventListener("click", uploadZip);
  el.uploadGithubBtn.addEventListener("click", uploadGithub);

  // Chat
  el.sendBtn.addEventListener("click", sendMessage);
  el.questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
  el.questionInput.addEventListener("input", () => {
    autoResizeTextarea();
    el.sendBtn.disabled = !el.questionInput.value.trim() || !state.sessionId;
  });

  // Clear
  el.clearBtn.addEventListener("click", clearChat);

  // Modal
  el.modalClose.addEventListener("click", () => el.modalOverlay.classList.add("hidden"));
  el.modalOverlay.addEventListener("click", (e) => {
    if (e.target === el.modalOverlay) el.modalOverlay.classList.add("hidden");
  });
}

function autoResizeTextarea() {
  const ta = el.questionInput;
  ta.style.height = "auto";
  ta.style.height = Math.min(ta.scrollHeight, 200) + "px";
}

/* ════════════════════════════════════════════════════════════════════
   FILE HANDLING
════════════════════════════════════════════════════════════════════ */
function handleFileSelect(file) {
  if (!file.name.endsWith(".zip")) {
    showToast("Only ZIP files are supported", "error");
    return;
  }
  state.selectedFile = file;
  el.fileNameDisplay.textContent = `${file.name} (${formatBytes(file.size)})`;
  el.filePreview.classList.remove("hidden");
  el.uploadZipBtn.disabled = false;
}

/* ── Upload ZIP ─────────────────────────────────────────────────── */
async function uploadZip() {
  if (!state.selectedFile) return;
  const formData = new FormData();
  formData.append("file", state.selectedFile);

  setUploading(true, "Uploading ZIP...");

  try {
    const res = await fetch(`${API_BASE}/upload`, {
      method: "POST",
      body: formData,
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");

    handleUploadSuccess(data);
  } catch (err) {
    showToast(`Upload failed: ${err.message}`, "error");
    setUploading(false);
  }
}

/* ── Upload GitHub ──────────────────────────────────────────────── */
async function uploadGithub() {
  const url = el.githubUrl.value.trim();
  if (!url) { showToast("Enter a GitHub URL", "error"); return; }
  if (!url.startsWith("http")) { showToast("Invalid URL format", "error"); return; }

  setUploading(true, "Cloning repository...");

  try {
    const res = await fetch(`${API_BASE}/upload-github`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ github_url: url }),
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Clone failed");

    handleUploadSuccess(data);
  } catch (err) {
    showToast(`GitHub clone failed: ${err.message}`, "error");
    setUploading(false);
  }
}

/* ── Upload Success Handler ─────────────────────────────────────── */
function handleUploadSuccess(data) {
  state.sessionId = data.session_id;
  setUploading(false);

  // Update UI
  el.statFiles.textContent = data.files_indexed.toLocaleString();
  el.statChunks.textContent = data.chunks_created.toLocaleString();
  el.indexStats.classList.remove("hidden");
  el.sessionBadge.textContent = data.session_id;
  setStatus(el.sessionBadge, data.session_id, "ok");

  // Enable chat input
  el.questionInput.disabled = false;
  el.questionInput.placeholder = "Ask anything about the codebase...";

  // Show suggestions
  el.suggestionsPanel.style.display = "block";

  showToast(`✓ Indexed ${data.files_indexed} files (${data.chunks_created} chunks)`, "success");

  // Add welcome message
  addMessage("assistant",
    `✅ **Codebase indexed!**\n\n` +
    `I analyzed **${data.files_indexed} files** split into **${data.chunks_created} chunks**.\n\n` +
    `You can now ask me anything about the code — architecture, functions, dependencies, patterns, bugs, etc.`
  );
}

/* ── Upload State Toggle ────────────────────────────────────────── */
function setUploading(loading, label = "Processing...") {
  const btns = [el.uploadZipBtn, el.uploadGithubBtn];
  if (loading) {
    btns.forEach(btn => {
      btn.querySelector(".btn-text").textContent = label;
      btn.querySelector(".btn-loader").classList.remove("hidden");
      btn.disabled = true;
    });
    el.progressContainer.classList.remove("hidden");
    animateProgress();
  } else {
    btns.forEach(btn => {
      btn.querySelector(".btn-text").textContent = btn === el.uploadZipBtn ? "Index Repository" : "Clone & Index";
      btn.querySelector(".btn-loader").classList.add("hidden");
      btn.disabled = false;
    });
    el.progressContainer.classList.add("hidden");
    el.progressBar.style.width = "0%";
  }
}

function animateProgress() {
  let p = 0;
  const labels = [
    "Reading files...",
    "Chunking code...",
    "Generating embeddings...",
    "Building FAISS index...",
    "Finalizing...",
  ];
  let labelIdx = 0;

  const iv = setInterval(() => {
    if (p >= 90) { clearInterval(iv); return; }
    p += Math.random() * 3;
    el.progressBar.style.width = `${Math.min(p, 90)}%`;
    if (p > labelIdx * 20) {
      el.progressLabel.textContent = labels[labelIdx] || "Processing...";
      labelIdx++;
    }
  }, 400);
}

/* ════════════════════════════════════════════════════════════════════
   CHAT
════════════════════════════════════════════════════════════════════ */
async function sendMessage() {
  const text = el.questionInput.value.trim();
  if (!text || state.isLoading || !state.sessionId) return;

  // Add user message
  addMessage("user", text);
  el.questionInput.value = "";
  autoResizeTextarea();
  el.sendBtn.disabled = true;
  state.isLoading = true;

  // Show thinking indicator
  const thinkingId = showThinking();

  try {
    const res = await fetch(`${API_BASE}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: text,
        session_id: state.sessionId,
      }),
    });

    const data = await res.json();
    removeThinking(thinkingId);

    if (!res.ok) throw new Error(data.detail || "Query failed");

    addMessage("assistant", data.answer, data.sources);
    state.chatHistory.push(
      { role: "user", content: text },
      { role: "assistant", content: data.answer, sources: data.sources }
    );
  } catch (err) {
    removeThinking(thinkingId);
    addMessage("assistant", `❌ **Error:** ${err.message}\n\nMake sure Ollama is running:\n\`\`\`bash\nollama serve\nollama pull mistral\n\`\`\``);
    showToast(err.message, "error");
  } finally {
    state.isLoading = false;
    el.sendBtn.disabled = false;
  }
}

/* ── Add Message ────────────────────────────────────────────────── */
function addMessage(role, content, sources = []) {
  // Hide welcome screen on first message
  if (el.welcomeScreen) {
    el.welcomeScreen.style.display = "none";
  }

  const msgEl = document.createElement("div");
  msgEl.className = `message ${role}`;

  const avatar = role === "user" ? "U" : "◈";
  const label = role === "user" ? "You" : "CodeRAG";
  const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const formattedContent = formatMessage(content);

  let sourcesHtml = "";
  if (sources && sources.length > 0) {
    sourcesHtml = `
      <button class="sources-btn" onclick="showSources(${JSON.stringify(sources).replace(/"/g, '&quot;')})">
        ◈ ${sources.length} source${sources.length > 1 ? "s" : ""} referenced
      </button>`;
  }

  msgEl.innerHTML = `
    <div class="msg-avatar">${avatar}</div>
    <div class="msg-content">
      <div class="msg-meta">
        <span>${label}</span>
        <span>${time}</span>
      </div>
      <div class="msg-bubble">
        ${formattedContent}
        ${sourcesHtml}
      </div>
    </div>`;

  el.messages.appendChild(msgEl);
  el.messages.scrollTop = el.messages.scrollHeight;
  return msgEl;
}

/* ── Thinking Indicator ─────────────────────────────────────────── */
function showThinking() {
  const id = "thinking-" + Date.now();
  const msgEl = document.createElement("div");
  msgEl.className = "message assistant";
  msgEl.id = id;
  msgEl.innerHTML = `
    <div class="msg-avatar">◈</div>
    <div class="msg-content">
      <div class="msg-meta"><span>CodeRAG</span></div>
      <div class="msg-bubble">
        <div class="thinking-dots">
          <div class="thinking-dot"></div>
          <div class="thinking-dot"></div>
          <div class="thinking-dot"></div>
        </div>
      </div>
    </div>`;
  el.messages.appendChild(msgEl);
  el.messages.scrollTop = el.messages.scrollHeight;
  return id;
}

function removeThinking(id) {
  const el2 = document.getElementById(id);
  if (el2) el2.remove();
}

/* ── Clear Chat ─────────────────────────────────────────────────── */
function clearChat() {
  state.chatHistory = [];
  el.messages.innerHTML = "";
  // Re-add welcome screen
  const ws = document.createElement("div");
  ws.className = "welcome-screen";
  ws.id = "welcome-screen";
  ws.innerHTML = `
    <div class="welcome-ascii"><pre class="ascii-art">
  ██████╗ ██████╗ ██████╗ ███████╗██████╗  █████╗  ██████╗ 
 ██╔════╝██╔═══██╗██╔══██╗██╔════╝██╔══██╗██╔══██╗██╔════╝ 
 ██║     ██║   ██║██║  ██║█████╗  ██████╔╝███████║██║  ███╗
 ██║     ██║   ██║██║  ██║██╔══╝  ██╔══██╗██╔══██║██║   ██║
 ╚██████╗╚██████╔╝██████╔╝███████╗██║  ██║██║  ██║╚██████╔╝
  ╚═════╝ ╚═════╝ ╚═════╝ ╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝ 
</pre></div>
    <p class="welcome-text">Upload a codebase to begin. Ask anything about the code.</p>
    <div class="welcome-features">
      <div class="feature-chip">⚡ Local LLM</div>
      <div class="feature-chip">🔍 Semantic Search</div>
      <div class="feature-chip">📂 Multi-language</div>
      <div class="feature-chip">🔒 Private</div>
    </div>`;
  el.messages.appendChild(ws);
}

/* ── Source Modal ───────────────────────────────────────────────── */
function showSources(sources) {
  el.modalBody.innerHTML = sources.map(s => `
    <div class="source-item">
      <div class="source-header">
        <span class="source-file">📄 ${s.file}</span>
        <span class="source-meta">${s.language} · L${s.start_line}–${s.end_line}</span>
      </div>
      <pre class="source-snippet">${escapeHtml(s.snippet)}</pre>
    </div>
  `).join("");
  el.modalOverlay.classList.remove("hidden");
}

/* ════════════════════════════════════════════════════════════════════
   UTILITIES
════════════════════════════════════════════════════════════════════ */

/** Basic markdown → HTML conversion */
function formatMessage(text) {
  return text
    // Code blocks (must come before inline code)
    .replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) =>
      `<pre><code class="lang-${lang}">${escapeHtml(code.trim())}</code></pre>`)
    // Inline code
    .replace(/`([^`]+)`/g, (_, c) => `<code>${escapeHtml(c)}</code>`)
    // Bold
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    // Italic
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    // Line breaks (but not inside pre blocks)
    .replace(/\n/g, "<br>");
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

let toastTimer;
function showToast(msg, type = "") {
  clearTimeout(toastTimer);
  el.toast.textContent = msg;
  el.toast.className = `toast ${type}`;
  el.toast.classList.remove("hidden");
  toastTimer = setTimeout(() => el.toast.classList.add("hidden"), 4000);
}

/* ── Boot ───────────────────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", init);
