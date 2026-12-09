const statusPill = document.getElementById("statusPill");
const statusText = document.getElementById("statusText");
const stageTitle = document.getElementById("stageTitle");
const stageMeta = document.getElementById("stageMeta");
const voiceSelect = document.getElementById("voiceSelect");
const modelSelect = document.getElementById("modelSelect");
const vadSelect = document.getElementById("vadSelect");
const connectBtn = document.getElementById("connectBtn");
const muteBtn = document.getElementById("muteBtn");
const toggleTranscriptBtn = document.getElementById("toggleTranscriptBtn");
const transcriptPanel = document.getElementById("transcriptPanel");
const transcriptLog = document.getElementById("transcriptLog");
const transcriptEmpty = document.getElementById("transcriptEmpty");
const clearTranscriptBtn = document.getElementById("clearTranscriptBtn");
const textForm = document.getElementById("textForm");
const textInput = document.getElementById("textInput");
const textSendBtn = document.getElementById("textSendBtn");
const knowledgeBtn = document.getElementById("knowledgeBtn");
const ragCount = document.getElementById("ragCount");
const ragModal = document.getElementById("ragModal");
const closeRagBtn = document.getElementById("closeRagBtn");
const ragUploadForm = document.getElementById("ragUploadForm");
const ragFileInput = document.getElementById("ragFileInput");
const ragUploadBtn = document.getElementById("ragUploadBtn");
const ragTextForm = document.getElementById("ragTextForm");
const ragTitleInput = document.getElementById("ragTitleInput");
const ragTextInput = document.getElementById("ragTextInput");
const ragSaveBtn = document.getElementById("ragSaveBtn");
const ragClearBtn = document.getElementById("ragClearBtn");
const ragStatus = document.getElementById("ragStatus");
const canvas = document.getElementById("visualizer");
const ctx = canvas.getContext("2d");

let ws = null;
let micStream = null;
let captureCtx = null;
let playbackCtx = null;
let workletNode = null;
let scriptNode = null;
let silentGain = null;
let nextPlayTime = 0;
let activeSources = new Set();
let isMuted = false;
let sessionStartMs = 0;
let timerInterval = null;
let micLevel = 0;
let aiLevel = 0;
let currentState = "idle";

let activeUserTurn = null;
let activeAiTurn = null;

// Inline AudioWorklet processor: linearly resamples mic input to 16 kHz Int16 PCM
const WORKLET_CODE = `
class Pcm16Processor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.chunkSamples = 640; // 40ms @ 16kHz
    this.buffer = new Int16Array(this.chunkSamples);
    this.offset = 0;
    this.phase = 0;
    this.lastSample = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) return true;
    const channel = input[0];
    const ratio = sampleRate / this.targetRate;

    let sumSq = 0;
    for (let i = 0; i < channel.length; i++) {
      sumSq += channel[i] * channel[i];
    }
    const rms = Math.sqrt(sumSq / channel.length);

    while (this.phase < channel.length) {
      const idx = Math.floor(this.phase);
      const frac = this.phase - idx;
      const s0 = idx === 0 ? this.lastSample : channel[idx - 1];
      const s1 = channel[idx];
      const interp = s0 + (s1 - s0) * frac;
      const clamped = Math.max(-1, Math.min(1, interp));
      this.buffer[this.offset++] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;

      if (this.offset === this.chunkSamples) {
        const out = this.buffer.slice();
        this.port.postMessage({ pcm: out.buffer, rms }, [out.buffer]);
        this.offset = 0;
      }
      this.phase += ratio;
    }

    this.phase -= channel.length;
    this.lastSample = channel[channel.length - 1];
    return true;
  }
}
registerProcessor("pcm16-processor", Pcm16Processor);
`;

function setState(state, label, caption) {
  currentState = state;
  statusPill.dataset.state = state;
  statusText.textContent = label;
  if (caption) {
    stageTitle.textContent = caption;
  }
}

function setControlsLocked(locked) {
  voiceSelect.disabled = locked;
  modelSelect.disabled = locked;
  vadSelect.disabled = locked;
  muteBtn.disabled = !locked;
  textInput.disabled = !locked;
  textSendBtn.disabled = !locked;
}

function formatDuration(ms) {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const m = String(Math.floor(sec / 60)).padStart(2, "0");
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function startTimer() {
  sessionStartMs = Date.now();
  clearInterval(timerInterval);
  timerInterval = setInterval(() => {
    const elapsed = formatDuration(Date.now() - sessionStartMs);
    stageMeta.textContent = `${modelSelect.value} · ${voiceSelect.value} · ${elapsed} / 15:00`;
  }, 1000);
}

function stopTimer() {
  clearInterval(timerInterval);
  timerInterval = null;
  stageMeta.textContent = "16 kHz in · 24 kHz out · Built-in VAD & barge-in";
}

function appendTranscript(role, text, finished) {
  if (!text) return;
  if (transcriptEmpty) {
    transcriptEmpty.style.display = "none";
  }

  let row = role === "user" ? activeUserTurn : role === "ai" ? activeAiTurn : null;
  if (!row) {
    row = document.createElement("div");
    row.className = "turn";
    row.dataset.role = role;

    const badge = document.createElement("span");
    badge.className = "turn-role";
    badge.textContent = role === "user" ? "You" : role === "system" ? "RAG" : "Gemini";

    const body = document.createElement("span");
    body.className = "turn-text";

    row.appendChild(badge);
    row.appendChild(body);
    transcriptLog.appendChild(row);

    if (role === "user") {
      activeUserTurn = row;
      activeAiTurn = null;
    } else if (role === "ai") {
      activeAiTurn = row;
      activeUserTurn = null;
    }
  }

  const bodyEl = row.querySelector(".turn-text");
  bodyEl.textContent += text;
  transcriptLog.scrollTop = transcriptLog.scrollHeight;

  if (finished) {
    if (role === "user") activeUserTurn = null;
    if (role === "ai") activeAiTurn = null;
  }
}

function clearPlaybackQueue() {
  for (const src of activeSources) {
    try {
      src.stop();
      src.disconnect();
    } catch {
      // ignore already-stopped nodes
    }
  }
  activeSources.clear();
  if (playbackCtx) {
    nextPlayTime = playbackCtx.currentTime;
  }
  aiLevel = 0;
}

function enqueuePcm24k(arrayBuffer) {
  if (!playbackCtx) return;
  if (playbackCtx.state === "suspended") {
    playbackCtx.resume();
  }

  const int16 = new Int16Array(arrayBuffer);
  if (int16.length === 0) return;

  const float32 = new Float32Array(int16.length);
  let sumSq = 0;
  for (let i = 0; i < int16.length; i++) {
    const sample = int16[i] / 32768;
    float32[i] = sample;
    sumSq += sample * sample;
  }
  aiLevel = Math.min(1, Math.sqrt(sumSq / int16.length) * 3.5);

  const audioBuffer = playbackCtx.createBuffer(1, float32.length, 24000);
  audioBuffer.copyToChannel(float32, 0);

  const source = playbackCtx.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(playbackCtx.destination);

  const now = playbackCtx.currentTime;
  const startAt = Math.max(now + 0.015, nextPlayTime);
  source.start(startAt);
  nextPlayTime = startAt + audioBuffer.duration;

  activeSources.add(source);
  setState("speaking", "Speaking", "Gemini is speaking — talk anytime to interrupt");

  source.onended = () => {
    activeSources.delete(source);
    if (activeSources.size === 0 && ws && ws.readyState === WebSocket.OPEN) {
      aiLevel = 0;
      setState(
        isMuted ? "muted" : "listening",
        isMuted ? "Muted" : "Listening",
        isMuted ? "Microphone muted" : "Listening in any language"
      );
    }
  };
}

function handleCapturedFrame(pcm, rms) {
  micLevel = isMuted ? 0 : Math.min(1, rms * 5.0);
  if (!isMuted && ws && ws.readyState === WebSocket.OPEN) {
    ws.send(pcm);
  }
}

async function setupMicCapture() {
  const source = captureCtx.createMediaStreamSource(micStream);
  try {
    const blob = new Blob([WORKLET_CODE], { type: "application/javascript" });
    const workletUrl = URL.createObjectURL(blob);
    await captureCtx.audioWorklet.addModule(workletUrl);
    URL.revokeObjectURL(workletUrl);

    workletNode = new AudioWorkletNode(captureCtx, "pcm16-processor");
    workletNode.port.onmessage = (event) => {
      handleCapturedFrame(event.data.pcm, event.data.rms);
    };
    source.connect(workletNode);
    return;
  } catch {
    // Fallback for mobile browsers that restrict AudioWorklet on self-signed HTTPS
  }

  const chunkSamples = 640;
  const outBuf = new Int16Array(chunkSamples);
  let offset = 0;
  let phaseAcc = 0;
  let lastSample = 0;

  scriptNode = captureCtx.createScriptProcessor(2048, 1, 1);
  silentGain = captureCtx.createGain();
  silentGain.gain.value = 0;

  scriptNode.onaudioprocess = (event) => {
    const channel = event.inputBuffer.getChannelData(0);
    const ratio = captureCtx.sampleRate / 16000;
    let sumSq = 0;
    for (let i = 0; i < channel.length; i++) {
      sumSq += channel[i] * channel[i];
    }
    const rms = Math.sqrt(sumSq / channel.length);

    while (phaseAcc < channel.length) {
      const idx = Math.floor(phaseAcc);
      const frac = phaseAcc - idx;
      const s0 = idx === 0 ? lastSample : channel[idx - 1];
      const s1 = channel[idx];
      const interp = s0 + (s1 - s0) * frac;
      const clamped = Math.max(-1, Math.min(1, interp));
      outBuf[offset++] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;

      if (offset === chunkSamples) {
        handleCapturedFrame(outBuf.slice().buffer, rms);
        offset = 0;
      }
      phaseAcc += ratio;
    }
    phaseAcc -= channel.length;
    lastSample = channel[channel.length - 1];
  };

  source.connect(scriptNode);
  scriptNode.connect(silentGain);
  silentGain.connect(captureCtx.destination);
}

async function startSession() {
  if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setState(
      "error",
      "HTTPS Required",
      "Open this page over https:// (not http://IP) so your phone allows microphone access."
    );
    return;
  }

  setState("connecting", "Connecting", "Opening live audio session...");
  connectBtn.disabled = true;

  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    captureCtx = new (window.AudioContext || window.webkitAudioContext)();
    playbackCtx = new (window.AudioContext || window.webkitAudioContext)({
      sampleRate: 24000,
    });
    nextPlayTime = playbackCtx.currentTime;

    await setupMicCapture();

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const params = new URLSearchParams({
      model: modelSelect.value,
      voice: voiceSelect.value,
      vad: vadSelect.value,
      lang: "auto",
    });

    ws = new WebSocket(`${proto}://${location.host}/ws/voice?${params.toString()}`);
    ws.binaryType = "arraybuffer";

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        enqueuePcm24k(event.data);
        return;
      }

      const msg = JSON.parse(event.data);
      if (msg.type === "ready") {
        isMuted = false;
        muteBtn.classList.remove("is-active");
        setControlsLocked(true);
        connectBtn.disabled = false;
        connectBtn.textContent = "End Voice";
        connectBtn.classList.add("is-live");
        setState("listening", "Listening", "Listening in any language");
        startTimer();
      } else if (msg.type === "interrupted") {
        clearPlaybackQueue();
        activeAiTurn = null;
        setState(
          isMuted ? "muted" : "listening",
          isMuted ? "Muted" : "Listening",
          "Interrupted — listening"
        );
      } else if (msg.type === "input_transcript") {
        appendTranscript("user", msg.text, msg.finished);
      } else if (msg.type === "output_transcript") {
        appendTranscript("ai", msg.text, msg.finished);
      } else if (msg.type === "rag_search") {
        stageMeta.textContent = `Searching knowledge: "${msg.query || "..."}"`;
        appendTranscript("system", `Looked up "${msg.query || "..."}"`, true);
      } else if (msg.type === "turn_complete") {
        activeUserTurn = null;
        activeAiTurn = null;
      } else if (msg.type === "go_away") {
        stageMeta.textContent = "15-min free session limit near — reconnect soon";
      } else if (msg.type === "error") {
        setState("error", "Error", msg.message || "Live session error");
      }
    };

    ws.onerror = () => {
      setState("error", "Error", "WebSocket connection failed");
    };

    ws.onclose = () => {
      cleanupSession(currentState === "error");
    };
  } catch (err) {
    setState("error", "Error", err.message || "Microphone access denied");
    cleanupSession(true);
  }
}

function cleanupSession(preserveError = false) {
  stopTimer();
  clearPlaybackQueue();

  if (workletNode) {
    workletNode.disconnect();
    workletNode = null;
  }
  if (scriptNode) {
    scriptNode.disconnect();
    scriptNode.onaudioprocess = null;
    scriptNode = null;
  }
  if (silentGain) {
    silentGain.disconnect();
    silentGain = null;
  }
  if (micStream) {
    micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
  }
  if (captureCtx) {
    captureCtx.close().catch(() => {});
    captureCtx = null;
  }
  if (playbackCtx) {
    playbackCtx.close().catch(() => {});
    playbackCtx = null;
  }
  if (ws && ws.readyState < WebSocket.CLOSING) {
    ws.close();
  }
  ws = null;
  micLevel = 0;
  aiLevel = 0;
  isMuted = false;
  activeUserTurn = null;
  activeAiTurn = null;

  setControlsLocked(false);
  connectBtn.disabled = false;
  connectBtn.textContent = "Start Voice";
  connectBtn.classList.remove("is-live");
  muteBtn.classList.remove("is-active");

  if (!preserveError) {
    setState("idle", "Idle", "Start a session and speak in any language");
  }
}

function toggleMute() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  isMuted = !isMuted;
  muteBtn.classList.toggle("is-active", isMuted);
  if (activeSources.size === 0) {
    setState(
      isMuted ? "muted" : "listening",
      isMuted ? "Muted" : "Listening",
      isMuted ? "Microphone muted" : "Listening in any language"
    );
  }
}

connectBtn.addEventListener("click", () => {
  if (ws) {
    cleanupSession(false);
  } else {
    startSession();
  }
});

muteBtn.addEventListener("click", toggleMute);

toggleTranscriptBtn.addEventListener("click", () => {
  const hidden = transcriptPanel.classList.toggle("hidden");
  toggleTranscriptBtn.textContent = hidden ? "Show Transcript" : "Hide Transcript";
});

clearTranscriptBtn.addEventListener("click", () => {
  transcriptLog.innerHTML = "";
  if (transcriptEmpty) {
    transcriptEmpty.style.display = "block";
    transcriptLog.appendChild(transcriptEmpty);
  }
  activeUserTurn = null;
  activeAiTurn = null;
});

textForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = textInput.value.trim();
  if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;
  ws.send(JSON.stringify({ type: "text", text }));
  appendTranscript("user", text, true);
  textInput.value = "";
});

window.addEventListener("keydown", (e) => {
  if (
    e.code === "Space" &&
    document.activeElement !== textInput &&
    document.activeElement !== ragTitleInput &&
    document.activeElement !== ragTextInput &&
    ws
  ) {
    e.preventDefault();
    toggleMute();
  }
});

async function refreshRagStats() {
  try {
    const res = await fetch("/api/rag/stats");
    if (!res.ok) return;
    const data = await res.json();
    ragCount.textContent = String(data.vector_count ?? 0);
    if (!data.configured) {
      ragStatus.textContent = "Upstash not configured";
    } else {
      ragStatus.textContent = `${data.vector_count} chunks stored`;
    }
  } catch {
    // ignore background stat errors
  }
}

knowledgeBtn.addEventListener("click", () => {
  ragModal.classList.remove("hidden");
  refreshRagStats();
});

closeRagBtn.addEventListener("click", () => {
  ragModal.classList.add("hidden");
});

ragModal.addEventListener("click", (e) => {
  if (e.target === ragModal) {
    ragModal.classList.add("hidden");
  }
});

ragUploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = ragFileInput.files && ragFileInput.files[0];
  if (!file) {
    ragStatus.textContent = "Choose a file first";
    return;
  }
  ragUploadBtn.disabled = true;
  ragStatus.textContent = "Embedding & uploading...";
  try {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/rag/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    ragFileInput.value = "";
    await refreshRagStats();
    ragStatus.textContent = `Added ${data.chunks_added} chunks from ${data.title}`;
  } catch (err) {
    ragStatus.textContent = err.message;
  } finally {
    ragUploadBtn.disabled = false;
  }
});

ragTextForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = ragTextInput.value.trim();
  const title = ragTitleInput.value.trim() || "Notes";
  if (!text) {
    ragStatus.textContent = "Enter some text first";
    return;
  }
  ragSaveBtn.disabled = true;
  ragStatus.textContent = "Embedding & saving...";
  try {
    const res = await fetch("/api/rag/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, text }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Save failed");
    ragTextInput.value = "";
    ragTitleInput.value = "";
    await refreshRagStats();
    ragStatus.textContent = `Saved ${data.chunks_added} chunks`;
  } catch (err) {
    ragStatus.textContent = err.message;
  } finally {
    ragSaveBtn.disabled = false;
  }
});

ragClearBtn.addEventListener("click", async () => {
  ragClearBtn.disabled = true;
  ragStatus.textContent = "Clearing...";
  try {
    const res = await fetch("/api/rag/clear", { method: "DELETE" });
    if (!res.ok) throw new Error("Clear failed");
    await refreshRagStats();
    ragStatus.textContent = "Knowledge base cleared";
  } catch (err) {
    ragStatus.textContent = err.message;
  } finally {
    ragClearBtn.disabled = false;
  }
});

refreshRagStats();

// Restrained studio dial visualizer
let smoothMic = 0;
let smoothAi = 0;
let phase = 0;

function drawDial() {
  const w = canvas.width;
  const h = canvas.height;
  const cx = w / 2;
  const cy = h / 2;

  smoothMic += (micLevel - smoothMic) * 0.22;
  smoothAi += (aiLevel - smoothAi) * 0.22;
  phase += 0.025;

  ctx.clearRect(0, 0, w, h);

  // Subtle outer dial ticks
  const tickCount = 48;
  for (let i = 0; i < tickCount; i++) {
    const angle = (i / tickCount) * Math.PI * 2;
    const isMajor = i % 4 === 0;
    const r0 = 186;
    const r1 = isMajor ? 196 : 191;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(angle) * r0, cy + Math.sin(angle) * r0);
    ctx.lineTo(cx + Math.cos(angle) * r1, cy + Math.sin(angle) * r1);
    ctx.strokeStyle = isMajor ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.06)";
    ctx.lineWidth = isMajor ? 2 : 1;
    ctx.stroke();
  }

  const level = Math.max(smoothMic, smoothAi);
  let accent = "rgba(243, 241, 236, 0.25)";
  let coreFill = "rgba(255, 255, 255, 0.03)";

  if (currentState === "speaking" || smoothAi > 0.03) {
    accent = "rgba(230, 169, 83, 0.9)";
    coreFill = `rgba(230, 169, 83, ${0.06 + smoothAi * 0.14})`;
  } else if (currentState === "listening") {
    accent = "rgba(89, 201, 141, 0.88)";
    coreFill = `rgba(89, 201, 141, ${0.05 + smoothMic * 0.14})`;
  } else if (currentState === "muted" || currentState === "error") {
    accent = "rgba(224, 108, 101, 0.7)";
    coreFill = "rgba(224, 108, 101, 0.06)";
  }

  // Organic acoustic ring
  const baseRadius = 112 + level * 22;
  const points = 72;
  ctx.beginPath();
  for (let i = 0; i <= points; i++) {
    const a = (i / points) * Math.PI * 2;
    const wave =
      Math.sin(a * 4 + phase * 2.2) * (level * 12) +
      Math.cos(a * 7 - phase * 1.4) * (level * 6);
    const r = baseRadius + wave;
    const x = cx + Math.cos(a) * r;
    const y = cy + Math.sin(a) * r;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fillStyle = coreFill;
  ctx.fill();
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.5;
  ctx.stroke();

  // Inner reference circle
  ctx.beginPath();
  ctx.arc(cx, cy, 74, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  requestAnimationFrame(drawDial);
}

drawDial();

