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
const ticketStrip = document.getElementById("ticketStrip");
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
let pendingStandby = false;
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
  stageMeta.textContent = 'Say "standby" anytime to pause & disconnect';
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
    badge.textContent = role === "user" ? "You" : role === "system" ? "Desk" : "Gemini";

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
  setState("speaking", "Speaking", "Speaking — talk anytime to interrupt");

  source.onended = () => {
    activeSources.delete(source);
    if (activeSources.size === 0) {
      aiLevel = 0;
      if (pendingStandby) {
        enterStandbyMode();
        return;
      }
      if (ws && ws.readyState === WebSocket.OPEN) {
        setState(
          isMuted ? "muted" : "listening",
          isMuted ? "Muted" : "Listening",
          isMuted ? "Microphone muted" : "Listening in Tanglish or English"
        );
      }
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
        pendingStandby = false;
        muteBtn.classList.remove("is-active");
        setControlsLocked(true);
        connectBtn.disabled = false;
        connectBtn.textContent = "End Voice";
        connectBtn.classList.add("is-live");
        setState("listening", "Listening", "Listening in Tanglish or English");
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
        stageMeta.textContent = `Checking records: "${msg.query || "..."}"`;
        appendTranscript("system", `Looked up "${msg.query || "..."}"`, true);
      } else if (msg.type === "pin_status") {
        appendTranscript(
          "system",
          msg.verified ? `PIN verified for ${msg.name}` : "PIN mismatch — retry requested",
          true
        );
      } else if (msg.type === "ticket_booked") {
        renderTicketCard(msg.ticket);
        const appNo = msg.ticket.application_number || msg.ticket.ticket_id;
        appendTranscript(
          "system",
          `Booked ${appNo} · ${msg.ticket.loan_type} (Rs ${msg.ticket.requested_amount})`,
          true
        );
      } else if (msg.type === "standby") {
        pendingStandby = true;
        appendTranscript("system", "Standby mode — disconnected from Gemini Live", true);
        if (activeSources.size === 0) {
          enterStandbyMode();
        } else {
          setTimeout(() => {
            if (pendingStandby) enterStandbyMode();
          }, 3000);
        }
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
      if (!pendingStandby) {
        cleanupSession(currentState === "error");
      }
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
  pendingStandby = false;
  activeUserTurn = null;
  activeAiTurn = null;

  setControlsLocked(false);
  connectBtn.disabled = false;
  connectBtn.textContent = "Start Voice";
  connectBtn.classList.remove("is-live");
  muteBtn.classList.remove("is-active");

  if (!preserveError) {
    setState("idle", "Idle", "Tap Start Voice & talk in Tanglish or English");
  }
}

function enterStandbyMode() {
  pendingStandby = false;
  cleanupSession(true);
  setState("standby", "Standby", "On standby — tap Start Voice anytime");
}

function renderTicketCard(ticket) {
  if (!ticket) return;
  ticketStrip.classList.remove("hidden");
  const card = document.createElement("div");
  card.className = "ticket-card";

  const main = document.createElement("div");
  main.className = "ticket-main";

  const appNo = ticket.application_number || ticket.ticket_id;
  const title = document.createElement("div");
  title.className = "ticket-title";
  title.textContent = `${appNo} · ${ticket.customer_name} (${ticket.loan_type})`;

  const sub = document.createElement("div");
  sub.className = "ticket-sub";
  sub.textContent = `₹${Number(ticket.requested_amount || 0).toLocaleString("en-IN")} · ${ticket.interest_rate} · ${ticket.city}`;

  const badge = document.createElement("span");
  badge.className = "ticket-badge";
  badge.textContent = ticket.status || "Booked";

  main.appendChild(title);
  main.appendChild(sub);
  card.appendChild(main);
  card.appendChild(badge);
  ticketStrip.prepend(card);
}

async function loadExistingTickets() {
  try {
    const res = await fetch("/api/tickets");
    if (!res.ok) return;
    const data = await res.json();
    if (Array.isArray(data.tickets) && data.tickets.length > 0) {
      ticketStrip.innerHTML = "";
      data.tickets.slice(0, 3).reverse().forEach(renderTicketCard);
    }
  } catch {
    // ignore startup errors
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
      isMuted ? "Microphone muted" : "Listening in Tanglish or English"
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
  if (e.code === "Space" && document.activeElement !== textInput && ws) {
    e.preventDefault();
    toggleMute();
  }
});

loadExistingTickets();

// Smooth animated acoustic studio dial
let smoothMic = 0;
let smoothAi = 0;
let phase = 0;
let ripple = 0;

function drawDial() {
  const w = canvas.width;
  const h = canvas.height;
  const cx = w / 2;
  const cy = h / 2;

  smoothMic += (micLevel - smoothMic) * 0.22;
  smoothAi += (aiLevel - smoothAi) * 0.22;
  phase += 0.028;

  const level = Math.max(smoothMic, smoothAi);
  const breath = Math.sin(phase * 0.9) * 2.5;
  ripple = (ripple + 0.008 + level * 0.015) % 1;

  ctx.clearRect(0, 0, w, h);

  // Slowly rotating outer dial ticks
  const tickCount = 48;
  const tickRot = phase * 0.08;
  for (let i = 0; i < tickCount; i++) {
    const angle = (i / tickCount) * Math.PI * 2 + tickRot;
    const isMajor = i % 4 === 0;
    const r0 = 186;
    const r1 = isMajor ? 198 : 192;
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(angle) * r0, cy + Math.sin(angle) * r0);
    ctx.lineTo(cx + Math.cos(angle) * r1, cy + Math.sin(angle) * r1);
    ctx.strokeStyle = isMajor ? "rgba(255,255,255,0.18)" : "rgba(255,255,255,0.06)";
    ctx.lineWidth = isMajor ? 2 : 1;
    ctx.stroke();
  }

  let accent = "rgba(243, 241, 236, 0.28)";
  let coreFill = "rgba(255, 255, 255, 0.03)";
  let rippleColor = "rgba(243, 241, 236, ";

  if (currentState === "speaking" || smoothAi > 0.03) {
    accent = "rgba(230, 169, 83, 0.92)";
    coreFill = `rgba(230, 169, 83, ${0.06 + smoothAi * 0.14})`;
    rippleColor = "rgba(230, 169, 83, ";
  } else if (currentState === "listening") {
    accent = "rgba(89, 201, 141, 0.9)";
    coreFill = `rgba(89, 201, 141, ${0.05 + smoothMic * 0.14})`;
    rippleColor = "rgba(89, 201, 141, ";
  } else if (currentState === "standby") {
    accent = "rgba(230, 169, 83, 0.48)";
    coreFill = "rgba(230, 169, 83, 0.04)";
    rippleColor = "rgba(230, 169, 83, ";
  } else if (currentState === "muted" || currentState === "error") {
    accent = "rgba(224, 108, 101, 0.75)";
    coreFill = "rgba(224, 108, 101, 0.06)";
    rippleColor = "rgba(224, 108, 101, ";
  }

  // Soft expanding ripple while live
  if (currentState === "listening" || currentState === "speaking") {
    const rPulse = 114 + ripple * (54 + level * 20);
    const alpha = (1 - ripple) * (0.22 + level * 0.25);
    ctx.beginPath();
    ctx.arc(cx, cy, rPulse, 0, Math.PI * 2);
    ctx.strokeStyle = `${rippleColor}${alpha.toFixed(3)})`;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  // Organic breathing + audio-reactive ring
  const baseRadius = 112 + breath + level * 22;
  const points = 72;
  ctx.beginPath();
  for (let i = 0; i <= points; i++) {
    const a = (i / points) * Math.PI * 2;
    const wave =
      Math.sin(a * 4 + phase * 2.2) * (1.2 + level * 12) +
      Math.cos(a * 7 - phase * 1.4) * (0.8 + level * 6);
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
  ctx.arc(cx, cy, 74 + breath * 0.4, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.09)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  requestAnimationFrame(drawDial);
}

drawDial();
