const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const statusText = document.getElementById("status-text");
const pipelineText = document.getElementById("pipeline-text");
const onlineDot = document.getElementById("online-dot");
const statusChip = document.getElementById("status-chip");
const fpsText = document.getElementById("fps-text");
const fpsFill = document.getElementById("fps-fill");
const resolutionText = document.getElementById("resolution-text");
const objectCountEl = document.getElementById("object-count");
const summaryText = document.getElementById("summary-text");
const detectionsList = document.getElementById("detections-list");
const modePill = document.getElementById("mode-pill");

const startBtn = document.getElementById("start-btn");
const stopBtn = document.getElementById("stop-btn");
const uploadBtn = document.getElementById("upload-btn");
const imageInput = document.getElementById("image-input");
const snapshotBtn = document.getElementById("snapshot-btn");
const gallery = document.getElementById("gallery");

const thresholdSlider = document.getElementById("threshold-slider");
const thresholdValue = document.getElementById("threshold-value");

let model = null;
let stream = null;
let running = false;
let lastFrameTime = performance.now();
let minScore = 0.5;
const photoSource = new Image();

/* -------- MODEL LOADING -------- */
async function loadModel() {
  try {
    pipelineText.textContent = "Loading COCO-SSD model…";
    statusText.textContent = "Loading COCO-SSD model…";
    model = await cocoSsd.load();
    pipelineText.textContent = "Model ready. Choose Live camera or Upload image to begin.";
    statusText.textContent = "Ready · No input selected.";
  } catch (err) {
    console.error(err);
    pipelineText.textContent = "Error loading model. Check your internet connection.";
    statusText.textContent = "Failed to load model.";
  }
}

/* -------- CAMERA HANDLING -------- */
async function startCamera() {
  if (running) return;

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: "environment",
        width: { ideal: 1280 },
        height: { ideal: 720 }
      },
      audio: false
    });

    video.srcObject = stream;
    await video.play();

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    resolutionText.textContent = `Resolution: ${video.videoWidth}×${video.videoHeight}`;

    running = true;
    modePill.textContent = "Mode: Live camera";
    setOnline(true);
    detectFrame();
  } catch (err) {
    console.error(err);
    statusText.textContent = "Camera access denied or unavailable.";
    pipelineText.textContent = "Cannot access camera. Check browser permissions.";
    setOnline(false);
  }
}

function stopCamera() {
  running = false;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  video.srcObject = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  objectCountEl.textContent = "0";
  summaryText.textContent = "Camera stopped.";
  detectionsList.innerHTML = "";
  fpsText.textContent = "FPS: --";
  fpsFill.style.transform = "scaleX(0.2)";
  setOnline(false);
}

/* -------- LIVE LOOP -------- */
async function detectFrame() {
  if (!running || !model) return;

  const now = performance.now();
  const delta = now - lastFrameTime;
  const fps = 1000 / delta;
  lastFrameTime = now;
  fpsText.textContent = `FPS: ${fps.toFixed(1)}`;
  const normalized = Math.min(Math.max(fps / 30, 0.15), 1);
  fpsFill.style.transform = `scaleX(${normalized})`;

  const predictions = await model.detect(video);

  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  drawPredictions(predictions);
  updateSidebar(predictions);

  statusText.textContent = `Live mode · ${predictions.length} object(s) detected`;

  if (running) {
    requestAnimationFrame(detectFrame);
  }
}

/* -------- IMAGE UPLOAD MODE -------- */
function handleImageUpload(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    photoSource.onload = () => {
      running = false;
      if (stream) {
        stopCamera();
      }
      modePill.textContent = "Mode: Uploaded image";
      setOnline(false);

      canvas.width = photoSource.width;
      canvas.height = photoSource.height;
      resolutionText.textContent = `Resolution: ${photoSource.width}×${photoSource.height}`;

      runImageDetection();
    };
    photoSource.src = reader.result;
  };
  reader.readAsDataURL(file);
}

async function runImageDetection() {
  if (!model) {
    pipelineText.textContent = "Model is still loading. Please wait…";
    return;
  }
  ctx.drawImage(photoSource, 0, 0, canvas.width, canvas.height);
  statusText.textContent = "Running inference on uploaded image…";
  const predictions = await model.detect(canvas);
  drawPredictions(predictions);
  updateSidebar(predictions);
  statusText.textContent = `Image mode · ${predictions.length} object(s) detected`;
}

/* -------- DRAWING + SIDEBAR -------- */
function drawPredictions(predictions) {
  const outlineColor = "rgba(56, 189, 248, 0.95)";
  const textBg = "rgba(15, 23, 42, 0.92)";
  const textColor = "#e5e7eb";

  predictions.forEach((pred) => {
    const [x, y, width, height] = pred.bbox;
    const score = pred.score;

    if (score < minScore) return;

    ctx.lineWidth = 2;
    ctx.strokeStyle = outlineColor;
    ctx.beginPath();
    if (ctx.roundRect) {
      ctx.roundRect(x, y, width, height, 4);
    } else {
      ctx.rect(x, y, width, height);
    }
    ctx.stroke();

    const label = `${pred.class} ${(score * 100).toFixed(1)}%`;
    const textX = x + 4;
    const textY = y + 16;

    ctx.font = "12px system-ui";
    const textWidth = ctx.measureText(label).width + 8;
    const textHeight = 16;

    ctx.fillStyle = textBg;
    ctx.fillRect(textX - 2, textY - 12, textWidth, textHeight);

    ctx.fillStyle = textColor;
    ctx.fillText(label, textX, textY);
  });
}

function updateSidebar(predictions) {
  const strongPreds = predictions.filter((p) => p.score >= minScore);
  objectCountEl.textContent = strongPreds.length.toString();

  if (!strongPreds.length) {
    summaryText.textContent =
      "No confident detections. Increase lighting or move an object closer to the camera.";
    detectionsList.innerHTML = "";
    return;
  }

  const top = strongPreds[0];
  summaryText.textContent = `Highest confidence: ${top.class} (${(
    top.score * 100
  ).toFixed(1)}%)`;

  detectionsList.innerHTML = "";
  strongPreds.slice(0, 8).forEach((pred, index) => {
    const [x, y, w, h] = pred.bbox;
    const area = Math.round((w * h) / 1000);
    const distanceHint = area > 180 ? "close" : area > 90 ? "medium" : "far";

    const item = document.createElement("div");
    item.className = "list-item";

    const name = document.createElement("div");
    name.className = "item-name";
    name.innerHTML = `<strong>#${index + 1} · ${pred.class}</strong>
      <span class="item-meta">Confidence: ${(pred.score * 100).toFixed(
        1
      )}% · Box: ${area}k area · ${distanceHint} range</span>`;

    const badge = document.createElement("div");
    badge.className = "item-badge";
    badge.textContent =
      distanceHint === "close"
        ? "Near"
        : distanceHint === "medium"
        ? "Mid-range"
        : "Far";

    item.appendChild(name);
    item.appendChild(badge);
    detectionsList.appendChild(item);
  });
}

/* -------- SNAPSHOTS -------- */
snapshotBtn.addEventListener("click", () => {
  if (!canvas.width || !canvas.height) return;
  const url = canvas.toDataURL("image/png");

  const wrapper = document.createElement("div");
  wrapper.className = "gallery-item";
  const img = document.createElement("img");
  img.src = url;
  wrapper.appendChild(img);

  // Click a snapshot to re-open and re-run detection
  wrapper.addEventListener("click", async () => {
    const imageObj = new Image();
    imageObj.onload = async () => {
      running = false;
      if (stream) {
        stopCamera();
      }
      modePill.textContent = "Mode: Snapshot";
      setOnline(false);

      canvas.width = imageObj.width;
      canvas.height = imageObj.height;
      ctx.drawImage(imageObj, 0, 0, canvas.width, canvas.height);

      if (!model) return;
      const preds = await model.detect(canvas);
      drawPredictions(preds);
      updateSidebar(preds);
      statusText.textContent = `Snapshot mode · ${preds.length} object(s) detected`;
    };
    imageObj.src = url;
  });

  gallery.prepend(wrapper);
  // keep only latest 6 snapshots
  while (gallery.children.length > 6) {
    gallery.removeChild(gallery.lastChild);
  }
});

/* -------- STATUS HELPERS -------- */
function setOnline(isOnline) {
  if (isOnline) {
    onlineDot.classList.remove("offline");
    statusChip.textContent = "Live";
    statusChip.classList.remove("bad");
  } else {
    onlineDot.classList.add("offline");
    statusChip.textContent = "Offline";
    statusChip.classList.add("bad");
  }
}

/* -------- EVENTS -------- */
startBtn.addEventListener("click", () => {
  if (!model) {
    pipelineText.textContent = "Model is still loading. Please wait a moment…";
    return;
  }
  pipelineText.textContent =
    "Camera active. Running inference on each frame.";
  startCamera();
});

stopBtn.addEventListener("click", () => {
  pipelineText.textContent =
    "Pipeline paused. Click “Start camera” to resume or upload an image.";
  stopCamera();
});

uploadBtn.addEventListener("click", () => {
  if (!model) {
    pipelineText.textContent = "Model is still loading. Please wait a moment…";
    return;
  }
  imageInput.value = "";
  imageInput.click();
});

imageInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  handleImageUpload(file);
});

thresholdSlider.addEventListener("input", () => {
  minScore = parseFloat(thresholdSlider.value);
  thresholdValue.textContent = `${Math.round(minScore * 100)}%`;
});

/* -------- INIT -------- */
loadModel();
window.addEventListener("beforeunload", stopCamera);
