/**
 * script.js — Potato Leaf Disease Classifier
 *
 * Responsibilities:
 *  1. Handle file selection via click and drag-and-drop.
 *  2. Show an image preview.
 *  3. POST the image to /predict and render the JSON result.
 *  4. Handle loading and error states gracefully.
 */

"use strict";

// ── DOM references ────────────────────────────────────────────────────────────
const dropZone      = document.getElementById("dropZone");
const dropContent   = document.getElementById("dropContent");
const fileInput     = document.getElementById("fileInput");
const previewImage  = document.getElementById("previewImage");
const clearBtn      = document.getElementById("clearBtn");
const analyseBtn    = document.getElementById("analyseBtn");

// Result panels
const resultIdle    = document.getElementById("resultIdle");
const resultLoading = document.getElementById("resultLoading");
const resultError   = document.getElementById("resultError");
const resultSuccess = document.getElementById("resultSuccess");
const errorMessage  = document.getElementById("errorMessage");

// Success panel elements
const predictionBadge  = document.getElementById("predictionBadge");
const badgeIcon        = document.getElementById("badgeIcon");
const predictionLabel  = document.getElementById("predictionLabel");
const confidenceValue  = document.getElementById("confidenceValue");
const probBars         = document.getElementById("probBars");
const diseaseInfo      = document.getElementById("diseaseInfo");

// ── State ─────────────────────────────────────────────────────────────────────
let selectedFile = null;

// ── Helpers ───────────────────────────────────────────────────────────────────

/** Show exactly one result panel, hide the rest. */
function showPanel(panel) {
  [resultIdle, resultLoading, resultError, resultSuccess].forEach(p => {
    p.classList.toggle("hidden", p !== panel);
  });
}

/** Validate that the file is an accepted image type and under 10 MB. */
function validateFile(file) {
  const allowed = ["image/jpeg", "image/png", "image/bmp", "image/webp"];
  if (!allowed.includes(file.type)) {
    return `Unsupported file type (${file.type}). Please use JPG or PNG.`;
  }
  if (file.size > 10 * 1024 * 1024) {
    return "File is too large (max 10 MB).";
  }
  return null;
}

/** Render a FileReader preview and store the selected file. */
function handleFile(file) {
  const err = validateFile(file);
  if (err) {
    showPanel(resultError);
    errorMessage.textContent = err;
    return;
  }

  selectedFile = file;

  // Show preview
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImage.src = e.target.result;
    previewImage.classList.remove("hidden");
    dropContent.classList.add("hidden");
  };
  reader.readAsDataURL(file);

  // Enable buttons
  clearBtn.disabled   = false;
  analyseBtn.disabled = false;

  // Reset results
  showPanel(resultIdle);
}

/** Clear selection and reset to initial state. */
function clearSelection() {
  selectedFile = null;
  previewImage.src = "";
  previewImage.classList.add("hidden");
  dropContent.classList.remove("hidden");
  fileInput.value = "";
  clearBtn.disabled   = true;
  analyseBtn.disabled = true;
  showPanel(resultIdle);
}

/**
 * Determine badge modifier class and icon based on prediction label.
 * Returns { modifier, icon }.
 */
function getBadgeStyle(prediction) {
  if (prediction.includes("Early")) return { modifier: "blight-early", icon: "⚠️" };
  if (prediction.includes("Late"))  return { modifier: "blight-late",  icon: "🚨" };
  return { modifier: "", icon: "✅" };
}

/**
 * Determine the CSS class for a probability bar fill.
 * Healthy → green (default), Early → orange, Late → red.
 */
function getBarClass(className) {
  if (className.includes("Early")) return "bar-orange";
  if (className.includes("Late"))  return "bar-red";
  return "";
}

/**
 * Render the probability bars section.
 * probs: { "Early Blight": 94.2, "Healthy": 3.1, "Late Blight": 2.7 }
 */
function renderProbBars(probs) {
  // Sort descending by probability
  const entries = Object.entries(probs).sort((a, b) => b[1] - a[1]);

  probBars.innerHTML = entries.map(([cls, pct]) => {
    const barClass = getBarClass(cls);
    return `
      <div class="prob-item">
        <div class="prob-header">
          <span class="prob-class">${cls}</span>
          <span class="prob-pct">${pct.toFixed(1)} %</span>
        </div>
        <div class="prob-bar-track" role="progressbar"
             aria-valuenow="${pct}" aria-valuemin="0" aria-valuemax="100"
             aria-label="${cls} probability">
          <div class="prob-bar-fill ${barClass}"
               style="width: ${pct}%">
          </div>
        </div>
      </div>`;
  }).join("");
}

/**
 * Render the prediction result JSON returned by /predict.
 */
function renderResult(data) {
  const { prediction, confidence, probabilities, info } = data;
  const { modifier, icon } = getBadgeStyle(prediction);

  // Badge
  predictionBadge.className = `prediction-badge ${modifier}`;
  badgeIcon.textContent       = icon;
  predictionLabel.textContent = prediction;

  // Confidence
  confidenceValue.textContent = `${confidence.toFixed(1)} %`;

  // Prob bars
  renderProbBars(probabilities);

  // Disease info
  diseaseInfo.textContent  = info;
  diseaseInfo.className    = `disease-info ${modifier === "blight-early" ? "info-orange" : modifier === "blight-late" ? "info-red" : ""}`;

  showPanel(resultSuccess);
}

// ── Main predict action ───────────────────────────────────────────────────────

async function runPrediction() {
  if (!selectedFile) return;

  showPanel(resultLoading);
  analyseBtn.disabled = true;

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok || !data.success) {
      throw new Error(data.error || `Server error (${response.status})`);
    }

    renderResult(data);

  } catch (err) {
    showPanel(resultError);
    errorMessage.textContent = err.message || "An unexpected error occurred.";
  } finally {
    analyseBtn.disabled = false;
  }
}

// ── Event listeners ───────────────────────────────────────────────────────────

// Click on drop zone → open file picker
dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") fileInput.click();
});

// File picker change
fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
});

// Drag-and-drop
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

// Buttons
clearBtn.addEventListener("click",   clearSelection);
analyseBtn.addEventListener("click", runPrediction);
