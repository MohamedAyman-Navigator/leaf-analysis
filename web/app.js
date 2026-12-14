/* Leaf Shape Analysis System — Vanilla ES6+ Workstation Controller */

const STAGE_META = {
  original: { label: "Original (Resized + 20px Pad)", member: 1 },
  gray: { label: "Grayscale", member: 1 },
  binary_raw: { label: "Raw Otsu + Gated Assist", member: 1 },
  binary_mask: { label: "Final Clean Mask", member: 1 },
  segmented_leaf: { label: "Segmented Leaf", member: 1 },
  contour_image: { label: "Contour Overlay (Member 2)", member: 2 },
  hull_image: { label: "Convex Hull Overlay (Member 3)", member: 3 },
};

const DIR_ARROWS = ["→", "↗", "↑", "↖", "←", "↙", "↓", "↘"];

const state = {
  analysis: null,
  activeStage: "binary_mask",
  viewMode: "single", // "single" | "compare"
  compareTarget: "binary_mask",
  splitPercent: 50,
  samples: [],
  activeSampleId: null,
};

// DOM References
const el = {
  statusPills: document.getElementById("statusPills"),
  quickSampleBtn: document.getElementById("quickSampleBtn"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  sampleList: document.getElementById("sampleList"),
  latencyBadge: document.getElementById("latencyBadge"),
  metaFilename: document.getElementById("metaFilename"),
  metaOrigSize: document.getElementById("metaOrigSize"),
  metaProcSize: document.getElementById("metaProcSize"),
  metaPad: document.getElementById("metaPad"),
  exportCsvBtn: document.getElementById("exportCsvBtn"),
  exportJsonBtn: document.getElementById("exportJsonBtn"),
  modeSingleBtn: document.getElementById("modeSingleBtn"),
  modeCompareBtn: document.getElementById("modeCompareBtn"),
  stageTabs: document.getElementById("stageTabs"),
  compareControls: document.getElementById("compareControls"),
  emptyState: document.getElementById("emptyState"),
  loadingOverlay: document.getElementById("loadingOverlay"),
  singleStageView: document.getElementById("singleStageView"),
  stageImage: document.getElementById("stageImage"),
  pendingStageView: document.getElementById("pendingStageView"),
  pendingStageTitle: document.getElementById("pendingStageTitle"),
  pendingStageMsg: document.getElementById("pendingStageMsg"),
  compareView: document.getElementById("compareView"),
  compareContainer: document.getElementById("compareContainer"),
  compareBaseImg: document.getElementById("compareBaseImg"),
  compareOverlayWrap: document.getElementById("compareOverlayWrap"),
  compareOverlayImg: document.getElementById("compareOverlayImg"),
  compareHandle: document.getElementById("compareHandle"),
  compareRightLabel: document.getElementById("compareRightLabel"),
  kpiOtsu: document.getElementById("kpiOtsu"),
  kpiCoverage: document.getElementById("kpiCoverage"),
  kpiScale: document.getElementById("kpiScale"),
  kpiPad: document.getElementById("kpiPad"),
  metricsTableBody: document.getElementById("metricsTableBody"),
  chainLengthBadge: document.getElementById("chainLengthBadge"),
  copyChainBtn: document.getElementById("copyChainBtn"),
  chainPendingState: document.getElementById("chainPendingState"),
  chainActiveState: document.getElementById("chainActiveState"),
  chainCodeBox: document.getElementById("chainCodeBox"),
  chainFreqChart: document.getElementById("chainFreqChart"),
  lightboxModal: document.getElementById("lightboxModal"),
  lightboxBackdrop: document.getElementById("lightboxBackdrop"),
  lightboxTitle: document.getElementById("lightboxTitle"),
  lightboxMeta: document.getElementById("lightboxMeta"),
  lightboxImg: document.getElementById("lightboxImg"),
  lightboxDownloadBtn: document.getElementById("lightboxDownloadBtn"),
  lightboxCloseBtn: document.getElementById("lightboxCloseBtn"),
  toastContainer: document.getElementById("toastContainer"),
};

/* ---------- Toast Notifications ---------- */
function showToast(message, isError = false) {
  const toast = document.createElement("div");
  toast.className = `toast${isError ? " is-error" : ""}`;
  toast.textContent = message;
  el.toastContainer.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transition = "opacity 200ms ease";
    setTimeout(() => toast.remove(), 220);
  }, 3000);
}

/* ---------- Health & Samples Initialization ---------- */
async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    updateStatusPills(data.modules);
  } catch (err) {
    console.warn("Health check failed:", err);
  }
}

function updateStatusPills(modules) {
  if (!modules) return;
  for (const key of ["m1", "m2", "m3", "m4"]) {
    const info = modules[key];
    const pill = el.statusPills.querySelector(`[data-module="${key}"]`);
    if (!info || !pill) continue;
    const isActive = info.status === "active";
    pill.classList.toggle("is-active", isActive);
    pill.classList.toggle("is-pending", !isActive);
    pill.innerHTML = `<span class="dot"></span>${key.toUpperCase()} &middot; ${isActive ? "Active" : "Pending"}`;
  }
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    if (!res.ok) throw new Error("Could not load samples");
    const data = await res.json();
    state.samples = data.samples || [];
    renderSampleButtons();
  } catch (err) {
    el.sampleList.innerHTML = `<p class="card-desc">No local samples found. Drop an image above.</p>`;
  }
}

function renderSampleButtons() {
  if (!state.samples.length) {
    el.sampleList.innerHTML = `<p class="card-desc">No local samples found. Drop an image above.</p>`;
    return;
  }
  el.sampleList.innerHTML = "";
  for (const s of state.samples) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `sample-btn${state.activeSampleId === s.id ? " is-active" : ""}`;
    btn.dataset.sampleId = s.id;
    btn.innerHTML = `<span>${s.label}</span><span class="sample-arrow">RUN →</span>`;
    btn.addEventListener("click", () => runSampleAnalysis(s.id));
    el.sampleList.appendChild(btn);
  }
}

/* ---------- Analysis Requests ---------- */
function setLoading(isLoading) {
  el.loadingOverlay.classList.toggle("hidden", !isLoading);
  el.quickSampleBtn.disabled = isLoading;
}

async function runUploadAnalysis(file) {
  if (!file) return;
  state.activeSampleId = null;
  renderSampleButtons();
  setLoading(true);
  try {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch("/api/analyze", { method: "POST", body: form });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    applyAnalysisResult(data);
    showToast(`Analyzed ${data.filename} in ${data.elapsed_ms} ms`);
  } catch (err) {
    showToast(`Analysis failed: ${err.message}`, true);
  } finally {
    setLoading(false);
  }
}

async function runSampleAnalysis(sampleId) {
  state.activeSampleId = sampleId;
  renderSampleButtons();
  setLoading(true);
  try {
    const res = await fetch(`/api/analyze-sample/${encodeURIComponent(sampleId)}`, {
      method: "POST",
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();
    applyAnalysisResult(data);
    showToast(`Sample ${data.filename} analyzed in ${data.elapsed_ms} ms`);
  } catch (err) {
    showToast(`Sample analysis failed: ${err.message}`, true);
  } finally {
    setLoading(false);
  }
}

/* ---------- Render Results ---------- */
function applyAnalysisResult(data) {
  state.analysis = data;
  el.emptyState.classList.add("hidden");
  el.exportCsvBtn.disabled = false;
  el.exportJsonBtn.disabled = false;

  const { m1, m2, m3, m4 } = data.stages;
  updateStatusPills(data.stages);

  // Metadata
  el.latencyBadge.textContent = `${data.elapsed_ms} ms`;
  el.metaFilename.textContent = data.filename;
  el.metaFilename.title = data.filename;
  el.metaOrigSize.textContent = `${m1.original_resolution[0]} × ${m1.original_resolution[1]}`;
  el.metaProcSize.textContent = `${m1.processed_resolution[0]} × ${m1.processed_resolution[1]}`;
  el.metaPad.textContent = `${m1.pad} px`;

  // Stage 1 KPI cards
  el.kpiOtsu.textContent = m1.otsu_threshold.toFixed(1);
  el.kpiCoverage.textContent = `${m1.coverage_percent.toFixed(2)}%`;
  el.kpiScale.textContent = m1.scale_factor.toFixed(3);
  el.kpiPad.textContent = `${m1.pad} px`;

  // Update tab readiness styling
  const m2Tab = el.stageTabs.querySelector('[data-stage="contour_image"]');
  const m3Tab = el.stageTabs.querySelector('[data-stage="hull_image"]');
  if (m2Tab) m2Tab.classList.toggle("is-ready", m2.status === "active");
  if (m3Tab) m3Tab.classList.toggle("is-ready", m3.status === "active");

  // Populate metrics table
  setMetricCell("otsu_threshold", m1.otsu_threshold.toFixed(2));
  setMetricCell("coverage_percent", `${m1.coverage_percent.toFixed(2)}%`);
  setMetricCell("scale_factor", m1.scale_factor.toFixed(4));
  setMetricCell("processed_resolution", `${m1.processed_resolution[0]} × ${m1.processed_resolution[1]}`);

  updateChip("m2", m2.status === "active");
  updateChip("m3", m3.status === "active");
  updateChip("m4", m4.status === "active");

  setMetricCell("area", m2.status === "active" ? m2.area.toLocaleString() : "Pending");
  setMetricCell("perimeter", m2.status === "active" ? m2.perimeter.toLocaleString() : "Pending");
  setMetricCell("hull_area", m3.status === "active" ? m3.hull_area.toLocaleString() : "Pending");
  setMetricCell("solidity", m3.status === "active" ? m3.solidity.toFixed(4) : "Pending");
  setMetricCell("circularity", m4.status === "active" ? m4.circularity.toFixed(4) : "Pending");
  setMetricCell("aspect_ratio", m4.status === "active" ? m4.aspect_ratio.toFixed(4) : "Pending");
  setMetricCell("extent", m4.status === "active" ? m4.extent.toFixed(4) : "Pending");
  setMetricCell(
    "equivalent_diameter",
    m4.status === "active" ? m4.equivalent_diameter.toFixed(2) : "Pending"
  );

  renderChainCodePanel(m3);
  renderViewport();
}

function setMetricCell(key, value) {
  const cell = el.metricsTableBody.querySelector(`[data-metric="${key}"]`);
  if (cell) cell.textContent = value;
}

function updateChip(stageKey, isActive) {
  el.metricsTableBody.querySelectorAll(`[data-chip="${stageKey}"]`).forEach((chip) => {
    chip.classList.toggle("active", isActive);
    chip.classList.toggle("pending", !isActive);
  });
}

function renderViewport() {
  if (!state.analysis) return;

  if (state.viewMode === "compare") {
    el.singleStageView.classList.add("hidden");
    el.pendingStageView.classList.add("hidden");
    el.compareControls.classList.remove("hidden");
    el.compareView.classList.remove("hidden");

    el.compareBaseImg.src = state.analysis.images.original;
    el.compareOverlayImg.src =
      state.analysis.images[state.compareTarget] || state.analysis.images.binary_mask;
    el.compareRightLabel.textContent = STAGE_META[state.compareTarget]?.label || "Final Mask";
    setCompareSplit(state.splitPercent);
    return;
  }

  // Single stage mode
  el.compareControls.classList.add("hidden");
  el.compareView.classList.add("hidden");

  const imgUri = state.analysis.images[state.activeStage];
  if (imgUri) {
    el.pendingStageView.classList.add("hidden");
    el.singleStageView.classList.remove("hidden");
    el.stageImage.src = imgUri;
    el.stageImage.alt = STAGE_META[state.activeStage]?.label || state.activeStage;
  } else {
    el.singleStageView.classList.add("hidden");
    el.pendingStageView.classList.remove("hidden");
    const memberNum = STAGE_META[state.activeStage]?.member || 2;
    const stageInfo = state.analysis.stages[`m${memberNum}`];
    el.pendingStageTitle.textContent = `Awaiting Member ${memberNum}`;
    el.pendingStageMsg.textContent =
      stageInfo?.message || `This output activates automatically once Member ${memberNum} merges their module.`;
  }
}

/* ---------- Chain Code Panel ---------- */
function renderChainCodePanel(m3) {
  if (m3.status !== "active") {
    el.chainPendingState.classList.remove("hidden");
    el.chainActiveState.classList.add("hidden");
    el.chainLengthBadge.textContent = "Pending";
    el.copyChainBtn.disabled = true;
    return;
  }

  el.chainPendingState.classList.add("hidden");
  el.chainActiveState.classList.remove("hidden");
  el.chainLengthBadge.textContent = `${m3.chain_code_length} pts`;
  el.copyChainBtn.disabled = false;
  el.chainCodeBox.textContent = m3.chain_code_str || "";

  const counts = m3.direction_counts || {};
  const maxCount = Math.max(1, ...Object.values(counts).map(Number));
  el.chainFreqChart.innerHTML = "";
  for (let d = 0; d < 8; d++) {
    const val = Number(counts[String(d)] || 0);
    const pct = (val / maxCount) * 100;
    const row = document.createElement("div");
    row.className = "freq-row";
    row.innerHTML = `
      <span>${d} ${DIR_ARROWS[d]}</span>
      <div class="freq-bar-track"><div class="freq-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
      <span class="align-right">${val}</span>
    `;
    el.chainFreqChart.appendChild(row);
  }
}

/* ---------- Before/After Slider Interaction ---------- */
function setCompareSplit(percent) {
  const clamped = Math.max(0, Math.min(100, percent));
  state.splitPercent = clamped;
  el.compareOverlayWrap.style.clipPath = `inset(0 0 0 ${clamped}%)`;
  el.compareHandle.style.left = `${clamped}%`;
  el.compareHandle.setAttribute("aria-valuenow", String(Math.round(clamped)));
}

function initCompareSlider() {
  let dragging = false;

  const updateFromClientX = (clientX) => {
    const rect = el.compareContainer.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setCompareSplit(pct);
  };

  el.compareHandle.addEventListener("pointerdown", (e) => {
    dragging = true;
    el.compareHandle.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  });

  el.compareContainer.addEventListener("pointerdown", (e) => {
    if (e.target === el.compareHandle) return;
    dragging = true;
    updateFromClientX(e.clientX);
  });

  window.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  });

  window.addEventListener("pointerup", () => {
    dragging = false;
  });

  el.compareHandle.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") setCompareSplit(state.splitPercent - 3);
    if (e.key === "ArrowRight") setCompareSplit(state.splitPercent + 3);
  });
}

/* ---------- Lightbox Modal ---------- */
function openLightbox() {
  if (!state.analysis) return;
  const imgUri = state.analysis.images[state.activeStage];
  if (!imgUri) return;
  const meta = STAGE_META[state.activeStage] || { label: state.activeStage };
  const [w, h] = state.analysis.stages.m1.processed_resolution;

  el.lightboxTitle.textContent = meta.label;
  el.lightboxMeta.textContent = `${state.analysis.filename} · ${w} × ${h} px`;
  el.lightboxImg.src = imgUri;
  el.lightboxDownloadBtn.href = imgUri;
  el.lightboxDownloadBtn.download = `${state.analysis.filename.replace(/\.[^.]+$/, "")}_${state.activeStage}.png`;
  el.lightboxModal.classList.remove("hidden");
}

function closeLightbox() {
  el.lightboxModal.classList.add("hidden");
}

/* ---------- Export CSV / JSON ---------- */
function buildExportPayload() {
  const { filename, elapsed_ms, stages } = state.analysis;
  return {
    filename,
    elapsed_ms,
    otsu_threshold: stages.m1.otsu_threshold,
    coverage_percent: stages.m1.coverage_percent,
    scale_factor: stages.m1.scale_factor,
    pad_px: stages.m1.pad,
    original_width: stages.m1.original_resolution[0],
    original_height: stages.m1.original_resolution[1],
    processed_width: stages.m1.processed_resolution[0],
    processed_height: stages.m1.processed_resolution[1],
    area_px2: stages.m2.status === "active" ? stages.m2.area : null,
    perimeter_px: stages.m2.status === "active" ? stages.m2.perimeter : null,
    hull_area_px2: stages.m3.status === "active" ? stages.m3.hull_area : null,
    solidity: stages.m3.status === "active" ? stages.m3.solidity : null,
    circularity: stages.m4.status === "active" ? stages.m4.circularity : null,
    aspect_ratio: stages.m4.status === "active" ? stages.m4.aspect_ratio : null,
    extent: stages.m4.status === "active" ? stages.m4.extent : null,
    equivalent_diameter_px: stages.m4.status === "active" ? stages.m4.equivalent_diameter : null,
  };
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function exportJSON() {
  if (!state.analysis) return;
  const payload = buildExportPayload();
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  triggerDownload(blob, `${payload.filename.replace(/\.[^.]+$/, "")}_metrics.json`);
  showToast("Exported measurements as JSON");
}

function exportCSV() {
  if (!state.analysis) return;
  const payload = buildExportPayload();
  const keys = Object.keys(payload);
  const values = keys.map((k) => {
    const v = payload[k];
    if (v === null || v === undefined) return "";
    const s = String(v);
    return s.includes(",") ? `"${s.replace(/"/g, '""')}"` : s;
  });
  const csv = `${keys.join(",")}\n${values.join(",")}\n`;
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  triggerDownload(blob, `${payload.filename.replace(/\.[^.]+$/, "")}_metrics.csv`);
  showToast("Exported measurements as CSV");
}

/* ---------- Wire Up Event Listeners ---------- */
function bindEvents() {
  // Drop Zone
  el.dropZone.addEventListener("click", () => el.fileInput.click());
  el.dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.fileInput.click();
    }
  });
  el.fileInput.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) runUploadAnalysis(file);
    el.fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.add("is-dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.remove("is-dragover");
    });
  });
  el.dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) runUploadAnalysis(file);
  });

  // Topbar quick sample button
  el.quickSampleBtn.addEventListener("click", () => {
    if (state.samples.length > 0) {
      runSampleAnalysis(state.samples[0].id);
    } else {
      showToast("No sample leaves available. Upload an image instead.", true);
    }
  });

  // Stage Tabs
  el.stageTabs.querySelectorAll(".stage-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      el.stageTabs.querySelectorAll(".stage-tab").forEach((t) => t.classList.remove("is-active"));
      tab.classList.add("is-active");
      state.activeStage = tab.dataset.stage;
      state.viewMode = "single";
      el.modeSingleBtn.classList.add("is-active");
      el.modeCompareBtn.classList.remove("is-active");
      renderViewport();
    });
  });

  // View Mode Switch
  el.modeSingleBtn.addEventListener("click", () => {
    state.viewMode = "single";
    el.modeSingleBtn.classList.add("is-active");
    el.modeCompareBtn.classList.remove("is-active");
    renderViewport();
  });
  el.modeCompareBtn.addEventListener("click", () => {
    state.viewMode = "compare";
    el.modeCompareBtn.classList.add("is-active");
    el.modeSingleBtn.classList.remove("is-active");
    renderViewport();
  });

  // Compare Target Pills
  el.compareControls.querySelectorAll(".pill-btn").forEach((pill) => {
    pill.addEventListener("click", () => {
      el.compareControls.querySelectorAll(".pill-btn").forEach((p) => p.classList.remove("is-active"));
      pill.classList.add("is-active");
      state.compareTarget = pill.dataset.compareTarget;
      renderViewport();
    });
  });

  // Lightbox
  el.stageImage.addEventListener("click", openLightbox);
  el.lightboxCloseBtn.addEventListener("click", closeLightbox);
  el.lightboxBackdrop.addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !el.lightboxModal.classList.contains("hidden")) {
      closeLightbox();
    }
  });

  // Copy Chain Code
  el.copyChainBtn.addEventListener("click", async () => {
    const code = state.analysis?.stages?.m3?.chain_code_str;
    if (!code) return;
    try {
      await navigator.clipboard.writeText(code);
      showToast("Freeman Chain Code copied to clipboard");
    } catch {
      showToast("Clipboard copy blocked by browser", true);
    }
  });

  // Export
  el.exportCsvBtn.addEventListener("click", exportCSV);
  el.exportJsonBtn.addEventListener("click", exportJSON);
}

/* ---------- Boot ---------- */
document.addEventListener("DOMContentLoaded", () => {
  bindEvents();
  initCompareSlider();
  loadHealth();
  loadSamples();
});
