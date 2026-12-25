/* Leaf Shape Analysis System — Desktop CV Studio Controller */

const STAGE_META = {
  original: { label: "Original (Resized + 20px Pad)", member: 1 },
  gray: { label: "Grayscale", member: 1 },
  binary_raw: { label: "Raw Otsu + Gated Assist", member: 1 },
  binary_mask: { label: "Final Mask", member: 1 },
  segmented_leaf: { label: "Segmented Leaf", member: 1 },
  contour_image: { label: "Contours", member: 2 },
  hull_image: { label: "Convex Hull", member: 3 },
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
  zoomBtn: document.getElementById("zoomBtn"),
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
  metricsTableBody: document.getElementById("metricsTableBody"),
  chainLengthBadge: document.getElementById("chainLengthBadge"),
  copyChainBtn: document.getElementById("copyChainBtn"),
  chainPendingState: document.getElementById("chainPendingState"),
  chainPendingTag: document.getElementById("chainPendingTag"),
  chainPendingMsg: document.getElementById("chainPendingMsg"),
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

/* ---------- Toasts ---------- */
function showToast(message, isError = false) {
  const toast = document.createElement("div");
  toast.className = `toast${isError ? " is-error" : ""}`;
  toast.textContent = message;
  el.toastContainer.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transition = "opacity 160ms ease";
    setTimeout(() => toast.remove(), 180);
  }, 2600);
}

/* ---------- Health & Samples ---------- */
async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    updateStatusStrip(data.modules);
  } catch (err) {
    console.warn("Health check failed:", err);
  }
}

function updateStatusStrip(modules) {
  if (!modules) return;
  for (const key of ["m1", "m2", "m3", "m4"]) {
    const info = modules[key];
    const item = el.statusPills.querySelector(`[data-module="${key}"]`);
    if (!info || !item) continue;
    const isActive = info.status === "active";
    item.classList.toggle("is-active", isActive);
    item.classList.toggle("is-pending", !isActive);
    item.title = `${info.module || key.toUpperCase()} — ${isActive ? "Active" : "Pending"}`;
    item.innerHTML = `${key.toUpperCase()} <span class="status-glyph">${isActive ? "●" : "○"}</span>`;
  }

  // Update M2/M3 stage tab tag colors immediately from /api/health
  const m2Active = modules.m2?.status === "active";
  const m3Active = modules.m3?.status === "active";
  const m2Tab = el.stageTabs.querySelector('[data-stage="contour_image"]');
  const m3Tab = el.stageTabs.querySelector('[data-stage="hull_image"]');
  if (m2Tab) m2Tab.classList.toggle("is-ready", m2Active);
  if (m3Tab) m3Tab.classList.toggle("is-ready", m3Active);

  // Sync initial empty-state placeholders before any leaf is loaded
  if (!state.analysis) {
    for (const key of ["m2", "m3", "m4"]) {
      const isActive = modules[key]?.status === "active";
      el.metricsTableBody
        .querySelectorAll(`[data-stage-group="${key}"]`)
        .forEach((cell) => {
          cell.textContent = isActive ? "—" : "Pending";
          cell.classList.add("is-muted");
        });
    }

    if (m3Active) {
      el.chainLengthBadge.textContent = "—";
      el.chainPendingTag.textContent = "READY";
      el.chainPendingTag.classList.add("is-ready");
      el.chainPendingMsg.textContent = "Load a leaf to compute Freeman Chain Code.";
    } else {
      el.chainLengthBadge.textContent = "Pending";
      el.chainPendingTag.textContent = "M3 PENDING";
      el.chainPendingTag.classList.remove("is-ready");
      el.chainPendingMsg.innerHTML =
        "Awaiting <code>compute_chain_and_hull()</code> in <code>src/chain_and_hull.py</code>.";
    }
  }
}

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    if (!res.ok) throw new Error("Could not load samples");
    const data = await res.json();
    state.samples = data.samples || [];
    renderSampleButtons();
  } catch {
    el.sampleList.innerHTML = `<span class="muted-tag">No local samples found.</span>`;
  }
}

function renderSampleButtons() {
  if (!state.samples.length) {
    el.sampleList.innerHTML = `<span class="muted-tag">No local samples found.</span>`;
    return;
  }
  el.sampleList.innerHTML = "";
  for (const s of state.samples) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `sample-btn${state.activeSampleId === s.id ? " is-active" : ""}`;
    btn.dataset.sampleId = s.id;
    btn.innerHTML = `<span>${s.label}</span><span class="sample-arrow">→</span>`;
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
    showToast(`${data.filename} · ${data.elapsed_ms} ms`);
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
    showToast(`${data.filename} · ${data.elapsed_ms} ms`);
  } catch (err) {
    showToast(`Sample failed: ${err.message}`, true);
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
  updateStatusStrip(data.stages);

  // File Info
  el.latencyBadge.textContent = `${data.elapsed_ms} ms`;
  el.metaFilename.textContent = data.filename;
  el.metaFilename.title = data.filename;
  el.metaOrigSize.textContent = `${m1.original_resolution[0]} × ${m1.original_resolution[1]}`;
  el.metaProcSize.textContent = `${m1.processed_resolution[0]} × ${m1.processed_resolution[1]}`;
  el.metaPad.textContent = `${m1.pad} px`;

  // Tab readiness markers
  const m2Tab = el.stageTabs.querySelector('[data-stage="contour_image"]');
  const m3Tab = el.stageTabs.querySelector('[data-stage="hull_image"]');
  if (m2Tab) m2Tab.classList.toggle("is-ready", m2.status === "active");
  if (m3Tab) m3Tab.classList.toggle("is-ready", m3.status === "active");

  // Measurements Table
  setMetricCell("otsu_threshold", m1.otsu_threshold.toFixed(2), false);
  setMetricCell("coverage_percent", `${m1.coverage_percent.toFixed(2)}%`, false);
  setMetricCell("scale_factor", m1.scale_factor.toFixed(4), false);
  setMetricCell(
    "processed_resolution",
    `${m1.processed_resolution[0]} × ${m1.processed_resolution[1]}`,
    false
  );

  const m2Ok = m2.status === "active";
  const m3Ok = m3.status === "active";
  const m4Ok = m4.status === "active";

  setMetricCell("area", m2Ok ? m2.area.toLocaleString() : "Pending", !m2Ok);
  setMetricCell("perimeter", m2Ok ? m2.perimeter.toLocaleString() : "Pending", !m2Ok);
  setMetricCell("hull_area", m3Ok ? m3.hull_area.toLocaleString() : "Pending", !m3Ok);
  setMetricCell("solidity", m3Ok ? m3.solidity.toFixed(4) : "Pending", !m3Ok);
  setMetricCell("circularity", m4Ok ? m4.circularity.toFixed(4) : "Pending", !m4Ok);
  setMetricCell("aspect_ratio", m4Ok ? m4.aspect_ratio.toFixed(4) : "Pending", !m4Ok);
  setMetricCell("extent", m4Ok ? m4.extent.toFixed(4) : "Pending", !m4Ok);
  setMetricCell(
    "equivalent_diameter",
    m4Ok ? m4.equivalent_diameter.toFixed(2) : "Pending",
    !m4Ok
  );

  renderChainCodePanel(m3);
  renderViewport();
}

function setMetricCell(key, value, isMuted) {
  const cell = el.metricsTableBody.querySelector(`[data-metric="${key}"]`);
  if (!cell) return;
  cell.textContent = value;
  cell.classList.toggle("is-muted", Boolean(isMuted));
}

function renderViewport() {
  if (!state.analysis) {
    el.zoomBtn.disabled = true;
    return;
  }

  if (state.viewMode === "compare") {
    el.singleStageView.classList.add("hidden");
    el.pendingStageView.classList.add("hidden");
    el.compareControls.classList.remove("hidden");
    el.compareView.classList.remove("hidden");
    el.zoomBtn.disabled = false;

    el.compareBaseImg.src = state.analysis.images.original;
    el.compareOverlayImg.src =
      state.analysis.images[state.compareTarget] || state.analysis.images.binary_mask;
    el.compareRightLabel.textContent = STAGE_META[state.compareTarget]?.label || "Final Mask";
    setCompareSplit(state.splitPercent);
    return;
  }

  el.compareControls.classList.add("hidden");
  el.compareView.classList.add("hidden");

  const imgUri = state.analysis.images[state.activeStage];
  if (imgUri) {
    el.pendingStageView.classList.add("hidden");
    el.singleStageView.classList.remove("hidden");
    el.stageImage.src = imgUri;
    el.stageImage.alt = STAGE_META[state.activeStage]?.label || state.activeStage;
    el.zoomBtn.disabled = false;
  } else {
    el.singleStageView.classList.add("hidden");
    el.pendingStageView.classList.remove("hidden");
    el.zoomBtn.disabled = true;
    const memberNum = STAGE_META[state.activeStage]?.member || 2;
    const stageInfo = state.analysis.stages[`m${memberNum}`];
    el.pendingStageTitle.textContent = `Awaiting Member ${memberNum}`;
    el.pendingStageMsg.textContent =
      stageInfo?.message || `Activates automatically once Member ${memberNum} merges their module.`;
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
      <div class="freq-track"><div class="freq-fill" style="width:${pct.toFixed(1)}%"></div></div>
      <span class="freq-val">${val}</span>
    `;
    el.chainFreqChart.appendChild(row);
  }
}

/* ---------- Split Slider ---------- */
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
    setCompareSplit(((clientX - rect.left) / rect.width) * 100);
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

/* ---------- Lightbox ---------- */
function openLightbox() {
  if (!state.analysis) return;
  const stageKey = state.viewMode === "compare" ? state.compareTarget : state.activeStage;
  const imgUri = state.analysis.images[stageKey];
  if (!imgUri) return;

  const meta = STAGE_META[stageKey] || { label: stageKey };
  const [w, h] = state.analysis.stages.m1.processed_resolution;

  el.lightboxTitle.textContent = meta.label;
  el.lightboxMeta.textContent = `${state.analysis.filename} · ${w} × ${h} px`;
  el.lightboxImg.src = imgUri;
  el.lightboxDownloadBtn.href = imgUri;
  el.lightboxDownloadBtn.download = `${state.analysis.filename.replace(/\.[^.]+$/, "")}_${stageKey}.png`;
  el.lightboxModal.classList.remove("hidden");
}

function closeLightbox() {
  el.lightboxModal.classList.add("hidden");
}

/* ---------- Exports ---------- */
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
  showToast("Exported JSON");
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
  showToast("Exported CSV");
}

/* ---------- Event Wiring ---------- */
function bindEvents() {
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

  el.quickSampleBtn.addEventListener("click", () => {
    if (state.samples.length > 0) {
      runSampleAnalysis(state.samples[0].id);
    } else {
      showToast("No sample leaves available.", true);
    }
  });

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

  el.compareControls.querySelectorAll("[data-compare-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      el.compareControls
        .querySelectorAll("[data-compare-target]")
        .forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      state.compareTarget = btn.dataset.compareTarget;
      renderViewport();
    });
  });

  el.stageImage.addEventListener("click", openLightbox);
  el.zoomBtn.addEventListener("click", openLightbox);
  el.lightboxCloseBtn.addEventListener("click", closeLightbox);
  el.lightboxBackdrop.addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !el.lightboxModal.classList.contains("hidden")) {
      closeLightbox();
    }
  });

  el.copyChainBtn.addEventListener("click", async () => {
    const code = state.analysis?.stages?.m3?.chain_code_str;
    if (!code) return;
    try {
      await navigator.clipboard.writeText(code);
      showToast("Chain Code copied");
    } catch {
      showToast("Clipboard copy blocked", true);
    }
  });

  el.exportCsvBtn.addEventListener("click", exportCSV);
  el.exportJsonBtn.addEventListener("click", exportJSON);
}

/* ---------- Boot ---------- */
document.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  initCompareSlider();

  const params = new URLSearchParams(window.location.search);
  const reqStage = params.get("stage");
  const reqMode = params.get("mode");
  const reqTarget = params.get("target");
  const reqSample = params.get("sample");

  if (reqStage && STAGE_META[reqStage]) {
    state.activeStage = reqStage;
    el.stageTabs.querySelectorAll(".stage-tab").forEach((t) => {
      t.classList.toggle("is-active", t.dataset.stage === reqStage);
    });
  }
  if (reqTarget && STAGE_META[reqTarget]) {
    state.compareTarget = reqTarget;
    el.compareControls.querySelectorAll("[data-compare-target]").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.compareTarget === reqTarget);
    });
  }
  if (reqMode === "compare") {
    state.viewMode = "compare";
    el.modeSingleBtn.classList.remove("is-active");
    el.modeCompareBtn.classList.add("is-active");
  }

  await Promise.all([loadHealth(), loadSamples()]);

  if (reqSample && state.samples.some((s) => s.id === reqSample)) {
    await runSampleAnalysis(reqSample);
  }
});
