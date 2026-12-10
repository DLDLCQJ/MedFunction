const sessionId = crypto.randomUUID();
let latestReportMarkdown = "";

const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const el = (id) => document.getElementById(id);

async function loadHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const denTag = data.model?.denoiser?.demo_mode ? "Signal-Prior Denoiser" : "V176 Neural Denoiser";
    const nTrained = (data.model?.predictor?.trained_domains || []).length;
    el("statusBadge").textContent = `${denTag} | ${nTrained}/4 Cohort-Trained | ${data.model?.device?.toUpperCase()} | RAG: ${data.rag_backend} (${data.rag_chunks} chunks)`;
  } catch {
    el("statusBadge").textContent = "API Offline";
  }
}

function setLoading(isLoading) {
  el("loadingBanner").classList.toggle("hidden", !isLoading);
  el("analyzeBtn").disabled = isLoading;
  if (isLoading) {
    latestReportMarkdown = "";
    el("resultsArea").classList.add("hidden");
    el("chatWindow").replaceChildren();
  }
  document.querySelectorAll(".sample-btn").forEach((b) => (b.disabled = isLoading));
}

function showError(msg) {
  const banner = el("errorBanner");
  if (!msg) {
    banner.classList.add("hidden");
    banner.textContent = "";
    return;
  }
  banner.textContent = msg;
  banner.classList.remove("hidden");
}

function appendChatMessage(role, text, citations = []) {
  const win = el("chatWindow");
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;

  if (citations.length > 0) {
    const cite = document.createElement("div");
    cite.className = "msg-cite";
    cite.textContent = "Sources: " + citations.map((c) => `${c.source} — ${c.title}`).join(" | ");
    div.appendChild(cite);
  }

  win.appendChild(div);
  win.scrollTop = win.scrollHeight;
}

function tierClass(tier) {
  if (tier === "Elevated Risk") return "elevated";
  if (tier === "Borderline / Monitor") return "borderline";
  if (tier === "Demonstration only") return "demo";
  return "low";
}

function renderResults(data) {
  el("resultsArea").classList.remove("hidden");

  // Calibration / Mode Banner
  const demo = el("demoBanner");
  const notes = [];
  if (data.model_info?.denoiser?.demo_mode) {
    notes.push(`Denoiser: ${data.model_info.denoiser.note}`);
  }
  if ((data.prediction?.composite?.provisional_count || 0) > 0) {
    notes.push(
      `${data.prediction.composite.provisional_count} of 4 functional domain head(s) use provisional biomarker priors (illustrative scores only; not risk probabilities).`
    );
  }
  if (notes.length > 0) {
    demo.textContent = notes.join(" | ");
    demo.classList.remove("hidden");
  } else {
    demo.classList.add("hidden");
  }

  // Composite & 4-Domain Cards
  const comp = data.prediction?.composite || {};
  el("compositePattern").textContent = `${comp.pattern_summary || "—"} (${Number(comp.mean_score || 0).toFixed(3)} descriptive mean score)`;

  const grid = el("domainGrid");
  grid.innerHTML = "";
  const domainOrder = ["language", "cognition", "memory", "communication"];
  domainOrder.forEach((key) => {
    const d = data.prediction?.domains?.[key];
    if (!d) return;
    const tCls = tierClass(d.risk_tier);
    const pct = Math.round(d.score * 100);
    const isTrained = d.calibration_status === "cohort_trained";
    const card = document.createElement("div");
    card.className = `domain-card risk-${tCls}`;
    card.innerHTML = `
      <div class="domain-top">
        <span class="domain-name">${escapeHtml(d.domain_name)}</span>
        <span class="cal-tag ${isTrained ? "trained" : ""}">${isTrained ? "Cohort-Trained" : "Biomarker Prior"}</span>
      </div>
      <div class="domain-prob">${d.score.toFixed(3)} <span class="muted">${isTrained ? "Research probability" : "Illustrative score"}</span></div>
      <div class="prob-track"><div class="prob-fill ${tCls}" style="width:${pct}%"></div></div>
      <div class="domain-tier ${tCls}">${escapeHtml(d.risk_tier)} &middot; Confidence: ${escapeHtml(d.confidence_tier)}</div>
      <div class="muted">${escapeHtml(d.clinical_scale)}</div>
    `;
    grid.appendChild(card);
  });

  // QC & Denoising Telemetry Chips
  const qc = data.qc || {};
  const denSum = data.denoising?.summary || {};
  const denTel = data.denoising?.telemetry || {};
  const qcChips = el("qcChips");
  qcChips.innerHTML = "";
  const items = [
    `File: ${data.filename}`,
    `Format: ${qc.input_type}`,
    `Tones: ${(qc.tones_present || []).join("/")}`,
    `Epochs: ${qc.mean_retained_epochs} -> ${qc.mean_target_epochs} eq.`,
    `Rejection: ${qc.mean_rejection_rate_pct}%`,
    `SNR: ${denSum.mean_pre_snr_db} -> ${denSum.mean_denoised_snr_db} dB (${denSum.mean_snr_gain_db >= 0 ? "+" : ""}${denSum.mean_snr_gain_db} dB)`,
    `Harmonic SNR: ${denSum.mean_denoised_harmonic_snr_db} dB`,
    `Spread / noise scale: ${denTel.mean_posterior_std}`,
  ];
  items.forEach((txt) => {
    const span = document.createElement("span");
    span.className = "chip";
    span.textContent = txt;
    qcChips.appendChild(span);
  });
  (qc.qc_warnings || []).forEach((w) => {
    const span = document.createElement("span");
    span.className = "chip warn";
    span.textContent = `QC: ${w}`;
    qcChips.appendChild(span);
  });

  // Diagnostic Figures
  el("denoisingBadge").textContent = `${denTel.denoiser_mode} | ${denTel.inference_sec}s | Sibling Context: ${denTel.sibling_conditioning_active ? "Active" : "Off"}`;
  const figs = data.figures || {};
  if (figs.waveform_denoising) el("figWaveform").src = `data:image/png;base64,${figs.waveform_denoising}`;
  if (figs.spectral_harmonic) el("figSpectral").src = `data:image/png;base64,${figs.spectral_harmonic}`;
  if (figs.domain_profile) el("figDomain").src = `data:image/png;base64,${figs.domain_profile}`;
  if (figs.spectrogram_pitch) el("figSpectrogram").src = `data:image/png;base64,${figs.spectrogram_pitch}`;

  // Auditory Pathways & Biomarker Bars
  const tb = data.pathways?.tone_balance || {};
  el("toneBalanceText").textContent = `${tb.dominant_register || "—"} (G2: ${tb.g2_98hz_hsnr_db ?? "—"} dB | G3: ${tb.g3_196hz_hsnr_db ?? "—"} dB | G4: ${tb.g4_392hz_hsnr_db ?? "—"} dB)`;

  const pChips = el("pathwayChips");
  pChips.innerHTML = "";
  Object.entries(data.pathways?.pathway_summary || {}).forEach(([pname, pdata]) => {
    const span = document.createElement("span");
    const cls = pdata.status === "Higher score contribution" ? "risk" : pdata.status === "Lower score contribution" ? "good" : "";
    span.className = `chip ${cls}`;
    span.textContent = `${pname}: ${Number(pdata.mean_importance).toFixed(3)} (${pdata.status})`;
    pChips.appendChild(span);
  });

  const bars = el("biomarkerBars");
  bars.innerHTML = "";
  const biomarkers = data.pathways?.top_biomarkers || [];
  const maxImp = biomarkers.length ? Math.max(...biomarkers.map((b) => b.mean_importance), 1e-6) : 1;
  biomarkers.forEach((b) => {
    const row = document.createElement("div");
    row.className = "atlas-row";
    const pct = Math.round((b.mean_importance / maxImp) * 100);
    const isRisk = b.signed_impact > 0.015;
    row.innerHTML = `
      <div><strong>${escapeHtml(b.name)}</strong><div class="muted">${escapeHtml(b.pathway)} &middot; val=${b.value ?? "—"}, z=${b.z_score >= 0 ? "+" : ""}${b.z_score}</div></div>
      <div class="atlas-bar-bg"><div class="atlas-bar-fg ${isRisk ? "risk" : ""}" style="width:${pct}%"></div></div>
      <div style="text-align:right">${b.signed_impact >= 0 ? "+" : ""}${b.signed_impact.toFixed(3)} (${escapeHtml(b.direction)})</div>
    `;
    bars.appendChild(row);
  });

  // Report
  latestReportMarkdown = data.report?.markdown || "";
  el("reportBox").textContent = latestReportMarkdown;
  const cites = (data.report?.citations || []).map((c) => `${c.source}: ${c.title}`).join(" | ");
  el("reportCitations").textContent = `Report mode: ${data.report?.generation_mode} | Evidence: ${cites}`;

  appendChatMessage(
    "bot",
    `MedFunction report ready for ${data.filename}: ${comp.pattern_summary}. Scores are for research demonstration; they do not establish developmental risk. Ask me about the 4 functional domains, FFR features, or validation requirements.`
  );
}

el("uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  showError("");
  const formData = new FormData(e.target);
  formData.append("session_id", sessionId);

  setLoading(true);
  try {
    const res = await fetch("/api/predict", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "FFR prediction failed.");
    renderResults(data);
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
});

document.querySelectorAll(".sample-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    showError("");
    setLoading(true);
    try {
      const profile = btn.getAttribute("data-profile");
      const res = await fetch(`/api/predict/sample/${profile}?session_id=${encodeURIComponent(sessionId)}`, {
        method: "POST",
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Sample FFR analysis failed.");
      renderResults(data);
    } catch (err) {
      showError(err.message);
    } finally {
      setLoading(false);
    }
  });
});

async function sendQuestion(question) {
  if (!question.trim()) return;
  appendChatMessage("user", question);
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: sessionId }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Invalid chat request.");
    appendChatMessage("bot", data.answer || "No response received.", data.citations || []);
  } catch (err) {
    appendChatMessage("bot", `Chat error: ${err.message}`);
  }
}

el("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = el("chatInput");
  const q = input.value.trim();
  input.value = "";
  await sendQuestion(q);
});

document.querySelectorAll(".pill").forEach((pill) => {
  pill.addEventListener("click", () => sendQuestion(pill.textContent));
});

el("resetChatBtn").addEventListener("click", async () => {
  el("chatWindow").innerHTML = "";
  await fetch("/api/chat/reset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
});

el("copyReportBtn").addEventListener("click", async () => {
  if (!latestReportMarkdown) return;
  await navigator.clipboard.writeText(latestReportMarkdown);
  el("copyReportBtn").textContent = "Copied!";
  setTimeout(() => (el("copyReportBtn").textContent = "Copy Markdown"), 1500);
});

el("downloadReportBtn").addEventListener("click", () => {
  if (!latestReportMarkdown) return;
  const blob = new Blob([latestReportMarkdown], { type: "text/markdown" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `ffr_medfunction_report_${sessionId}.md`;
  a.click();
  URL.revokeObjectURL(a.href);
});

loadHealth();
