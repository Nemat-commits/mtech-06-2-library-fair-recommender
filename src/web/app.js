/* Project 06.2 — Offline-ready editorial dashboard client (Chart.js self-hosted). */

const state = {
  subjects: [],
  patrons: [],
  catOffset: 0,
  catLimit: 20,
  charts: {},
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtPct(v, digits = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return `${(Number(v) * 100).toFixed(digits)}%`;
}

function fmtNum(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

function showBanner(msg, kind = "ok") {
  const el = $("#globalBanner");
  el.className = `banner ${kind}`;
  el.textContent = msg;
  if (kind === "ok") {
    setTimeout(() => el.classList.add("hidden"), 5000);
  }
}

async function apiFetch(url, options = {}) {
  const opts = {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  };
  const resp = await fetch(url, opts);
  const text = await resp.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { message: text };
  }
  return { ok: resp.ok, status: resp.status, data };
}

function setupTabs() {
  $$(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      $$(".tab").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    });
  });
}

async function loadHealth() {
  const res = await apiFetch("/api/v1/health");
  const dbPill = $("#pillDb");
  const modelPill = $("#pillModel");
  if (!res.ok) {
    dbPill.textContent = "DB: offline";
    dbPill.className = "pill err";
    return;
  }
  dbPill.textContent = "DB: connected";
  dbPill.className = "pill ok";
  $("#kpiBooks").textContent = res.data.books_count.toLocaleString();
  $("#kpiColdSub").textContent = `${res.data.cold_start_count} cold-start arrivals`;
  $("#kpiLoans").textContent = res.data.loans_count.toLocaleString();

  if (res.data.model_version) {
    modelPill.textContent = `Model: ${res.data.model_version}`;
    modelPill.className = "pill ok";
  } else {
    modelPill.textContent = "Model: untrained";
    modelPill.className = "pill err";
  }
}

async function loadSubjects() {
  const res = await apiFetch("/api/v1/subjects");
  if (!res.ok) return;
  state.subjects = res.data.subjects || [];

  const bkSel = $("#bkSubject");
  const fltSel = $("#catSubjectFilter");
  bkSel.innerHTML = "";
  fltSel.innerHTML = `<option value="">All subjects</option>`;
  state.subjects.forEach((s) => {
    const opt1 = new Option(`${s.code} — ${s.name} (${s.department_tier})`, s.code);
    const opt2 = new Option(`${s.code} (${s.book_count})`, s.code);
    bkSel.add(opt1);
    fltSel.add(opt2);
  });

  renderLoanSkewChart(state.subjects);
}

function renderLoanSkewChart(subjects) {
  const canvas = $("#loanSkewChart");
  if (!canvas || typeof Chart === "undefined") return;
  if (state.charts.loanSkew) state.charts.loanSkew.destroy();
  const colors = subjects.map((s) =>
    s.department_tier === "large" ? "#1d5c4b" : s.department_tier === "medium" ? "#4f7fa3" : "#c47d18"
  );
  state.charts.loanSkew = new Chart(canvas, {
    type: "bar",
    data: {
      labels: subjects.map((s) => s.code),
      datasets: [
        {
          label: "Loan Event Share (%)",
          data: subjects.map((s) => Number((s.loan_share * 100).toFixed(2))),
          backgroundColor: colors,
          borderRadius: 4,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: (items) => {
              const s = subjects[items[0].dataIndex];
              return `${s.code} — ${s.name} (${s.department_tier})`;
            },
            label: (item) => `${item.raw}% of total loan events`,
          },
        },
      },
      scales: {
        y: { beginAtZero: true, title: { display: true, text: "Share of Loans (%)" } },
      },
    },
  });
}

async function loadLatestModel() {
  const res = await apiFetch("/api/v1/models/latest");
  if (!res.ok) {
    $("#latestModelBox").textContent = "No trained wALS model found yet. Click Train above.";
    return;
  }
  const m = res.data.metrics || {};
  $("#kpiRecall").textContent = fmtNum(m.test_recall_at_10, 4);
  $("#kpiPopSub").textContent = `Popularity baseline: ${fmtNum(m.popularity_recall_at_10, 4)}`;
  $("#kpiColdCos").textContent = fmtNum(m.cold_start_val_cosine_sim, 4);
  $("#kpiColdRmse").textContent = `RMSE: ${fmtNum(m.cold_start_val_rmse, 4)}`;
  $("#latestModelBox").innerHTML =
    `<strong>${esc(res.data.model_version)}</strong> · train_loans=${esc(m.train_loans)} · warm=${esc(m.warm_books)} · cold=${esc(m.cold_books_projected)}<br>` +
    `test Recall@10=${fmtNum(m.test_recall_at_10)} (pop=${fmtNum(m.popularity_recall_at_10)}) · test NDCG@10=${fmtNum(m.test_ndcg_at_10)} · α=${esc(m.cold_start_ridge_alpha)} · ${esc(m.duration_s)}s`;
}

async function loadPatrons() {
  const res = await apiFetch("/api/v1/sample-patrons");
  if (!res.ok) return;
  state.patrons = res.data.patrons || [];
  const sel = $("#recPatron");
  sel.innerHTML = "";
  state.patrons.forEach((p) => sel.add(new Option(p.label, p.user_hash)));
}

async function loadBooks(offset = 0) {
  state.catOffset = offset;
  const params = new URLSearchParams({
    limit: String(state.catLimit),
    offset: String(offset),
  });
  const subj = $("#catSubjectFilter").value;
  const q = $("#catSearch").value.trim();
  const cold = $("#catColdOnly").checked;
  if (subj) params.set("subject_code", subj);
  if (q) params.set("q", q);
  if (cold) params.set("cold_start_only", "true");

  const res = await apiFetch(`/api/v1/books?${params}`);
  if (!res.ok) return;
  const tbody = $("#booksTable tbody");
  const items = res.data.items || [];
  if (!items.length) {
    tbody.innerHTML = `<tr><td colspan="5" class="empty">No matching books.</td></tr>`;
  } else {
    tbody.innerHTML = items
      .map(
        (b) => `<tr>
          <td><code>${esc(b.book_id)}</code></td>
          <td>${esc(b.title)}<br><small class="muted">${esc(b.keywords)}</small></td>
          <td>${esc(b.subject_code)}</td>
          <td>${b.is_cold_start ? '<span class="badge badge-new">COLD START</span>' : '<span class="badge badge-ok">WARM</span>'}</td>
          <td>${b.has_factor_vector ? "Yes" : "Pending"}</td>
        </tr>`
      )
      .join("");
  }

  const total = res.data.total || 0;
  const page = Math.floor(offset / state.catLimit) + 1;
  const pages = Math.max(1, Math.ceil(total / state.catLimit));
  $("#catPager").innerHTML = `
    <span>Showing ${items.length ? offset + 1 : 0}–${offset + items.length} of ${total} books (Page ${page}/${pages})</span>
    <span class="form-actions">
      <button class="btn btn-secondary" id="pgPrev" ${offset <= 0 ? "disabled" : ""}>Prev</button>
      <button class="btn btn-secondary" id="pgNext" ${offset + state.catLimit >= total ? "disabled" : ""}>Next</button>
    </span>`;
  $("#pgPrev")?.addEventListener("click", () => loadBooks(Math.max(0, offset - state.catLimit)));
  $("#pgNext")?.addEventListener("click", () => loadBooks(offset + state.catLimit));
}

async function runRecommendations(overrideShare = null) {
  const errBox = $("#recErrorBox");
  const metaBar = $("#recMeta");
  errBox.classList.add("hidden");
  metaBar.classList.add("hidden");

  const share = overrideShare !== null ? overrideShare : Number($("#recShare").value);
  const customToken = $("#recCustomToken").value.trim();
  const payload = {
    top_k: Number($("#recTopK").value),
    mode: $("#recMode").value,
    min_subject_share: share,
    exclude_seen: true,
    compare_unconstrained: true,
  };
  if (customToken) {
    payload.patron_token = customToken;
  } else {
    payload.user_hash = $("#recPatron").value;
  }

  $("#btnRec").disabled = true;
  const res = await apiFetch("/api/v1/recommendations", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  $("#btnRec").disabled = false;

  if (!res.ok) {
    errBox.classList.remove("hidden");
    errBox.innerHTML =
      `<strong>HTTP ${res.status} — ${esc(res.data?.error_code || "ERROR")}</strong>: ${esc(res.data?.message || "Request rejected.")}` +
      `<pre>${esc(JSON.stringify(res.data, null, 2))}</pre>`;
    return;
  }

  const d = res.data;
  metaBar.classList.remove("hidden");
  metaBar.innerHTML =
    `<span>run_id: <strong>${esc(d.run_id)}</strong></span>` +
    `<span>user_state: <strong>${esc(d.user_state)}</strong></span>` +
    `<span>mode: <strong>${esc(d.mode)}</strong></span>` +
    `<span>solver: <strong>${esc(d.solver_status)}</strong> (${esc(d.solver_ms)} ms)</span>` +
    `<span>constraint_met: <strong>${esc(d.constraint_met)}</strong></span>`;

  $("#fairTable tbody").innerHTML = d.items
    .map((it) => {
      const shift =
        it.rank_delta > 0
          ? `<span class="badge-up">+${it.rank_delta}</span>`
          : it.rank_delta < 0
            ? `<span class="badge-down">${it.rank_delta}</span>`
            : "0";
      return `<tr>
        <td>${it.rank}</td>
        <td><strong>${esc(it.title)}</strong><br><small class="muted">${esc(it.book_id)}</small></td>
        <td>${esc(it.subject_code)}</td>
        <td>${fmtNum(it.raw_score, 4)}</td>
        <td>${shift}</td>
        <td>${it.is_cold_start ? '<span class="badge badge-new">NEW</span>' : ""}</td>
      </tr>`;
    })
    .join("");

  if (d.unconstrained_items) {
    $("#uncTable tbody").innerHTML = d.unconstrained_items
      .map(
        (it) => `<tr>
          <td>${it.rank}</td>
          <td>${esc(it.title)}<br><small class="muted">${esc(it.book_id)}</small></td>
          <td>${esc(it.subject_code)}</td>
          <td>${fmtNum(it.raw_score, 4)}</td>
          <td>${it.is_cold_start ? '<span class="badge badge-new">NEW</span>' : ""}</td>
        </tr>`
      )
      .join("");
  }

  $("#exposureTable tbody").innerHTML = (d.subject_exposure_summary || [])
    .map(
      (s) => `<tr>
        <td><strong>${esc(s.subject_code)}</strong> — ${esc(s.subject_name)}</td>
        <td>${s.slate_impressions}</td>
        <td>${fmtPct(s.slate_share, 1)}</td>
        <td>${fmtPct(s.tracked_share, 2)}</td>
        <td>${fmtPct(s.min_required_share, 1)}</td>
        <td>${s.constraint_met ? '<span class="badge badge-ok">MET</span>' : '<span class="badge badge-fail">BELOW</span>'}</td>
      </tr>`
    )
    .join("");

  const expRes = await apiFetch(`/api/v1/exposure?run_id=${encodeURIComponent(d.run_id)}`);
  if (expRes.ok) {
    $("#exposureGiniTag").textContent = `Gini: ${fmtNum(expRes.data.gini_exposure, 4)}`;
  }
}

async function loadTradeoff() {
  const res = await apiFetch("/api/v1/evaluation/tradeoff/latest");
  if (!res.ok) return;
  renderTradeoff(res.data);
}

function renderTradeoff(data) {
  const pts = data.points || [];
  const pop = data.popularity_baseline || {};
  $("#tradeoffTable tbody").innerHTML = pts
    .map(
      (p) => `<tr>
        <td><code>${esc(p.constraint_label)}</code></td>
        <td>${fmtPct(p.min_subject_share, 1)}</td>
        <td>${fmtNum(p.recall_at_10, 4)}</td>
        <td>${fmtNum(p.ndcg_at_10, 4)}</td>
        <td>${fmtNum(p.popularity_recall_at_10, 4)}</td>
        <td>${fmtPct(p.subject_coverage, 1)}</td>
        <td>${fmtPct(p.item_coverage, 1)}</td>
        <td>${fmtNum(p.gini_exposure, 4)}</td>
        <td>${fmtPct(p.min_observed_share, 2)}</td>
        <td>${p.avg_solver_ms !== null && p.avg_solver_ms !== undefined ? Number(p.avg_solver_ms).toFixed(1) : "—"}</td>
        <td>${p.feasible ? '<span class="badge badge-ok">YES</span>' : '<span class="badge badge-fail">NO</span>'}</td>
      </tr>`
    )
    .join("");

  const feasible = pts.filter((p) => p.feasible);
  if (typeof Chart === "undefined" || !feasible.length) return;

  if (state.charts.tradeoff) state.charts.tradeoff.destroy();
  state.charts.tradeoff = new Chart($("#tradeoffChart"), {
    type: "line",
    data: {
      labels: feasible.map((p) => `${(p.min_subject_share * 100).toFixed(1)}%`),
      datasets: [
        {
          label: "Recall@10",
          data: feasible.map((p) => p.recall_at_10),
          borderColor: "#1d5c4b",
          backgroundColor: "#1d5c4b",
          tension: 0.2,
          yAxisID: "y",
        },
        {
          label: "NDCG@10",
          data: feasible.map((p) => p.ndcg_at_10),
          borderColor: "#2f6690",
          backgroundColor: "#2f6690",
          borderDash: [5, 4],
          tension: 0.2,
          yAxisID: "y",
        },
        {
          label: "Popularity Recall@10",
          data: feasible.map(() => pop.recall_at_10 ?? null),
          borderColor: "#9b2c2c",
          borderDash: [3, 3],
          pointRadius: 0,
          yAxisID: "y",
        },
        {
          label: "Gini (lower = fairer)",
          data: feasible.map((p) => p.gini_exposure),
          borderColor: "#c47d18",
          backgroundColor: "#c47d18",
          tension: 0.2,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { position: "left", title: { display: true, text: "Accuracy" } },
        y1: { position: "right", min: 0, grid: { drawOnChartArea: false }, title: { display: true, text: "Gini" } },
      },
    },
  });

  if (state.charts.floor) state.charts.floor.destroy();
  state.charts.floor = new Chart($("#floorGuaranteeChart"), {
    type: "line",
    data: {
      labels: feasible.map((p) => `${(p.min_subject_share * 100).toFixed(1)}%`),
      datasets: [
        {
          label: "Observed Min Subject Share (%)",
          data: feasible.map((p) => Number((p.min_observed_share * 100).toFixed(2))),
          borderColor: "#1d5c4b",
          backgroundColor: "rgba(29,92,75,0.12)",
          fill: true,
          tension: 0.15,
        },
        {
          label: "Requested Floor (%)",
          data: feasible.map((p) => Number((p.min_subject_share * 100).toFixed(2))),
          borderColor: "#486581",
          borderDash: [5, 4],
          pointRadius: 2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { beginAtZero: true, title: { display: true, text: "Exposure Share (%)" } },
      },
    },
  });
}

function bindEvents() {
  $("#recShare").addEventListener("input", (e) => {
    $("#recShareLabel").textContent = `${(Number(e.target.value) * 100).toFixed(1)}%`;
  });

  $("#trainForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("#btnTrain").disabled = true;
    $("#trainStatus").textContent = "Training wALS and fitting cold-start Ridge projector...";
    const res = await apiFetch("/api/v1/train", {
      method: "POST",
      body: JSON.stringify({
        factors: Number($("#trFactors").value),
        alpha: Number($("#trAlpha").value),
        regularization: Number($("#trReg").value),
        iterations: Number($("#trIter").value),
        confidence_mode: $("#trMode").value,
        seed: Number($("#trSeed").value),
      }),
    });
    $("#btnTrain").disabled = false;
    if (!res.ok) {
      $("#trainStatus").textContent = `Error: ${res.data?.message || res.status}`;
      showBanner(`Training failed: ${res.data?.message || res.status}`, "err");
      return;
    }
    $("#trainStatus").textContent = `Done in ${res.data.duration_s}s`;
    showBanner(`Trained ${res.data.model_version} (test Recall@10 = ${fmtNum(res.data.test_recall_at_10)})`);
    await Promise.all([loadHealth(), loadLatestModel(), loadBooks(0)]);
  });

  $("#recForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runRecommendations();
  });

  $("#btnTriggerFail").addEventListener("click", () => {
    $("#recShare").value = "0.15";
    $("#recShareLabel").textContent = "15.0%";
    runRecommendations(0.15);
  });

  $("#bookForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const res = await apiFetch("/api/v1/books", {
      method: "POST",
      body: JSON.stringify({
        title: $("#bkTitle").value.trim(),
        author_anon: $("#bkAuthor").value.trim(),
        subject_code: $("#bkSubject").value,
        keywords: $("#bkKeywords").value.trim(),
        description: $("#bkDesc").value.trim(),
      }),
    });
    const box = $("#coldResultBox");
    box.classList.remove("hidden");
    if (!res.ok) {
      box.className = "error-box";
      box.textContent = `HTTP ${res.status}: ${res.data?.message || "Failed to add book."}`;
      return;
    }
    box.className = "result-box";
    const nn = (res.data.nearest_warm_books || [])
      .map((b) => `<li><code>${esc(b.book_id)}</code> ${esc(b.title)} (${esc(b.subject_code)}, cos=${b.cosine_sim})</li>`)
      .join("");
    box.innerHTML =
      `<strong>Added &amp; Projected:</strong> <code>${esc(res.data.book_id)}</code> — dim=${esc(res.data.projected_factor_dim)} (<code>${esc(res.data.cold_start_model_version || "untrained")}</code>)` +
      (nn ? `<br><strong>Nearest warm neighbours:</strong><ul>${nn}</ul>` : "");
    $("#bkTitle").value = "";
    $("#bkKeywords").value = "";
    $("#bkDesc").value = "";
    await Promise.all([loadHealth(), loadBooks(0)]);
  });

  $("#btnReproject").addEventListener("click", async () => {
    const res = await apiFetch("/api/v1/books/project-cold-start", { method: "POST" });
    if (res.ok) {
      showBanner(`Projected ${res.data.projected_count} pending cold-start books.`);
      await loadBooks(state.catOffset);
    } else {
      showBanner(`Projection failed: ${res.data?.message || res.status}`, "err");
    }
  });

  $("#btnSearchBooks").addEventListener("click", () => loadBooks(0));
  $("#catSubjectFilter").addEventListener("change", () => loadBooks(0));
  $("#catColdOnly").addEventListener("change", () => loadBooks(0));

  $("#btnRunSweep").addEventListener("click", async () => {
    $("#btnRunSweep").disabled = true;
    $("#sweepStatus").textContent = "Running HiGHS MILP trade-off sweep...";
    const res = await apiFetch("/api/v1/evaluation/tradeoff", {
      method: "POST",
      body: JSON.stringify({
        eval_users: Number($("#swUsers").value),
        top_k: Number($("#swTopK").value),
      }),
    });
    $("#btnRunSweep").disabled = false;
    if (!res.ok) {
      $("#sweepStatus").textContent = `Error: ${res.data?.message || res.status}`;
      return;
    }
    $("#sweepStatus").textContent = `Completed (${res.data.eval_users_count} test users).`;
    renderTradeoff(res.data);
  });
}

async function init() {
  setupTabs();
  bindEvents();
  await Promise.all([loadHealth(), loadSubjects(), loadLatestModel(), loadPatrons(), loadBooks(0), loadTradeoff()]);
}

init();
