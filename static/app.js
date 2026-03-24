/**
 * NBA Lab — analytics tabs + assistant chat (powered by Manish Kanuri)
 */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function seasonPayload() {
  return {
    season: $("#global-season").value,
    refresh: $("#opt-refresh").checked,
    quick_train: $("#opt-quick").checked,
  };
}

function showAlert(msg) {
  const el = $("#global-alert");
  el.textContent = msg;
  el.classList.add("is-visible");
}

function hideAlert() {
  const el = $("#global-alert");
  el.classList.remove("is-visible");
  el.textContent = "";
}

function setStatus(tab, text, variant) {
  const el = $(`#status-${tab}`);
  if (!el) return;
  el.textContent = text;
  el.classList.remove("is-loading", "is-ok", "is-err");
  if (variant) el.classList.add(variant);
}

async function postJson(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data.detail ?? res.statusText;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function inlineBold(text) {
  const parts = text.split(/\*\*/);
  let html = "";
  parts.forEach((p, i) => {
    html += i % 2 === 1 ? `<strong>${escapeHtml(p)}</strong>` : escapeHtml(p);
  });
  return html;
}

function formatReplyMarkdown(text) {
  const blocks = text.split(/\n\n+/);
  return blocks
    .map((block) => {
      const lines = block.split("\n");
      return lines
        .map((line) => {
          if (line.startsWith("### ")) {
            return `<h3 class="chat-h3">${escapeHtml(line.slice(4))}</h3>`;
          }
          if (line.trim() === "") return "";
          return `<p>${inlineBold(line)}</p>`;
        })
        .join("");
    })
    .join("");
}

function appendChatMessage(role, htmlOrText, isHtml = false) {
  const thread = $("#chat-thread");
  const wrap = document.createElement("div");
  wrap.className = `chat-msg ${role}`;
  const inner = document.createElement("div");
  inner.className = "chat-msg-inner";
  if (isHtml) {
    inner.innerHTML = htmlOrText;
  } else {
    inner.textContent = htmlOrText;
  }
  wrap.appendChild(inner);
  thread.appendChild(wrap);
  thread.scrollTop = thread.scrollHeight;
}

async function sendChat(text) {
  const t = text.trim();
  if (!t) return;
  appendChatMessage("user", t, false);
  $("#chat-input").value = "";
  const sendBtn = $("#chat-send");
  sendBtn.disabled = true;
  try {
    const body = {
      message: t,
      season: $("#global-season").value,
      refresh: $("#opt-refresh").checked,
      quick_train: $("#opt-quick").checked,
      top_n: 8,
    };
    const data = await postJson("/api/chat", body);
    const html = formatReplyMarkdown(data.reply || "");
    appendChatMessage("bot", html, true);
  } catch (e) {
    appendChatMessage("bot", e.message || "Request failed.", false);
  } finally {
    sendBtn.disabled = false;
    $("#chat-input").focus();
  }
}

function renderMetrics(container, metrics) {
  if (!metrics || typeof metrics !== "object") {
    container.innerHTML = "";
    return;
  }
  const items = Object.entries(metrics).map(
    ([k, v]) =>
      `<li><strong>${escapeHtml(k.replace(/_/g, " "))}</strong> — ${escapeHtml(String(v))}</li>`
  );
  container.innerHTML = items.length ? `<ul class="metrics">${items.join("")}</ul>` : "";
}

function renderTable(container, rows, columns) {
  if (!rows?.length) {
    container.innerHTML = '<p class="empty-hint">No rows to show.</p>';
    return;
  }
  const heads = columns.map((c) => `<th scope="col">${escapeHtml(c.label)}</th>`).join("");
  const body = rows
    .map((row) => {
      const cells = columns.map((c) => {
        let v = row[c.key];
        if (v == null) v = "—";
        if (typeof v === "number" && c.format === "pct") {
          v = (v * 100).toFixed(2) + "%";
        } else if (typeof v === "number" && c.format === "float") {
          v = v.toFixed(4);
        } else if (typeof v === "number" && c.format === "fixed1") {
          v = v.toFixed(1);
        }
        const cls = typeof row[c.key] === "number" ? "num" : "";
        if (c.key === "ARCHETYPE_LABEL") {
          return `<td><span class="badge-pos">${escapeHtml(String(v))}</span></td>`;
        }
        return `<td class="${cls}">${escapeHtml(String(v))}</td>`;
      });
      return `<tr>${cells.join("")}</tr>`;
    })
    .join("");
  container.innerHTML = `<div class="table-wrap"><table>
    <thead><tr>${heads}</tr></thead>
    <tbody>${body}</tbody>
  </table></div>`;
}

async function loadMeta() {
  const res = await fetch("/api/meta");
  const meta = await res.json();
  const sel = $("#global-season");
  sel.innerHTML = "";
  for (const s of meta.seasons) {
    const opt = document.createElement("option");
    opt.value = s;
    opt.textContent = s;
    if (s === meta.default_season) opt.selected = true;
    sel.appendChild(opt);
  }
  window.__positionOrder = meta.position_order || ["PG", "SG", "SF", "PF", "C"];
}

async function runArchetypes() {
  hideAlert();
  setStatus("archetypes", "Loading…", "is-loading");
  $("#btn-archetypes").disabled = true;
  try {
    const body = {
      season: $("#global-season").value,
      refresh: $("#opt-refresh").checked,
      min_minutes: Number($("#arch-min-min").value),
      top: Number($("#arch-top").value),
    };
    const data = await postJson("/api/archetypes", body);
    renderMetrics($("#metrics-archetypes"), {
      total_players: data.total_players_clustered,
      season: data.season,
      ...data.position_counts,
    });
    renderTable($("#table-archetypes"), data.rows, [
      { key: "PLAYER_NAME", label: "Player" },
      { key: "TEAM_ABBREVIATION", label: "Team" },
      { key: "ARCHETYPE_LABEL", label: "Role" },
      { key: "MIN", label: "MIN", format: "fixed1" },
      { key: "PTS", label: "PTS", format: "fixed1" },
      { key: "AST", label: "AST", format: "fixed1" },
      { key: "REB", label: "REB", format: "fixed1" },
    ]);
    setStatus("archetypes", "Ready", "is-ok");
  } catch (e) {
    setStatus("archetypes", "Error", "is-err");
    showAlert(e.message || "Archetypes failed.");
  } finally {
    $("#btn-archetypes").disabled = false;
  }
}

function allNbaCols(pk) {
  return [
    { key: "PLAYER_NAME", label: "Player" },
    { key: "TEAM_ABBREVIATION", label: "Team" },
    { key: pk, label: "1st team score", format: "float" },
    { key: "PTS", label: "PTS", format: "fixed1" },
    { key: "AST", label: "AST", format: "fixed1" },
    { key: "MIN", label: "MIN", format: "fixed1" },
  ];
}

function mvpCols(pk) {
  return [
    { key: "PLAYER_NAME", label: "Player" },
    { key: "TEAM_ABBREVIATION", label: "Team" },
    { key: pk, label: "MVP score", format: "float" },
    { key: "PTS", label: "PTS", format: "fixed1" },
    { key: "AST", label: "AST", format: "fixed1" },
    { key: "REB", label: "REB", format: "fixed1" },
  ];
}

async function runRoty() {
  hideAlert();
  setStatus("roty", "Training / fetching…", "is-loading");
  $("#btn-roty").disabled = true;
  try {
    const body = { ...seasonPayload(), top: Number($("#roty-top").value) };
    const data = await postJson("/api/roty", body);
    renderMetrics($("#metrics-roty"), {
      ...data.metrics,
      training_mode: data.quick_train ? "Quick" : "Full history",
      season: data.season,
    });
    const pk = data.prob_key || "ROTY_PROB";
    renderTable($("#table-roty"), data.rows, [
      { key: "PLAYER_NAME", label: "Player" },
      { key: "TEAM_ABBREVIATION", label: "Team" },
      { key: pk, label: "ROTY score", format: "float" },
      { key: "PTS", label: "PTS", format: "fixed1" },
      { key: "MIN", label: "MIN", format: "fixed1" },
    ]);
    setStatus("roty", "Ready", "is-ok");
  } catch (e) {
    setStatus("roty", "Error", "is-err");
    showAlert(e.message || "ROTY failed.");
  } finally {
    $("#btn-roty").disabled = false;
  }
}

async function runDpoy() {
  hideAlert();
  setStatus("dpoy", "Training / fetching…", "is-loading");
  $("#btn-dpoy").disabled = true;
  try {
    const body = { ...seasonPayload(), top: Number($("#dpoy-top").value) };
    const data = await postJson("/api/dpoy", body);
    renderMetrics($("#metrics-dpoy"), {
      ...data.metrics,
      training_mode: data.quick_train ? "Quick" : "Full history",
      season: data.season,
    });
    const pk = data.prob_key || "DPOY_PROB";
    renderTable($("#table-dpoy"), data.rows, [
      { key: "PLAYER_NAME", label: "Player" },
      { key: "TEAM_ABBREVIATION", label: "Team" },
      { key: pk, label: "DPOY score", format: "float" },
      { key: "REB", label: "REB", format: "fixed1" },
      { key: "MIN", label: "MIN", format: "fixed1" },
    ]);
    setStatus("dpoy", "Ready", "is-ok");
  } catch (e) {
    setStatus("dpoy", "Error", "is-err");
    showAlert(e.message || "DPOY failed.");
  } finally {
    $("#btn-dpoy").disabled = false;
  }
}

async function runAllNba() {
  hideAlert();
  setStatus("allnba", "Training / fetching…", "is-loading");
  $("#btn-allnba").disabled = true;
  try {
    const body = { ...seasonPayload(), top: Number($("#allnba-top").value) };
    const data = await postJson("/api/allnba", body);
    renderMetrics($("#metrics-allnba"), {
      ...data.metrics,
      training_mode: data.quick_train ? "Quick" : "Full history",
      season: data.season,
    });
    const pk = data.prob_key || "FIRST_TEAM_PROB";
    renderTable($("#table-allnba"), data.rows, allNbaCols(pk));
    setStatus("allnba", "Ready", "is-ok");
  } catch (e) {
    setStatus("allnba", "Error", "is-err");
    showAlert(e.message || "All-NBA failed.");
  } finally {
    $("#btn-allnba").disabled = false;
  }
}

async function runMvp() {
  hideAlert();
  setStatus("mvp", "Training / fetching…", "is-loading");
  $("#btn-mvp").disabled = true;
  try {
    const body = { ...seasonPayload(), top: Number($("#mvp-top").value) };
    const data = await postJson("/api/mvp", body);
    renderMetrics($("#metrics-mvp"), {
      ...data.metrics,
      training_mode: data.quick_train ? "Quick" : "Full history",
      season: data.season,
    });
    const pk = data.prob_key || "MVP_PROB";
    renderTable($("#table-mvp"), data.rows, mvpCols(pk));
    setStatus("mvp", "Ready", "is-ok");
  } catch (e) {
    setStatus("mvp", "Error", "is-err");
    showAlert(e.message || "MVP failed.");
  } finally {
    $("#btn-mvp").disabled = false;
  }
}

async function runTitle() {
  hideAlert();
  setStatus("title", "Training / fetching…", "is-loading");
  $("#btn-title").disabled = true;
  try {
    const body = { ...seasonPayload(), top: Number($("#title-top").value) };
    const data = await postJson("/api/title", body);
    renderMetrics($("#metrics-title"), {
      ...data.metrics,
      training_mode: data.quick_train ? "Quick" : "Full history",
      season: data.season,
    });
    const pk = data.prob_key || "TITLE_PROB";
    renderTable($("#table-title"), data.rows, [
      { key: "TEAM_NAME", label: "Team" },
      { key: pk, label: "Title score", format: "float" },
    ]);
    setStatus("title", "Ready", "is-ok");
  } catch (e) {
    setStatus("title", "Error", "is-err");
    showAlert(e.message || "Title failed.");
  } finally {
    $("#btn-title").disabled = false;
  }
}

function setupTabs() {
  const tabs = $$('[role="tab"]');
  const panels = $$('[role="tabpanel"]');
  function syncAria() {
    panels.forEach((p) => {
      p.setAttribute("aria-hidden", p.classList.contains("is-active") ? "false" : "true");
    });
  }
  syncAria();
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const id = tab.getAttribute("aria-controls");
      tabs.forEach((t) => t.setAttribute("aria-selected", t === tab ? "true" : "false"));
      panels.forEach((p) => {
        p.classList.toggle("is-active", p.id === id);
      });
      syncAria();
    });
  });
}

function setupChat() {
  $("#chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChat($("#chat-input").value);
  });
  $("#chat-chips").addEventListener("click", (e) => {
    const btn = e.target.closest(".chip");
    if (!btn || !btn.dataset.q) return;
    sendChat(btn.dataset.q);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  setupChat();
  loadMeta().catch((e) => showAlert(e.message));

  $("#btn-archetypes").addEventListener("click", runArchetypes);
  $("#btn-roty").addEventListener("click", runRoty);
  $("#btn-dpoy").addEventListener("click", runDpoy);
  $("#btn-allnba").addEventListener("click", runAllNba);
  $("#btn-mvp").addEventListener("click", runMvp);
  $("#btn-title").addEventListener("click", runTitle);
  $("#btn-run-all").addEventListener("click", async () => {
    await runArchetypes();
    await runRoty();
    await runDpoy();
    await runAllNba();
    await runMvp();
    await runTitle();
  });
});
