// Shared browser helpers: API client, auth storage, rendering utilities, and the assistant chat widget.
const TOKEN_KEY = "insureco_token";
const USER_KEY = "insureco_user";

const Auth = {
  token: () => { try { return localStorage.getItem(TOKEN_KEY); } catch { return null; } },
  user: () => { try { return JSON.parse(localStorage.getItem(USER_KEY) || "null"); } catch { return null; } },
  save(data) { try { localStorage.setItem(TOKEN_KEY, data.access_token); localStorage.setItem(USER_KEY, JSON.stringify(data.user)); } catch {} },
  clear() { try { localStorage.removeItem(TOKEN_KEY); localStorage.removeItem(USER_KEY); } catch {} },
};

async function api(path, { method = "GET", body, quiet = false } = {}) {
  const headers = { "Content-Type": "application/json" };
  const t = Auth.token();
  if (t) headers.Authorization = `Bearer ${t}`;
  const res = await fetch(`/api/${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  let data = null;
  try { data = await res.json(); } catch {}
  if (res.status === 401 && t) { Auth.clear(); location.href = "/"; }
  if (!res.ok) {
    const detail = data && data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : res.statusText;
    if (!quiet) toast(detail, true);
    throw new Error(detail);
  }
  return data;
}

function toast(text, error = false) {
  const el = document.createElement("div");
  el.className = "toast" + (error ? " error" : "");
  el.textContent = text;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 4000);
}

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const money = (v) => v == null ? "—" : Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const KYC_LABELS = { passport: "Passport", national_id: "National ID", driving_licence: "Driving licence", address_proof: "Proof of address" };
const STATUS_CLASS = { active: "ok", paid: "ok", approved: "ok", verified: "ok", ok: "ok", bound: "ok", accepted: "ok", verify: "ok",
  need_more_info: "warn", blocked: "bad",
  pending: "warn", submitted: "warn", under_review: "warn", open: "warn", running: "warn",
  cancelled: "bad", rejected: "bad", void: "bad", expired: "bad", refused: "bad", model_error: "bad", failed: "bad", step_limit: "bad" };
const chip = (s) => `<span class="chip ${STATUS_CLASS[s] || ""}">${esc(s)}</span>`;

function table(rows, cols) {
  if (!rows || !rows.length) return `<p class="muted">Nothing here yet.</p>`;
  const head = cols.map((c) => `<th>${esc(c.label)}</th>`).join("");
  const body = rows.map((r) => `<tr>${cols.map((c) => `<td>${c.render ? c.render(r) : esc(r[c.key])}</td>`).join("")}</tr>`).join("");
  return `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

const stat = (label, value) => `<div class="card stat"><div class="label">${esc(label)}</div><div class="value">${esc(value)}</div></div>`;

function setupShell({ role, tabs, render }) {
  const user = Auth.user();
  if (!user || user.role !== role) { location.href = "/"; return null; }
  const initials = (user.full_name || "?").split(/\s+/).map((w) => w[0]).slice(0, 2).join("").toUpperCase();
  document.querySelector(".who").innerHTML = `<span class="avatar" aria-hidden="true">${esc(initials)}</span><span class="who-name">${esc(user.full_name)}</span><a href="#" id="logout">Sign out</a>`;
  document.getElementById("logout").onclick = (e) => { e.preventDefault(); Auth.clear(); location.href = "/"; };
  const nav = document.querySelector("nav.tabs");
  nav.innerHTML = tabs.map((t) => `<button data-tab="${t.id}">${esc(t.label)}</button>`).join("");
  const show = async (id) => {
    nav.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.tab === id));
    const view = document.getElementById("view");
    view.innerHTML = `<p class="muted">Loading…</p>`;
    try { await render(id, view); } catch (e) { view.innerHTML = `<p class="muted">Could not load: ${esc(e.message)}</p>`; }
    try { localStorage.setItem(`tab_${role}`, id); } catch {}
  };
  nav.onclick = (e) => { const b = e.target.closest("button"); if (b) show(b.dataset.tab); };
  let start = tabs[0].id;
  try { start = localStorage.getItem(`tab_${role}`) || start; } catch {}
  show(tabs.some((t) => t.id === start) ? start : tabs[0].id);
  return { show, user };
}

function formData(form) {
  const out = {};
  new FormData(form).forEach((v, k) => { out[k] = v; });
  return out;
}

// ------------------------------------------------------------------ assistant chat
async function renderChat(view, { assistantName, placeholder, suggestions }) {
  const cfg = await api("assistant/config").catch(() => null);
  view.innerHTML = `
    <div class="row" style="justify-content:space-between;margin-bottom:8px">
      <h2 style="margin:0">${esc(assistantName)}</h2>
      <span class="chip">${cfg ? `model: ${esc(cfg.model)}${cfg.credentials_configured ? "" : " (offline mode: no API key configured)"}` : ""}</span>
    </div>
    <div class="chat">
      <div class="sessions"><button class="secondary" id="new-chat" style="width:100%;margin-bottom:8px">+ New chat</button><div id="session-list"></div></div>
      <div>
        <div class="log" id="log"></div>
        <div class="row small" id="suggest" style="margin-top:8px"></div>
        <form id="chat-form"><input name="message" autocomplete="off" placeholder="${esc(placeholder)}" /><button>Send</button></form>
      </div>
    </div>`;
  let sessionId = null;
  const log = view.querySelector("#log");
  const add = (speaker, text, meta = "") => {
    const d = document.createElement("div");
    d.className = `msg ${speaker}`;
    d.innerHTML = `${esc(text)}${meta ? `<div class="meta">${meta}</div>` : ""}`;
    log.appendChild(d); log.scrollTop = log.scrollHeight;
    return d;
  };
  const addActions = (bubble, actions) => {
    for (const a of actions || []) {
      const box = document.createElement("div");
      box.className = "action";
      box.innerHTML = `<div><b>Needs your approval:</b> ${esc(a.summary)}</div><div class="row" style="margin-top:6px"><button data-ok>Approve</button><button class="secondary" data-no>Reject</button></div>`;
      const decide = async (approve) => {
        box.querySelectorAll("button").forEach((b) => (b.disabled = true));
        try {
          const r = await api(`assistant/actions/${a.id}`, { method: "POST", body: { approve } });
          box.innerHTML = `<div>${chip(r.status)} ${esc(r.summary)}${r.error ? ` — ${esc(r.error)}` : ""}</div>`;
          if (r.status === "approved") toast("Done: " + r.summary);
        } catch { box.querySelectorAll("button").forEach((b) => (b.disabled = false)); }
      };
      box.querySelector("[data-ok]").onclick = () => decide(true);
      box.querySelector("[data-no]").onclick = () => decide(false);
      bubble.appendChild(box);
    }
  };
  const loadSessions = async () => {
    const list = await api("assistant/sessions", { quiet: true }).catch(() => []);
    const el = view.querySelector("#session-list");
    el.innerHTML = list.map((s) => `<div data-id="${s.id}" class="${s.id === sessionId ? "active" : ""}">${esc(s.title)}</div>`).join("") || `<p class="small muted">No chats yet</p>`;
    el.onclick = async (e) => {
      const d = e.target.closest("[data-id]"); if (!d) return;
      sessionId = d.dataset.id;
      const s = await api(`assistant/sessions/${sessionId}`);
      log.innerHTML = "";
      s.turns.forEach((t) => add(t.speaker, t.text));
      loadSessions();
    };
  };
  view.querySelector("#new-chat").onclick = () => { sessionId = null; log.innerHTML = ""; add("event", "New conversation"); loadSessions(); };
  view.querySelector("#suggest").innerHTML = suggestions.map((s) => `<button class="secondary" type="button">${esc(s)}</button>`).join("");
  view.querySelector("#suggest").onclick = (e) => { const b = e.target.closest("button"); if (b) { form.message.value = b.textContent; form.requestSubmit(); } };
  const form = view.querySelector("#chat-form");
  form.onsubmit = async (e) => {
    e.preventDefault();
    const message = form.message.value.trim(); if (!message) return;
    form.message.value = ""; add("user", message);
    const thinking = add("event", `${assistantName} is working…`);
    form.querySelector("button").disabled = true;
    try {
      const r = await api("assistant/chat", { method: "POST", body: { message, session_id: sessionId } });
      sessionId = r.session_id; thinking.remove();
      const u = r.usage || {};
      const bubble = add("assistant", r.reply, `${esc(r.status)} · ${u.steps ?? 0} steps · ${u.tool_calls ?? 0} tool calls · ${u.latency_ms ?? 0} ms`);
      addActions(bubble, r.pending_actions);
      loadSessions();
    } catch { thinking.textContent = "Something went wrong."; }
    finally { form.querySelector("button").disabled = false; form.message.focus(); }
  };
  add("event", `Ask ${assistantName} anything. Actions that change your data always ask for your approval first.`);
  loadSessions();
}

// Builds a claim-document upload body from a form with `doc_type`, `file` and `text` fields.
// Files go as base64 (the claims service extracts text from PDFs); pasted text goes as-is.
async function documentBody(form) {
  const file = form.file.files[0], text = form.text.value.trim();
  if (!file && !text) { toast("Choose a file or paste the text", true); return null; }
  if (!file) return { doc_type: form.doc_type.value, filename: "pasted-text.txt", text };
  if (file.size > 5 * 1024 * 1024) { toast("File is larger than 5 MB", true); return null; }
  const b64 = await new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",")[1] || "");
    r.onerror = reject;
    r.readAsDataURL(file);
  });
  return { doc_type: form.doc_type.value, filename: file.name, content_base64: b64 };
}
