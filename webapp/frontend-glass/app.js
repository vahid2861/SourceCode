// رابط کاربری تک‌صفحه‌ای؛ روی پورت 3000 اجرا شود (CORS بک‌اند)

// آدرس API از روی همان هاستی که صفحه از آن باز شده ساخته می‌شود؛
// لوکال ← 127.0.0.1:8000 و از راه تونل ← <ip-server>:8000
const API_BASE = "http://" + window.location.hostname + ":8000";
const ACCESS_KEY = "thesis_access";
const REFRESH_KEY = "thesis_refresh";
const THEME_KEY = "thinker-theme";

// --- ابزارک‌های کوچک ---
const $ = (sel, root = document) => root.querySelector(sel);
const stage = $("#stage");
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
  );
const icon = (id, cls = "", size = 20) =>
  `<svg class="${cls}" width="${size}" height="${size}" aria-hidden="true"><use href="#i-${id}"/></svg>`;

// --- توکن‌ها ---
const getAccess = () => localStorage.getItem(ACCESS_KEY);
const getRefresh = () => localStorage.getItem(REFRESH_KEY);
const setTokens = (a, r) => {
  if (a) localStorage.setItem(ACCESS_KEY, a);
  if (r) localStorage.setItem(REFRESH_KEY, r);
};
const clearTokens = () => {
  localStorage.removeItem(ACCESS_KEY);
  localStorage.removeItem(REFRESH_KEY);
};

async function refreshAccess() {
  const refresh = getRefresh();
  if (!refresh) return null;
  const res = await fetch(`${API_BASE}/api/auth/refresh/`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ refresh }),
  });
  if (!res.ok) return null;
  const data = await res.json();
  setTokens(data.access);
  return data.access;
}

async function api(path, options = {}, retry = true) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  const access = getAccess();
  if (access) headers["Authorization"] = `Bearer ${access}`;
  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });

  if (res.status === 401 && retry) {
    const a = await refreshAccess();
    if (a) return api(path, options, false);
  }
  if (!res.ok) {
    let detail = `خطای ${res.status}`;
    try {
      const b = await res.json();
      detail = b.detail || Object.values(b).flat().join(" ") || detail;
    } catch (e) {}
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  if (res.status === 204) return null;
  return res.json();
}

function authHeaders() {
  const h = { "Content-Type": "application/json" };
  const a = getAccess();
  if (a) h["Authorization"] = `Bearer ${a}`;
  return h;
}

// POST با بدنه‌ی استریم؛ روی 401 یک‌بار توکن را تازه و دوباره تلاش می‌کند.
async function postStream(path, body) {
  const opts = () => ({ method: "POST", headers: authHeaders(), body: JSON.stringify(body) });
  let res = await fetch(`${API_BASE}${path}`, opts());
  if (res.status === 401) {
    const a = await refreshAccess();
    if (a) res = await fetch(`${API_BASE}${path}`, opts());
  }
  return res;
}

// --- تم ---
const getTheme = () => document.documentElement.getAttribute("data-theme") || "dark";
function toggleTheme() {
  const next = getTheme() === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
  document.querySelectorAll("[data-theme-switch]").forEach(syncSwitch);
}
function syncSwitch(el) {
  const dark = getTheme() === "dark";
  const knob = $(".knob use", el);
  if (knob) knob.setAttribute("href", dark ? "#i-moon" : "#i-sun");
  el.setAttribute("aria-checked", String(dark));
}
function themeSwitch() {
  return `
    <button class="theme-switch glass" data-theme-switch role="switch"
            aria-checked="${getTheme() === "dark"}" aria-label="تغییر تم روشن/تاریک" title="تم">
      <svg class="ico sun" width="14" height="14" aria-hidden="true"><use href="#i-sun"/></svg>
      <svg class="ico moon" width="14" height="14" aria-hidden="true"><use href="#i-moon"/></svg>
      <span class="knob"><svg width="13" height="13" aria-hidden="true"><use href="#i-${getTheme() === "dark" ? "moon" : "sun"}"/></svg></span>
    </button>`;
}
function bindSwitches(root = document) {
  root.querySelectorAll("[data-theme-switch]").forEach((el) =>
    el.addEventListener("click", toggleTheme)
  );
}

// --- حالت سراسری ---
const state = {
  user: null,
  sessions: [],
  activeId: null,
  messages: [],
  sending: false,
  filter: "در انتظار پاسخ",
};

function greeting() {
  const h = new Date().getHours();
  if (h < 5) return "شب بخیر";
  if (h < 12) return "صبح بخیر";
  if (h < 17) return "ظهر بخیر";
  return "عصر بخیر";
}
const initial = (u) => (u.display_name || u.username || "؟").charAt(0).toUpperCase();
const markUse = (size) =>
  `<svg class="mark" width="${size}" height="${size}" aria-hidden="true"><use href="#i-mark"/></svg>`;

// --- نمای ورود ---
function renderLogin(mode = "login") {
  stage.innerHTML = `
    <div style="position:fixed;top:18px;left:18px;z-index:5">${themeSwitch()}</div>
    <section class="auth-card glass">
      <header class="auth-head">
        ${markUse(34)}
        <div>
          <h1>گنجینه</h1>
        </div>
      </header>
      <div class="auth-body">
        <div class="tabs">
          <button data-mode="login" class="${mode === "login" ? "active" : ""}">ورود</button>
          <button data-mode="register" class="${mode === "register" ? "active" : ""}">ثبت‌نام</button>
        </div>
        <div id="auth-error"></div>
        <form id="auth-form">
          ${mode === "register"
            ? `<label class="field"><span class="eyebrow">نام نمایشی</span>
                 <div class="field-wrap"><input name="display_name" placeholder="مثلاً علی رضایی" /></div></label>`
            : ""}
          <label class="field"><span class="eyebrow">نام کاربری</span>
            <div class="field-wrap"><input name="username" dir="ltr" placeholder="username" autocomplete="username" required /></div></label>
          <label class="field"><span class="eyebrow">رمز عبور</span>
            <div class="field-wrap">
              <input name="password" type="password" dir="ltr" placeholder="••••••••" autocomplete="current-password" required />
              <button type="button" class="icon-btn" id="toggle-pass" aria-label="نمایش رمز" tabindex="-1">${icon("eye")}</button>
            </div></label>
          <button class="btn btn-block" type="submit" id="auth-submit">
            ${mode === "login" ? "ورود به دفتر" : "ثبت‌نام و ورود"}
          </button>
        </form>
        <p class="eyebrow auth-foot">
          آزمایشی — کاربر <span dir="ltr">user / user1234</span> ·
          پرسنل <span dir="ltr">personnel / personnel1234</span>
        </p>
      </div>
    </section>`;

  bindSwitches();
  stage.querySelectorAll(".tabs button").forEach((b) =>
    b.addEventListener("click", () => renderLogin(b.dataset.mode))
  );
  const passInput = $('input[name="password"]');
  $("#toggle-pass").addEventListener("click", () => {
    passInput.type = passInput.type === "password" ? "text" : "password";
  });

  $("#auth-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    const btn = $("#auth-submit");
    const errBox = $("#auth-error");
    errBox.innerHTML = "";
    btn.disabled = true;
    btn.textContent = "لطفاً صبر کنید…";
    try {
      if (mode === "register") {
        await api("/api/auth/register/", {
          method: "POST",
          body: JSON.stringify({
            username: f.get("username"),
            password: f.get("password"),
            display_name: f.get("display_name") || "",
          }),
        });
      }
      const res = await fetch(`${API_BASE}/api/auth/login/`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: f.get("username"), password: f.get("password") }),
      });
      if (!res.ok) throw new Error("نام کاربری یا رمز عبور نادرست است.");
      const data = await res.json();
      setTokens(data.access, data.refresh);
      state.user = data.user;
      enterChat();
    } catch (err) {
      errBox.innerHTML = `<div class="alert" role="alert">${esc(err.message)}</div>`;
      btn.disabled = false;
      btn.textContent = mode === "login" ? "ورود به دفتر" : "ثبت‌نام و ورود";
    }
  });
}

// --- نمای چت ---
function shellHeader(title, sub) {
  const u = state.user;
  return `
    <header class="shell-head">
      <button class="icon-btn" id="open-drawer" aria-label="فهرست گفتگوها" title="گفتگوها">${icon("menu")}</button>
      <div class="brand"><span class="name">${esc(title)}</span></div>
      <span class="spacer"></span>
      ${u.is_personnel ? `<button class="btn-ghost" id="go-panel">${icon("panel")}<span>دفترِ ثبت</span></button>` : ""}
      ${themeSwitch()}
      <div class="usermenu">
        <div class="avatar" title="${esc(u.display_name || u.username)}">${esc(initial(u))}</div>
        <button class="icon-btn" id="logout" aria-label="خروج" title="خروج">${icon("logout")}</button>
      </div>
    </header>`;
}

function renderChat() {
  const empty = state.messages.length === 0 && !state.sending;
  stage.innerHTML = `
    <section class="shell glass">
      ${shellHeader("گنجینه")}
      <div class="thread" id="thread"></div>
      <div class="composer-wrap">
        <form class="composer" id="composer">
          <textarea id="msg-input" rows="1" placeholder="پرسش خود را بنویسید…" autocomplete="off"></textarea>
          <button class="send" type="submit" aria-label="ارسال" title="ارسال">${icon("send")}</button>
        </form>
      </div>
    </section>
    ${drawerMarkup()}`;

  bindSwitches();
  $("#logout").addEventListener("click", logout);
  $("#open-drawer").addEventListener("click", openDrawer);
  const panelBtn = $("#go-panel");
  if (panelBtn) panelBtn.addEventListener("click", enterPanel);
  bindDrawer();

  // آهنگساز
  const input = $("#msg-input");
  const autosize = () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 160) + "px"; };
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); }
  });
  $("#composer").addEventListener("submit", (e) => { e.preventDefault(); send(input.value); input.value = ""; autosize(); });
  if (empty) input.focus();

  renderThread();
}

function renderThread() {
  const thread = $("#thread");
  if (!thread) return;
  const empty = state.messages.length === 0 && !state.sending;

  if (empty) {
    const name = state.user.display_name || state.user.username;
    thread.innerHTML = `
      <div class="welcome">
        ${markUse(46)}
        <h2>${esc(greeting())}، ${esc(name)}</h2>
        <p>هر پرسشی درباره‌ی اسناد و دانشِ سازمان داری بپرس؛ پاسخ‌ها مستند است.</p>
        <div class="chips" id="chips">
          <button class="chip">چگونه کد بورسی خود را اخذ کنم؟</button>
          <button class="chip">قرارداد آتی در بورس کالا چه نوع قراردادی است؟</button>
          <button class="chip">تالار سیمان امروز چه ساعتی شروع می‌شود؟</button>
        </div>
      </div>`;
    thread.querySelectorAll(".chip").forEach((c) =>
      c.addEventListener("click", () => send(c.textContent))
    );
    return;
  }

  thread.innerHTML = `<div class="thread-inner">${state.messages.map(bubble).join("")}${
    state.sending ? typingBubble() : ""
  }</div>`;
  thread.querySelectorAll(".fb-btn").forEach((b) =>
    b.addEventListener("click", () => sendFeedback(Number(b.dataset.fb), b.dataset.val, b))
  );
  thread.scrollTo({ top: thread.scrollHeight, behavior: "smooth" });
}

const FA_DIGITS = "۰۱۲۳۴۵۶۷۸۹";
const toFa = (s) => String(s).replace(/[0-9]/g, (d) => FA_DIGITS[+d]);
function fmtTime(ms) {
  if (ms == null) return "";
  return toFa((ms / 1000).toFixed(1)) + " ثانیه";
}

// نوار زیر پاسخ مدل: لایک/دیسلایک + زمان پاسخ (خاکستری کم‌رنگ)
function feedbackBar(m) {
  if (m.role !== "assistant" || !m.id) return "";
  const fb = m.feedback || "";
  const time = m.response_ms != null
    ? `<span class="resp-time">${fmtTime(m.response_ms)}</span>` : "";
  return `<div class="msg-foot">
    <button class="fb-btn ${fb === "like" ? "on" : ""}" data-fb="${m.id}" data-val="like" aria-label="پسندیدم" title="پسندیدم">${icon("like", "", 15)}</button>
    <button class="fb-btn dislike ${fb === "dislike" ? "on" : ""}" data-fb="${m.id}" data-val="dislike" aria-label="نپسندیدم" title="نپسندیدم">${icon("dislike", "", 15)}</button>
    ${time}
  </div>`;
}

function bubble(m) {
  if (m.role === "user") {
    return `<div class="msg user"><span class="who">${esc(initial(state.user))}</span>` +
           `<div class="bubble">${esc(m.content)}</div></div>`;
  }
  return `<div class="msg bot">
    <span class="who"><svg width="18" height="18" aria-hidden="true"><use href="#i-mark"/></svg></span>
    <div class="msg-body">
      <div class="bubble">${esc(m.content)}</div>
      ${feedbackBar(m)}
    </div>
  </div>`;
}

async function sendFeedback(id, val, btn) {
  const msg = state.messages.find((m) => m.id === id);
  const cur = msg ? msg.feedback || "" : "";
  const next = cur === val ? "" : val; // کلیکِ دوباره روی همان = برداشتنِ بازخورد
  try {
    await api(`/api/chat/messages/${id}/feedback/`, {
      method: "POST",
      body: JSON.stringify({ feedback: next }),
    });
  } catch (err) {
    return; // در صورت خطا وضعیت را دست‌نخورده می‌گذاریم
  }
  if (msg) msg.feedback = next;
  const foot = btn.closest(".msg-foot");
  foot.querySelectorAll(".fb-btn").forEach((b) =>
    b.classList.toggle("on", b.dataset.val === next)
  );
}
function typingBubble() {
  return `<div class="msg bot"><span class="who"><svg width="18" height="18" aria-hidden="true"><use href="#i-mark"/></svg></span>
    <div class="bubble"><span class="typing"><span></span><span></span><span></span></span></div></div>`;
}

// به‌روزرسانی زنده‌ی متن آخرین حباب دستیار حین استریم (بدون رندر کامل رشته)
function updateLastBot(text) {
  const thread = $("#thread");
  if (!thread) return;
  const bubbles = thread.querySelectorAll(".msg.bot .bubble");
  const last = bubbles[bubbles.length - 1];
  if (last) last.textContent = text;
  thread.scrollTo({ top: thread.scrollHeight });
}

async function send(text) {
  text = (text || "").trim();
  if (!text || state.sending) return;
  state.messages.push({ role: "user", content: text });
  state.sending = true;        // نشانگر «در حال تایپ» تا اولین توکن
  renderThread();

  const botMsg = { role: "assistant", content: "" };
  let started = false;

  try {
    const res = await postStream("/api/chat/ask/stream/", {
      message: text,
      session_id: state.activeId,
    });
    if (!res.ok || !res.body) {
      let detail = `خطای ${res.status}`;
      try { detail = (await res.json()).detail || detail; } catch (e) {}
      throw new Error(detail);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });

      let nl;
      while ((nl = buf.indexOf("\n\n")) !== -1) {
        const raw = buf.slice(0, nl);
        buf = buf.slice(nl + 2);
        const line = raw.replace(/^data:\s?/, "").trim();
        if (!line) continue;
        let ev;
        try { ev = JSON.parse(line); } catch (e) { continue; }

        if (ev.type === "meta") {
          if (state.activeId !== ev.session_id) state.activeId = ev.session_id;
        } else if (ev.type === "token") {
          if (!started) {
            started = true;
            state.sending = false;      // حبابِ دستیارِ واقعی جای نشانگر را می‌گیرد
            state.messages.push(botMsg);
            renderThread();
          }
          botMsg.content += ev.v;
          updateLastBot(botMsg.content);
        } else if (ev.type === "done") {
          botMsg.id = ev.id;
          botMsg.response_ms = ev.response_ms;
          loadSessions();
        } else if (ev.type === "error") {
          throw new Error(ev.detail);
        }
      }
    }
  } catch (err) {
    if (!started) {
      state.messages.push({ role: "assistant", content: "خطا در دریافت پاسخ: " + err.message });
    } else {
      botMsg.content += "\n\n[خطا: " + err.message + "]";
    }
  } finally {
    state.sending = false;
    renderThread();
  }
}

// --- کشوی نشست‌ها ---
function drawerMarkup() {
  return `
    <div class="scrim" id="scrim"></div>
    <aside class="drawer glass" id="drawer">
      <div class="drawer-head">
        <div class="brand">${markUse(24)}<div><span class="name">گنجینه</span></div></div>
        <button class="icon-btn" id="close-drawer" aria-label="بستن">${icon("close")}</button>
      </div>
      <div style="padding:12px 12px 0">
        <button class="btn btn-block" id="new-chat">${icon("plus")}&nbsp; گفتگوی تازه</button>
        <p class="drawer-label">تاریخچه گفتگوها</p>
      </div>
      <div class="drawer-body" id="sess-list"></div>
    </aside>`;
}
function bindDrawer() {
  $("#scrim").addEventListener("click", closeDrawer);
  $("#close-drawer").addEventListener("click", closeDrawer);
  $("#new-chat").addEventListener("click", () => { newChat(); closeDrawer(); });
  renderSessions();
}
function openDrawer() { $("#scrim").classList.add("open"); $("#drawer").classList.add("open"); }
function closeDrawer() { $("#scrim").classList.remove("open"); $("#drawer").classList.remove("open"); }

function renderSessions() {
  const box = $("#sess-list");
  if (!box) return;
  if (state.sessions.length === 0) {
    box.innerHTML = `<p class="eyebrow" style="text-align:center;margin-top:24px;opacity:.7">دفتر خالی است</p>`;
    return;
  }
  box.innerHTML = state.sessions.map((s, i) =>
    `<div class="sess ${state.activeId === s.id ? "active" : ""}" data-id="${s.id}" role="button" tabindex="0">
       <span class="num">${String(state.sessions.length - i).padStart(2, "0")}</span>
       <span class="ttl">${esc(s.title)}</span>
       <button class="sess-del" data-del="${s.id}" aria-label="حذف گفتگو" title="حذف">${icon("trash", "", 16)}</button>
     </div>`
  ).join("");
  box.querySelectorAll(".sess").forEach((row) =>
    row.addEventListener("click", () => { openSession(Number(row.dataset.id)); closeDrawer(); })
  );
  box.querySelectorAll(".sess-del").forEach((b) =>
    b.addEventListener("click", (e) => { e.stopPropagation(); deleteSession(Number(b.dataset.del)); })
  );
}

async function deleteSession(id) {
  if (!confirm("این گفتگو برای همیشه حذف شود؟")) return;
  try {
    await api(`/api/chat/sessions/${id}/`, { method: "DELETE" });
  } catch (err) {
    alert("خطا در حذف: " + err.message);
    return;
  }
  state.sessions = state.sessions.filter((s) => s.id !== id);
  if (state.activeId === id) { state.activeId = null; state.messages = []; renderThread(); }
  renderSessions();
}

async function loadSessions() {
  try { state.sessions = await api("/api/chat/sessions/"); renderSessions(); } catch (e) {}
}
async function openSession(id) {
  state.activeId = id;
  try {
    const data = await api(`/api/chat/sessions/${id}/`);
    state.messages = data.messages;
  } catch (e) { state.messages = []; }
  renderChat();
}
function newChat() { state.activeId = null; state.messages = []; renderChat(); }

function enterChat() {
  state.activeId = null;
  state.messages = [];
  renderChat();
  loadSessions();
}

// --- نمای پنل پرسنل ---
const STATUSES = ["همه", "در انتظار پاسخ", "نیازمند بازبینی", "تعارض با منابع", "پاسخ داده شده", "وارد پایگاه داده شد", "نامرتبط"];

function statusChipStyle(s) {
  if (s === "در انتظار پاسخ" || s === "نیازمند بازبینی" || s === "تعارض با منابع")
    return "color:var(--marker);border-color:var(--marker);background:var(--marker-soft)";
  if (s === "وارد پایگاه داده شد")
    return "color:var(--accent);border-color:var(--accent);background:var(--accent-soft)";
  return "color:var(--muted);border-color:var(--glass-border)";
}

function renderPanel() {
  stage.innerHTML = `
    <section class="panel glass">
      <header class="panel-head">
        <button class="btn-ghost" id="back-chat">${icon("chat")}<span>گفتگو</span></button>
        <div class="brand"><span class="name">دفترِ ثبت</span></div>
        <span class="spacer" style="flex:1"></span>
        <button class="btn-ghost" id="sync-btn">${icon("refresh")}<span>همگام‌سازی</span></button>
        ${themeSwitch()}
        <button class="icon-btn" id="logout" aria-label="خروج" title="خروج">${icon("logout")}</button>
      </header>
      <div class="panel-body">
        <div class="panel-intro">
          <h2>سؤال‌های بی‌پاسخ</h2>
          <p>پاسخِ شما در پایگاه دانش ثبت می‌شود تا دفعه‌ی بعد خودکار به کاربر داده شود.</p>
        </div>
        <div class="filters" id="filters">
          ${STATUSES.map((s) => `<button data-s="${s}" class="${state.filter === s ? "active" : ""}">${s}</button>`).join("")}
        </div>
        <div class="records" id="records"><p class="empty-note">در حال بارگذاری…</p></div>
      </div>
    </section>`;

  bindSwitches();
  $("#logout").addEventListener("click", logout);
  $("#back-chat").addEventListener("click", enterChat);
  $("#sync-btn").addEventListener("click", syncQuestions);
  $("#filters").querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => { state.filter = b.dataset.s; renderPanel(); loadQuestions(); })
  );
  loadQuestions();
}

async function loadQuestions() {
  const box = $("#records");
  try {
    const q = state.filter === "همه" ? "" : `?status=${encodeURIComponent(state.filter)}`;
    const list = await api(`/api/qa/questions/${q}`);
    if (!box) return;
    if (list.length === 0) { box.innerHTML = `<p class="empty-note">موردی ثبت نشده است</p>`; return; }
    box.innerHTML = list.map(recordCard).join("");
    box.querySelectorAll("[data-answer]").forEach((form) => {
      form.addEventListener("submit", (e) => {
        e.preventDefault();
        submitAnswer(Number(form.dataset.answer), $("textarea", form), $("button[type=submit]", form));
      });
    });
    box.querySelectorAll("[data-irrelevant]").forEach((btn) => {
      btn.addEventListener("click", () => markIrrelevant(Number(btn.dataset.irrelevant), btn));
    });
  } catch (err) {
    if (box) box.innerHTML = `<p class="empty-note">خطا: ${esc(err.message)}</p>`;
  }
}

function recordCard(q) {
  const pending = q.status === "در انتظار پاسخ";
  // پاسخ «نیازمند بازبینی»: سند مرتبطش تغییر کرده؛ کارشناس همان پاسخ را تایید یا اصلاح می‌کند
  const stale = q.status === "نیازمند بازبینی";
  const conflict = q.status === "تعارض با منابع";
  return `
    <article class="record glass">
      <div class="record-top">
        <div style="flex:1">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
            <span class="rid">#${String(q.row_id).padStart(3, "0")}</span>
            ${q.topic ? `<span class="topic">${esc(q.topic)}</span>` : ""}
          </div>
          <p class="q">${esc(q.question)}</p>
        </div>
        <span class="status-chip" style="${statusChipStyle(q.status)}">${esc(q.status)}</span>
      </div>
      ${q.answer ? `<div class="answer-box"><span class="by">پاسخِ ${esc(q.responder || "—")} — </span>${esc(q.answer)}</div>` : ""}
      ${pending ? `
        <form class="answer-form" data-answer="${q.row_id}">
          <textarea placeholder="پاسخ مستند را بنویسید…" required></textarea>
          <div class="row">
            <button class="btn-danger" type="button" data-irrelevant="${q.row_id}" title="این سؤال خارج از حوزه‌ی سازمان است و پیگیری نمی‌شود">سؤال نامرتبط</button>
            <button class="btn" type="submit">${icon("check")}&nbsp; ثبت پاسخ</button>
          </div>
        </form>` : ""}
      ${stale ? `
        <form class="answer-form" data-answer="${q.row_id}">
          <p class="empty-note" style="margin:0 0 6px">سندِ مرتبط با این پاسخ تغییر کرده است؛ پاسخ را بازبینی و تایید یا اصلاح کنید.</p>
          <textarea required>${esc(q.answer || "")}</textarea>
          <div class="row">
            <button class="btn" type="submit">${icon("check")}&nbsp; تایید و ثبت دوباره</button>
          </div>
        </form>` : ""}
      ${conflict ? `
        <form class="answer-form" data-answer="${q.row_id}">
          <p class="empty-note" style="margin:0 0 6px">این پاسخ با منابع موجود تعارض دارد و وارد پایگاه دانش نشد${q.conflict_note ? ": " + esc(q.conflict_note) : ""}. پاسخ را اصلاح کنید، یا اگر از درستی آن مطمئن هستید، همان پاسخ را دوباره تایید کنید.</p>
          <textarea required>${esc(q.answer || "")}</textarea>
          <div class="row">
            <button class="btn" type="submit">${icon("check")}&nbsp; ثبت دوباره</button>
          </div>
        </form>` : ""}
    </article>`;
}

async function submitAnswer(rowId, textarea, btn) {
  const text = textarea.value.trim();
  if (!text) return;
  btn.disabled = true;
  btn.innerHTML = `${icon("refresh", "spin")}&nbsp; در حال ثبت…`;
  try {
    const res = await api(`/api/qa/questions/${rowId}/answer/`, {
      method: "POST",
      body: JSON.stringify({ answer: text }),
    });
    if (res && res.status === "تعارض با منابع")
      alert("این پاسخ با منابع موجود تعارض دارد و وارد پایگاه دانش نشد" + (res.conflict_note ? ":\n" + res.conflict_note : ".") + "\nدر فیلتر «تعارض با منابع» می‌توانید آن را اصلاح یا دوباره تایید کنید.");
    loadQuestions();
  } catch (err) {
    alert("خطا: " + err.message);
    btn.disabled = false;
    btn.innerHTML = `${icon("check")}&nbsp; ثبت پاسخ`;
  }
}

async function markIrrelevant(rowId, btn) {
  btn.disabled = true;
  const old = btn.innerHTML;
  btn.innerHTML = `${icon("refresh", "spin")}&nbsp; …`;
  try {
    await api(`/api/qa/questions/${rowId}/irrelevant/`, { method: "POST" });
    loadQuestions();
  } catch (err) {
    alert("خطا: " + err.message);
    btn.disabled = false;
    btn.innerHTML = old;
  }
}

async function syncQuestions() {
  const btn = $("#sync-btn");
  btn.disabled = true;
  const old = btn.innerHTML;
  btn.innerHTML = `${icon("refresh", "spin")}<span>همگام‌سازی…</span>`;
  try { await api("/api/qa/sync/", { method: "POST" }); await loadQuestions(); }
  catch (err) { alert("خطا: " + err.message); }
  finally { btn.disabled = false; btn.innerHTML = old; }
}

function enterPanel() {
  if (!state.user?.is_personnel) return;
  renderPanel();
}

// --- احراز هویت / مسیریابی ---
function logout() { clearTokens(); state.user = null; renderLogin(); }

async function boot() {
  if (getAccess()) {
    try {
      state.user = await api("/api/auth/me/");
      enterChat();
      return;
    } catch (e) { clearTokens(); }
  }
  renderLogin();
}

// همگام‌سازی سوییچ‌های تم با تغییر تنظیمات سیستم
matchMedia("(prefers-color-scheme: dark)").addEventListener?.("change", () => {
  document.querySelectorAll("[data-theme-switch]").forEach(syncSwitch);
});

boot();
