(() => {
  const $ = (id) => document.getElementById(id);
  const els = {
    messages: $("messages"), empty: $("empty"), form: $("form"), input: $("input"),
    send: $("send"), status: $("status"), chatList: $("chatList"), sidebar: $("sidebar"),
    scrim: $("scrim"), menuBtn: $("menuBtn"), newChat: $("newChat"), clearBtn: $("clearBtn"),
  };

  const KEY = "novatech-chats-v1";
  let chats = JSON.parse(localStorage.getItem(KEY) || "[]");
  let currentId = null;
  let busy = false;
  let ready = false;

  const save = () => localStorage.setItem(KEY, JSON.stringify(chats));
  const current = () => chats.find((c) => c.id === currentId);

  function newChat() {
    const chat = { id: Date.now().toString(36), title: "New chat", messages: [] };
    chats.unshift(chat);
    currentId = chat.id;
    save(); render(); closeDrawer();
  }

  function deleteChat() {
    chats = chats.filter((c) => c.id !== currentId);
    currentId = chats[0]?.id ?? null;
    if (!currentId) return newChat();
    save(); render();
  }

  function bubble(role, text, extra = "") {
    const d = document.createElement("div");
    d.className = `msg ${role} ${extra}`.trim();
    d.textContent = text;
    els.messages.appendChild(d);
    scroll();
    return d;
  }

  const scroll = () => { els.messages.scrollTop = els.messages.scrollHeight; };

  function render() {
    els.chatList.innerHTML = "";
    chats.forEach((c) => {
      const li = document.createElement("li");
      li.textContent = c.title;
      li.title = c.title;
      if (c.id === currentId) li.className = "active";
      li.onclick = () => { currentId = c.id; render(); closeDrawer(); };
      els.chatList.appendChild(li);
    });
    els.messages.querySelectorAll(".msg").forEach((n) => n.remove());
    const msgs = current()?.messages ?? [];
    els.empty.style.display = msgs.length ? "none" : "";
    msgs.forEach((m) => bubble(m.role, m.content));
  }

  async function sendMessage(text) {
    if (busy || !ready || !text.trim()) return;
    const chat = current();
    chat.messages.push({ role: "user", content: text.trim() });
    if (chat.messages.length === 1) chat.title = text.trim().slice(0, 40);
    save(); els.empty.style.display = "none";
    bubble("user", text.trim());
    render_titleOnly();

    busy = true; els.send.disabled = true;
    const out = bubble("assistant", "", "typing");
    let reply = "";
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: chat.messages, max_new_tokens: 250, temperature: 0 }),
      });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop();
        for (const p of parts) {
          const data = p.replace(/^data: /, "");
          if (!data || data === "[DONE]") continue;
          reply += JSON.parse(data).token;
          out.textContent = reply;
          scroll();
        }
      }
      out.classList.remove("typing");
      chat.messages.push({ role: "assistant", content: reply.trim() });
      save();
    } catch (err) {
      out.classList.remove("typing");
      out.classList.add("error");
      out.textContent = `Error: ${err.message}`;
      chat.messages.pop(); // let the user retry
      save();
    } finally {
      busy = false; els.send.disabled = !ready;
      els.input.focus();
    }
  }

  function render_titleOnly() {
    const li = els.chatList.querySelector("li.active");
    if (li) { li.textContent = current().title; }
  }

  async function pollHealth() {
    try {
      const h = await (await fetch("/api/health")).json();
      if (h.status === "ready") {
        ready = true; els.send.disabled = busy;
        els.status.textContent = "Online" + (h.gpu ? ` · ${h.gpu}` : "");
        els.status.className = "status ready";
        return;
      }
      if (h.status === "error") {
        els.status.textContent = "Model error: " + h.error;
        els.status.className = "status error";
        return;
      }
      els.status.textContent = "Loading model…";
    } catch {
      els.status.textContent = "Server unreachable";
      els.status.className = "status error";
    }
    setTimeout(pollHealth, 2000);
  }

  function autosize() {
    els.input.style.height = "auto";
    els.input.style.height = Math.min(els.input.scrollHeight, 160) + "px";
  }
  const openDrawer = () => { els.sidebar.classList.add("open"); els.scrim.classList.add("show"); };
  const closeDrawer = () => { els.sidebar.classList.remove("open"); els.scrim.classList.remove("show"); };

  els.form.addEventListener("submit", (e) => {
    e.preventDefault();
    const t = els.input.value;
    els.input.value = ""; autosize();
    sendMessage(t);
  });
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); els.form.requestSubmit(); }
  });
  els.input.addEventListener("input", autosize);
  document.querySelectorAll(".chip").forEach((c) => (c.onclick = () => sendMessage(c.textContent)));
  els.newChat.onclick = newChat;
  els.clearBtn.onclick = deleteChat;
  els.menuBtn.onclick = openDrawer;
  els.scrim.onclick = closeDrawer;

  els.send.disabled = true;
  if (!chats.length) newChat(); else { currentId = chats[0].id; render(); }
  pollHealth();
})();
