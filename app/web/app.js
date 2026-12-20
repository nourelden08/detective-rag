// Detective: front end. Plain JS, no build step. Talks to app/server.py.
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

const S = { cases: [], game: null, target: null, busy: false, clues: [], turnNodes: [] };

/* ---------------------------------------------------------------- api */
async function api(path, body) {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

// Reads the server's newline-delimited JSON stream and calls onEvent for each LangGraph event.
async function stream(path, body, onEvent) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
      if (line) onEvent(JSON.parse(line));
    }
  }
}

/* ---------------------------------------------------------------- screen 1: case drawer */
function silhouette() {
  return `<svg viewBox="0 0 100 100" aria-hidden="true"><circle cx="50" cy="38" r="19"/><path d="M12 100c2-24 18-37 38-37s36 13 38 37z"/></svg>`;
}

function renderFolders(list) {
  const box = $("#folders");
  if (!list.length) { box.innerHTML = `<p class="engine">No case matches that search. Try a place, like "casino".</p>`; return; }
  box.innerHTML = list.map((c, i) => `
    <button class="folder" data-id="${c.case_id}" data-no="${esc(c.title.split(":")[0])}" style="--tilt:${((i * 37) % 7) - 3}deg">
      <span class="folder-body">
        <span class="folder-title">The death of ${esc(c.victim)}</span>
        <span class="folder-meta">Found at the ${esc(c.crime_scene)}. Weapon: ${esc(c.weapon)}.</span>
        <span class="folder-sus">${c.suspects.map((s) => `<span>${esc(s)}</span>`).join("")}</span>
      </span>
    </button>`).join("");
  box.querySelectorAll(".folder").forEach((f) => f.addEventListener("click", () => startCase(f.dataset.id)));
}

function shuffled(a) { return a.map((x) => [Math.random(), x]).sort((p, q) => p[0] - q[0]).map((p) => p[1]); }

function filterFolders() {
  const q = $("#search").value.trim().toLowerCase();
  const list = q ? S.cases.filter((c) => [c.victim, c.crime_scene, c.weapon, ...c.suspects].join(" ").toLowerCase().includes(q))
                 : shuffled(S.cases).slice(0, 12);
  renderFolders(list.slice(0, 24));
}

async function boot() {
  try {
    const h = await api("/api/health");
    $("#engine").textContent = `Engine ready: ${h.model}`; $("#engine").className = "engine ok";
  } catch { $("#engine").textContent = "Engine offline: start the server"; $("#engine").className = "engine bad"; }
  S.cases = await api("/api/cases").catch(() => []);
  filterFolders();
  const saved = localStorage.getItem("detective.thread");
  if (saved) {
    try { const st = await api(`/api/games/${saved}`); $("#continue-case").hidden = false; $("#continue-case").textContent = `Continue: the death of ${st.case.victim}`; $("#continue-case").onclick = () => openGame(saved, st); }
    catch { localStorage.removeItem("detective.thread"); }
  }
  if (location.hash.startsWith("#game=")) {
    const tid = location.hash.slice(6);
    api(`/api/games/${tid}`).then((st) => openGame(tid, st)).catch(() => {});
  }
}

async function startCase(caseId) {
  const st = await api("/api/games", { case_id: caseId });
  localStorage.setItem("detective.thread", st.thread_id);
  openGame(st.thread_id, st);
}

/* ---------------------------------------------------------------- screen 2: investigation */
function openGame(tid, st) {
  S.game = { tid, case: st.case }; S.target = null; S.clues = [];
  location.hash = `game=${tid}`;
  $("#screen-cases").hidden = true; $("#screen-game").hidden = false;
  const c = st.case;
  $("#cf-number").textContent = c.title.split(":")[0];
  $("#cf-title").textContent = `The death of ${c.victim}`;
  $("#cf-victim").textContent = c.victim; $("#cf-weapon").textContent = c.weapon; $("#cf-scene").textContent = c.crime_scene;
  $("#cf-report").textContent = c.police_report;
  renderSuspects(c);
  $("#transcript").innerHTML = "";
  st.history.filter((m) => m.role !== "police_report").forEach(addNote);
  if (!st.history.some((m) => m.role === "player")) addNote({ role: "game_master", text: `Two people had a reason to be near ${c.victim}: ${c.suspects.join(" and ")}. Click a photo to question them.` });
  setClues(st.evidence_found || []);
  $("#steps").innerHTML = `<li class="empty">Your first question will show its path here.</li>`;
  drawMap();
  setClosed(st.phase, st.verdict);
  if (st.pending) openPause(st.pending);
  window.scrollTo({ top: 0 });
}

function renderSuspects(c) {
  const box = $("#suspects");
  box.innerHTML = c.suspects.map((s) => `
    <button class="polaroid" data-name="${esc(s)}" aria-pressed="false">
      <span class="photo">${silhouette()}</span>
      <span class="initial">${esc(s[0])}</span>
      <span class="name">${esc(s)}</span>
      <span class="role">${esc(c.roles?.[s] || "a person of interest")}</span>
      <span class="tag">Being questioned</span>
    </button>`).join("");
  box.querySelectorAll(".polaroid").forEach((p) => {
    p.addEventListener("click", () => pickSuspect(p.dataset.name));
    if (!reduceMotion) tilt(p);
  });
}

function tilt(el) {
  el.addEventListener("pointermove", (e) => {
    const r = el.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width - .5, y = (e.clientY - r.top) / r.height - .5;
    el.style.setProperty("--ry", `${x * 26}deg`); el.style.setProperty("--rx", `${-y * 26}deg`);
  });
  el.addEventListener("pointerleave", () => { el.style.setProperty("--ry", "0deg"); el.style.setProperty("--rx", "0deg"); });
}

function pickSuspect(name) {
  S.target = name;
  document.querySelectorAll("#suspects .polaroid").forEach((p) => {
    const on = p.dataset.name === name; p.classList.toggle("active", on); p.setAttribute("aria-pressed", on);
  });
  const ask = $("#ask");
  if (!ask.value.trim() || S.game.case.suspects.some((s) => ask.value.startsWith(s + ","))) ask.value = `${name}, `;
  ask.placeholder = `Ask ${name} something…`;
  ask.focus();
}

const SPEAKER_LABEL = { player: "You", case_file: "Case file", game_master: "Game master", police_report: "Police report" };
function addNote(m) {
  const suspects = S.game.case.suspects;
  const kind = suspects.includes(m.role) ? "suspect" : m.role;
  const el = document.createElement("div");
  el.className = `note ${kind}`;
  el.innerHTML = `<span class="who">${esc(SPEAKER_LABEL[m.role] || m.role)}</span><p>${esc(m.text)}</p>`;
  $("#transcript").append(el);
  el.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "end" });
  return el;
}

function setClues(list, fresh = false) {
  const ul = $("#clues");
  const added = list.filter((t) => !S.clues.includes(t));
  S.clues = [...S.clues, ...added];
  $("#clue-count").textContent = S.clues.length;
  if (!S.clues.length) return;
  ul.innerHTML = S.clues.map((t, i) => `<li style="--r:${(i % 2 ? .7 : -.6)}deg" class="${fresh && added.includes(t) ? "new" : ""}">${esc(t)}</li>`).join("");
}

/* ---------------------------------------------------------------- the agent's mind: map + steps */
const NODES = {
  router: [170, 26, "Read intent"],
  clarify: [62, 92, "Ask you"], retrieve: [170, 92, "Search notes"], general_chat: [282, 92, "How to play"],
  grade_docs: [170, 158, "Grade notes"], rewrite_query: [282, 158, "Rephrase"], refuse: [282, 26, "Refuse"],
  generate: [170, 224, "Answer"], leak_guard: [170, 290, "Leak guard"], fallback: [282, 290, "Safe reply"],
  finalize: [170, 356, "Deliver"],
  confirm_accusation: [62, 224, "Confirm"], judge_accusation: [62, 356, "Verdict"], cancel_accusation: [62, 422, "Withdraw"],
  game_over: [62, 26, "Case closed"],
};
const EDGES = [["router", "clarify"], ["router", "retrieve"], ["router", "general_chat"], ["router", "refuse"],
  ["router", "confirm_accusation"], ["clarify", "retrieve"], ["clarify", "confirm_accusation"], ["clarify", "clarify"],
  ["retrieve", "grade_docs"], ["grade_docs", "rewrite_query"], ["rewrite_query", "retrieve"], ["grade_docs", "generate"],
  ["generate", "leak_guard"], ["leak_guard", "generate"], ["leak_guard", "fallback"], ["leak_guard", "finalize"],
  ["fallback", "finalize"], ["confirm_accusation", "judge_accusation"], ["confirm_accusation", "cancel_accusation"]];

function edgePath(a, b) {
  const [x1, y1] = NODES[a], [x2, y2] = NODES[b];
  if (a === b) return `M${x1 - 30} ${y1 - 12} c -30 -26 -50 10 -40 18`;
  if (a === "rewrite_query" && b === "retrieve") return `M${x1} ${y1 - 14} Q ${x1} ${y2} ${x2 + 46} ${y2}`;
  if (a === "leak_guard" && b === "generate") return `M${x1 - 46} ${y1} Q ${x1 - 80} ${(y1 + y2) / 2} ${x2 - 46} ${y2}`;
  return `M${x1} ${y1} L${x2} ${y2}`;
}

function drawMap() {
  const svg = $("#map");
  svg.innerHTML = EDGES.map(([a, b]) => `<path class="edge" data-e="${a}>${b}" d="${edgePath(a, b)}"/>`).join("") +
    `<text class="loop" x="300" y="128">retry</text><text class="loop" x="82" y="262">retry</text>` +
    Object.entries(NODES).map(([id, [x, y, label]]) =>
      `<g class="node" data-n="${id}"><rect x="${x - 46}" y="${y - 14}" width="92" height="28"/><text x="${x}" y="${y}">${label}</text></g>`).join("");
  S.turnNodes = [];
}

function lightNode(step) {
  const svg = $("#map"), n = step.node, prev = S.turnNodes[S.turnNodes.length - 1];
  svg.querySelectorAll(".node.now").forEach((g) => g.classList.remove("now"));
  const g = svg.querySelector(`[data-n="${n}"]`);
  if (g) { g.classList.add("lit", "now"); if (n === "leak_guard" && step.passed === false) g.classList.add("fail"); }
  if (prev) svg.querySelector(`[data-e="${prev}>${n}"]`)?.classList.add("lit");
  S.turnNodes.push(n);
}

function stepView(s) {
  const n = s.node;
  let cls = "", title = NODES[n]?.[2] || n, detail = "";
  switch (n) {
    case "router":
      detail = `Route: <b>${esc(s.route)}</b>${s.target ? ` to ${esc(s.target)}` : ""}${s.complexity === "contradiction_check" ? ", a contradiction check" : ""} (${s.by === "llm" ? "decided by the LLM" : "by a rule"})`; break;
    case "retrieve":
      detail = `Looked only in notes visible to <b>${esc(s.visible_to.join(" + "))}</b>, top ${s.k}: “${esc(s.query)}”`; break;
    case "grade_docs":
      cls = s.passed ? "good" : "bad"; detail = `${s.relevant} of ${s.of} notes are relevant${s.passed ? "" : ", not enough"}`; break;
    case "rewrite_query":
      cls = "retry"; detail = `Retry ${s.retry} of ${s.max}: “${esc(s.new_query)}”`; break;
    case "generate":
      detail = s.speaker === "case_file" ? `Case file answers from ${s.context_docs} notes` : `${esc(s.speaker)} answers: ${s.admit} facts to admit, ${s.hide} to hide${s.confronted ? ", confronted" : ""}`; break;
    case "leak_guard":
      cls = s.passed ? "good" : "bad";
      detail = s.passed ? `Passed: no leak, grounded in the notes` : `Rejected: ${esc(s.problems.join("; "))}`;
      detail += `</span><span class="meter" title="groundedness ${s.groundedness}"><i style="width:${Math.round(s.groundedness * 100)}%"></i>`; break;
    case "fallback": cls = "bad"; detail = "Retries used up, so a safe answer was used"; break;
    case "clarify": cls = "retry"; detail = s.target ? `You chose ${esc(s.target)}` : "Waiting for you"; break;
    case "confirm_accusation": cls = s.confirmed ? "good" : "retry"; detail = s.confirmed ? `You confirmed: ${esc(s.target)}` : "You withdrew the accusation"; break;
    case "judge_accusation": cls = s.correct ? "good" : "bad"; detail = s.correct ? "Correct" : "Wrong suspect"; break;
    case "finalize": detail = `Delivered by ${esc(SPEAKER_LABEL[s.speaker] || s.speaker)}`; break;
    default: detail = "";
  }
  return `<li class="step ${cls}"><b>${esc(title)}</b><span class="ms">${(s.ms / 1000).toFixed(1)} s</span><span class="detail">${detail}</span></li>`;
}

function newTurn(label) {
  const steps = $("#steps");
  steps.querySelector(".empty")?.remove();
  steps.insertAdjacentHTML("beforeend", `<li class="turn">${esc(label)}<span class="route" hidden></span></li>`);
  drawMap();
}

/* ---------------------------------------------------------------- a turn */
async function runTurn(path, body, label) {
  if (S.busy) return;
  S.busy = true; $("#send").disabled = true;
  newTurn(label);
  const thinking = addNote({ role: "game_master", text: "" });
  thinking.className = "note thinking"; thinking.querySelector("p").innerHTML = `Thinking<span class="dots"><span>.</span><span>.</span><span>.</span></span>`;
  const turnEl = $("#steps").lastElementChild;
  try {
    await stream(path, body, (ev) => {
      if (ev.type === "step") {
        lightNode(ev.step);
        $("#steps").insertAdjacentHTML("beforeend", stepView(ev.step));
        $("#steps").lastElementChild.scrollIntoView({ block: "nearest" });
        if (ev.step.node === "generate" && S.game.case.suspects.includes(ev.step.speaker))
          document.querySelector(`.polaroid[data-name="${CSS.escape(ev.step.speaker)}"]`)?.classList.add("speaking");
      } else if (ev.type === "message") {
        thinking.before(addNote(ev.message));
      } else if (ev.type === "error") {
        thinking.before(addNote({ role: "game_master", text: ev.message }));
      } else if (ev.type === "done") {
        const r = turnEl.querySelector(".route"); if (ev.route) { r.hidden = false; r.textContent = ev.route.replace("_", " "); }
        setClues(ev.evidence_found || [], true);
        if (ev.pending) openPause(ev.pending);
        if (ev.verdict) showVerdict(ev.verdict);
        setClosed(ev.phase, ev.verdict);
      }
    });
  } catch (e) {
    addNote({ role: "game_master", text: `Something went wrong: ${e.message}` });
  } finally {
    thinking.remove();
    document.querySelectorAll(".polaroid.speaking").forEach((p) => p.classList.remove("speaking"));
    S.busy = false; $("#send").disabled = false;
  }
}

function ask(text) {
  text = text.trim();
  if (!text || S.busy) return;
  addNote({ role: "player", text });
  $("#ask").value = S.target ? `${S.target}, ` : "";
  runTurn(`/api/games/${S.game.tid}/stream`, { text }, `“${text.length > 44 ? text.slice(0, 44) + "…" : text}”`);
}

/* ---------------------------------------------------------------- human-in-the-loop pause */
function openPause(p) {
  const box = $("#pause-options");
  $("#pause-kind").textContent = p.type === "confirm" ? "The game is paused: confirm your accusation" : "The game is paused: it needs your answer";
  $("#pause-msg").textContent = p.message;
  if (p.type === "clarify") {
    box.innerHTML = p.options.map((s) => `<button class="polaroid" data-a="${esc(s)}"><span class="photo">${silhouette()}</span><span class="initial">${esc(s[0])}</span><span class="name">${esc(s)}</span></button>`).join("");
    if (!reduceMotion) box.querySelectorAll(".polaroid").forEach(tilt);
  } else {
    box.innerHTML = `<button class="btn3d btn-red" data-a="yes">Yes, accuse</button><button class="btn3d btn-paper" data-a="no">No, keep investigating</button>`;
  }
  box.querySelectorAll("[data-a]").forEach((b) => b.addEventListener("click", () => answerPause(b.dataset.a)));
  $("#pause").hidden = false;
  box.querySelector("button")?.focus();
}

function answerPause(answer) {
  $("#pause").hidden = true;
  addNote({ role: "player", text: answer === "yes" ? "Yes, I'm sure." : answer === "no" ? "No, not yet." : answer });
  if (S.game.case.suspects.includes(answer)) pickSuspect(answer);
  runTurn(`/api/games/${S.game.tid}/resume/stream`, { answer }, `You answered: ${answer}`);
}

// When the case is over the ask bar is disabled; say so clearly (players thought the game had frozen).
function setClosed(phase, verdict) {
  const closed = phase && phase !== "investigating";
  document.querySelector(".room").classList.toggle("closed", closed);
  $("#room-closed")?.remove();
  if (!closed) return;
  const box = document.createElement("div");
  box.id = "room-closed"; box.className = "room-closed";
  const what = verdict ? (verdict.correct ? `You solved it: ${verdict.culprit} was the killer.`
                                          : `You accused ${verdict.accused}, but the killer was ${verdict.culprit}.`) : "";
  box.innerHTML = `<p><b>This case is closed.</b> ${esc(what)} You can read the transcript, or start a new case.</p>
    <button type="button" class="btn3d btn-red" id="closed-new">Open a new case</button>`;
  $("#askbar").before(box);
  $("#closed-new").addEventListener("click", () => $("#home").click());
}

/* ---------------------------------------------------------------- the verdict */
function showVerdict(v) {
  $("#stamp").textContent = v.correct ? "Case closed" : "Case lost";
  $("#stamp").className = `stamp ${v.correct ? "" : "lost"}`;
  $("#verdict-text").textContent = v.correct
    ? `${v.culprit} did it, and you proved it with one accusation.`
    : `${v.accused} was innocent. The killer was ${v.culprit}. Read the transcript again and see what you missed.`;
  $("#verdict").hidden = false;
  localStorage.removeItem("detective.thread");
}

/* ---------------------------------------------------------------- wiring */
$("#askbar").addEventListener("submit", (e) => { e.preventDefault(); ask($("#ask").value); });
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => ask(c.dataset.say)));
$("#search").addEventListener("input", filterFolders);
$("#shuffle").addEventListener("click", () => { $("#search").value = ""; filterFolders(); });
$("#random-case").addEventListener("click", () => S.cases.length && startCase(S.cases[Math.floor(Math.random() * S.cases.length)].case_id));
$("#home").addEventListener("click", () => { location.hash = ""; $("#screen-game").hidden = true; $("#screen-cases").hidden = false; boot(); });
$("#verdict-close").addEventListener("click", () => { $("#verdict").hidden = true; });
$("#verdict-new").addEventListener("click", () => { $("#verdict").hidden = true; $("#home").click(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#verdict").hidden) $("#verdict").hidden = true; });

boot();
