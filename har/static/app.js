"use strict";
const $ = (id) => document.getElementById(id);
const SPAN = 60;
let colors = {};   // activity -> CSS colour, fixed for the whole session
let bars = {};
let recordingState = "idle";

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;  // never HTML: names come from users
  if (className) node.className = className;
  return node;
}
const percent = (x) => `${Math.round(x * 100)}%`;
const setHidden = (node, hidden) => { if (node.hidden !== hidden) node.hidden = hidden; };

async function getJSON(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`);
  return body;
}
const post = (url, body = {}) => getJSON(url, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

function setUp(info) {
  info.activities.forEach((name, i) => {
    colors[name] = i < 8 ? `var(--s${i + 1})` : "var(--idle)";
    const row = el("div", undefined, "bar");
    const track = el("div", undefined, "track");
    const fill = el("div", undefined, "fill");
    fill.style.background = colors[name];
    track.append(fill);
    const value = el("span", "–", "num");
    const label = el("span", undefined, "name");
    const key = el("span", undefined, "key");
    key.style.background = colors[name];
    label.append(key, el("span", name, "capital"));
    row.append(label, track, value);
    $("bars").append(row);
    bars[name] = { fill, value };
    const option = el("option");
    option.value = name;
    $("activities").append(option);
  });
  if (info.mode !== "camera") {
    $("mode").textContent = info.mode === "demo" ? "Demo: replaying training recordings" : "Video file";
    $("mode").hidden = false;
  }
  if (!info.can_record) {
    $("record-help").textContent = "Recording needs a camera. Run: python -m har serve";
    for (const field of $("record").elements) field.disabled = true;
  }
}

async function showSessions(info) {
  const groups = {};
  for (const s of await getJSON("/api/sessions")) {
    const g = groups[s.activity] ??= { count: 0, seconds: 0, people: new Set() };
    g.count += 1;
    g.seconds += s.seconds;
    if (s.person !== "unknown") g.people.add(s.person);
  }
  $("data").replaceChildren(...Object.keys(groups).sort().map((name) => {
    const g = groups[name];
    const recall = info.metrics?.per_activity[name]?.recall;
    const row = el("tr");
    row.append(el("td", name, "capital"), el("td", g.count, "num"),
      el("td", g.people.size || "Unknown", "num"), el("td", (g.seconds / 60).toFixed(1), "num"),
      el("td", recall === undefined ? "–" : percent(recall), "num"));
    return row;
  }));
  const m = info.model;
  $("model").textContent = `${m.kind.replace("-", " ")} trained ${m.trained} on ${m.recordings} recordings.`
    + (info.metrics ? ` ${percent(info.metrics.accuracy)} correct on recordings it had not seen.` : "");
}

function showTimeline(state) {
  const shown = state.timeline
    .map(([name, start, end]) => ({ name, start: Math.max(start, state.now - SPAN), end }))
    .filter((s) => s.end > s.start);
  while ($("timeline").children.length > shown.length) $("timeline").lastChild.remove();
  shown.forEach((s, i) => {
    const node = $("timeline").children[i] || $("timeline").appendChild(el("div"));
    node.style.left = `${100 * (1 - (state.now - s.start) / SPAN)}%`;
    node.style.width = `${100 * (s.end - s.start) / SPAN}%`;
    node.style.background = s.name ? colors[s.name] : "var(--idle)";
    node.dataset.label = `${s.name || "No answer"}, ${(s.end - s.start).toFixed(1)} s`;
  });
  if ($("log").closest("details").open) {
    $("log").replaceChildren(...shown.reverse().map((s) => {
      const row = el("tr");
      row.append(el("td", s.name || "No answer", "capital"),
        el("td", `${Math.round(state.now - s.start)} s ago`, "num"),
        el("td", `${(s.end - s.start).toFixed(1)} s`, "num"));
      return row;
    }));
  }
}

function showRecording(rec, info) {
  const busy = rec.state === "countdown" || rec.state === "recording";
  const banner = $("banner");
  if (busy) {
    const counting = rec.state === "countdown";
    banner.className = counting ? "banner count" : "banner";
    banner.textContent = counting ? Math.ceil(rec.left) : `● Recording, ${Math.ceil(rec.left)} s left`;
  }
  setHidden(banner, !busy);
  setHidden($("cancel"), !busy);
  if (info.can_record) $("start").disabled = busy;
  if (rec.state !== recordingState) {
    recordingState = rec.state;
    $("record-status").textContent = rec.message;
    $("record-status").className = { saved: "good", failed: "bad" }[rec.state] || "";
    if (rec.state === "saved") {
      $("record-status").textContent += ". To learn from it, run: python -m har train";
      showSessions(info);
    }
  }
}

function show(state, info) {
  const hero = $("activity");
  let title = state.activity || state.message || "Starting";
  let detail = state.activity ? `${percent(state.confidence)} confident` : "";
  if (state.status === "not_visible") [title, detail] = ["Can't see you fully", state.message];
  if (state.status === "unfamiliar") [title, detail] = ["Unfamiliar movement", state.message];
  if (!state.running) {
    title = state.error ? "Stopped" : "Finished";
    detail = state.error || "The video has ended.";
  }
  if (hero.textContent !== title) hero.textContent = title;
  hero.className = state.running && state.activity ? "hero capital" : "hero idle";
  $("detail").textContent = detail;
  $("fps").textContent = state.running && state.fps ? `${Math.round(state.fps)} fps` : "";
  for (const [name, { fill, value }] of Object.entries(bars)) {
    const p = state.probabilities?.[name];
    fill.style.clipPath = `inset(0 ${100 - 100 * (p || 0)}% 0 0 round 0 4px 4px 0)`;
    value.textContent = p === undefined ? "–" : percent(p);
  }
  if (state.timeline) showTimeline(state);
  if (state.recording) showRecording(state.recording, info);
}

async function main() {
  const info = await getJSON("/api/info");
  setUp(info);
  showSessions(info);

  const events = new EventSource("/api/events");
  events.onmessage = (event) => {
    const state = JSON.parse(event.data);
    show(state, info);
    if (!state.running) events.close();
  };
  events.onerror = () => {
    $("activity").textContent = "Disconnected";
    $("activity").className = "hero idle";
    $("detail").textContent = "The server is not running. Restart it, then reload this page.";
  };

  $("record").addEventListener("submit", async (event) => {
    event.preventDefault();
    const values = Object.fromEntries(new FormData(event.target));
    try {
      $("record-status").className = "";
      $("record-status").textContent = "";
      recordingState = "idle";
      await post("/api/recording/start", { ...values, seconds: Number(values.seconds) });
    } catch (error) {
      $("record-status").textContent = error.message;
      $("record-status").className = "bad";
    }
  });
  $("cancel").addEventListener("click", () => post("/api/recording/cancel"));

  $("timeline").addEventListener("pointermove", (event) => {
    const label = event.target.dataset.label;
    $("tooltip").hidden = !label;
    if (!label) return;
    const card = $("timeline-card").getBoundingClientRect();
    $("tooltip").textContent = label;
    $("tooltip").style.left = `${event.clientX - card.left}px`;
    $("tooltip").style.top = `${$("timeline").offsetTop - 6}px`;
  });
  $("timeline").addEventListener("pointerleave", () => { $("tooltip").hidden = true; });
}
main().catch((error) => { $("activity").textContent = "Error"; $("detail").textContent = error.message; });
