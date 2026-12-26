"use strict";
const $ = (s, r = document) => r.querySelector(s);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const svg = (tag, at) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k in at) e.setAttribute(k, at[k]); return e; };
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const get = async (u, o) => { const r = await fetch(u, o); if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `error ${r.status}`); return r.json(); };
const pos = (la, lo) => `${Math.abs(la).toFixed(4)}${la < 0 ? "S" : "N"} ${Math.abs(lo).toFixed(4)}${lo < 0 ? "W" : "E"}`;
const when = (t) => (t ? (t.length > 10 ? `${t.slice(0, 10)} ${t.slice(11, 16)} UTC` : t) : "");
const SOURCES = { "ortho-fr": "IGN France aerial", "ortho-es": "IGN Spain aerial", "ortho-ch": "swisstopo aerial", "ortho-at": "basemap.at aerial", "ortho-nl": "Beeldmateriaal Nederland aerial", "sentinel-2": "Sentinel-2", "maxar-open-data": "Maxar", naip: "NAIP aerial", openaerialmap: "OpenAerialMap" };
const TRIES = ["ships off cuba", "is the us about to strike cuba", "show me norfolk naval station", "what are the biggest things happening right now"];
const NAMES = { sweep_ships: "searching the sea for ships", flashpoint: "weighing talk against movement", sharpest_look: "finding the sharpest picture", detect_ships: "looking for ships",
  detect_objects: "running YOLO", search_imagery: "looking up pictures", detect_changes: "comparing dates", assess_damage: "measuring damage", world_now: "reading the live picture" };

/* ---------------------------------------------------------------- clock */
setInterval(() => { $("#clock").textContent = new Date().toISOString().slice(0, 19).replace("T", " ") + "Z"; }, 1000);
function state(text, on) { $("#state").textContent = text; $("#state").classList.toggle("on", !!on); }

/* ---------------------------------------------------------------- marks: boxes drawn over a picture, 0..1000 on each side */
function mark(box, small) {
  const x = box.x * 1000, y = box.y * 1000;
  if (box.conf == null) return svg("circle", { class: "spot", cx: x, cy: y, r: 12 });
  if (box.l < 0.009) return svg("rect", { class: "dot", x: x - 2.5, y: y - 2.5, width: 5, height: 5 }); // a car from high up
  const g = svg("g", {}), l = Math.max(box.l * 1000 * 1.15, 14), w = Math.max(box.w * 1000 * 1.5, 12);
  // axis is the bearing of the long side, clockwise from north
  if (box.axis != null) g.append(svg("rect", { class: "box", x: x - w / 2, y: y - l / 2, width: w, height: l, transform: `rotate(${box.axis} ${x} ${y})` }));
  else g.append(svg("rect", { class: "box", x: x - l / 2, y: y - l / 2, width: l, height: l }));
  if (box.course != null && !small) {
    const a = (box.course * Math.PI) / 180, r0 = l / 2 + 8, r1 = l / 2 + 130;
    g.append(svg("line", { class: "way", x1: x + r0 * Math.sin(a), y1: y - r0 * Math.cos(a), x2: x + r1 * Math.sin(a), y2: y - r1 * Math.cos(a) }));
  }
  return g;
}

/* ---------------------------------------------------------------- viewer */
const view = { frame: null, drawn: 0 };
function facts(rows) {
  const d = $("#facts"); d.replaceChildren();
  for (const [k, v] of rows) if (v) { d.append(el("dt", "", k)); const dd = el("dd"); v instanceof Node ? dd.append(v) : (dd.textContent = v); d.append(dd); }
}
function clearView() { zoom.k = 1; zoom.cx = zoom.cy = 0.5; zoom.tiles = null; place(); $("#pic").replaceChildren(); $("#marks").replaceChildren(); $("#tags").replaceChildren(); view.drawn = 0; }
function loadImg(src, cls) { return new Promise((ok) => { const i = new Image(); i.className = cls || ""; i.alt = ""; i.onload = () => ok(i); i.onerror = () => ok(null); i.src = src; }); }

function drawBoxes(f, many) {
  const fresh = f.boxes.slice(view.drawn), m = $("#marks");
  if (f.boxes.length < view.drawn) { m.replaceChildren(); $("#tags").replaceChildren(); view.drawn = 0; return drawBoxes(f, true); }
  fresh.forEach((b, i) => {
    const n = mark(b);
    if (!many) { n.classList.add("new"); n.style.animationDelay = `${Math.min(i * 45, 900)}ms`; n.style.animationFillMode = "backwards"; }
    m.append(n);
    if (b.label && b.l >= 0.009 && b.x > 0 && b.x < 1 && b.y > 0 && b.y < 1 && $("#tags").childElementCount < 24) {
      const t = el("span", "", b.label + (b.conf != null ? ` ${Math.round(b.conf * 100)}%` : ""));
      t.style.left = `${Math.min(Math.max(b.x * 100, 16), 84)}%`; const a = ((b.axis ?? 0) * Math.PI) / 180, down = b.axis == null ? b.l : Math.max(b.l * Math.abs(Math.cos(a)), b.w * 1.5) * 1.1; // how far the tilted box reaches down
      t.style.top = `${Math.min(b.y * 100 + down * 50, 93)}%`;
      $("#tags").append(t);
    }
  });
  view.drawn = f.boxes.length;
}
function count(f) {
  if (f.kind === "scan" && f.boxes.every((b) => b.conf == null)) return `${f.boxes.length} bright spots to check`;
  if (f.kind === "close") return f.boxes[0] ? f.boxes[0].label : "";
  const c = {}; for (const b of f.boxes) { const k = b.label.split(",")[0]; c[k] = (c[k] || 0) + 1; }
  const s = Object.entries(c).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${n} ${k}${n > 1 && k !== "aircraft" ? "s" : ""}`).join(", ");
  return (s || "nothing yet") + (f.done < 1 ? `, ${Math.round(f.done * 100)}% searched` : "");
}
function frameFacts(f) {
  facts([["found", count(f)], ["where", pos(f.lat, f.lon)], ["taken", when(f.time)], ["picture", `${SOURCES[f.source] || f.credit || f.source}, ${f.gsd} m a pixel, ${f.size_m >= 5000 ? Math.round(f.size_m / 1000) + " km" : f.size_m + " m"} across`]]);
}
async function showFrame(f, many) {
  view.frame = f;
  const i = f.tiles ? null : await loadImg(f.img, "full");
  if (view.frame !== f) return;
  clearView(); if (i) $("#pic").append(i); else if (f.tiles) putTiles(f.tiles, f.lat, f.lon, f.max_zoom, f.size_m);
  drawBoxes(f, many); frameFacts(f); world.at(f.lat, f.lon);
}

/* Map tiles laid side by side: `side` metres across, `k` times enlarged around a centre (0..1 of the square). */
function mosaic(tpl, lat, lon, maxz, size, side = 1500, k = 1, cx = 0.5, cy = 0.5) {
  const d = el("div", "mosaic"), c = Math.cos((lat * Math.PI) / 180), all = (40075017 * c * size) / side; // the whole world, in screen pixels
  const z = Math.min(maxz, Math.ceil(Math.log2((all * k * Math.min(devicePixelRatio || 1, 2)) / 256))), n = 2 ** z, t = all / n;
  const s = Math.sin((lat * Math.PI) / 180), wx = ((lon + 180) / 360) * all, wy = (0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * all;
  const x0 = wx - size / 2, y0 = wy - size / 2, half = size / k / 2; // left and top edge of the square
  for (let i = Math.floor((x0 + cx * size - half) / t); i * t < x0 + cx * size + half; i++) for (let j = Math.floor((y0 + cy * size - half) / t); j * t < y0 + cy * size + half; j++) {
    const im = new Image(); im.alt = ""; im.src = tpl.replace("{z}", z).replace("{x}", i).replace("{y}", j); im.onerror = () => im.remove();
    im.style.cssText = `left:${i * t - x0}px;top:${j * t - y0}px;width:${t + 0.3}px;height:${t + 0.3}px`; d.append(im);
  }
  return d;
}
/* zoom: wheel or the buttons, drag to move */
const zoom = { k: 1, cx: 0.5, cy: 0.5, tiles: null, timer: 0 };
const least = () => (zoom.tiles ? 0.1 : 1); // map tiles go on past the edge, pictures don't
function place() {
  const m = 0.5 / zoom.k, lim = (v) => (m > 0.5 ? Math.min(Math.max(v, -2), 3) : zoom.tiles ? v : Math.min(Math.max(v, m), 1 - m)); zoom.cx = lim(zoom.cx); zoom.cy = lim(zoom.cy);
  $("#stage").style.transform = `scale(${zoom.k}) translate(${(0.5 - zoom.cx) * 100}%, ${(0.5 - zoom.cy) * 100}%)`;
  document.documentElement.style.setProperty("--un", 1 / zoom.k); $("#out").disabled = zoom.k <= least();
  if (zoom.tiles) { clearTimeout(zoom.timer); zoom.timer = setTimeout(() => { const t = zoom.tiles; if (t) $("#pic").append(mosaic(t.tpl, t.lat, t.lon, t.maxz, $("#view").clientWidth, t.side, zoom.k, zoom.cx, zoom.cy)); while ($("#pic").childElementCount > 4) $("#pic").children[1].remove(); }, 160); }
}
function by(f, px = 0.5, py = 0.5) { const k = Math.min(Math.max(zoom.k * f, least()), 12), x = zoom.cx + (px - 0.5) / zoom.k, y = zoom.cy + (py - 0.5) / zoom.k; zoom.cx = x - (px - 0.5) / k; zoom.cy = y - (py - 0.5) / k; zoom.k = k; hold = Date.now(); place(); }
$("#in").onclick = () => by(1.6); $("#out").onclick = () => by(1 / 1.6);
$("#view").addEventListener("wheel", (e) => { e.preventDefault(); const r = $("#view").getBoundingClientRect(); by(Math.exp(-e.deltaY / 300), (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height); }, { passive: false });
$("#view").addEventListener("pointerdown", (e) => {
  if (e.target.closest("button") || (zoom.k <= 1 && !zoom.tiles)) return;
  const r = $("#view").getBoundingClientRect(), a = { x: e.clientX, y: e.clientY, cx: zoom.cx, cy: zoom.cy }; $("#view").setPointerCapture(e.pointerId);
  const mv = (m) => { zoom.cx = a.cx - (m.clientX - a.x) / r.width / zoom.k; zoom.cy = a.cy - (m.clientY - a.y) / r.height / zoom.k; place(); };
  $("#view").addEventListener("pointermove", mv); $("#view").addEventListener("pointerup", () => $("#view").removeEventListener("pointermove", mv), { once: true });
});
function putTiles(tpl, lat, lon, maxz, side) { zoom.tiles = { tpl, lat, lon, maxz, side }; $("#out").disabled = false; $("#pic").append(mosaic(tpl, lat, lon, maxz, $("#view").clientWidth, side)); }
async function showShot(s) {
  view.frame = s; world.at(s.lat, s.lon);
  if (s.frame) return showFrame(s.frame, true);
  clearView();
  if (s.tiles) putTiles(s.tiles, s.lat, s.lon, s.zoom, 1500);
  else { const i = await loadImg(s.img, "full"); if (view.frame !== s) return; if (i) $("#pic").append(i); }
  facts([["shows", s.title], ["where", s.lat != null ? pos(s.lat, s.lon) : ""], ["taken", when(s.time)], ["picture", s.credit || ""]]);
}

/* ---------------------------------------------------------------- small world map */
const world = (() => {
  const c = $("#world"), g = c.getContext("2d"); let land = null, dots = [], here = null;
  const xy = (la, lo, w, h) => [((lo + 180) / 360) * w, ((90 - la) / 180) * h];
  function draw() {
    const k = devicePixelRatio || 1, w = (c.width = c.clientWidth * k), h = (c.height = c.clientHeight * k); if (!w) return;
    g.clearRect(0, 0, w, h);
    if (land) { g.beginPath(); for (const ring of land) ring.forEach(([lo, la], i) => { const p = xy(la, lo, w, h); i ? g.lineTo(...p) : g.moveTo(...p); }); g.fillStyle = "#232723"; g.fill(); }
    g.fillStyle = "#ffd447"; for (const [la, lo] of dots) { const p = xy(la, lo, w, h); g.fillRect(p[0] - k, p[1] - k, 2 * k, 2 * k); }
    if (here) { const p = xy(...here, w, h); g.strokeStyle = "#ffd447"; g.lineWidth = k; g.beginPath(); g.moveTo(p[0], 0); g.lineTo(p[0], p[1] - 7 * k); g.moveTo(p[0], p[1] + 7 * k); g.lineTo(p[0], h); g.moveTo(0, p[1]); g.lineTo(p[0] - 7 * k, p[1]); g.moveTo(p[0] + 7 * k, p[1]); g.lineTo(w, p[1]); g.stroke(); g.strokeRect(p[0] - 5 * k, p[1] - 5 * k, 10 * k, 10 * k); }
  }
  get("/static/land.json").then((l) => { land = l; draw(); }).catch(() => {});
  addEventListener("resize", draw);
  return { at(la, lo) { if (la == null) return; here = [la, lo]; draw(); }, dots(d) { dots = d; draw(); } };
})();

/* ---------------------------------------------------------------- a run */
const strip = (t) => t.replace(/\s*\[(E\d+(?:,\s*)?)+\]/g, "").replace(/\*\*/g, "").trim();
function answer(text, ev, box) {
  const parts = { top: [], more: [], gaps: [] }; let at = "top";
  for (const raw of (text || "").split("\n")) {
    const l = raw.trim(); if (!l) continue;
    const h = l.replace(/[*#:]/g, "").trim().toLowerCase();
    if (/^(bottom line|evidence|assessment|confidence and gaps|gaps|confidence|key findings|what i did)$/.test(h)) { at = /gap|confidence/.test(h) ? "gaps" : /bottom/.test(h) ? "top" : "more"; continue; }
    parts[at].push(l.replace(/^[-•]\s*/, ""));
  }
  const line = (t, cls) => {
    const p = el("p", cls, strip(t)), ids = t.match(/E\d+/g) || [], u = ids.map((i) => ev[i]?.links?.source || ev[i]?.links?.market).find(Boolean);
    if (u && /^https?:/.test(u)) { const a = el("a", "", "source"); a.href = u; a.target = "_blank"; a.rel = "noopener"; p.append(" ", a); }
    return p;
  };
  box.replaceChildren(...parts.top.map((t, i) => line(t, i ? "" : "lead")), ...parts.more.map((t) => line(t)));
  if (parts.gaps.length) { const d = el("details"); d.append(el("summary", "", "What this can't tell you"), ...parts.gaps.map((t) => line(t))); box.append(d); }
}
function shots(d) {
  const out = [], frames = new Map((d.frames || []).map((f) => [f.id, f]));
  for (const e of Object.values(d.evidence || {})) {
    const l = e.links || {}, base = { title: e.data?.title || e.summary, time: e.data?.date || e.time, lat: e.lat, lon: e.lon, near: e.data?.near, conf: e.data?.confidence };
    const f = frames.get(e.data?.frame);
    if (f) out.push({ ...base, img: f.img, frame: f });
    else if (l.tiles && !(d.frames || []).some((x) => x.tiles === l.tiles && x.boxes.length)) out.push({ ...base, tiles: l.tiles, zoom: e.data.zoom, credit: e.data.credit });
    else if (l.tiles || (e.tool === "sharpest_look" && frames.size)) continue; // the same picture, already shown with live boxes
    else for (const k of ["image", "chip", "before", "after", "overlay"]) if (l[k]) out.push({ ...base, title: k === "before" || k === "after" ? `${k}: ${base.title}` : base.title, img: l[k] });
  }
  for (const f of d.frames || []) if (f.kind === "yolo" && f.boxes.length) out.unshift({ title: count(f), time: f.time, lat: f.lat, lon: f.lon, img: f.img, tiles: f.tiles, zoom: f.max_zoom, frame: f });
  const seen = new Set(); return out.filter((s) => { const k = s.img || s.tiles; if (seen.has(k)) return false; seen.add(k); return true; });
}
function tile(s) {
  const b = el("button", "tile"), im = el("div", "im"), cap = el("span", "cap");
  if (s.tiles) im.append(mosaic(s.tiles, s.lat, s.lon, s.zoom, 200)); else { const i = new Image(); i.loading = "lazy"; i.alt = s.title; i.src = s.img; i.onerror = () => b.remove(); im.append(i); }
  if (s.frame) { const m = svg("svg", { viewBox: "0 0 1000 1000" }); s.frame.boxes.forEach((x) => m.append(mark(x, true))); im.append(m); }
  cap.append(el("b", "", s.title.length > 90 ? s.title.slice(0, 88) + "…" : s.title));
  if (s.near) cap.append(el("span", "", s.near));
  if (s.time) cap.append(el("span", "", when(s.time)));
  if (s.lat != null) cap.append(el("span", "", pos(s.lat, s.lon)));
  if (s.conf != null) cap.append(el("span", "", `${Math.round(s.conf * 100)}% sure it's a ship`));
  b.append(im, cap);
  b.onclick = () => { document.querySelectorAll(".tile.on").forEach((x) => x.classList.remove("on")); b.classList.add("on"); hold = Date.now(); document.body.classList.remove("idle"); showShot(s); if (innerWidth < 860) $("#scope").scrollIntoView({ behavior: "smooth" }); };
  return b;
}
let busy = false, hold = 0;
async function run(q) {
  if (busy) return;
  busy = true; $("#go").disabled = true; $("#intro")?.remove(); document.body.classList.remove("idle"); clearView(); facts([["viewer", "waiting for the first picture"]]); dispatchEvent(new Event("resize"));
  const r = el("article", "run"), steps = el("div", "steps"), say = el("div", "say"), sheet = el("div", "sheet"), t0 = Date.now(), log = $("#log");
  r.append(el("h2", "", q), steps, say, sheet); log.append(r); r.scrollIntoView({ block: "start" }); hold = 0;
  const lines = new Map(), put = new Map(); let d = null, playing = false, shown = 0, over = false;
  const play = async () => { // pictures in the order they were searched; faster when a queue builds up
    if (playing) return; playing = true;
    while (d && shown < d.frames.length && !hold) {
      const id = d.frames[shown].id; await showFrame(d.frames[shown]); shown++;
      const left = d.frames.length - shown;
      await wait(over ? 350 : left > 4 ? 500 : 1300);
      while (d && !hold && !over && shown === d.frames.length && d.frames[shown - 1].done < 1) { const f = d.frames[shown - 1]; if (f.id !== id) break; drawBoxes(f); frameFacts(f); await wait(400); }
      if (d && !hold) { const f = d.frames.find((x) => x.id === id); if (f && f.boxes.length !== view.drawn) { drawBoxes(f); frameFacts(f); } }
    }
    playing = false;
  };
  const tiles = () => { const now = new Set(shots(d).map((s) => s.img || s.tiles)); for (const [k, v] of put) if (!now.has(k)) { v.b.remove(); put.delete(k); } for (const s of shots(d)) { const k = s.img || s.tiles; const old = put.get(k); if (!old || (s.frame && old.n !== s.frame.boxes.length)) { const b = tile(s); old ? old.b.replaceWith(b) : sheet.append(b); put.set(k, { b, n: s.frame?.boxes.length }); } } world.dots(shots(d).filter((s) => s.lat != null).map((s) => [s.lat, s.lon])); };
  try {
    const { id } = await get("/api/investigate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }) });
    for (;;) {
      d = await get(`/api/investigations/${encodeURIComponent(id)}`); d.frames ||= [];
      for (const s of d.steps || []) {
        if (s.type !== "tool") continue;
        let n = lines.get(s.n); if (!n) { n = el("div"); n.append(el("span"), el("span")); steps.append(n); lines.set(s.n, n); }
        n.firstChild.textContent = s.status === "running" ? `${Math.round(Date.now() / 1000 - s.t)}s` : s.status === "error" ? "failed" : "done"; n.classList.toggle("bad", s.status === "error");
        n.lastChild.textContent = (NAMES[s.tool] || s.tool.replaceAll("_", " ")) + (s.input?.where || s.input?.country ? `: ${s.input.where || s.input.country}` : "") + (s.status === "error" ? `. ${s.summary || ""}` : "");
      }
      const last = d.frames.at(-1);
      state(`working ${Math.round((Date.now() - t0) / 1000)}s${last ? `, ${d.frames.length} picture${d.frames.length > 1 ? "s" : ""} searched` : ""}`, true);
      tiles(); play();
      if (d.status !== "running") break;
      await wait(700);
    }
    over = true; answer(d.answer || d.error || "No answer.", d.evidence || {}, say); steps.hidden = d.status === "done" && ![...lines.values()].some((n) => n.classList.contains("bad"));
    state(`done in ${Math.round((Date.now() - t0) / 1000)}s`); r.scrollIntoView({ block: "start", behavior: "smooth" });
    while (playing) await wait(200);
    if (!hold) { const s = shots(d)[0]; if (s) { await showShot(s); put.get(s.img || s.tiles)?.b.classList.add("on"); } }
  } catch (e) { say.append(el("p", "lead", `That didn't work: ${e.message}.`)); state("failed"); }
  busy = false; $("#go").disabled = false; $("#q").focus({ preventScroll: true });
}
$("#ask").onsubmit = (e) => { e.preventDefault(); const q = $("#q").value.trim(); if (q && !busy) { past.push(q); at = past.length; $("#q").value = ""; run(q); } };
const past = []; let at = 0;
$("#q").onkeydown = (e) => { if (e.key === "ArrowUp" && at > 0) { $("#q").value = past[--at]; e.preventDefault(); } else if (e.key === "ArrowDown") { at = Math.min(at + 1, past.length); $("#q").value = past[at] || ""; } };

/* ---------------------------------------------------------------- opening */
document.body.classList.add("idle");
for (const t of TRIES) { const b = el("button", "", t); b.onclick = () => run(t); $("#tries").append(b); }
get("/api/live/flash").then(({ board, top }) => {
  const n = $("#now"); if (!n) return;
  if (board.length) { n.append(el("h2", "", "Where people are betting on force")); for (const b of board.slice(0, 6)) {
    const r = el("button", "row"), mv = Math.round(b.day_move * 100); r.append(el("b", "cut", b.country), el("span", "", `${Math.round(b.p * 100)}%`), el("span", mv >= 4 ? "up" : "", mv ? `${mv > 0 ? "+" : ""}${mv} pt` : ""), el("span", "cut", b.question));
    r.onclick = () => run(`is a strike on ${b.country} about to happen`); n.append(r); } }
  if (top.length) { n.append(el("h2", "", "Biggest things on Oracle's map right now")); for (const s of top) { const r = el("button", "row wide"); r.append(el("b", "cut", s.title), el("span", "", s.place)); r.onclick = () => run(`what happened: ${s.title}`); n.append(r); } }
  world.dots(board.filter((b) => b.lat != null).map((b) => [b.lat, b.lon]));
}).catch(() => {});
const ask0 = new URLSearchParams(location.search).get("q"); if (ask0) { $("#q").value = ask0; }
