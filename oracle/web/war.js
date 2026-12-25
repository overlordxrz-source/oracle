"use strict";
/* War room: 3D ground, and films. A film is a list of shots; each shot moves the camera, says one line and may
   lay satellite pictures on the terrain. Everything shown is data Oracle already holds. Runs after live.js. */
const DEM = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png";
const R = { on3d: false, token: 0, imgs: [], rec: null, now: null };
const wait = (ms) => new Promise((ok) => setTimeout(ok, ms));
const calm = matchMedia("(prefers-reduced-motion: reduce)");

function terrain(on) {
  R.on3d = on;
  if (on && !map.getSource("dem")) map.addSource("dem", { type: "raster-dem", tiles: [DEM], encoding: "terrarium", tileSize: 256, maxzoom: 14, attribution: "Terrain: Mapzen, AWS Open Data" });
  map.setTerrain(on ? { source: "dem", exaggeration: 1.3 } : null);
  $("#t3d").classList.toggle("on", on);
}
$("#t3d").onclick = () => { terrain(!R.on3d); if (!R.now) map.easeTo({ pitch: R.on3d ? 62 : 0, bearing: R.on3d ? 20 : 0, duration: 1200 }); };

// ------------------------------------------------------------------ pictures on the ground
const corners = ([w, s, e, n]) => [[w, n], [e, n], [e, s], [w, s]];
function lay(url, bbox, opacity = 1, fade = 700) {
  const id = "film-" + (R.n = (R.n || 0) + 1);
  map.addSource(id, { type: "image", url, coordinates: corners(bbox) });
  map.addLayer({ id, type: "raster", source: id, paint: { "raster-opacity": 0, "raster-opacity-transition": { duration: fade }, "raster-fade-duration": 0 } }, "night");
  R.imgs.push(id); requestAnimationFrame(() => show(id, opacity));
  return id;
}
const show = (id, o) => map.getLayer(id) && map.setPaintProperty(id, "raster-opacity", o);
function clearImgs() { for (const id of R.imgs) { if (map.getLayer(id)) map.removeLayer(id); if (map.getSource(id)) map.removeSource(id); } R.imgs = []; }
const preload = (urls) => Promise.race([Promise.all(urls.map((u) => new Promise((ok) => { const i = new Image(); i.onload = i.onerror = ok; i.src = u; }))), wait(8000)]);

// ------------------------------------------------------------------ a satellite crossing, drawn as it happened
async function sweep(sat, alive) {
  const P = sat.path, half = sat.swath_km / 2, L_ = [], Q = [], T0 = performance.now(), dur = 5200;
  for (let i = 0; i < P.length; i++) {
    const [lon, lat] = P[i], b = i + 1 < P.length ? bearing(P[i], P[i + 1]) : bearing(P[i - 1], P[i]);
    const c = sat.offset_km ? ahead(lat, lon, b + 90, sat.offset_km) : [lon, lat];
    L_.push(ahead(c[1], c[0], b - 90, half)); Q.push(ahead(c[1], c[0], b + 90, half));
  }
  while (alive()) {
    const k = Math.min((performance.now() - T0) / dur, 1), n = Math.max(2, Math.round(k * (P.length - 1)) + 1), last = P[n - 1];
    setSrc("l-sat", fc([{ type: "Feature", properties: { k: "swath" }, geometry: { type: "Polygon", coordinates: [[...L_.slice(0, n), ...Q.slice(0, n).reverse(), L_[0]]] } }, { type: "Feature", properties: { k: "track" }, geometry: { type: "LineString", coordinates: P } }]));
    setSrc("l-satpt", fc([point(...last, { name: sat.name, sub: "" })]));
    if (k >= 1) break;
    await wait(50);
  }
}

// ------------------------------------------------------------------ the projector
// A shot only starts counting once its ground and pictures are on screen (or after a fair wait on a slow line).
async function settled(alive, max = 9000) {
  const t = performance.now(); await wait(120);
  while (alive() && performance.now() - t < max && !(map.areTilesLoaded() && R.imgs.every((id) => !map.getSource(id) || map.isSourceLoaded(id)))) await wait(120);
}
const SIT = ["zone-line", "zone-label", "sit-halo", "sit-core", "sit-label", "orbit-fill", "orbit-line"];
const F = { cap: $("#fcap"), line: $("#fline"), sub: $("#fsub"), bar: $("#fbar i"), foot: $("#fcredit") };
function say(s) {
  $("#film .words").classList.remove("lit");
  setTimeout(() => { F.cap.textContent = s.cap || ""; F.line.textContent = s.line || ""; F.sub.innerHTML = s.sub || ""; $("#film .words").classList.add("lit"); }, 220);
  R.words = s;
}
async function film(shots, urls = [], again = null) {
  stopFilm(true); L.halt?.(); if (L.tour) $("#tour").click();
  const token = ++R.token, alive = () => token === R.token, was = { on3d: R.on3d, center: map.getCenter(), zoom: map.getZoom(), pad: map.getPadding(), on: { ...L.on } };
  R.now = { was, again }; closeInspector(); closeEyes(); $("#lightbox").classList.remove("on");
  document.body.classList.add("film"); map.setPadding({ left: 0, right: 0, top: 0, bottom: 0 });
  for (const k of ["air", "ships", "heat", "jam", "sats"]) toggleLive(k, k === "sats");
  setSrc("l-sat", fc([])); setSrc("l-satpt", fc([])); L.film = true;
  SIT.forEach((id) => map.setLayoutProperty(id, "visibility", "none"));
  terrain(true); say({ cap: "", line: "" }); await preload(urls);
  const total = shots.reduce((a, s) => a + s.hold + (s.fly ?? 3000), 0); let gone = 0;
  for (const s of shots) {
    if (!alive()) return;
    F.bar.style.width = `${(gone / total) * 100}%`; say(s);
    const fly = calm.matches ? 0 : (s.fly ?? 3000);
    if (s.cam) { map.flyTo({ ...s.cam, duration: fly, essential: true, curve: 1.3 }); await wait(fly * 0.75); }
    if (!alive()) return;
    await wait(s.cam ? fly * 0.25 : 0); await s.stage?.(alive); await settled(alive); if (!alive()) return;
    const t0 = performance.now(), b0 = map.getBearing(), work = s.enter?.(alive);
    while (alive() && performance.now() - t0 < s.hold) {
      if (s.spin && !calm.matches) map.setBearing(b0 + (s.spin * (performance.now() - t0)) / 1000);
      await new Promise((ok) => (document.hidden ? setTimeout(ok, 60) : requestAnimationFrame(ok)));
    }
    await work; if (!alive()) return;
    gone += s.hold + (s.fly ?? 3000);
  }
  F.bar.style.width = "100%"; const rec = R.rec; if (rec) { await wait(600); rec.stop(); }
  if (alive()) $("#film").classList.add("end");
}
function stopFilm(quiet) {
  if (!R.now) return; const w = R.now.was; R.now = null; R.token++;
  if (R.rec) { R.rec.drop = true; R.rec.stop(); }
  clearImgs(); L.film = false; document.body.classList.remove("film"); $("#film").classList.remove("end"); F.bar.style.width = "0";
  for (const [k, v] of Object.entries(w.on)) toggleLive(k, v);
  SIT.forEach((id) => map.setLayoutProperty(id, "visibility", "visible")); if (typeof shows === "function") shows(S.mode);
  terrain(w.on3d); map.setPadding(w.pad); if (!quiet) map.easeTo({ pitch: w.on3d ? 62 : 0, bearing: 0, duration: 800 }); tick(true);
}
$("#filmx").onclick = () => stopFilm(); document.addEventListener("keydown", (e) => { if (e.key === "Escape" && R.now) stopFilm(); });
$("#fagain").onclick = () => { const g = R.now?.again; if (g) { $("#film").classList.remove("end"); g(); } };
$("#frec").onclick = async () => { const g = R.now?.again; if (!g) return; $("#film").classList.remove("end"); record(); g(true); };

// Saves the film as a video: map and words are painted onto one canvas, credits included.
function record() {
  const src = map.getCanvas(), c = document.createElement("canvas"); c.width = 1920; c.height = 1080;
  const g = c.getContext("2d"), draw = () => {
    const k = Math.max(c.width / src.width, c.height / src.height), w = src.width * k, h = src.height * k;
    g.fillStyle = "#050505"; g.fillRect(0, 0, c.width, c.height); g.drawImage(src, (c.width - w) / 2, (c.height - h) / 2, w, h);
    const s = g.createLinearGradient(0, 680, 0, 1080); s.addColorStop(0, "rgba(5,5,5,0)"); s.addColorStop(1, "rgba(5,5,5,.92)"); g.fillStyle = s; g.fillRect(0, 680, c.width, 400);
    const q = R.words || {}; g.fillStyle = "#a3a3a8"; g.font = "500 20px monospace"; g.fillText((q.cap || "").toUpperCase(), 110, 850);
    g.fillStyle = "#fff"; g.font = "600 44px Inter, system-ui, sans-serif"; let y = 910; for (const l of wrap(g, q.line || "", 1500).slice(0, 2)) { g.fillText(l, 110, y); y += 54; }
    g.fillStyle = "#c9c9c9"; g.font = "26px Inter, system-ui, sans-serif"; const t = document.createElement("div"); t.innerHTML = q.sub || ""; for (const l of wrap(g, t.textContent, 1650).slice(0, 2)) { g.fillText(l, 110, y); y += 34; }
    g.fillStyle = "#8a8a92"; g.font = "16px monospace"; g.fillText("ORACLE  ·  " + F.foot.textContent, 110, 1058);
  };
  const type = ["video/mp4;codecs=avc1", "video/webm;codecs=vp9", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t)), parts = [];
  const m = new MediaRecorder(c.captureStream(30), { mimeType: type, videoBitsPerSecond: 14e6 });
  map.on("render", draw); const beat = setInterval(() => map.triggerRepaint(), 33);
  m.ondataavailable = (e) => e.data.size && parts.push(e.data);
  m.onstop = () => {
    map.off("render", draw); clearInterval(beat); $("#film").classList.remove("rec"); if (R.rec?.m === m) R.rec = null;
    if (m.drop || !parts.length) return;
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob(parts, { type })); a.download = `oracle-film-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.${type.startsWith("video/mp4") ? "mp4" : "webm"}`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  };
  const h = { m, stop: () => { m.drop = h.drop; if (m.state !== "inactive") m.stop(); } };
  m.start(1000); setTimeout(() => { R.rec = h; $("#film").classList.add("rec"); }, 0);
}
function wrap(g, text, w) { const out = []; let l = ""; for (const x of text.split(/\s+/)) { if (l && g.measureText(l + " " + x).width > w) { out.push(l); l = x; } else l = l ? l + " " + x : x; } if (l) out.push(l); return out; }

// ------------------------------------------------------------------ scripts
const utc = (t) => new Date(typeof t === "number" ? t * 1000 : t).toISOString().slice(0, 16).replace("T", " ") + " UTC";
const orbitShot = (lat, lon, cap, line, sub) => ({ cam: { center: [lon, lat], zoom: 2.2, pitch: 0, bearing: 0 }, fly: 2200, hold: 3600, cap, line, sub });
const mid = (b) => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
const zoomFor = (b) => Math.min(15.5, Math.log2((360 * innerHeight * 0.9) / (512 * Math.max(b[3] - b[1], 0.002) / Math.cos((b[1] * Math.PI) / 180))));

async function passShot(lat, lon, family, t) {
  try {
    const p = await api(`/api/live/overflight?lat=${lat}&lon=${lon}&family=${encodeURIComponent(family)}&t=${encodeURIComponent(t)}`);
    return { cam: { center: [lon, lat], zoom: 3.6, pitch: 35, bearing: -15 }, hold: 5600, cap: utc(p.time), line: `${p.satellite.name} crosses at ${p.satellite.alt_km} km`, sub: p.satellite.family === "sentinel-1" ? "Its radar sees through night and cloud." : `It sees a strip ${Math.round(p.satellite.swath_km)} km wide.`, enter: (alive) => sweep(p.satellite, alive) };
  } catch { return null; } // older than the orbit data reaches: leave the shot out rather than invent a track
}
// before -> after -> back -> after, then what Oracle marked
function pictures(id, bbox, { before, after, over, text, title }) {
  const u = (w) => `/api/live/look/${id}/${w}`, cam = { center: mid(bbox), zoom: zoomFor(bbox), pitch: 52, bearing: 15 }; let a;
  const shots = [
    { cam, hold: 3600, spin: 1.5, cap: before, line: "Before", stage: () => { lay(u("before"), bbox); } },
    { hold: 5200, fly: 0, spin: 1.5, cap: after, line: "After", stage: () => { a = lay(u("after"), bbox); }, enter: async (alive) => { for (const o of [0, 1]) { await wait(1700); if (alive()) show(a, o); } } },
  ];
  if (over) shots.push({ hold: 5600, fly: 0, spin: 1.5, cap: "What changed", line: title, sub: text, stage: () => { lay(u("overlay"), bbox); } });
  return { shots, urls: ["before", "after", ...(over ? ["overlay"] : [])].map(u) };
}
async function filmSituation(id, rec) {
  let d; try { d = await api("/api/live/situation/" + encodeURIComponent(id)); } catch (e) { return toast(esc(e.message), true); }
  const im = d.imagery, lat = im?.lat ?? d.lat, lon = im?.lon ?? d.lon, urls = [], shots = [orbitShot(lat, lon, d.label, d.title, `${esc(d.place)} · ${utc(d.first)}`)];
  const reps = [...d.reports].sort((a, b) => a.time - b.time || String(a.time).localeCompare(b.time)), seen = new Set(), pick = reps.filter((r) => !seen.has(r.outlet) && !seen.has(r.title) && seen.add(r.outlet) && seen.add(r.title)).slice(0, 3), z = d.radius_km > 200 ? 4.2 : d.radius_km > 40 ? 7 : 10.5;
  pick.forEach((r, i) => shots.push({ ...(i ? { fly: 0 } : { cam: { center: [lon, lat], zoom: z, pitch: 60, bearing: -25 }, fly: 4200 }), hold: 3600, spin: 1.6, cap: `${r.outlet} · ${utc(r.time)}`, line: r.title, sub: i === 0 ? d.reports.length > 1 ? `One of ${d.reports.length} reports` : "The only report" : "" }));
  if (im?.change_id && im.bbox) {
    const p = im.time && im.source ? await passShot(lat, lon, im.source, im.time) : null; if (p) shots.push(p);
    const x = pictures(im.change_id, im.bbox, { before: im.before?.[0] || "", after: day(im.time), over: im.status !== "nothing", title: im.status === "confirmed" ? "Change confirmed from orbit" : "Change seen from orbit", text: esc(im.text) }); shots.push(...x.shots); urls.push(...x.urls);
  }
  shots.push({ cam: { center: [lon, lat], zoom: Math.max(z - 3, 3), pitch: 30, bearing: 0 }, hold: 5000, cap: "Where it stands", line: im?.status === "nothing" ? "The satellite sees nothing unusual" : `${pct(d.confidence)} sure it happened as reported`, sub: esc(d.why) });
  if (rec) record(); film(shots, urls, (r) => filmSituation(id, r));
}
async function filmBlast(b, rec) {
  const [lon, lat] = mid(b.bbox), top = b.blobs[0], fam_ = await passShot(lat, lon, "sentinel-1", b.after[b.after.length - 1]);
  const x = pictures(b.id, b.bbox, { before: `Radar, average of ${b.before} passes`, after: `Radar, ${b.after[0]} to ${b.after[b.after.length - 1]}`, over: b.damaged_ha > 0, title: b.seen ? `About ${Math.round(b.damaged_ha)} hectares of buildings changed for good` : "No lasting damage stands out", text: `The same test on ordinary days found ${b.quiet_ha.map(Math.round).join(", ")} ha.` });
  const shots = [orbitShot(lat, lon, "Blast radar", b.label, utc(b.event)), ...(fam_ ? [fam_] : []), ...x.shots];
  if (b.seen && top) shots.push({ cam: { center: [top.lon, top.lat], zoom: 15.4, pitch: 62, bearing: 60 }, hold: 6000, spin: 3, cap: "Hardest hit", line: `${top.area_ha} hectares around ${top.lat.toFixed(4)}, ${top.lon.toFixed(4)}`, sub: "Ten metre radar: it finds collapsed and heavily damaged buildings, not broken windows." });
  if (rec) record(); film(shots, x.urls, (r) => filmBlast(b, r));
}
function filmBrief(b, rec) {
  const shots = [orbitShot(b.questions[0]?.lat ?? 20, b.questions[0]?.lon ?? 30, "Morning brief", `${b.questions.length} open question${b.questions.length === 1 ? "" : "s"} from the night`, utc(b.at))];
  for (const q of b.questions) shots.push({ cam: { center: [q.lon, q.lat], zoom: q.kind === "hotspot" ? 4.6 : 8.5, pitch: 55, bearing: -20 }, fly: 4200, hold: 7000, spin: 1.3, cap: q.title, line: q.ask, sub: q.explanations.slice(0, 3).map((e) => `<b>${pct(e.share)}</b> ${esc(e.text)}`).join("<br>") });
  if (b.tolls.length) shots.push({ cam: { center: [35, 18], zoom: 2, pitch: 0, bearing: 0 }, hold: 6000, cap: "Chance of 100 or more killed in the next 14 days", line: b.tolls.slice(0, 3).map((t) => `${t.name} ${pct(t.p100)}`).join("   "), sub: "" });
  if (rec) record(); film(shots, [], (r) => filmBrief(b, r));
}
