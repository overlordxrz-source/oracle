"use strict";
/* The live console. Runs after the main script and shares its helpers ($, api, map, S, openInspector...). */
const L = { world: null, movers: { aircraft: [], ships: [] }, local: [], sats: null, sel: null, family: null, replay: null, tour: null, eyes: null, on: {}, seenAlerts: null };

// layer -> [family, colour]. Colour says what kind of thing it is; size and order say how much it matters.
const FAMILY = { conflict: "human", unrest: "human", naval: "sea", maritime: "sea", air: "sea", quake: "nature", fire: "nature", volcano: "nature", storm: "nature", flood: "nature", disaster: "nature", jamming: "system", outage: "system", launch: "system", space: "system" };
const FNAME = { human: "Conflict", nature: "Nature", sea: "Sea & air", system: "Signals" };
const fam = (l) => FAMILY[l] || "system";
const fcol = (l) => css("--f-" + fam(l));
const point = (lon, lat, properties) => ({ type: "Feature", geometry: { type: "Point", coordinates: [lon, lat] }, properties });
const fc = (features) => ({ type: "FeatureCollection", features });
const setSrc = (id, d) => map.getSource(id)?.setData(d);
const nowS = () => Date.now() / 1000;
function ago(t) {
  const s = (Date.now() - (typeof t === "number" ? t * 1000 : Date.parse(t))) / 1000, a = Math.abs(s);
  const v = a < 90 ? "now" : a < 5400 ? Math.round(a / 60) + "m" : a < 129600 ? Math.round(a / 3600) + "h" : Math.round(a / 86400) + "d";
  return s < -90 ? "in " + v : v;
}
const SAT = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="m9 15-3 3-4-4 5-5 4 4M15 9l3-3 4 4-5 5-4-4M9.5 14.5l5-5"/></svg>';
const ring = (lat, lon, km, n = 64) => {
  const out = [], d = km / 6371, la = (lat * Math.PI) / 180, lo = (lon * Math.PI) / 180;
  for (let i = 0; i <= n; i++) {
    const b = (i / n) * 2 * Math.PI, y = Math.asin(Math.sin(la) * Math.cos(d) + Math.cos(la) * Math.sin(d) * Math.cos(b));
    const x = lo + Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(la), Math.cos(d) - Math.sin(la) * Math.sin(y));
    out.push([(x * 180) / Math.PI, (y * 180) / Math.PI]);
  }
  return out;
};
const ahead = (lat, lon, brg, km) => { // dead reckoning
  const d = km / 6371, b = (brg * Math.PI) / 180, la = (lat * Math.PI) / 180, y = Math.asin(Math.sin(la) * Math.cos(d) + Math.cos(la) * Math.sin(d) * Math.cos(b));
  return [lon + (Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(la), Math.cos(d) - Math.sin(la) * Math.sin(y)) * 180) / Math.PI, (y * 180) / Math.PI];
};

// ------------------------------------------------------------------ map layers
function glyph(draw, size = 48) {
  const c = document.createElement("canvas"); c.width = c.height = size;
  const g = c.getContext("2d"); g.translate(size / 2, size / 2); g.scale(size / 24, size / 24); draw(g);
  return g.getImageData(0, 0, size, size);
}
const PLANE = new Path2D("M0-10C.9-10 1.3-8.6 1.3-7V-2.6L10 3v2L1.3 2.4V7L4 9v1.4L0 9.4-4 10.4V9l2.7-2V2.4L-10 5V3l8.7-5.6V-7C-1.3-8.6-.9-10 0-10Z");
const ROTOR = new Path2D("M-1-9h2v8l7 -1v2l-7 0V6l2.6 2v1.5h-7.2V8L-1 6V0l-7 0v-2l7 1Z");
const LAYERS_OF = {
  situations: ["sit-halo", "sit-core", "sit-label"], air: ["mv-trail", "mv-air", "mv-air-label", "orbit-fill", "orbit-line", "loc-air"], ships: ["mv-ship"], fleet: ["fleet-ring", "fleet-label"],
  heat: ["heat"], jam: ["jam"], sats: ["sat-swath", "sat-track", "sat-pt", "sat-label"], night: ["night"], zones: ["zone-line", "zone-label"],
};
const DEFAULT_ON = { situations: 1, air: 1, ships: 1, fleet: 0, heat: 0, jam: 0, sats: 1, night: 1, zones: 1 };

map.on("load", () => {
  map.setProjection({ type: "globe" });
  if (innerWidth > 1180) map.setPadding({ left: 500, right: 0, top: 0, bottom: 0 });
  map.setSky({ "sky-color": "#050505", "horizon-color": "#1c2733", "fog-color": "#050505", "sky-horizon-blend": 0.6, "atmosphere-blend": ["interpolate", ["linear"], ["zoom"], 0, 0.75, 4, 0.4, 6, 0] });
  const rec = (d) => (g) => { g.lineWidth = 2.4; g.strokeStyle = "rgba(0,0,0,.75)"; g.lineJoin = "round"; g.stroke(d); g.fillStyle = "#fff"; g.fill(d); };
  map.addImage("plane", glyph(rec(PLANE)), { pixelRatio: 2 });
  map.addImage("rotor", glyph(rec(ROTOR)), { pixelRatio: 2 });
  map.addImage("sat", glyph((g) => { g.strokeStyle = "#000"; g.lineWidth = 3; g.fillStyle = "#fff"; for (const r of [[-2, -3, 4, 6], [-10, -2, 6, 4], [4, -2, 6, 4]]) { g.strokeRect(...r); } for (const r of [[-2, -3, 4, 6], [-10, -2, 6, 4], [4, -2, 6, 4]]) g.fillRect(...r); }), { pixelRatio: 2 });
  for (const id of ["night", "jam", "heat", "sat", "satpt", "trail", "air", "loc", "ship", "orbit", "fleet", "zone", "sit", "yolo"]) map.addSource("l-" + id, { type: "geojson", data: fc([]) });
  const add = (l, before) => map.addLayer(l, before);
  const T = (extra) => ({ "text-font": ["Open Sans Semibold"], "text-size": 10.5, ...extra });
  const TP = { "text-color": "#e4e4e7", "text-halo-color": "#050505", "text-halo-width": 1.3 };
  add({ id: "night", type: "fill", source: "l-night", paint: { "fill-color": "#000", "fill-antialias": false, "fill-opacity": ["interpolate", ["linear"], ["zoom"], 3, 0.16, 6, 0] } }, "aoi");
  add({ id: "jam", type: "fill", source: "l-jam", paint: { "fill-color": css("--f-system"), "fill-opacity": ["interpolate", ["linear"], ["get", "share"], 0.02, 0.1, 0.3, 0.5] } }, "aoi");
  add({ id: "heat", type: "circle", source: "l-heat", paint: { "circle-color": css("--f-nature"), "circle-opacity": 0.75, "circle-radius": ["interpolate", ["linear"], ["zoom"], 1, ["interpolate", ["linear"], ["get", "w"], 0, 0.7, 300, 2.4], 9, ["interpolate", ["linear"], ["get", "w"], 0, 3, 300, 9]] } }, "aoi");
  add({ id: "sat-swath", type: "fill", source: "l-sat", filter: ["==", ["get", "k"], "swath"], paint: { "fill-color": "#fff", "fill-opacity": 0.14 } }, "aoi");
  add({ id: "sat-track", type: "line", source: "l-sat", filter: ["==", ["get", "k"], "track"], paint: { "line-color": "#fff", "line-opacity": 0.2, "line-width": 1, "line-dasharray": [1, 3] } }, "aoi");
  add({ id: "mv-ship", type: "circle", source: "l-ship", paint: { "circle-color": css("--f-sea"), "circle-opacity": 0.9, "circle-radius": ["interpolate", ["linear"], ["zoom"], 2, 1.1, 8, 3, 13, 6], "circle-stroke-color": "#04121c", "circle-stroke-width": ["interpolate", ["linear"], ["zoom"], 5, 0, 8, 1] } });
  add({ id: "orbit-fill", type: "fill", source: "l-orbit", filter: ["==", ["geometry-type"], "Polygon"], paint: { "fill-color": "#fff", "fill-opacity": 0.05 } });
  add({ id: "orbit-line", type: "line", source: "l-orbit", filter: ["==", ["geometry-type"], "Polygon"], paint: { "line-color": "#fff", "line-opacity": 0.7, "line-width": 1, "line-dasharray": [3, 2] } });
  add({ id: "mv-trail", type: "line", source: "l-trail", layout: { "line-cap": "round" }, paint: { "line-color": "#fff", "line-opacity": 0.35, "line-width": 1.2 } });
  add({ id: "loc-air", type: "symbol", source: "l-loc", minzoom: 5.5, layout: { "icon-image": "plane", "icon-size": 0.55, "icon-rotate": ["get", "track"], "icon-rotation-alignment": "map", "icon-allow-overlap": true }, paint: { "icon-opacity": 0.5 } });
  add({ id: "mv-air", type: "symbol", source: "l-air", layout: { "icon-image": ["match", ["get", "role"], "helicopter", "rotor", "plane"], "icon-size": ["interpolate", ["linear"], ["zoom"], 1, 0.5, 6, 0.85], "icon-rotate": ["get", "track"], "icon-rotation-alignment": "map", "icon-allow-overlap": true, "icon-ignore-placement": true } });
  add({ id: "mv-air-label", type: "symbol", source: "l-air", minzoom: 4, layout: T({ "text-field": ["get", "label"], "text-offset": [0, 1.3], "text-anchor": "top" }), paint: TP });
  add({ id: "fleet-ring", type: "circle", source: "l-fleet", paint: { "circle-radius": 6, "circle-color": "rgba(0,0,0,.5)", "circle-stroke-color": css("--f-sea"), "circle-stroke-width": 2 } });
  add({ id: "fleet-label", type: "symbol", source: "l-fleet", layout: T({ "text-field": ["get", "name"], "text-offset": [0, 1], "text-anchor": "top" }), paint: TP });
  add({ id: "zone-line", type: "line", source: "l-zone", filter: ["==", ["geometry-type"], "Polygon"], paint: { "line-color": "#fff", "line-width": 1.2, "line-opacity": 0.8 } });
  add({ id: "zone-label", type: "symbol", source: "l-zone", filter: ["==", ["geometry-type"], "Point"], layout: T({ "text-field": ["get", "name"], "text-anchor": "bottom" }), paint: TP });
  add({ id: "sat-pt", type: "symbol", source: "l-satpt", layout: { "icon-image": "sat", "icon-size": 0.62, "icon-allow-overlap": true, "icon-ignore-placement": true } });
  add({ id: "sat-label", type: "symbol", source: "l-satpt", minzoom: 2.2, layout: T({ "text-field": ["get", "name"], "text-size": 9.5, "text-offset": [0, 1.2], "text-anchor": "top" }), paint: { ...TP, "text-color": "#a3a3a8" } });
  add({ id: "yolo-box", type: "line", source: "l-yolo", filter: ["==", ["geometry-type"], "Polygon"], paint: { "line-color": colorExpr, "line-width": ["interpolate", ["linear"], ["zoom"], 15, 1, 19, 2.2] } });
  add({ id: "yolo-pt", type: "circle", source: "l-yolo", filter: ["==", ["geometry-type"], "Point"], paint: { "circle-color": "rgba(0,0,0,0)", "circle-radius": 7, "circle-stroke-color": colorExpr, "circle-stroke-width": 2 } });
  const size = ["interpolate", ["linear"], ["get", "score"], 0.05, 3, 0.8, 9];
  add({ id: "sit-halo", type: "circle", source: "l-sit", layout: { "circle-sort-key": ["get", "score"] }, paint: { "circle-color": ["get", "color"], "circle-opacity": ["case", ["get", "sel"], 0.4, 0.2], "circle-radius": ["interpolate", ["linear"], ["get", "score"], 0.05, 6, 0.8, 24] } });
  add({ id: "sit-core", type: "circle", source: "l-sit", layout: { "circle-sort-key": ["get", "score"] }, paint: { "circle-color": ["get", "color"], "circle-radius": size, "circle-stroke-color": ["case", ["get", "sel"], "#fff", "rgba(0,0,0,.7)"], "circle-stroke-width": ["case", ["get", "sel"], 2, 1] } });
  add({ id: "sit-label", type: "symbol", source: "l-sit", layout: T({ "text-field": ["get", "place"], "text-size": 11, "text-offset": [0, 1.3], "text-anchor": "top", "symbol-sort-key": ["-", 0, ["get", "score"]], "text-max-width": 12 }), paint: TP });

  const tip = new maplibregl.Popup({ closeButton: false, closeOnClick: false, offset: 12 });
  const hov = (id, html) => {
    map.on("mousemove", id, (e) => { map.getCanvas().style.cursor = "pointer"; tip.setLngLat(e.lngLat).setHTML(html(e.features[0].properties)).addTo(map); });
    map.on("mouseleave", id, () => { map.getCanvas().style.cursor = ""; tip.remove(); });
  };
  hov("sit-core", (p) => `<div class="hvt">${esc(p.title)}</div><div class="hvs">${esc(p.place)} · ${esc(p.kind)}</div>`);
  hov("mv-air", (p) => `<div class="hvt">${esc(p.label || p.id)}</div><div class="hvs">${esc(p.sub)}</div>`);
  hov("loc-air", (p) => `<div class="hvt">${esc(p.label || p.id)}</div><div class="hvs">${esc(p.sub)}</div>`);
  hov("mv-ship", (p) => `<div class="hvt">${esc(p.name || p.id)}</div><div class="hvs">${esc(p.sub)}</div>`);
  hov("sat-pt", (p) => `<div class="hvt">${esc(p.name)}</div><div class="hvs">${esc(p.sub)}</div>`);
  hov("fleet-ring", (p) => `<div class="hvt">${esc(p.name)}</div><div class="hvs">${esc(p.sub)}</div>`);
  const click = (id, fn) => map.on("click", id, (e) => { if (e.originalEvent._h) return; e.originalEvent._h = 1; fn(e.features[0].properties); });
  click("sit-core", (p) => openSituation(p.id)); click("mv-air", (p) => openTrack(p.id)); click("mv-ship", (p) => openTrack(p.id)); click("fleet-ring", () => setMode("fleet"));
  click("sit-halo", (p) => openSituation(p.id));
  for (const [k, v] of Object.entries(DEFAULT_ON)) toggleLive(k, !!v);
  map.on("moveend", debounce(loadLocal, 400));
  night(); setInterval(night, 60000);
  start();
});

function toggleLive(k, on) {
  L.on[k] = on ?? !L.on[k];
  for (const id of LAYERS_OF[k]) map.getLayer(id) && map.setLayoutProperty(id, "visibility", L.on[k] ? "visible" : "none");
  $(`#layers [data-live="${k}"]`)?.classList.toggle("on", L.on[k]);
  if (L.on[k] && k === "heat" && !L.heat) loadHeat();
  if (L.on[k] && k === "jam" && !L.jam) { L.jam = 1; api("/api/live/jam").then((d) => setSrc("l-jam", d)).catch(() => (L.jam = 0)); }
}
$$("#layers [data-live]").forEach((b) => (b.onclick = () => toggleLive(b.dataset.live)));
async function loadHeat() {
  L.heat = 1;
  try { const d = await api("/api/live/heat?limit=15000"); setSrc("l-heat", fc(d.points.map(([la, lo, w]) => point(lo, la, { w })))); } catch { L.heat = 0; }
}

// ------------------------------------------------------------------ basemaps
const GIBS = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/";
const yday = () => new Date(Date.now() - 30 * 36e5).toISOString().slice(0, 10);
const BASES = {
  sharp: null,
  today: { tiles: () => [`${GIBS}VIIRS_NOAA20_CorrectedReflectance_TrueColor/default/${yday()}/GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpg`], maxzoom: 9, note: () => `The whole planet as VIIRS saw it on ${yday()}, 375 m per pixel` },
  lights: { tiles: () => [`${GIBS}VIIRS_Black_Marble/default/2016-01-01/GoogleMapsCompatible_Level8/{z}/{y}/{x}.png`], maxzoom: 8, note: () => "City lights from orbit (NASA Black Marble, 2016 composite)" },
};
function setBase(k) {
  $$("#basesw button").forEach((b) => b.classList.toggle("on", b.dataset.b === k));
  if (map.getLayer("alt")) map.removeLayer("alt"); if (map.getSource("alt")) map.removeSource("alt");
  const b = BASES[k]; if (!b) return;
  map.addSource("alt", { type: "raster", tiles: b.tiles(), tileSize: 256, maxzoom: b.maxzoom, attribution: "NASA GIBS / ESDIS" });
  map.addLayer({ id: "alt", type: "raster", source: "alt", paint: { "raster-brightness-max": k === "today" ? 0.75 : 1, "raster-opacity": ["interpolate", ["linear"], ["zoom"], b.maxzoom + 1, 1, b.maxzoom + 3, 0] } }, "night");
  toast(esc(b.note()));
}
$$("#basesw button").forEach((b) => (b.onclick = () => setBase(b.dataset.b)));

function night() { // the half of Earth that is dark right now
  const d = Date.now() / 864e5 - 10957.5, r = Math.PI / 180, g = (357.529 + 0.98560028 * d) * r, lam = (280.459 + 0.98564736 * d + 1.915 * Math.sin(g)) * r, eps = 23.439 * r;
  const dec = Math.asin(Math.sin(eps) * Math.sin(lam)) / r, ra = Math.atan2(Math.cos(eps) * Math.sin(lam), Math.cos(lam)) / r;
  const lon0 = ((((ra - (280.46062 + 360.98564737 * d)) % 360) + 540) % 360) - 180, line = [], t = Math.tan((Math.abs(dec) < 0.3 ? 0.3 : dec) * r);
  for (let lo = -180; lo <= 180; lo += 3) line.push([lo, Math.atan(-Math.cos((lo - lon0) * r) / t) / r]);
  const pole = dec > 0 ? -89.9 : 89.9;
  setSrc("l-night", { type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [[...line, [180, pole], [-180, pole], line[0]]] } });
}

// ------------------------------------------------------------------ polling
function start() {
  const every = (fn, ms) => { fn(); setInterval(() => !document.hidden && fn(), ms); };
  every(loadWorld, 15000); every(loadMovers, 10000); every(loadSats, 40 * 60000); every(loadZones, 60000); every(loadLocal, 15000);
  api("/api/live/fleet").then((d) => { L.fleet = d.ships; drawFleet(); if (S.mode === "fleet") renderFleet(); }).catch(() => {});
  setInterval(() => !document.hidden && tick(), 1000);
  if (S.mode === "world") renderWorld();
  const quiet = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let spin = !quiet && map.getZoom() < 3.2;
  const halt = () => (spin = false);
  for (const ev of ["mousedown", "wheel", "touchstart"]) map.getCanvas().addEventListener(ev, halt, { passive: true });
  document.addEventListener("keydown", halt, { once: true }); L.halt = halt;
  let last = performance.now();
  const turn = (t) => { if (!spin) return; if (!document.hidden && t - last > 40) { const c = map.getCenter(); map.jumpTo({ center: [c.lng + ((t - last) / 1000) * 0.9, c.lat] }); last = t; } requestAnimationFrame(turn); };
  requestAnimationFrame(turn);
}
async function loadWorld() {
  if (L.replay) return;
  try { L.world = await api("/api/live/world?limit=150"); L.down = false; } catch { L.down = true; }
  drawSituations(); if (S.mode === "world") renderWorld(); newAlerts();
}
async function loadMovers() {
  if (L.replay) return;
  try { const d = await api("/api/live/movers"); L.movers = d; L.skew = nowS() - d.time; tick(true); } catch {}
}
async function loadLocal() {
  if (map.getZoom() < 6 || L.replay || !L.on.air) { L.local = []; setSrc("l-loc", fc([])); return; }
  const c = map.getCenter().wrap();
  try { L.local = (await api(`/api/live/air?lat=${c.lat.toFixed(3)}&lon=${c.lng.toFixed(3)}&nm=${map.getZoom() < 7.5 ? 220 : 90}`)).aircraft; tick(true); } catch {}
}
async function loadSats() { try { L.sats = await api("/api/live/satellites"); tick(true); } catch {} }

// ------------------------------------------------------------------ motion
const airText = (a) => [a.desc || a.type, a.role && a.role !== "other" ? a.role : "", a.alt_ft ? Math.round(a.alt_ft / 100) * 100 + " ft" : a.ground ? "on the ground" : "", a.kt ? Math.round(a.kt) + " kt" : ""].filter(Boolean).join(" · ");
function placed(a, limit) {
  const dt = Math.min(Math.max(nowS() - (L.skew || 0) - (a.t || nowS()), 0), limit);
  return a.kt > 1 && a.track != null && !a.ground && !L.replay ? ahead(a.lat, a.lon, a.track, (a.kt * 1.852 * dt) / 3600) : [a.lon, a.lat];
}
let beat = 0;
function tick(force) {
  beat++;
  if (!map.getSource("l-air")) return;
  if (L.on.air) {
    const mil = new Set(L.movers.aircraft.map((a) => a.id));
    setSrc("l-air", fc(L.movers.aircraft.map((a) => point(...placed(a, 120), { id: a.id, role: a.role, track: a.track || 0, label: a.call || a.type || a.id, sub: airText(a) }))));
    if (L.local.length) setSrc("l-loc", fc(L.local.filter((a) => !mil.has(a.id)).map((a) => point(...placed(a, 60), { id: a.id, track: a.track || 0, label: a.call || a.type, sub: airText(a) }))));
    if (force || beat % 10 === 0) setSrc("l-trail", fc(L.movers.aircraft.filter((a) => a.trail?.length > 1).map((a) => ({ type: "Feature", properties: { id: a.id }, geometry: { type: "LineString", coordinates: a.trail } }))));
  }
  if (L.on.ships && (force || beat % 5 === 0)) setSrc("l-ship", fc(L.movers.ships.map((a) => point(...placed(a, 900), { id: a.id, name: a.name, sub: [a.kind, a.kt > 0.5 ? a.kt.toFixed(1) + " kt" : "stopped", a.dest ? "for " + a.dest : ""].filter(Boolean).join(" · ") }))));
  if (L.on.sats && L.sats && !L.replay && !L.film) drawSats();
}
function drawSats() {
  const k = (nowS() - L.sats.start) / L.sats.step_s, pts = [], shapes = [];
  for (const s of L.sats.satellites) {
    const i = Math.floor(k); if (i < 0 || i + 1 >= s.path.length) continue;
    const [a, b] = [s.path[i], s.path[i + 1]], f = k - i;
    let dx = b[0] - a[0]; if (dx > 180) dx -= 360; if (dx < -180) dx += 360;
    const lon = a[0] + dx * f, lat = a[1] + (b[1] - a[1]) * f, brg = bearing(a, b);
    pts.push(point(lon, lat, { name: s.name, sub: `${s.family} · ${s.alt_km} km up · sees a ${Math.round(s.swath_km)} km strip` }));
    const c = s.offset_km ? ahead(lat, lon, brg + 90, s.offset_km) : [lon, lat], h = s.swath_km / 2;
    const e = [[-90, 60], [90, 60], [90, -60], [-90, -60]].map(([side, fwd]) => { const p = ahead(c[1], c[0], brg + side, h); return ahead(p[1], p[0], brg, fwd); });
    shapes.push({ type: "Feature", properties: { k: "swath" }, geometry: { type: "Polygon", coordinates: [[...e, e[0]]] } });
    const path = [[lon, lat]]; // the next 25 minutes, unwrapped across the date line
    for (const p of s.path.slice(i + 1, i + 51)) { let x = p[0]; const q = path[path.length - 1][0]; while (x - q > 180) x -= 360; while (x - q < -180) x += 360; path.push([x, p[1]]); }
    shapes.push({ type: "Feature", properties: { k: "track" }, geometry: { type: "LineString", coordinates: path } });
  }
  setSrc("l-satpt", fc(pts)); setSrc("l-sat", fc(shapes));
}
function bearing(a, b) {
  const r = Math.PI / 180, d = (b[0] - a[0]) * r;
  return Math.atan2(Math.sin(d) * Math.cos(b[1] * r), Math.cos(a[1] * r) * Math.sin(b[1] * r) - Math.sin(a[1] * r) * Math.cos(b[1] * r) * Math.cos(d)) / r;
}
function drawSituations() {
  const list = (L.replay ? L.replay.situations : L.world?.situations) || [];
  setSrc("l-sit", fc(list.filter((s) => s.layer !== "space" && (!L.family || fam(s.layer) === L.family)).map((s) => point(s.lon, s.lat, { id: s.id, title: s.title, place: s.score > 0.12 ? s.place.replace(/^\d+ km \w+ of /, "near ") : "", kind: s.label, score: s.score, color: fcol(s.layer), sel: s.id === L.sel }))));
  setSrc("l-orbit", fc((L.replay ? [] : L.world?.orbits || []).map((o) => ({ type: "Feature", properties: { id: o.id }, geometry: { type: "Polygon", coordinates: [ring(o.lat, o.lon, Math.max(o.radius_km, 8))] } }))));
}
function drawFleet() {
  const at = {};
  setSrc("l-fleet", fc((L.fleet || []).map((f) => { const k = `${f.lat},${f.lon}`, n = (at[k] = (at[k] || 0) + 1) - 1; return point(f.lon + n * 1.6, f.lat - n * 1.2, { name: f.name, sub: `${f.status}, ${f.where} · reported ${f.as_of}, not a live position` }); })));
}

// ------------------------------------------------------------------ world feed
const lookLine = (im) => {
  if (!im) return "";
  const next = Object.values(im.passes || {}).filter((p) => p?.likely && Date.parse(p.time) > Date.now()).sort((a, b) => a.time.localeCompare(b.time))[0];
  if (im.status === "confirmed") return `<div class="o hit">${SAT}change confirmed from orbit</div>`;
  if (im.status === "likely") return `<div class="o hit">${SAT}change seen from orbit, one image</div>`;
  if (im.status === "nothing") return `<div class="o">${SAT}satellite sees nothing unusual</div>`;
  if (im.status === "context") return `<div class="o">${SAT}satellite picture of the area</div>`;
  if (im.status === "waiting") return `<div class="o">${SAT}${next ? "next satellite " + ago(next.time) : "waiting for a satellite"}</div>`;
  return "";
};
function renderWorld() {
  const w = L.world, el = $("#wlist"); if (!el) return;
  if (L.down && !w) { el.innerHTML = `<div class="empty">The live engine isn't answering. If you started with ORACLE_LIVE=0 it is switched off.</div>`; return; }
  if (!w) { el.innerHTML = `<div class="empty"><span class="spin"></span>Reading the world. The first picture takes about half a minute.</div>`; return; }
  const src = L.replay ? L.replay.situations : w.situations, by = { human: 0, nature: 0, sea: 0, system: 0 };
  src.forEach((s) => by[fam(s.layer)]++);
  $("#wcounts").innerHTML = Object.entries(FNAME).map(([k, n]) => `<div data-f="${k}" class="${L.family && L.family !== k ? "off" : ""}"><b>${by[k]}</b><span><i class="dot" style="display:inline-block;width:6px;height:6px;margin-right:5px;background:var(--f-${k})"></i>${n}</span></div>`).join("");
  $$("#wcounts div").forEach((d) => (d.onclick = () => { L.family = L.family === d.dataset.f ? null : d.dataset.f; renderWorld(); drawSituations(); }));
  const bad = w.feeds.filter((f) => f.state === "down" && !f.optional).length;
  $("#wstat").innerHTML = `<span class="live-dot ${L.down ? "down" : "beat"}"></span> ${L.down ? "connection lost" : `${w.counts.signals.toLocaleString()} reports, ${w.counts.aircraft} military aircraft, ${w.counts.ships.toLocaleString()} ships${bad ? `, ${bad} feeds down` : ""}`}`;
  $("#stats").innerHTML = `<b>${w.n_situations}</b> situations`;
  const list = src.filter((s) => !L.family || fam(s.layer) === L.family).slice(0, 60);
  const top = el.parentElement.scrollTop;
  const orb = !L.family || L.family === "sea" ? (w.orbits || []) : [];
  el.innerHTML = (list.map((s) => `<div class="sit ${s.id === L.sel ? "sel" : ""}" data-id="${esc(s.id)}"><div class="bar" style="--fc:var(--f-${fam(s.layer)});--h:${Math.round(Math.min(s.score / 0.8, 1) * 100)}%"></div><div style="min-width:0"><h5>${esc(s.title)}</h5><div class="m"><span>${esc(s.place)}${s.independent > 1 ? ` · ${s.independent} independent outlets` : ""}</span><span class="ago">${ago(s.last)}</span></div>${lookLine(s.imagery)}</div></div>`).join("") || `<div class="empty">Nothing of this kind right now.</div>`)
    + (orb.length && !L.replay ? `<h4 class="cap">Aircraft circling</h4>${orb.map((o) => `<div class="row2" data-tr="${esc(o.id)}"><span><b>${esc(o.call || o.type)}</b> ${esc(o.role)} · ${esc(o.place)}</span><span class="r">${o.minutes} min</span></div>`).join("")}` : "")
    + `<h4 class="cap">Feeds</h4><div class="feeds">${w.feeds.map((f) => `<div title="${esc(f.error || "")}"><span class="live-dot ${f.state}"></span><span>${esc(f.label)}</span><span class="n">${f.age_s == null ? "–" : ago(nowS() - f.age_s)}</span></div>`).join("")}</div>${w.learning ? `<p class="empty">Still learning what is normal for each place (${w.baseline_days} of 3 days), so “unusual” is not scored yet.</p>` : ""}`;
  $$("[data-id]", el).forEach((d) => (d.onclick = () => openSituation(d.dataset.id, true)));
  $$("[data-tr]", el).forEach((d) => (d.onclick = () => openTrack(d.dataset.tr, true)));
  el.parentElement.scrollTop = top;
}

// ------------------------------------------------------------------ dossier
function swipe(id, a, b, over) {
  const u = (w) => `/api/live/look/${id}/${w}`;
  return `<div class="swipe" style="--x:50%"><img src="${u("after")}" alt="after">${over ? `<img src="${u("overlay")}" alt="">` : ""}<div class="top"><img src="${u("before")}" alt="before"></div><div class="line"></div><em>${esc(a)}</em><em>${esc(b)}</em></div>`;
}
function armSwipes(el) {
  $$(".swipe", el).forEach((s) => {
    const mv = (e) => { const r = s.getBoundingClientRect(); s.style.setProperty("--x", Math.min(Math.max(((e.clientX - r.left) / r.width) * 100, 0), 100) + "%"); };
    s.onpointerdown = (e) => { s.setPointerCapture(e.pointerId); mv(e); s.onpointermove = mv; }; s.onpointerup = () => (s.onpointermove = null);
  });
  $$(".shot", el).forEach((i) => (i.onclick = () => { $("#lightbox img").src = i.src; $("#lightbox").classList.add("on"); }));
}
function testPlot(t) { // the event against the same test on ordinary days
  const W = 380, H = 44, top = Math.max(t.area_ha, ...t.controls_ha, 1), x = (v) => 6 + Math.sqrt(v / top) * (W - 60);
  return `<svg class="test" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(t.kind)}: ${t.area_ha} ha now, ${t.controls_ha.join(", ")} ha on ordinary days"><line x1="6" x2="${W - 54}" y1="14" y2="14" stroke="rgba(255,255,255,.12)"/>
    ${t.controls_ha.map((c) => `<circle cx="${x(c)}" cy="14" r="4" fill="none" stroke="#8a8a92" stroke-width="1.4"><title>${c} ha on an ordinary day</title></circle>`).join("")}<circle cx="${x(t.area_ha)}" cy="14" r="5.5" fill="${t.seen ? css("--f-human") : "#ededee"}"><title>${t.area_ha} ha after the event</title></circle>
    <text x="6" y="38" fill="#6b6b72" font-size="10" font-family="var(--mono)">○ ordinary days  ● after: ${t.area_ha} ha ${esc(t.kind)}</text></svg>`;
}
function sharpCard(sh) {
  if (!sh) return "";
  const c = sh.census;
  return `<div class="card"><div class="cap">Sharpest free image</div><p>${esc(sh.text || "")}</p>${c?.id ? `<img class="shot" loading="lazy" src="/api/live/look/${esc(c.id)}/after" alt="Sharp image with detections boxed">` : ""}${sh.earlier && sh.difference && Object.keys(sh.difference).length ? `<p>Against ${esc(sh.earlier.date)}: ${Object.entries(sh.difference).map(([k, v]) => `${v > 0 ? "+" : ""}${v} ${esc(k)}`).join(", ")}.</p>` : ""}</div>`;
}
const metre = (n, v) => `<div><span class="cap">${n}</span><b>${pct(v)}</b><div class="meter"><i style="width:${Math.round(v * 100)}%"></i></div></div>`;
const passRows = (ps) => Object.values(ps || {}).filter(Boolean).sort((a, b) => a.time.localeCompare(b.time)).map((p) => `<div class="row2" style="cursor:default"><span><b>${esc(p.satellite)}</b> ${p.family === "sentinel-1" ? "radar, sees through cloud" : "optical"}</span><span class="r">${ago(p.time)} · ${esc(p.time.slice(5, 16).replace("T", " "))}Z</span></div>`).join("");
const actions = (lat, lon, more = "") => `<div class="acts2">${more}<button class="btn sm" data-eyes="${lat},${lon}">Time machine</button><button class="btn sm" data-sharp="${lat},${lon}">Sharpest image + YOLO</button><button class="btn sm" data-fresh="${lat},${lon}" title="Newest clear Sentinel-2 image, sharpened from 10 m to 2.5 m by AI. For viewing, not evidence.">Newest image, sharpened</button><button class="btn sm" data-dmg="${lat},${lon}" title="Radar before and after a date you pick">Damage since…</button><button class="btn sm" data-zone="${lat},${lon}">Watch this area</button></div><div id="extra"></div>`;
function armActions(el) {
  const ll = (b, k) => b.dataset[k].split(",").map(Number);
  $$("[data-eyes]", el).forEach((b) => (b.onclick = () => openEyes(...ll(b, "eyes"))));
  $$("[data-fresh]", el).forEach((b) => (b.onclick = () => freshest(...ll(b, "fresh"))));
  $$("[data-dmg]", el).forEach((b) => (b.onclick = () => { setMode("blast"); $("#bwhere").value = b.dataset.dmg; $("#bdate").focus(); }));
  $$("[data-zone]", el).forEach((b) => (b.onclick = () => addZone(...ll(b, "zone"))));
  $$("[data-sharp]", el).forEach((b) => (b.onclick = async () => {
    const [lat, lon] = ll(b, "sharp"); b.disabled = true;
    try { const { job } = await api("/api/live/sharp", { body: { lat, lon } }); const r = await waitJob(job, "Finding the sharpest image and running YOLO"); const x = $("#extra", el); if (x) { x.innerHTML = sharpCard(r); armSwipes(x); } }
    catch (e) { toast(esc(e.message), true); } finally { b.disabled = false; }
  }));
}
function dossier(title, html) { openInspector(title, html); $("#insp").classList.add("wide"); document.body.classList.add("dossier"); armSwipes($("#ibody")); armActions($("#ibody")); $("#ibody").scrollTop = 0; }
const oldClose = closeInspector; closeInspector = function () { oldClose(); L.sel = null; document.body.classList.remove("dossier"); $("#insp").classList.remove("wide"); drawSituations(); }; $("#iclose").onclick = () => closeInspector();

const DOUBT = { stands: "stands", shaky: "shaky", falls: "falls apart" };
const doubtCard = (q) => !q ? "" : `<div class="card"><div class="cap">The Skeptic<span class="sp"></span><span class="verdict ${q.verdict}">${DOUBT[q.verdict]}</span></div>${q.objections.length ? q.objections.map((o) => `<p>${esc(o.text)}</p>`).join("") : "<p>Oracle tried to break this and found no hole.</p>"}<p style="color:var(--text-3)">What would settle it: ${esc(q.disproof[0].toLowerCase() + q.disproof.slice(1))}</p></div>`;
async function openSituation(id, fly = false) {
  L.halt?.(); L.sel = id; drawSituations(); $$(".sit").forEach((x) => x.classList.toggle("sel", x.dataset.id === id));
  let d; try { d = await api("/api/live/situation/" + encodeURIComponent(id)); } catch (e) { return toast(esc(e.message), true); }
  if (L.sel !== id) return;
  const im = d.imagery, zoom = d.radius_km > 200 ? 4 : d.radius_km > 40 ? 6 : 9;
  if (fly) map.flyTo({ center: [im?.lon ?? d.lon, im?.lat ?? d.lat], zoom, padding: { right: 440, left: innerWidth > 1180 ? 510 : 0 }, duration: 2200 });
  const V = { confirmed: "confirmed", likely: "likely", nothing: "nothing seen", waiting: "waiting", context: "context" };
  const sat = im ? `<div class="card"><div class="cap">Satellite check<span class="sp"></span><span class="verdict ${esc(im.status)}">${esc(V[im.status] || im.status)}</span></div><p>${esc(im.text)}</p>${im.change_id ? swipe(im.change_id, im.before?.[0] ? "before · " + im.before[0] : "before", "after · " + day(im.time), im.status !== "nothing") : ""}${(im.test || []).filter((t) => t.area_ha >= 0.3 || t.seen).map(testPlot).join("")}${im.passes && Object.keys(im.passes).length ? `<div class="cap" style="margin:12px 0 4px">Next free satellites</div>${passRows(im.passes)}` : ""}</div>`
    : d.watchable ? `<div class="card"><div class="cap">Satellite check</div><p>Queued. Oracle works down the list from the top; “Look now” skips the queue.</p></div>` : `<div class="card"><div class="cap">Satellite check</div><p>The reports only place this within ${Math.round(d.radius_km)} km, too vague to point a satellite at.</p></div>`;
  dossier(esc(d.label), `<h2 class="dtitle">${esc(d.title)}</h2><div class="dsub">${esc(d.place)} · first ${ago(d.first)}, latest ${ago(d.last)}${d.radius_km > 3 ? ` · placed within ${Math.round(d.radius_km)} km` : ""}</div>
    <div class="three">${metre("Severity", d.severity)}${metre("Confidence", d.confidence)}${metre("Unusual", d.surprise)}</div>
    <p style="margin:0 0 12px;color:var(--text-2)">${esc(d.why)}</p>
    ${actions(+(im?.lat ?? d.lat).toFixed(4), +(im?.lon ?? d.lon).toFixed(4), `<button class="btn sm pri" id="asksit">Ask Oracle</button><button class="btn sm" id="filmsit">Play as film</button>${d.watchable ? `<button class="btn sm" id="looknow">Look now</button>` : ""}`)}
    ${doubtCard(d.doubt)}${sat}${sharpCard(im?.sharp)}
    ${d.sensors?.length ? `<h4 class="cap">Sensors that agree</h4>${d.sensors.map((x) => `<div class="row2" style="cursor:default">${esc(typeof x === "string" ? x : x.text || x.title || JSON.stringify(x))}</div>`).join("")}` : ""}
    ${d.reports.length ? `<h4 class="cap">Reports (${d.reports.length})</h4>${d.reports.slice(0, 25).map((r) => `<a class="rep" ${/^https?:/.test(r.url || "") ? `href="${esc(r.url)}"` : ""} target="_blank" rel="noopener noreferrer">${esc(r.title)}<small>${esc(r.outlet)} · ${ago(r.time)}</small></a>`).join("")}` : ""}
    ${d.aircraft?.length ? `<h4 class="cap">Military aircraft within 350 km</h4>${d.aircraft.map((a) => `<div class="row2" data-tr="${esc(a.id)}"><span><b>${esc(a.call || a.type || a.id)}</b> ${esc(airText(a))}</span></div>`).join("")}` : ""}
    ${d.nearby?.length ? `<h4 class="cap">Also nearby</h4>${d.nearby.map((n) => `<div class="row2" data-sid="${esc(n.id)}"><span>${esc(n.title)}</span><span class="r">${n.km} km</span></div>`).join("")}` : ""}`);
  const el = $("#ibody");
  $$("[data-tr]", el).forEach((x) => (x.onclick = () => openTrack(x.dataset.tr, true))); $$("[data-sid]", el).forEach((x) => (x.onclick = () => openSituation(x.dataset.sid, true)));
  $("#filmsit").onclick = () => filmSituation(id);
  $("#asksit").onclick = () => ask(`What is happening in ${d.place}? "${d.title}"`);
  $("#looknow")?.addEventListener("click", async (e) => { e.target.disabled = true; try { const { job } = await api(`/api/live/situation/${id}/look`, { method: "POST" }); await waitJob(job, "Checking the satellites"); if (L.sel === id) openSituation(id); } catch (x) { toast(esc(x.message), true); e.target.disabled = false; } });
}
async function openTrack(id, fly = false) {
  L.halt?.();
  let t; try { t = await api("/api/live/track/" + encodeURIComponent(id)); } catch (e) { return toast(esc(e.message), true); }
  if (fly) map.flyTo({ center: [t.lon, t.lat], zoom: 6.5 });
  const ship = t.kind !== undefined, o = t.orbit;
  dossier(ship ? "Ship" : "Aircraft", `<h2 class="dtitle">${esc(t.name || t.call || t.type || id)}</h2><div class="dsub">${esc(t.near)}</div><dl class="kv">${ship ? `<dt>type</dt><dd>${esc(t.kind)}</dd><dt>speed</dt><dd>${(t.kt || 0).toFixed(1)} kt</dd><dt>bound for</dt><dd>${esc(t.dest || "not given")}</dd><dt>MMSI</dt><dd>${esc(id)}</dd>` : `<dt>type</dt><dd>${esc(t.desc || t.type || "unknown")}</dd><dt>role</dt><dd>${esc(t.role)}</dd><dt>altitude</dt><dd>${t.alt_ft ? Math.round(t.alt_ft).toLocaleString() + " ft" : t.ground ? "on the ground" : "–"}</dd><dt>speed</dt><dd>${t.kt ? Math.round(t.kt) + " kt" : "–"}</dd><dt>heading</dt><dd>${t.track != null ? Math.round(t.track) + "°" : "–"}</dd>${t.nac_p != null ? `<dt>GPS quality</dt><dd>${t.nac_p >= 8 ? "good" : `degraded (NACp ${t.nac_p})`}</dd>` : ""}`}<dt>heard</dt><dd>${ago(t.t)}</dd></dl>
    ${o ? `<div class="card"><div class="cap">Holding a pattern</div><p>Circling a ${o.radius_km} km area for <b>${o.minutes} minutes</b>. Tankers, radar planes and sensor aircraft do this; the pattern alone doesn't say why.</p></div>` : ""}`);
}
async function openPoint(lat, lon) {
  L.halt?.();
  let d; try { d = await api(`/api/live/point?lat=${lat.toFixed(4)}&lon=${lon.toFixed(4)}`); } catch (e) { return toast(esc(e.message), true); }
  map.easeTo({ center: [lon, lat], padding: { left: innerWidth > 1180 ? 500 : 0, right: 440 }, duration: 900 });
  const facts = [d.heat.n ? `${d.heat.n} hot spots from orbit in the last day (strongest ${d.heat.max_mw} MW)` : "", d.jam > 0.02 ? `GPS interference: ${pct(d.jam)} of aircraft reported bad positions` : "", d.ships ? `${d.ships} ships broadcasting` : "", d.fleet.length ? `Inside the region reported for ${d.fleet.join(", ")}` : ""].filter(Boolean);
  dossier("Point", `<h2 class="dtitle">${esc(d.place)}</h2><div class="dsub">${lat.toFixed(4)}, ${lon.toFixed(4)} · ${d.sun > 0 ? "daylight" : d.sun > -12 ? "twilight" : "night"} · everything within ${d.radius_km} km</div>${actions(+lat.toFixed(5), +lon.toFixed(5), `<button class="btn sm pri" id="askpt">Ask Oracle</button>`)}
    ${facts.length ? `<div class="card"><div class="cap">Sensors right now</div>${facts.map((f) => `<p>${esc(f)}</p>`).join("")}</div>` : ""}
    <div class="card" id="ptpass"><div class="cap">Next free satellites</div><p><span class="spin"></span></p></div>
    ${d.situations.length ? `<h4 class="cap">Happening here</h4>${d.situations.map((n) => `<div class="row2" data-sid="${esc(n.id)}"><span>${esc(n.title)}</span><span class="r">${n.km} km</span></div>`).join("")}` : ""}
    ${d.aircraft.length ? `<h4 class="cap">Military aircraft within 250 km</h4>${d.aircraft.map((a) => `<div class="row2" data-tr="${esc(a.id)}"><span><b>${esc(a.call || a.type || a.id)}</b> ${esc(airText(a))}</span><span class="r">${a.km} km</span></div>`).join("")}` : ""}
    ${d.history.length ? `<h4 class="cap">Last 14 days (${d.n_history})</h4>${d.history.map((r) => `<a class="rep" ${/^https?:/.test(r.url || "") ? `href="${esc(r.url)}"` : ""} target="_blank" rel="noopener noreferrer">${esc(r.title)}<small>${ago(r.time)} · ${esc(r.source)}</small></a>`).join("")}` : `<p class="empty">Nothing reported here in the last 14 days.</p>`}`);
  const el = $("#ibody");
  $$("[data-tr]", el).forEach((x) => (x.onclick = () => openTrack(x.dataset.tr, true))); $$("[data-sid]", el).forEach((x) => (x.onclick = () => openSituation(x.dataset.sid, true)));
  $("#askpt").onclick = () => ask(`What is happening around ${d.place} (${lat.toFixed(3)}, ${lon.toFixed(3)})?`);
  try { const p = await api(`/api/passes?lat=${lat.toFixed(3)}&lon=${lon.toFixed(3)}&days=6`), first = {}; for (const x of p.passes) if (x.likely !== false) first[x.family] ??= x; const c = $("#ptpass p"); if (c) c.outerHTML = passRows(first) || "<p>None in the next 6 days.</p>"; } catch { $("#ptpass")?.remove(); }
}

// ------------------------------------------------------------------ time machine: every sharp view of a point
async function openEyes(lat, lon) {
  L.halt?.(); closeEyes();
  const t = toast(`<span class="spin"></span>Reading every sharp image ever published here`, false, 0);
  let d; try { d = await api(`/api/live/eyes?lat=${lat}&lon=${lon}`); } catch (e) { return toast(esc(e.message), true); } finally { t.remove(); }
  if (!d.views.length) return toast("No sub-metre image of this spot has been published for free. Sentinel-2 (10 m, every few days) is under Imagery.", true, 7000);
  L.eyes = { ...d, i: d.views.length - 1, play: null };
  document.body.classList.add("eyes"); closeInspector(); L.eyes.sheet = !$("#sheet").classList.contains("hide"); $("#sheet").classList.add("hide");
  setAoiFromPoint(lat, lon); map.flyTo({ center: [lon, lat], zoom: Math.max(map.getZoom(), 17), duration: 1800, padding: { right: 0, left: 0 } });
  showEye(L.eyes.i);
}
function showEye(i) {
  const E = L.eyes; if (!E) return;
  E.i = (i + E.views.length) % E.views.length;
  const v = E.views[E.i], id = "eye" + (E.n = (E.n || 0) + 1);
  const tiles = v.tiles ? [v.tiles] : [`${location.origin}/api/tiles/{z}/{x}/{y}.png?spec=${v.spec}`];
  map.addSource(id, { type: "raster", tiles, tileSize: 256, maxzoom: v.tiles ? 20 : nativeZoom(v.gsd, E.lat), ...(v.bounds ? { bounds: v.bounds } : {}), attribution: esc(v.attribution) });
  map.addLayer({ id, type: "raster", source: id, paint: { "raster-fade-duration": 0 } }, "night");
  const old = E.layer; E.layer = id; // keep the previous view under the new one until it has loaded
  const drop = () => { if (old && map.getLayer(old)) { map.removeLayer(old); map.removeSource(old); } };
  E.drop?.(); E.drop = drop; map.once("idle", () => { drop(); if (E.drop === drop) E.drop = null; });
  $("#eyed").textContent = v.date; $("#eyei").textContent = `${v.dated ? "" : "published · "}${v.gsd ? (v.gsd < 1 ? Math.round(v.gsd * 100) + " cm" : v.gsd + " m") + " per pixel · " : ""}${v.source}${v.platform ? " · " + v.platform : ""}`;
  drawYolo();
  $("#eyeyolo").style.display = v.yolo ? "" : "none";
  const W = 820, t0 = Date.parse(E.views[0].date), t1 = Math.max(Date.now(), t0 + 864e5), x = (t) => 12 + ((t - t0) / (t1 - t0)) * (W - 24), y0 = new Date(t0).getUTCFullYear(), y1 = new Date(t1).getUTCFullYear();
  let g = `<line x1="12" x2="${W - 12}" y1="14" y2="14" stroke="rgba(255,255,255,.14)"/>`;
  const step = Math.ceil((y1 - y0) / 10) || 1;
  for (let y = y0 + 1; y <= y1; y += step) g += `<text x="${x(Date.UTC(y, 0, 1))}" y="42" fill="#6b6b72" font-size="10" text-anchor="middle" font-family="var(--mono)">${y}</text><line x1="${x(Date.UTC(y, 0, 1))}" x2="${x(Date.UTC(y, 0, 1))}" y1="24" y2="29" stroke="rgba(255,255,255,.2)"/>`;
  E.views.forEach((q, k) => (g += `<g data-k="${k}" style="cursor:pointer"><circle cx="${x(Date.parse(q.date))}" cy="14" r="12" fill="transparent"/><circle cx="${x(Date.parse(q.date))}" cy="14" r="${k === E.i ? 6.5 : 4}" fill="${k === E.i ? "#fff" : q.yolo ? css("--f-sea") : "#8a8a92"}"/><title>${esc(q.date)} · ${esc(q.source)}</title></g>`));
  const svg = $("#eyesvg"); svg.setAttribute("viewBox", `0 0 ${W} 46`); svg.innerHTML = g;
  $$("[data-k]", svg).forEach((q) => (q.onclick = () => showEye(+q.dataset.k)));
}
function closeEyes() {
  const E = L.eyes; if (!E) return; setSrc("l-yolo", fc([]));
  clearInterval(E.play); E.drop?.(); if (map.getLayer(E.layer)) { map.removeLayer(E.layer); map.removeSource(E.layer); }
  if (E.sheet) $("#sheet").classList.remove("hide");
  L.eyes = null; document.body.classList.remove("eyes"); $("#eyeplay").textContent = "Play";
}
$("#eyex").onclick = closeEyes; $("#eyeprev").onclick = () => L.eyes && showEye(L.eyes.i - 1); $("#eyenext").onclick = () => L.eyes && showEye(L.eyes.i + 1);
$("#eyeplay").onclick = (e) => { const E = L.eyes; if (!E) return; if (E.play) { clearInterval(E.play); E.play = null; } else E.play = setInterval(() => showEye(E.i + 1), 1800); e.target.textContent = E.play ? "Pause" : "Play"; };
$("#eyeyolo").onclick = async () => {
  const v = L.eyes?.views[L.eyes.i]; if (!v?.scene) return;
  const r = 0.4, dlat = r / 110.574, dlon = r / (111.32 * Math.cos((L.eyes.lat * Math.PI) / 180)); // small enough to be quick on a plain CPU
  const E = L.eyes, bbox = [E.lon - dlon, E.lat - dlat, E.lon + dlon, E.lat + dlat], b = $("#eyeyolo"); setAoi(bbox); b.disabled = true;
  try {
    const { job } = await api("/api/detect", { body: { scene: v.scene, bbox } });
    v.found = await waitJob(job, `YOLO is reading the ${v.date} image`);
    if (L.eyes === E) { drawYolo(); toast(foundText(v), false, 9000); }
  } catch (e) { toast(esc(e.message), true); } finally { b.disabled = false; }
};
const PLURAL = { vessel: "ships and boats", aircraft: "aircraft", helicopter: "helicopters", vehicle: "cars", "large-vehicle": "trucks", "storage-tank": "tanks" };
function foundText(v) {
  const n = {}; v.found.features.forEach((f) => (n[f.properties.cls] = (n[f.properties.cls] || 0) + 1));
  return `${esc(v.date)}: ` + (Object.entries(n).sort((a, b) => b[1] - a[1]).map(([k, c]) => `<b>${c}</b> ${esc(PLURAL[k] || k)}`).join(", ") || "YOLO found nothing");
}
function drawYolo() { // boxes belong to one image, so they only show on that image
  const v = L.eyes?.views[L.eyes.i];
  setSrc("l-yolo", fc((v?.found?.features || []).map((f) => {
    const p = f.properties, [lon, lat] = f.geometry.coordinates; if (!p.length_m || p.axis_deg == null) return f;
    const at = (l, w) => { const q = ahead(lat, lon, p.axis_deg, (l * p.length_m) / 2000); return ahead(q[1], q[0], p.axis_deg + 90, (w * (p.width_m || p.length_m / 3)) / 2000); };
    const c = [at(1, 1), at(1, -1), at(-1, -1), at(-1, 1)];
    return { type: "Feature", properties: { cls: p.cls }, geometry: { type: "Polygon", coordinates: [[...c, c[0]]] } };
  })));
}

// The newest view of anywhere: last clear Sentinel-2 pass, super-resolved to 2.5 m.
async function freshest(lat, lon) {
  L.halt?.();
  const r = 1.2, dlat = r / 110.574, dlon = r / (111.32 * Math.max(Math.cos((lat * Math.PI) / 180), 0.05)), bbox = [lon - dlon, lat - dlat, lon + dlon, lat + dlat];
  toast("Looking for the newest clear pass");
  try {
    const q = new URLSearchParams({ bbox: bbox.join(","), start: new Date(Date.now() - 60 * 864e5).toISOString().slice(0, 10), sources: "sentinel-2", max_cloud: 30, sort: "date", limit: 5 });
    const s = (await api("/api/search?" + q)).scenes[0];
    if (!s) return toast("No clear Sentinel-2 image here in the last 60 days.", true);
    setAoi(bbox); map.flyTo({ center: [lon, lat], zoom: 15, duration: 1500 }); S.scenes = [s]; S.cur = -1; viewScene(0);
    toast(`Sentinel-2, ${esc(hm(s.datetime))}Z, ${ago(s.datetime)} old. Sharpening…`); enhanceScene(s);
  } catch (e) { toast(esc(e.message), true); }
}

// ------------------------------------------------------------------ replay
let rt = null;
$("#rp").oninput = (e) => {
  const back = +e.target.max - +e.target.value; clearTimeout(rt);
  if (back < 0.01) { L.replay = null; $("#replay").classList.remove("past"); $("#rpw").textContent = "LIVE"; loadWorld(); loadMovers(); return; }
  const t = nowS() - back * 3600; $("#replay").classList.add("past"); $("#rpw").textContent = new Date(t * 1000).toISOString().slice(5, 16).replace("T", " ") + "Z";
  rt = setTimeout(async () => {
    try { const d = await api("/api/live/replay?t=" + t); L.replay = { t, situations: d.situations }; L.movers = { aircraft: d.aircraft, ships: [] }; drawSituations(); tick(true); renderWorld(); if (!d.aircraft.length && !d.situations.length) $("#rpw").textContent += " · no record"; } catch {}
  }, 120);
};
api("/api/live/timeline?hours=168").then((d) => { const t = Math.min(d.movers[0] ?? Infinity, d.situations[0] ?? Infinity); if (isFinite(t)) { const h = Math.min(Math.max((nowS() - t) / 3600, 1), 168); $("#rp").max = h; $("#rp").value = h; } }).catch(() => {});

// ------------------------------------------------------------------ watch zones
async function loadZones() {
  try {
    const d = await api("/api/live/zones"); L.zones = d.zones; L.alerts = d.alerts;
    setSrc("l-zone", fc(d.zones.flatMap((z) => { const r = ring(z.lat, z.lon, z.radius_km); return [{ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [r] } }, point(...r[0], { name: z.name })]; })));
    if (S.mode === "watch") renderZones();
  } catch {}
}
async function addZone(lat, lon) {
  L.halt?.();
  const km = +(prompt("Watch how many kilometres around this point?", "100") || 0); if (!(km > 0)) return;
  try { const z = await api("/api/live/zones", { body: { lat, lon, radius_km: Math.min(km, 2000) } }); toast(`Watching ${esc(z.name)}. You'll get an alert when something new happens within ${z.radius_km} km.`); loadZones(); } catch (e) { toast(esc(e.message), true); }
}
function newAlerts() {
  const a = L.world?.alerts || [];
  if (L.seenAlerts) a.filter((x) => !L.seenAlerts.has(x.id)).slice(0, 3).forEach((x) => toast(`<b>${esc(x.zone_name)}</b> · ${esc(x.text)}`, false, 9000));
  if (L.seenAlerts && a.some((x) => !L.seenAlerts.has(x.id))) loadZones();
  L.seenAlerts = new Set(a.map((x) => x.id));
}
function renderZones() {
  const z = L.zones || [], a = L.alerts || [];
  $("#watchlist").innerHTML = (z.length ? z.map((x) => `<div class="item" data-z="${esc(x.id)}"><div class="t"><b>${esc(x.name)}</b><span class="r">${x.alerts}</span></div><div class="m">${x.radius_km} km around ${x.lat.toFixed(2)}, ${x.lon.toFixed(2)} · since ${ago(x.since)}</div><div class="acts"><button class="btn sm" data-del>Stop watching</button></div></div>`).join("") : `<div class="empty">Nothing watched yet. Click anywhere on the globe, then “Watch this area”.</div>`)
    + (a.length ? `<h4 class="cap">Alerts</h4>${a.map((x) => `<div class="row2" data-a="${esc(x.id)}"><span><b>${esc(x.zone_name)}</b> ${esc(x.text)}</span><span class="r">${ago(x.t)}</span></div>`).join("")}` : "");
  $$("[data-z]").forEach((el) => (el.onclick = async (e) => { const x = z.find((q) => q.id === el.dataset.z); if (e.target.dataset.del !== undefined) { await api("/api/live/zones/" + x.id, { method: "DELETE" }).catch(() => {}); return loadZones(); } map.flyTo({ center: [x.lon, x.lat], zoom: Math.max(2, 9.5 - Math.log2(x.radius_km / 20)) }); }));
  $$("[data-a]").forEach((el) => (el.onclick = () => { const x = a.find((q) => q.id === el.dataset.a); if (x.kind === "situation") openSituation(x.ref, true); else map.flyTo({ center: [x.lon, x.lat], zoom: 8 }); }));
}

// ------------------------------------------------------------------ fleet + harbour census
function renderFleet() {
  const f = L.fleet || [];
  $("#fleetlist").innerHTML = f.length ? f.map((s, i) => `<div class="item" data-i="${i}"><div class="t"><b>${esc(s.name)}</b><span class="r">${esc(s.hull)}</span></div><div class="m">${esc(s.status)} · ${esc(s.where)} · reported ${esc(s.as_of)}</div></div>`).join("") + `<p class="empty">From USNI News' weekly tracker. These are reported regions, not live positions.</p>` : `<div class="empty">The fleet tracker hasn't loaded yet.</div>`;
  $$("#fleetlist [data-i]").forEach((e) => (e.onclick = () => { const s = f[+e.dataset.i]; toggleLive("fleet", true); map.flyTo({ center: [s.lon, s.lat], zoom: s.status === "in port" ? 9 : 4.5 }); }));
  if (!$("#harbor").options.length) api("/api/live/harbors").then((h) => { L.harbors = h; $("#harbor").innerHTML = h.map((x) => `<option>${esc(x.name)}</option>`).join(""); }).catch(() => {});
}
$("#berthgo").onclick = async () => {
  const name = $("#harbor").value, h = L.harbors?.find((x) => x.name === name); if (!h) return; $("#berthgo").disabled = true;
  map.flyTo({ center: [h.lon, h.lat], zoom: 14 });
  try {
    const { job } = await api("/api/live/berths", { body: { harbor: name, months: +$("#hmonths").value } }), c = await waitJob(job, `Measuring every hull at ${name}`), k = c.latest;
    const big = k?.hulls.filter((x) => x.cls === "carrier-size").length || 0, img = (d) => `/api/live/berths/${esc(c.id)}/${esc(d)}.png`;
    dossier("Harbour", `<h2 class="dtitle">${esc(name)}</h2><div class="dsub">${c.looks.length} clear Sentinel-2 images</div>${k ? `<div class="card"><div class="cap">Newest clear image, ${esc(k.date)}</div><p><b>${k.hulls.length}</b> hulls${big ? `, <b>${big}</b> of aircraft-carrier size` : ", none of aircraft-carrier size"}. Sizes come from the image; names can't be read at 10 m.</p><img class="shot" id="hshot" src="${img(k.date)}" alt="Harbour with hulls outlined"><div class="cap" id="hdate">${esc(k.date)}</div><input id="hsl" type="range" min="0" max="${c.looks.length - 1}" value="${c.looks.length - 1}" aria-label="Image date"></div>` : ""}
      <h4 class="cap">Berth log, large hulls</h4>${c.timeline.filter((v) => v.length_m >= 150).slice(0, 40).map((v) => `<div class="row2" data-ll="${v.lat},${v.lon}"><span><b>${esc(v.cls)}</b> ${v.length_m} m, berth ${esc(v.berth)}</span><span class="r">${esc(v.first_seen.slice(2))} → ${v.left_before ? esc(v.last_seen.slice(2)) : "still there"}</span></div>`).join("") || `<p class="empty">No hull over 150 m.</p>`}`);
    $("#hsl") && ($("#hsl").oninput = debounce((e) => { const d = c.looks[+e.target.value].date; $("#hshot").src = img(d); $("#hdate").textContent = d; }, 120));
    $$("#ibody [data-ll]").forEach((e) => (e.onclick = () => { const [a, b] = e.dataset.ll.split(",").map(Number); map.flyTo({ center: [b, a], zoom: 16 }); }));
  } catch (e) { toast(esc(e.message), true); } finally { $("#berthgo").disabled = false; }
};

// ------------------------------------------------------------------ tour: Oracle flies you through the top stories
$("#tour").onclick = () => {
  const b = $("#tour"); if (L.tour) { clearInterval(L.tour); L.tour = null; b.textContent = "Tour"; return; }
  const list = (L.world?.situations || []).filter((s) => !L.family || fam(s.layer) === L.family).slice(0, 12); if (!list.length) return;
  let i = 0; const go = () => { if (i >= list.length) { clearInterval(L.tour); L.tour = null; b.textContent = "Tour"; return; } openSituation(list[i++].id, true); };
  b.textContent = "Stop tour"; go(); L.tour = setInterval(go, 11000);
};

// ------------------------------------------------------------------ hooks into the shell
const LIVE_MODES = ["world", "fleet", "watch", "ask", "brief", "trip", "dark", "blast", "clip", "boom", "econ", "odds", "rewind", "space", "radar", "rules"];
const oldMode = setMode;
setMode = function (m, toggle = false) { oldMode(m, toggle); document.body.classList.toggle("world", m === "world"); document.body.classList.toggle("live", LIVE_MODES.includes(m)); if (m === "world") renderWorld(); if (m === "fleet") renderFleet(); if (m === "watch") { renderZones(); loadZones(); } if (toggle || m !== "world") L.halt?.(); };
map.on("click", (e) => { if (e.originalEvent._h) return; if (["world", "watch", "fleet", "brief", "trip", "dark"].includes(S.mode) && !L.eyes && !L.film) { const p = e.lngLat.wrap(); openPoint(p.lat, p.lng); } });
document.addEventListener("keydown", (e) => { if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName) || !L.eyes) return; if (e.key === "ArrowRight") showEye(L.eyes.i + 1); if (e.key === "ArrowLeft") showEye(L.eyes.i - 1); if (e.key === "Escape") closeEyes(); });
$("#lightbox").onclick = () => $("#lightbox").classList.remove("on");
document.body.classList.toggle("world", S.mode === "world"); document.body.classList.toggle("live", LIVE_MODES.includes(S.mode));
