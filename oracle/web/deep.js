"use strict";
/* Space, radar noise, rules. Runs after frontier.js. */
const DP = {}, DLAY = { space: ["space-link", "space-pt", "space-label"], radar: ["radar-fill", "radar-line", "radar-label"] };
map.on("load", () => {
  for (const id of ["space", "radar"]) map.addSource("d-" + id, { type: "geojson", data: fc([]) });
  const T = { "text-font": ["Open Sans Semibold"], "text-size": 10.5 }, P = { "text-color": "#e4e4e7", "text-halo-color": "#050505", "text-halo-width": 1.3 };
  map.addLayer({ id: "radar-fill", type: "fill", source: "d-radar", paint: { "fill-color": "#ededee", "fill-opacity": ["min", 0.55, ["*", 1.4, ["get", "v"]]] } });
  map.addLayer({ id: "radar-line", type: "line", source: "d-radar", paint: { "line-color": ["case", ["==", ["get", "s"], "louder"], css("--s-warning"), "#ededee"], "line-opacity": ["case", ["==", ["get", "s"], "louder"], 0.9, 0.3], "line-width": 1.2 } });
  map.addLayer({ id: "radar-label", type: "symbol", source: "d-radar", layout: { ...T, "text-field": ["get", "label"] }, paint: P });
  map.addLayer({ id: "space-link", type: "line", source: "d-space", filter: ["==", ["geometry-type"], "LineString"], paint: { "line-color": "#ededee", "line-opacity": 0.35, "line-width": 1.2, "line-dasharray": [2, 3] } });
  map.addLayer({ id: "space-pt", type: "circle", source: "d-space", filter: ["==", ["geometry-type"], "Point"], paint: { "circle-radius": 5, "circle-color": ["case", ["get", "hot"], css("--s-warning"), "#ededee"], "circle-stroke-color": "#050505", "circle-stroke-width": 1.5 } });
  map.addLayer({ id: "space-label", type: "symbol", source: "d-space", filter: ["==", ["geometry-type"], "Point"], layout: { ...T, "text-field": ["get", "label"], "text-offset": [0, 1.2], "text-anchor": "top" }, paint: P });
  deepShows(S.mode);
});
function deepShows(m) {
  for (const [k, ids] of Object.entries(DLAY)) ids.forEach((id) => map.getLayer(id) && map.setLayoutProperty(id, "visibility", m === k ? "visible" : "none"));
  const calm = m in DLAY;
  if (calm !== !!DP.calm) { DP.calm = calm; for (const k of ["air", "zones"]) for (const id of LAYERS_OF[k]) if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", calm || !L.on[k] ? "none" : "visible"); }
  if (calm) for (const id of ["sit-label", "sit-halo", "sit-core"]) if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", "none");
}
Object.assign(RUN, { space: loadSpace, radar: loadRadar, rules: loadRules });
const frontMode = setMode;
setMode = function (m, toggle = false) { frontMode(m, toggle); deepShows(m); };

const whenRead = (d) => (d.at ? `Read ${ago(new Date(d.at * 1000).toISOString())} ago.` : "");
/* The latest answer of a slow sense; starts its first run if it never ran. */
async function sense(name, el, wait) {
  let d; try { d = await api("/api/live/sense/" + name); } catch (e) { el.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return null; }
  if (d.at || d.rules) return d;
  el.innerHTML = `<div class="empty"><span class="spin"></span>${wait}</div>`;
  try { DP[name] ??= api("/api/live/sense/" + name, { method: "POST" }).then(({ job }) => waitJob(job, wait)); d = await DP[name]; } catch (e) { el.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return null; } finally { delete DP[name]; }
  if (!d.at) { el.innerHTML = `<div class="empty">That source isn't answering: ${esc(d.error)}</div>`; return null; }
  return d;
}

// ------------------------------------------------------------------ space
const OWNERS = { CIS: "Russia", PRC: "China", US: "USA", JPN: "Japan", EUTE: "Eutelsat", AZER: "Azerbaijan", FR: "France", IND: "India", UK: "UK", GER: "Germany", IT: "Italy", SES: "SES", ITSO: "Intelsat", ISRA: "Israel", SKOR: "South Korea", TURK: "Turkey", AB: "Arabsat", INMA: "Inmarsat", SPN: "Spain", CA: "Canada", AUS: "Australia", IRAN: "Iran", PAKI: "Pakistan", INDO: "Indonesia", ESA: "ESA", LUXE: "Luxembourg", UAE: "UAE", SAUD: "Saudi Arabia", QAT: "Qatar" };
const owner = (c) => OWNERS[c] || c;
const spkind = () => $("#spkind .on").dataset.v;
$$("#spkind button").forEach((b) => (b.onclick = () => { $$("#spkind button").forEach((x) => x.classList.toggle("on", x === b)); loadSpace(); }));
async function loadSpace() {
  const k = spkind(), el = $("#splist"); $("#splaunch").style.display = k === "plumes" ? "block" : "none";
  if (k === "plumes") return loadPlumes();
  const d = await sense("orbits", el, "Reading the orbits of 17,000 satellites"); if (!d || spkind() !== k || S.mode !== "space") return;
  $("#spsub").textContent = `${d.satellites.toLocaleString()} satellites, from public orbits. ${whenRead(d)}`;
  if (k === "pairs") {
    const ps = d.pairs.filter((p) => p.state), at = ps.filter((p) => p.lon != null);
    setSrc("d-space", fc(at.filter((p, i) => at.findIndex((q) => q.a === p.a) === i).map((p) => point(p.lon, 0, { hot: p.min_km < 30, label: p.a }))));
    el.innerHTML = ps.map((p, i) => `<div class="hot" data-s="${i}"><div class="t"><b>${esc(p.a)}, ${esc(owner(p.a_owner))}</b><span class="r">${p.min_km < 10 ? p.min_km.toFixed(0) : Math.round(p.min_km)} km</span></div><div class="m">beside ${esc(p.b)}, ${esc(owner(p.b_owner))}, at closest today${p.speed_ms > 50 ? ". Only passing by" : ""}</div></div>`).join("") + `<p class="empty">${esc(d.note)}</p>`;
    $$("[data-s]", el).forEach((x) => (x.onclick = () => { const p = ps[+x.dataset.s]; if (p.lon != null) map.flyTo({ center: [p.lon, 0], zoom: 3 }); }));
  } else {
    setSrc("d-space", fc(d.moving.map((m) => point(m.lon, 0, { hot: false, label: `${m.name} ${m.deg_per_day > 0 ? "→" : "←"}` }))));
    el.innerHTML = `<h4 class="cap">State satellites changing place</h4>${d.moving.slice(0, 20).map((m) => `<div class="row2" style="cursor:default"><span>${esc(m.name)}</span><span class="r">${Math.abs(m.deg_per_day)}° a day ${m.deg_per_day > 0 ? "east" : "west"}</span></div>`).join("") || `<p class="empty">None today.</p>`}
      <h4 class="cap">Engine burns</h4>${d.burns.slice(0, 40).map((b) => `<div class="row2" style="cursor:default"><span>${esc(b.name)}</span><span class="r">${b.da_m > 0 ? "+" : "−"}${Math.abs(Math.round(b.da_m))} m · ${esc(b.when.slice(0, 10))}</span></div>`).join("") || `<p class="empty">None yet. Oracle keeps every orbit it reads, and needs about a week of them to tell a burn from drift.</p>`}`;
  }
}
async function loadPlumes() {
  if (!$("#spad").options.length) { DP.pads = await api("/api/live/pads"); $("#spad").innerHTML = DP.pads.map((p) => `<option value="${p.key}">${esc(p.name)}</option>`).join(""); }
  setSrc("d-space", fc(DP.pads.map((p) => point(p.lon, p.lat, { hot: false, label: p.name.split(",")[0] }))));
  const d = await sense("plumes", $("#splist"), "Checking the latest launches"); if (!d || spkind() !== "plumes") return;
  $("#spsub").textContent = "Weather satellites see a big rocket's plume for a minute or two. Americas and East Asia.";
  if (!DP.look) $("#splist").innerHTML = (d.seen || []).slice().reverse().map((x) => `<div class="hot" style="cursor:default"><div class="t"><b>${esc(x.title)}</b><span class="r" style="white-space:nowrap">${x.plumes.length ? "seen" : "not seen"}</span></div><div class="m">${ago(x.due)}${x.plumes.length ? ` · ${Math.round(x.plumes[0].vapour_k)}° warmer than the sky around it` : ""}</div></div>`).join("") + `<p class="empty">Many launches fall between two pictures, so “not seen” proves nothing.</p>`;
}
$("#spgo").onclick = () => busy($("#spgo"), async () => {
  const t = $("#swhen").value; if (!t) throw new Error("Give the liftoff time, in UTC.");
  const { job } = await api("/api/live/launch", { body: { pad: $("#spad").value, time: t + ":00Z" } }), d = await waitJob(job, "Reading the weather satellites");
  $("#splist").innerHTML = `<div class="card"><p class="verd">${d.plumes.length ? "Rocket plume seen" : "No plume seen"}</p>${d.plumes.map((p) => `<div class="row2" style="cursor:default"><span>${p.t.slice(11, 19)} UTC, ${Math.round(p.km_from_pad)} km from the pad</span><span class="r">+${Math.round(p.vapour_k)}°</span></div>`).join("") || "<p>It may have fallen between two pictures.</p>"}</div>`;
  setSrc("d-space", fc([point(d.lon, d.lat, { hot: false, label: d.pad }), ...d.plumes.map((p) => point(p.lon, p.lat, { hot: true, label: p.t.slice(11, 19) }))]));
  map.flyTo({ center: [d.lon, d.lat], zoom: 6 });
});

// ------------------------------------------------------------------ radar noise
async function loadRadar() {
  const el = $("#radlist"), d = await sense("radar", el, "Reading three months of radar passes, about a minute"); if (!d || S.mode !== "radar") return;
  const rs = d.regions.filter((r) => r.now != null).sort((a, b) => (b.state === "louder") - (a.state === "louder") || b.now - a.now), top = Math.max(...rs.flatMap((r) => r.readings.map((x) => x.share || 0)), 0.01);
  setSrc("d-radar", fc(rs.map((r) => { const [w, s, e, n] = r.box; return { type: "Feature", properties: { v: r.now, s: r.state, label: `${r.region.replace(/ \(.*/, "")} ${pct(r.now)}` }, geometry: { type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] } }; })));
  const bars = (v) => `<svg viewBox="0 0 ${v.length * 10} 24" preserveAspectRatio="none" style="width:100%;height:24px;display:block;margin:7px 0 4px" role="img" aria-label="Spoiled share, twelve days a bar">${v.map((x, i) => { const h = x.moments ? Math.max(1, (x.share / top) * 24) : 0; return `<rect x="${i * 10}" y="${24 - h}" width="8" height="${h}" fill="#ededee" opacity="${i === v.length - 1 ? 0.95 : 0.4}"><title>to ${x.z}: ${pct(x.share || 0)}</title></rect>`; }).join("")}</svg>`;
  el.innerHTML = rs.map((r, i) => `<div class="hot" data-r="${i}"><div class="t"><b>${esc(r.region)}</b><span class="r" ${r.state === "louder" ? 'style="color:var(--s-warning)"' : ""}>${pct(r.now)}</span></div>${bars(r.readings)}<div class="m">${{ louder: "Louder than usual", quieter: "Quieter than usual", usual: "As usual" }[r.state] || esc(r.state)} · usually ${pct(r.usual)}</div></div>`).join("") + `<p class="empty">Weather radars and radio links count too. A bar is twelve days. ${whenRead(d)}</p>`;
  $$("[data-r]", el).forEach((x) => (x.onclick = () => { const [w, s, e, n] = rs[+x.dataset.r].box; map.fitBounds([[w, s], [e, n]], { padding: 80, duration: 1400 }); }));
}

// ------------------------------------------------------------------ rules
async function loadRules() {
  const el = $("#rulelist"), d = await sense("loop", el, "Working through three years of weeks"); if (!d) return;
  const t = d.tally, sh = d.report.shuffled;
  $("#rulesub").textContent = `Oracle wrote ${t.tried} rules about what follows what. ${t.kept} earned their place, to the week of ${d.week}.`;
  el.innerHTML = `<div class="card"><div class="cap">How far to trust them</div><p>Fed shuffled history, the same loop still keeps about ${Math.round(sh.kept_mean)}. So roughly half of these are luck. Leads, not facts.</p><p>${d.live.forecasts ? `${d.live.forecasts} sealed weekly bets so far.` : "The real test is the bets it seals from now on, one round a week."}</p></div>`
    + (d.next_week.length ? `<h4 class="cap">Next bets</h4>${d.next_week.slice(0, 8).map((n) => `<div class="hot" style="cursor:default"><div class="t"><b>${esc(n.what[0].toUpperCase() + n.what.slice(1))}</b><span class="r">${pct(n.chance)}</span></div><div class="m">${pct(n.plain)} without the rules</div></div>`).join("")}` : "")
    + `<h4 class="cap">Rules that hold</h4>${d.rules.slice(0, 31).map((r) => `<div class="hot" style="cursor:default"><div class="t"><b style="white-space:normal">${esc(r.text.replace(/ is more likely than its own habits say$/, ""))}</b></div><div class="m">True ${r.came_true} times of ${r.fired}. Usual would be ${Math.round(r.usual_would_be)}.</div></div>`).join("")}`;
}
if (["space", "radar", "rules"].includes(S.mode)) { deepShows(S.mode); RUN[S.mode](); }
