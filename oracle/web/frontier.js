"use strict";
/* Shockwave, economy, odds, rewind. Runs after intel.js. */
const FR = { boom: null, econ: {}, plants: null };
map.on("load", () => {
  for (const id of ["boom", "econ", "rewind"]) map.addSource("f-" + id, { type: "geojson", data: fc([]) });
  const T = { "text-font": ["Open Sans Semibold"], "text-size": 10.5 }, P = { "text-color": "#e4e4e7", "text-halo-color": "#050505", "text-halo-width": 1.3 };
  map.addLayer({ id: "boom-area", type: "fill", source: "f-boom", filter: ["==", ["get", "k"], "area"], paint: { "fill-color": css("--f-human"), "fill-opacity": 0.14 } });
  map.addLayer({ id: "boom-wave", type: "line", source: "f-boom", filter: ["==", ["get", "k"], "wave"], paint: { "line-color": css("--f-human"), "line-width": 1.6, "line-opacity": 0.75 } });
  map.addLayer({ id: "boom-pt", type: "circle", source: "f-boom", filter: ["==", ["geometry-type"], "Point"], paint: { "circle-radius": ["match", ["get", "k"], "src", 6, 3.5], "circle-color": ["match", ["get", "k"], "src", css("--f-human"), "#ededee"], "circle-opacity": ["match", ["get", "k"], "src", 1, 0.8], "circle-stroke-color": "#050505", "circle-stroke-width": 1 } });
  map.addLayer({ id: "boom-label", type: "symbol", source: "f-boom", filter: ["==", ["geometry-type"], "Point"], layout: { ...T, "text-field": ["get", "label"], "text-offset": [0, 1.1], "text-anchor": "top" }, paint: P });
  map.addLayer({ id: "econ-link", type: "line", source: "f-econ", filter: ["==", ["geometry-type"], "LineString"], paint: { "line-color": "#ededee", "line-opacity": 0.28, "line-width": 1.2, "line-dasharray": [2, 3] } });
  map.addLayer({ id: "econ-pt", type: "circle", source: "f-econ", filter: ["==", ["geometry-type"], "Point"], paint: { "circle-radius": ["get", "r"], "circle-color": ["match", ["get", "s"], "down", css("--f-human"), "up", css("--f-sea"), "cold", css("--f-human"), "running", "#ededee", "rgba(160,160,165,.45)"], "circle-opacity": 0.85, "circle-stroke-color": "#050505", "circle-stroke-width": 1 } });
  map.addLayer({ id: "econ-label", type: "symbol", source: "f-econ", filter: ["==", ["geometry-type"], "Point"], layout: { ...T, "text-field": ["get", "label"], "text-offset": [0, 1.2], "text-anchor": "top" }, paint: P });
  map.addLayer({ id: "rewind-pt", type: "circle", source: "f-rewind", paint: { "circle-radius": ["+", 3, ["*", 6, ["get", "sev"]]], "circle-color": "#fab219", "circle-opacity": 0.75, "circle-stroke-color": "#050505", "circle-stroke-width": 1 } });
  frontShows(S.mode);
});
const FLAY = { boom: ["boom-area", "boom-wave", "boom-pt", "boom-label"], econ: ["econ-link", "econ-pt", "econ-label"], rewind: ["rewind-pt"] };
function frontShows(m) {
  for (const [k, ids] of Object.entries(FLAY)) ids.forEach((id) => map.getLayer(id) && map.setLayoutProperty(id, "visibility", m === k ? "visible" : "none"));
  // live aircraft and watch zones would read as results here
  const calm = m === "boom" || m === "econ";
  if (calm !== FR.calm) { FR.calm = calm; for (const k of ["air", "zones"]) for (const id of LAYERS_OF[k]) if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", calm || !L.on[k] ? "none" : "visible"); }
  if (FLAY[m]) for (const id of ["sit-label", "sit-halo", "sit-core"]) if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", "none");
}
Object.assign(RUN, { boom: () => {}, econ: loadEcon, odds: loadOdds, rewind: loadRewind });
const intelMode = setMode;
setMode = function (m, toggle = false) { intelMode(m, toggle); frontShows(m); };
const signed = (v) => `${v > 0 ? "+" : "−"}${Math.abs(Math.round(v * 100))}%`;

// ------------------------------------------------------------------ shockwave
const KNOWN = [["Beirut port, 2020", "33.95, 35.40", "2020-08-04T15:05"], ["Nord Stream, 2022", "54.80, 15.60", "2022-09-26T00:06"], ["Toropets depot, 2024", "56.50, 31.70", "2024-09-18T00:55"]];
$("#hknown").innerHTML = KNOWN.map((k, i) => `<span class="chip" data-k="${i}">${k[0]}</span>`).join("");
$$("#hknown .chip").forEach((c) => (c.onclick = () => { const k = KNOWN[+c.dataset.k]; $("#hwhere").value = k[1]; $("#hwhen").value = k[2]; $("#hgo").click(); }));
$$("#hmin button").forEach((b) => (b.onclick = () => $$("#hmin button").forEach((x) => x.classList.toggle("on", x === b))));
map.on("click", (e) => { if (S.mode !== "boom" || e.originalEvent._h) return; const p = e.lngLat.wrap(); $("#hwhere").value = `${p.lat.toFixed(4)}, ${p.lng.toFixed(4)}`; });
$("#hgo").onclick = () => busy($("#hgo"), async () => {
  const p = await spot($("#hwhere").value), t = $("#hwhen").value; if (!t) throw new Error("Give a rough time, in UTC.");
  map.flyTo({ center: [p.lon, p.lat], zoom: 5.4 });
  const { job } = await api("/api/live/listen", { body: { lat: p.lat, lon: p.lon, time: t + ":00Z", minutes: +$("#hmin .on").dataset.v } });
  FR.boom = await waitJob(job, "Listening to every open station around it"); renderBoom(p);
});
function renderBoom(p) {
  const h = FR.boom, el = $("#boomlist"), far = Math.max(60, ...h.heard_by.map((s) => s.km));
  el.innerHTML = `<div class="card"><p class="verd">${h.found ? `Heard at ${h.time.slice(11, 19)} UTC` : "Nothing heard"}</p>${h.found ? `<div class="tl" style="margin-bottom:10px"><span>magnitude <b>${h.magnitude ?? "?"}</b></span><span>likely within <b>${Math.round(h.error_km)} km</b></span><span>stations <b>${h.heard_by.length}/${h.listened}</b></span></div>` : ""}<p>${esc(h.text)}</p>${h.found ? `<div class="acts2" style="margin-top:12px"><button class="btn sm pri" id="hplay">Play the wave</button><button class="btn sm" id="hdam">Look for damage there</button></div>` : ""}</div>
    ${h.found && h.air?.arrays.length ? `<div class="card"><div class="cap">Through the air</div><p>${h.air.heard ? `Microphones heard it too: ${h.air.arrays.filter((a) => a.p < .05).map((a) => `${esc(a.array)}, ${Math.round(a.km)} km away`).join("; ")}.` : "The microphone arrays in reach heard nothing special. The wind decides that, so it proves little."}</p></div>` : ""}
    ${h.heard_by.length && h.found ? `<h4 class="cap">Who felt it</h4>${h.heard_by.slice(0, 14).map((s) => `<div class="row2" style="cursor:default"><span>${esc(s.station)}</span><span class="r">${s.km} km</span></div>`).join("")}` : ""}
    <p class="empty">Only big blasts carry this far: depots, ports, the largest bombs. Shells and drones are far too small. War zones often have few open stations, so read the magnitude it could have heard.</p>`;
  if (!h.found) return setSrc("f-boom", fc([]));
  const base = [{ type: "Feature", properties: { k: "area" }, geometry: { type: "Polygon", coordinates: [ring(h.lat, h.lon, Math.max(h.error_km, 3))] } }, point(h.lon, h.lat, { k: "src", label: `M ${h.magnitude ?? "?"}` }), ...h.heard_by.map((s) => point(s.lon, s.lat, { k: "sta", label: s.station.split(".")[1] }))];
  setSrc("f-boom", fc(base)); map.fitBounds([[h.lon - far / 70, h.lat - far / 111], [h.lon + far / 70, h.lat + far / 111]], { padding: 40, duration: 1600 });
  $("#hplay").onclick = () => { cancelAnimationFrame(FR.raf); const t0 = performance.now(), T = far / 8 + 8; const step = (n) => { const s = (n - t0) / 1000 * 12, on = s < T && S.mode === "boom"; setSrc("f-boom", fc(on ? [...base, ...[8.04, 4.47].map((v) => ({ type: "Feature", properties: { k: "wave" }, geometry: { type: "LineString", coordinates: ring(h.lat, h.lon, Math.max(v * s, 1)) } }))] : base)); if (on) FR.raf = requestAnimationFrame(step); }; FR.raf = requestAnimationFrame(step); };
  $("#hdam").onclick = () => { $("#bwhere").value = `${h.lat.toFixed(4)}, ${h.lon.toFixed(4)}`; $("#bdate").value = h.time.slice(0, 10); setMode("blast"); };
}

// ------------------------------------------------------------------ economy
const ekind = () => $("#ekind .on").dataset.v;
$$("#ekind button").forEach((b) => (b.onclick = () => { $$("#ekind button").forEach((x) => x.classList.toggle("on", x === b)); loadEcon(); }));
async function loadEcon() {
  const k = ekind(), el = $("#econlist"); $("#eplant").style.display = k === "plants" ? "flex" : "none";
  if (k === "plants") { $("#esub").textContent = "Steelworks, smelters and flares, judged by their own heat from orbit."; return FR.plants ? renderPlants() : (setSrc("f-econ", fc([])), (el.innerHTML = `<div class="empty">Name a country. Oracle reads five years of heat for every plant in it and says which went cold, and when.</div>`)); }
  if (!FR.econ[k]) { el.innerHTML = `<div class="empty"><span class="spin"></span>Reading seven years of ship counts</div>`; try { FR.econ[k] = await api("/api/live/ripple?kind=" + k); } catch (e) { el.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; } }
  if (ekind() !== k) return;
  const d = FR.econ[k], off = Object.fromEntries(d.off_normal.map((r) => [r.strait, r])), at = d.where;
  $("#esub").textContent = `Ships through the world's straits to ${d.until}, against each one's own past year.`;
  setSrc("f-econ", fc([...d.links.filter((x) => at[x.from] && at[x.to]).map((x) => ({ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: [at[x.from], at[x.to]].map(([la, lo]) => [lo, la]) } })), ...Object.entries(at).map(([n, [la, lo]]) => { const r = off[n]; return point(lo, la, { s: r ? (r.change < 0 ? "down" : "up") : "ok", r: r ? 5 + 12 * Math.min(Math.abs(r.change), 1) : 2.5, label: r ? `${n} ${signed(r.change)}` : "" }); })]));
  el.innerHTML = (d.off_normal.map((r) => `<div class="hot" data-s="${esc(r.strait)}"><div class="t"><b>${esc(r.strait)}</b><span class="r">${signed(r.change)}</span></div><div class="m">${Math.round(r.now)} a day against ${Math.round(r.usual)} usual, for ${r.weeks} week${r.weeks > 1 ? "s" : ""}</div>${r.linked.map((x) => `<div class="m" style="color:var(--text-2)">${x.r > 0 ? "Has moved with" : "Has moved against"} ${esc(x.from === r.strait ? x.to : x.from)}</div>`).join("")}</div>`).join("") || `<div class="empty">No strait is far from its own normal.</div>`)
    + `<h4 class="cap">Tied together</h4>${d.links.map((x) => `<div class="row2" style="cursor:default"><span>${esc(x.from)} and ${esc(x.to)}</span><span class="r">${x.r > 0 ? "together" : "opposite"} ${Math.abs(x.r).toFixed(2)}</span></div>`).join("") || `<p class="empty">None beyond chance.</p>`}<p class="empty">Learned from ${d.weeks} weeks of counts. A tie is a habit of the past, not proof that one causes the other. Source: ${esc(d.source)}.</p>`;
  $$("[data-s]", el).forEach((x) => (x.onclick = () => { const p = at[x.dataset.s]; if (p) map.flyTo({ center: [p[1], p[0]], zoom: 4.5 }); }));
}
$("#ego").onclick = () => busy($("#ego"), async () => { const c = $("#ecountry").value.trim(); if (!c) throw new Error("Name a country."); const { job } = await api("/api/live/pulse", { body: { country: c } }); FR.plants = await waitJob(job, "Reading five years of heat"); renderPlants(true); });
$("#ecountry").onkeydown = (e) => e.key === "Enter" && $("#ego").click();
const heartbeat = (b) => `<svg viewBox="0 0 ${b.length * 5} 24" preserveAspectRatio="none" style="width:100%;height:24px;display:block;margin:7px 0 4px" role="img" aria-label="Days seen glowing, by month">${b.map((v, i) => `<rect x="${i * 5}" y="${23 - v / 31 * 22}" width="3.6" height="${Math.max(v / 31 * 22, 0.7)}" fill="${v ? "#c9c9ce" : "rgba(255,255,255,.18)"}"/>`).join("")}</svg>`;
function renderPlants(fly) {
  const d = FR.plants, el = $("#econlist"), shown = d.sites.filter((r) => r.state !== "unreadable"), c = d.counts;
  $("#esub").textContent = d.until ? `${d.country}, ${d.from} to ${d.until}: ${c.cold} cold, ${c.running} running, ${c.unreadable} too faint to judge.` : d.note;
  setSrc("f-econ", fc(d.sites.map((r) => point(r.lon, r.lat, { s: r.state, r: r.state === "cold" ? 7 : r.state === "running" ? 4.5 : 2.5, label: r.state === "cold" ? `${r.name || r.place} · ${r.last_seen}` : "" }))));
  el.innerHTML = shown.map((r, i) => `<div class="hot" data-p="${i}"><div class="t"><b>${esc(r.name || r.place)}</b><span class="r" ${r.state === "cold" ? 'style="color:var(--s-warning)"' : ""}>${r.state}</span></div>${heartbeat(r.beat)}<div class="m">${r.name ? esc(r.place) + " · " : ""}${r.state === "cold" ? `last glow ${r.last_seen}` : `glows ${pct(r.usual_share)} of days`}</div></div>`).join("") + `<p class="empty">${esc(d.note)} In a war zone, fires can look like a working furnace.</p>`;
  $$("[data-p]", el).forEach((x) => (x.onclick = () => { const r = shown[+x.dataset.p]; map.flyTo({ center: [r.lon, r.lat], zoom: 12 }); }));
  if (fly && d.sites.length) { const la = d.sites.map((r) => r.lat), lo = d.sites.map((r) => r.lon); map.fitBounds([[Math.min(...lo), Math.min(...la)], [Math.max(...lo), Math.max(...la)]], { padding: 60, maxZoom: 7, duration: 1600 }); }
}

// ------------------------------------------------------------------ odds
async function loadOdds() {
  const el = $("#oddslist"); let d; try { d = await api("/api/live/odds"); } catch (e) { el.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  if (!d.at) { el.innerHTML = `<div class="empty"><span class="spin"></span>Waiting for the first prices</div>`; clearTimeout(FR.odt); FR.odt = setTimeout(() => S.mode === "odds" && loadOdds(), 5000); return; }
  const s = d.score, all = [...d.jumps, ...d.questions.filter((q) => !d.jumps.some((j) => j.id === q.id))];
  const row = (q) => `<div class="hot" data-id="${esc(q.id)}"><div class="t"><b>${esc(q.question)}</b><span class="r">${pct(q.p)}</span></div><div class="range"><i style="width:${q.p * 100}%"></i></div><div class="tl"><span>${esc(q.by)}</span>${Math.abs(q.day_move) >= 0.01 ? `<span style="color:${Math.abs(q.day_move) >= 0.08 ? "var(--s-warning)" : "inherit"}">${signed(q.day_move)} in a day</span>` : ""}${q.oracle ? `<span>Oracle <b>${pct(q.oracle.oracle)}</b></span>` : ""}${q.ends ? `<span>to ${esc(q.ends.slice(0, 10))}</span>` : ""}</div>${q.oracle ? `<div class="m" style="margin-top:5px">${esc(q.oracle.why)}</div>` : q.p <= 0.02 || q.p >= 0.98 ? "" : `<div class="acts2" style="margin-top:9px"><button class="btn sm" data-f="${esc(q.id)}">Oracle's own number</button></div>`}</div>`;
  $("#osub").textContent = `What prediction markets say about the world, and what Oracle says without looking. Read ${ago(d.at)} ago.`;
  el.innerHTML = `<div class="card"><div class="cap">The score</div><p>${s.enough ? `After ${s.closed} answered questions, error score Oracle <b>${s.oracle}</b>, market <b>${s.market}</b>. Lower is better.` : `${s.closed} of Oracle's questions answered so far, ${s.open} waiting. <b>No verdict before ${s.need}.</b> Until then, trust the market more.`}</p></div>`
    + (d.jumps.length ? `<h4 class="cap">Moved since yesterday</h4>${d.jumps.map(row).join("")}` : "") + `<h4 class="cap">Most traded</h4>${d.questions.filter((q) => !d.jumps.some((j) => j.id === q.id)).map(row).join("")}<p class="empty">Read-only. Oracle never trades. Its first number for a question is sealed in the black box before the answer is known, and that one is scored.</p>`;
  $$("[data-f]", el).forEach((b) => (b.onclick = (e) => { e.stopPropagation(); busy(b, async () => { const { job } = await api("/api/live/odds/" + encodeURIComponent(b.dataset.f), { method: "POST" }); await waitJob(job, "Weighing the evidence, price hidden"); loadOdds(); }); }));
  $$("[data-id]", el).forEach((x) => (x.onclick = () => { const q = all.find((v) => v.id === x.dataset.id); if (q?.lat != null) map.flyTo({ center: [q.lon, q.lat], zoom: 4.5 }); }));
}

// ------------------------------------------------------------------ rewind
async function loadRewind() {
  let h; try { h = await api("/api/live/blackbox"); } catch (e) { $("#rwlist").innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  FR.box = h; if (!h.entries) { $("#rwlist").innerHTML = `<div class="empty">The record starts when Oracle runs. Nothing is in it yet.</div>`; return; }
  seekBox();
}
const boxTime = () => { const v = +$("#rwt").value / 1000, h = FR.box; return new Date(h.from_ms + v * (Math.max(h.to_ms, h.from_ms + 1000) - h.from_ms) + (v === 1 ? 1000 : 0)); };
$("#rwt").oninput = () => { if (!FR.box?.entries) return; $("#rwstat").textContent = boxTime().toISOString().slice(0, 16).replace("T", " ") + " UTC"; clearTimeout(FR.rwt); FR.rwt = setTimeout(seekBox, 220); };
async function seekBox() {
  const t = boxTime(), n = (FR.seek = (FR.seek || 0) + 1); let d; try { d = await api("/api/live/blackbox/at?t=" + encodeURIComponent(t.toISOString())); } catch (e) { toast(esc(e.message), true); return; }
  if (n !== FR.seek) return;
  $("#rwstat").textContent = `${t.toISOString().slice(0, 16).replace("T", " ")} UTC · ${d.signals.toLocaleString()} signals known · ${d.entries.toLocaleString()} entries in all`;
  setSrc("f-rewind", fc(d.situations.map((s) => point(s.lon, s.lat, { sev: s.severity }))));
  $("#rwlist").innerHTML = d.situations.slice(0, 60).map((s, i) => `<div class="hot" data-r="${i}"><div class="t"><b>${esc(s.title)}</b><span class="r">${pct(s.confidence)}</span></div><div class="m">${esc(s.place)} · known since ${new Date(s.known_ms).toISOString().slice(5, 16).replace("T", " ")}${s.rev ? ` · version ${s.rev + 1}` : ""}</div></div>`).join("") || `<div class="empty">Oracle had pieced nothing together by then.</div>`;
  $$("[data-r]").forEach((x) => (x.onclick = () => { const s = d.situations[+x.dataset.r]; map.flyTo({ center: [s.lon, s.lat], zoom: 5.5 }); }));
}
$("#rwcheck").onclick = () => busy($("#rwcheck"), async () => { const c = (await api("/api/live/blackbox?check=true")).check; toast(c.ok ? `All ${c.checked.toLocaleString()} entries are as they were written.` : `The record was changed at or before entry ${c.broken_at}.`, !c.ok, 7000); });
if (["boom", "econ", "odds", "rewind"].includes(S.mode)) { frontShows(S.mode); RUN[S.mode](); }
