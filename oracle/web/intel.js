"use strict";
/* Morning brief, tripwire, dark ships, damage, clip check. Runs after live.js and war.js. */
const I = { clip: null, blast: null };
map.on("load", () => {
  for (const id of ["dark", "trip"]) map.addSource("i-" + id, { type: "geojson", data: fc([]) });
  const T = { "text-font": ["Open Sans Semibold"], "text-size": 10.5 }, P = { "text-color": "#e4e4e7", "text-halo-color": "#050505", "text-halo-width": 1.3 };
  map.addLayer({ id: "trip-fill", type: "fill", source: "i-trip", filter: ["==", ["geometry-type"], "Polygon"], paint: { "fill-color": css("--f-human"), "fill-opacity": ["interpolate", ["linear"], ["get", "p"], 0, 0.02, 1, 0.38] } }, "sit-halo");
  map.addLayer({ id: "trip-label", type: "symbol", source: "i-trip", filter: ["==", ["geometry-type"], "Point"], layout: { ...T, "text-field": ["get", "label"], "symbol-sort-key": ["-", 0, ["get", "p"]] }, paint: P });
  map.addLayer({ id: "dark-path", type: "line", source: "i-dark", filter: ["==", ["geometry-type"], "LineString"], paint: { "line-color": css("--f-human"), "line-width": 1.5, "line-dasharray": [2, 2] } });
  map.addLayer({ id: "dark-pt", type: "circle", source: "i-dark", filter: ["==", ["geometry-type"], "Point"], paint: {
    "circle-color": ["match", ["get", "status"], "dark", css("--f-human"), "broadcasting", css("--f-sea"), "ghost", "rgba(0,0,0,0)", "rgba(160,160,165,.5)"],
    "circle-stroke-color": ["match", ["get", "status"], "ghost", css("--f-system"), "#050505"], "circle-stroke-width": ["match", ["get", "status"], "ghost", 2, 1],
    "circle-radius": ["interpolate", ["linear"], ["zoom"], 5, ["match", ["get", "status"], "dark", 3.4, ["ghost", "broadcasting"], 2.5, 1.5], 10, ["match", ["get", "status"], "dark", 8, ["ghost", "broadcasting"], 6, 3.6]] } });
  map.addLayer({ id: "dark-label", type: "symbol", source: "i-dark", minzoom: 8, filter: ["in", ["get", "status"], ["literal", ["dark", "ghost"]]], layout: { ...T, "text-field": ["get", "label"], "text-offset": [0, 1.1], "text-anchor": "top" }, paint: P });
  shows(S.mode);
});
const LAY = { trip: ["trip-fill", "trip-label"], dark: ["dark-path", "dark-pt", "dark-label"] };
function shows(m) { for (const [k, ids] of Object.entries(LAY)) ids.forEach((id) => map.getLayer(id) && map.setLayoutProperty(id, "visibility", m === k ? "visible" : "none")); for (const id of ["sit-label", "sit-halo", "sit-core"]) if (map.getLayer(id)) map.setLayoutProperty(id, "visibility", m === "trip" || m === "dark" ? "none" : "visible"); if (map.getLayer("mv-ship") && !L.film) map.setLayoutProperty("mv-ship", "visibility", m === "dark" || !L.on.ships ? "none" : "visible"); }
const RUN = { brief: loadNights, trip: loadTrip, dark: loadWaters, blast: () => {}, clip: () => {} };
const liveMode = setMode;
setMode = function (m, toggle = false) { liveMode(m, toggle); shows(m); RUN[m]?.(); };
map.on("click", (e) => { if (e.originalEvent._h || L.film || L.eyes) return; const box = { blast: "#bwhere", clip: "#cwhere" }[S.mode]; if (box) { const p = e.lngLat.wrap(); $(box).value = `${p.lat.toFixed(4)}, ${p.lng.toFixed(4)}`; setAoiFromPoint(p.lat, p.lng); } });
async function spot(text) { // "lat, lon" or the name of a place
  const m = text.match(/^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$/); if (m) return { lat: +m[1], lon: +m[2], label: text.trim() };
  if (!text.trim()) throw new Error("Give a place: click the map, or type lat,lon or a name."); 
  const g = await api("/api/geocode?q=" + encodeURIComponent(text)); return { lat: g.center[0], lon: g.center[1], label: g.name };
}
const busy = async (b, fn) => { b.disabled = true; try { return await fn(); } catch (e) { toast(esc(e.message), true, 8000); } finally { b.disabled = false; } };

// ------------------------------------------------------------------ morning brief
const whyRows = (q) => q.explanations.map((e, i) => `<div class="why"><b>${pct(e.share)}</b><span class="${i ? "" : "first"}">${esc(e.text)}</span><div class="range"><i style="width:${e.share * 100}%${i ? ";opacity:.45" : ""}"></i></div></div>`).join("");
async function loadNights() {
  let d; try { d = await api("/api/live/night"); } catch { return; }
  const b = d.nights[0], el = $("#nightlist"); I.brief = b; $("#nightplay").disabled = !b; $("#nstatus").innerHTML = d.working ? `<span class="spin"></span>${esc(d.working)}` : b ? `Written ${ago(b.at)} ago · next one on its own at ${d.hour}:00` : `Runs on its own at ${d.hour}:00 while Oracle is on`;
  if (!b) { el.innerHTML = `<div class="empty">No brief yet.</div>`; return; }
  el.innerHTML = (b.prose ? `<div class="card"><p>${esc(b.prose).replace(/\n+/g, "<br><br>")}</p></div>` : "")
    + b.questions.map((q, i) => `<div class="hot" data-q="${i}"><div class="t"><b>${esc(q.title)}</b></div><div class="m">${esc(q.ask)}</div>${whyRows(q)}<details class="more"><summary>Evidence and what would settle it</summary>${q.evidence.map((e) => `<p class="note">${esc(e.text)}</p>`).join("")}${q.note ? `<p class="note">${esc(q.note)}</p>` : ""}<p class="note"><b>To settle it:</b> ${esc(q.settle)}</p></details></div>`).join("")
    + (b.movers.length ? `<h4 class="cap">Moved most in a week</h4>${b.movers.map((m) => `<div class="row2" style="cursor:default"><span>${esc(m.name)}</span><span class="r">${pct(m.was)} → ${pct(m.now)}</span></div>`).join("")}` : "")
    + (b.dark.length ? `<h4 class="cap">Dark ships</h4>${b.dark.map((x) => `<p class="note" style="padding:0 14px"><b>${esc(x.name)}</b> ${esc(x.text)}</p>`).join("")}` : "")
    + `<p class="empty">The shares rank the explanations against each other. They come from written-down judgement, not from measured odds.</p>`;
  $$("[data-q]", el).forEach((x) => (x.onclick = (e) => { if (e.target.closest("details")) return; const q = b.questions[+x.dataset.q]; if (q.kind === "event" && L.world?.situations.some((s) => s.id === q.ref)) openSituation(q.ref, true); else map.flyTo({ center: [q.lon, q.lat], zoom: q.kind === "hotspot" ? 5 : 11 }); }));
}
$("#nightgo").onclick = () => busy($("#nightgo"), async () => { const { job } = await api("/api/live/night", { method: "POST" }); const t = setInterval(loadNights, 4000); try { await waitJob(job, "Working through the open questions"); } finally { clearInterval(t); loadNights(); } });
$("#nightplay").onclick = () => I.brief && filmBrief(I.brief);

// ------------------------------------------------------------------ tripwire
function calib(rep) { // said against happened: on the diagonal is honest
  const W = 352, H = 186, x = (v) => 40 + v * (W - 60), y = (v) => H - 34 - v * (H - 50), c = rep.toll["100"].calibration;
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Forecast against outcome for 100 or more killed: ${c.map((q) => `said ${pct(q.said)}, happened ${pct(q.happened)}`).join("; ")}">
    ${[0, 0.5, 1].map((v) => `<line x1="${x(0)}" x2="${x(1)}" y1="${y(v)}" y2="${y(v)}" stroke="rgba(255,255,255,.07)"/><text x="34" y="${y(v) + 3}" text-anchor="end" fill="#8a8a92" font-size="10">${pct(v)}</text><text x="${x(v)}" y="${H - 20}" text-anchor="middle" fill="#8a8a92" font-size="10">${pct(v)}</text>`).join("")}
    <line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="rgba(255,255,255,.28)" stroke-dasharray="3 4"/>
    <polyline points="${c.map((q) => `${x(q.said)},${y(q.happened)}`).join(" ")}" fill="none" stroke="#ededee" stroke-width="2"/>${c.map((q) => `<circle cx="${x(q.said)}" cy="${y(q.happened)}" r="4.5" fill="#ededee" stroke="#0d0d0e" stroke-width="2"><title>said ${pct(q.said)}, happened ${pct(q.happened)}, ${q.n.toLocaleString()} forecasts</title></circle>`).join("")}
    <text x="${x(1)}" y="${H - 5}" text-anchor="end" fill="#8a8a92" font-size="10">what it said →</text><text x="${x(0) + 6}" y="12" fill="#8a8a92" font-size="10">↑ how often it happened</text></svg>`;
}
async function loadTrip() {
  const el = $("#triplist"); if (!I.trip) el.innerHTML = `<div class="empty"><span class="spin"></span>Reading 29 hotspots</div>`;
  let d; try { d = I.trip = await api("/api/live/tripwire"); } catch (e) { el.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  $("#tripsub").textContent = `Chance of 100 or more killed in the next ${d.horizon_days} days. News to ${d.until}, deaths known to ${d.deaths_until}.`;
  setSrc("i-trip", fc(d.hotspots.flatMap((r) => { const [w, s, e, n] = r.bbox; return [{ type: "Feature", properties: { p: r.p100 }, geometry: { type: "Polygon", coordinates: [[[w, s], [e, s], [e, n], [w, n], [w, s]]] } }, point(r.lon, r.lat, { p: r.p100, label: `${r.name} ${pct(r.p100)}` })]; })));
  const t = d.report.toll["100"], k = d.report.alarm;
  el.innerHTML = d.hotspots.map((r, i) => { const m = Math.round((r.p100 - r.p100_week_ago) * 100); return `<div class="hot" data-h="${i}"><div class="t"><b>${esc(r.name)}</b><span class="r">${pct(r.p100)}</span></div><div class="range"><i style="width:${r.p100 * 100}%"></i></div><div class="tl"><span>25+ <b>${pct(r.p25)}</b></span><span>400+ <b>${pct(r.p400)}</b></span><span>${Math.abs(m) >= 3 ? `${m > 0 ? "up" : "down"} ${Math.abs(m)} points in a week` : "steady"}</span></div>${r.unusual.map((o) => `<div class="odd">${esc(o.text)}</div>`).join("")}</div>`; }).join("")
    + `<h4 class="cap">Its record</h4><div class="card"><p>Replayed day by day from ${esc(d.report.tested[0])} to ${esc(d.report.tested[1])}, never shown the future. The closer to the dashed line, the more its percentages can be trusted.</p>${calib(d.report)}<p>Error score ${t.brier} against ${t.brier_base_rate} for always saying the average (lower is better).</p></div>
      <div class="card"><div class="cap">Sudden wars</div><p>The yellow notes alone are a <b>weak alarm</b>. They ranked a place in the top three the day before ${k.top3_day_before} of ${k.onsets} sudden escalations; luck gives ${Math.round(k.luck * k.onsets)}.</p>${d.report.famous.map((f) => `<div class="row2" style="cursor:default"><span>${esc(f.what)} <span class="m" style="color:var(--muted)">${esc(f.day)}</span></span><span class="r" style="color:${f.rank_day_before <= 3 ? "var(--ok)" : "var(--muted)"}">${f.rank_day_before <= 3 ? "#" + f.rank_day_before + " the day before" : "missed, #" + f.rank_day_before}</span></div>`).join("")}</div>`;
  $$("[data-h]", el).forEach((x) => (x.onclick = () => { const r = d.hotspots[+x.dataset.h]; map.fitBounds([[r.bbox[0], r.bbox[1]], [r.bbox[2], r.bbox[3]]], { padding: 60, duration: 1600 }); }));
}

// ------------------------------------------------------------------ dark ships
const dkN = () => +$("#dkpass .on").dataset.v;
$$("#dkpass button").forEach((b) => (b.onclick = () => $$("#dkpass button").forEach((x) => x.classList.toggle("on", x === b))));
async function loadWaters() {
  let w; try { w = I.waters = await api("/api/live/waters"); } catch { return; }
  $("#darklist").innerHTML = w.map((x) => { const h = x.last?.hunts[0], c = h?.counts; return `<div class="hot" data-w="${x.key}"><div class="t"><b>${esc(x.name)}</b><span class="r">${h ? (h.heard ? `${c.dark} dark` : "no AIS then") : ""}</span></div><div class="m">${esc(x.why)}</div>${h ? `<div class="m" style="color:var(--text-2)">${esc(h.text)}</div>` : ""}<div class="acts"><button class="btn sm" data-hunt="${x.key}">${h ? "Hunt again" : "Hunt"}</button></div></div>`; }).join("")
    + `<div class="card"><div class="keys"><span><i style="background:var(--f-human);height:8px;width:8px;border-radius:50%"></i>dark</span><span><i style="background:var(--f-sea);height:8px;width:8px;border-radius:50%"></i>broadcasting</span><span><i style="border:2px solid var(--f-system);height:9px;width:9px;border-radius:50%"></i>claims to be here, radar sees nothing</span></div><p style="margin-top:10px">Dark isn't guilty. Warships, fishing boats and broken transmitters are silent too. A ship can only be called dark if Oracle was recording broadcasts when the radar passed, so leave it running. The Finnish waters work without a key; the others need a free aisstream.io key.</p></div>`;
  $$("[data-hunt]").forEach((b) => (b.onclick = (e) => { e.stopPropagation(); busy(b, async () => { const { job } = await api(`/api/live/waters/${b.dataset.hunt}?passes=${dkN()}`, { method: "POST" }); const r = await waitJob(job, "Measuring every hull in the radar image"); await loadWaters(); drawHunt(r); }); }));
  $$("[data-w]").forEach((x) => (x.onclick = () => { const q = w.find((v) => v.key === x.dataset.w); if (q.last) drawHunt(q.last); else map.flyTo({ center: [q.lon, q.lat], zoom: 8 }); }));
}
function drawHunt(d) {
  const h = d.hunts[0], tag = { dark: "silent", broadcasting: "broadcasting", fixed: "always there: platform, rock or turbine", small: "too faint to judge", unknown: "nothing to compare with", echo: "radar echo" };
  setSrc("i-dark", fc([...h.hulls.map((x) => point(x.lon, x.lat, { status: x.status, label: `${Math.round(x.length_m)} m`, sub: `${Math.round(x.length_m)} m hull · ${tag[x.status]}${x.ship?.name ? " · " + x.ship.name : ""}` })), ...h.ghosts.map((g) => point(g.lon, g.lat, { status: "ghost", label: g.name || g.mmsi, sub: "broadcasting from here, but radar sees no ship" })),
    ...d.followed.map((t) => ({ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: t.path.map((p) => p.slice(0, 2)) } }))]));
  const [w, s, e, n] = h.bbox; map.fitBounds([[w, s], [e, n]], { padding: 40, duration: 1800 });
}
{ const tip = new maplibregl.Popup({ closeButton: false, closeOnClick: false, offset: 10 });
  map.on("mousemove", "dark-pt", (e) => tip.setLngLat(e.lngLat).setHTML(`<div class="hvs">${esc(e.features[0].properties.sub)}</div>`).addTo(map)); map.on("mouseleave", "dark-pt", () => tip.remove());
  map.on("click", "dark-pt", (e) => { e.originalEvent._h = 1; const [lon, lat] = e.features[0].geometry.coordinates; map.flyTo({ center: [lon, lat], zoom: 13 }); }); }

// ------------------------------------------------------------------ damage
$("#bdate").max = new Date().toISOString().slice(0, 10);
$("#bgo").onclick = () => busy($("#bgo"), async () => {
  const p = await spot($("#bwhere").value), date = $("#bdate").value; if (!date) throw new Error("Pick the day it happened.");
  map.flyTo({ center: [p.lon, p.lat], zoom: 13.4 });
  const { job } = await api("/api/live/blast", { body: { lat: p.lat, lon: p.lon, date: date + "T12:00:00Z" } }), b = await waitJob(job, "Comparing months of radar passes"); b.label = p.label; I.blast = b; renderBlast();
});
function renderBlast() {
  const b = I.blast; if (!b) return;
  $("#blastlist").innerHTML = `<div class="card"><p class="verd">${b.seen ? `About ${Math.round(b.damaged_ha)} hectares of buildings changed for good` : "No lasting damage stands out"}</p><p>${esc(b.text)}</p>${swipe(b.id, "before", `${b.after[0]} on`, b.damaged_ha > 0)}${testPlot({ kind: "of buildings changed", area_ha: b.damaged_ha, controls_ha: b.quiet_ha, seen: b.seen })}<div class="acts2"><button class="btn sm pri" id="bfilm">Play as film</button><button class="btn sm" id="bmap">Show on the map</button></div></div>
    <h4 class="cap">Hardest hit</h4>${b.blobs.slice(0, 10).map((x) => `<div class="row2" data-ll="${x.lat},${x.lon}"><span>${x.lat.toFixed(4)}, ${x.lon.toFixed(4)}</span><span class="r">${x.area_ha} ha</span></div>`).join("") || `<p class="empty">Nothing above the ordinary.</p>`}<p class="empty">Radar at 10 m finds collapsed and heavily damaged blocks. It misses broken windows, light damage and single small houses, and building sites can look like damage.</p>`;
  const el = $("#blastlist"); armSwipes(el); $("#bfilm").onclick = () => filmBlast(b);
  $("#bmap").onclick = (e) => { if (R.imgs.length) { clearImgs(); e.target.textContent = "Show on the map"; return; } lay(`/api/live/look/${b.id}/overlay`, b.bbox, 0.9); map.fitBounds([[b.bbox[0], b.bbox[1]], [b.bbox[2], b.bbox[3]]], { padding: 30 }); e.target.textContent = "Take it off"; };
  $$("[data-ll]", el).forEach((x) => (x.onclick = () => { const [la, lo] = x.dataset.ll.split(",").map(Number); openEyes(la, lo); }));
}

// ------------------------------------------------------------------ clip check
function takeClip(f) { if (!f) return; I.clip = f; $("#cname").textContent = `${f.name}, ${(f.size / 1e6).toFixed(1)} MB`; $("#cgo").disabled = false; }
$("#cfile").onchange = (e) => takeClip(e.target.files[0]);
for (const [ev, on] of [["dragover", 1], ["dragleave", 0], ["drop", 0]]) $("#cdrop").addEventListener(ev, (e) => { e.preventDefault(); $("#cdrop").classList.toggle("over", !!on); if (ev === "drop") takeClip(e.dataTransfer.files[0]); });
$("#cgo").onclick = () => busy($("#cgo"), async () => {
  const q = new URLSearchParams({ name: I.clip.name }), t = $("#cwhen").value;
  if ($("#cwhere").value.trim()) { const p = await spot($("#cwhere").value); q.set("lat", p.lat); q.set("lon", p.lon); }
  if (t) { q.set("when", t + ":00Z"); q.set("exact", !$("#cday").checked); }
  if ($("#cshadow").value) q.set("shadow", $("#cshadow").value);
  const { job } = await api("/api/live/clip?" + q, { method: "POST", raw: I.clip }); renderClip(await waitJob(job, "Checking the file, light, weather and hills"));
});
function renderClip(c) {
  const sky = c.checks.find((k) => k.name === "skyline" && k.data.terrain), pl = (l) => l.map(([x, y]) => `${x * 100},${y * 100}`).join(" ");
  $("#cliplist").innerHTML = `<div class="card"><p class="verd">${esc(c.verdict)}</p><div class="pic"><img src="${c.thumb}" alt="Frame from the clip">${sky ? `<svg viewBox="0 0 100 100" preserveAspectRatio="none"><polyline points="${pl(sky.data.line)}" fill="none" stroke="#fff" stroke-width="1.5" vector-effect="non-scaling-stroke"/><polyline points="${pl(sky.data.terrain)}" fill="none" stroke="#fab219" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>` : ""}</div>${sky ? `<div class="keys"><span><i style="background:#fff"></i>skyline in the picture</span><span><i style="background:#fab219"></i>real hills at the claimed place</span></div>` : ""}
    ${c.checks.map((k) => `<div class="ck"><div><div class="n">${esc(k.name)}</div><div class="v ${k.status}">${{ fits: "fits", contradicts: "contradicts", unclear: "can't tell", note: "for you to judge" }[k.status]}</div></div><p>${esc(k.text)}</p></div>`).join("")}</div><p class="empty">Oracle never says a clip is genuine. The best result is that nothing contradicts the claim. The footage is deleted from Oracle after the check; only a fingerprint stays, to catch reuse.</p>`;
}
if (RUN[S.mode]) RUN[S.mode]();
