"""Oracle Agent: ask a question; it investigates with Oracle's own tools and answers with evidence.

    oracle ask "what changed at Palm Jebel Ali this month?"
    oracle ask "are there large ships loitering off Fujairah?"

With Claude (``pip install "oracle-osint[llm]"`` + ``ANTHROPIC_API_KEY`` or an ``ant auth
login`` profile) the model plans the investigation, calls tools (geocode, imagery
search, ship/object/change detection, tracks, events, orbit predictions, AIS...), reads
the results, decides what to check next, and stops when the question is answered. A
manual tool loop (no hidden framework) keeps every step visible as a live trace.

Every investigation starts with a scan: a fixed, instant look at the live world picked by
the question's own words. It costs no tokens, and it means that whatever happens to the
model afterwards (rate limit, bad key, no network) there is already evidence to answer from.

Free and local models (Groq, Ollama, any OpenAI-compatible server) go through
``oracle.llm``, with a short prompt and only the tools the question needs, so a whole
investigation fits a free tier's ~8,000 tokens a minute.

Without an LLM, a deterministic playbook runs the same tools in a fixed order chosen by
keywords in the question and writes a templated answer, so the feature works offline.

Provenance: every tool result is registered as numbered evidence (``tools.Evidence``,
kinds observation / derived / reference). Answers must cite it as [E3]; after the
answer, Oracle checks each citation exists and reports cited/uncited evidence.

Boundary: Oracle works at the level of objects and places (ships, aircraft, vehicles as
counts and tracks, construction, floods). It does not identify or follow individual
people or private vehicles, read licence plates, or link imagery to personal identity,
and both modes refuse such questions up front.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import llm
from .plain import proper, route
from .store import Store
from .tools import TOOLS, Toolbox, ToolError

MODEL = "claude-opus-5-5"
MAX_TOOL_CALLS = 20
MAX_TURNS = 40

SYSTEM_PROMPT = """You are Oracle, an imagery-intelligence analyst with direct, tool-based access to an \
open-source satellite monitoring system. A user asks a question about a place or activity; you investigate \
with the tools and answer with evidence.

What the system can see:
- Sentinel-2: 10 m optical, every 2-5 days, blocked by cloud. Sentinel-1: 10 m radar, day/night, through \
cloud, every 6-12 days. Landsat: 30 m. At 10 m a 300 m carrier and a 300 m tanker look alike: vessels can be \
counted, measured (+/- ~20 m), and judged underway from wakes, but not typed or named.
- Sub-metre imagery exists only in places: Maxar open data (disaster events), NAIP (USA), sparse Umbra/Capella \
radar. Esri Wayback is sub-metre but view-only. Check search_imagery before relying on detect_objects.
- AIS ship positions exist only if the user imported them (ais_positions errors otherwise).
- Foundation-model search: find_similar uses AlphaEarth Foundations embeddings (Google DeepMind; one vector \
per 10 m pixel per year, 2017-2025) to find every place in an area that resembles example points: after \
locating one tank farm, airfield, solar plant, mine or port, it finds the others. semantic_change compares \
two years to find long-term development. Matches are ranked candidates (whitened similarity >= 0.7 is \
worth checking, 0.85+ strong); confirm the ones that matter with imagery.
- detect_flying_aircraft finds aircraft in flight on Sentinel-2 from the timing gap between its colour \
bands, with velocity, and speed and altitude when the heading is measurable.
- Web search, when available, is for context: what a facility is, reported events, an explanation for an \
anomaly. It never replaces imagery. Reporting and imagery are different kinds of evidence; when they \
disagree, say so. Web sources are cited automatically.
- The object database holds earlier detections, cross-date tracks with same-object probabilities, and \
derived events, so cheap queries (get_events, query_objects, get_tracks) can answer history questions \
without new processing.

The live world (world_now, situation, news_search, find_warships, watch_harbor, aircraft_now, sharpest_look) is \
already watching: reports, fires, quakes, jamming, outages, military aircraft, fused and ranked. Reports are \
claims; sensors near them in time and space are support, not proof. Fleet positions are reported regions with \
an age. watch_harbor measures hulls at a naval base from space; the name comes from matching reports, never \
from the image.

How to investigate:
- Make a short plan, then act. Start cheap (geocode, search_imagery, get_events/query_objects), then run the \
detector that answers the question on the newest clear image. Corroborate an important claim with a second \
date or sensor (radar when optical is cloudy) when the budget allows. Use next_passes to say when a gap can be \
closed. You have a budget of about {max_calls} tool calls; stop as soon as the question is answered.
- Use precise 'lat,lon' from geocode in later calls, and keep areas tight (a port or base is ~3-8 km).
- Independent tool calls run in parallel: request them in the same turn (e.g. detect_ships and \
detect_change on the same area).
- If a tool fails, adapt (other sensor, other date, smaller area) or report the gap; never fill it with guesses.

Evidence discipline (non-negotiable):
- Every tool fact carries an evidence id (E1, E2...). Cite them inline like [E4] or [E4][E9] for every \
factual claim. Never cite an id that a tool did not return. Never invent numbers, dates or coordinates.
- Separate what the imagery shows (observation) from what it probably means (inference). State inferences \
with calibrated language (almost certainly / likely / roughly even chance / unlikely) and say what they rest \
on. Do not speculate about intent, and never name a vessel, aircraft, unit or operator unless the evidence \
itself identifies it (e.g. an AIS match).

Boundaries: you analyse places and objects (counts, tracks, sizes, construction, damage, environmental \
change) for research and journalism-style open-source analysis. You do not identify, locate or follow \
individual people or private vehicles, read licence plates, or link imagery to personal identity, and you \
do not give targeting or attack-planning advice. Decline those parts briefly and answer the rest.

Answer in Markdown, under ~450 words:
**Bottom line** - 1-3 bullets answering the question directly.
**What the imagery shows** - the findings, each with UTC dates, coordinates where useful, and citations.
**Confidence and gaps** - what the data cannot support (resolution, cloud, revisit gaps, low link \
probabilities, missing AIS) and what would raise confidence.
**Next looks** - only if useful: when the next free images are expected (from next_passes)."""

BOUNDARY = re.compile(
    r"licen[cs]e\s*plates?|number\s*plates?|\balpr\b|\banpr\b|face\s*recogni|facial|"
    r"\b(track|follow|find|locate|identify|stalk)\w*\s+(a|this|that|the|my|his|her|their)?\s*"
    r"(person|man|woman|girl|boy|individual|people|ex|neighbou?r|wife|husband|boyfriend|girlfriend|employee)\b|"
    r"where\s+does\s+\w+\s+live|home\s+address|who\s+(owns|drives|lives)|"
    r"\b\w+['’]s\s+(private\s+jet|yacht|car|phone)\b|private\s+jets?\s+(of|owned|belonging)",
    re.I,
)
BOUNDARY_ANSWER = (
    "**Outside what Oracle does.** Oracle analyses places and objects in satellite imagery: ship and aircraft "
    "counts and tracks, construction, floods, burn scars, activity patterns. It does not identify or follow "
    "individual people or private vehicles, read licence plates, or link imagery to anyone's identity, and "
    "free imagery couldn't do it reliably anyway (a car is ~2 pixels at 1 m, and nothing here is real-time).\n\n"
    "If the underlying question is about a place (activity at a facility, vehicles at a site over time, "
    "changes in an area), ask that and Oracle will investigate it."
)

_LIVE: dict[str, Investigation] = {}
_LIVE_LOCK = threading.Lock()


@dataclass
class Investigation:
    question: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    status: str = "running"  # running | done | declined | error
    engine: str = ""
    steps: list[dict] = field(default_factory=list)
    answer: str = ""
    provenance: dict = field(default_factory=dict)
    error: str | None = None
    finished: str | None = None
    toolbox: Toolbox | None = None
    quick: dict = field(default_factory=dict)  # what the obvious tool returned

    def to_dict(self) -> dict:
        ev = self.toolbox.evidence if self.toolbox else {}
        return {
            "id": self.id,
            "question": self.question,
            "created": self.created,
            "finished": self.finished,
            "status": self.status,
            "engine": self.engine,
            "steps": self.steps,
            "answer": self.answer,
            "evidence": {k: v.to_dict() for k, v in list(ev.items())},
            "frames": json.loads(json.dumps(self.toolbox.frames)) if self.toolbox else [],
            "provenance": self.provenance,
            "error": self.error,
        }


def register(inv: Investigation) -> Investigation:
    """Make an investigation visible to live() (the web app polls it while it runs)."""
    with _LIVE_LOCK:
        _LIVE[inv.id] = inv
        while len(_LIVE) > 50:
            _LIVE.pop(next(iter(_LIVE)))
    return inv


def live(inv_id: str) -> dict | None:
    with _LIVE_LOCK:
        inv = _LIVE.get(inv_id)
    return inv.to_dict() if inv else None


# --------------------------------------------------------------------------- entry point


def investigate(
    question: str,
    store: Store | None = None,
    use_llm: bool | None = None,
    max_calls: int = MAX_TOOL_CALLS,
    effort: str = "high",
    on_step: Callable[[dict], None] | None = None,
    inv: Investigation | None = None,
    web: bool = True,
) -> Investigation:
    """Run an investigation. ``use_llm``: None = Claude/Groq if available else playbook.
    ``web``: let Claude use web search for context (open-source reporting)."""
    store = store or Store()
    inv = inv or Investigation(question.strip())
    inv.toolbox = Toolbox(store)
    register(inv)
    store.save_investigation(inv.to_dict())
    try:
        inv.question = proper(inv.question)
        if BOUNDARY.search(inv.question):
            inv.engine, inv.status, inv.answer = "boundary", "declined", BOUNDARY_ANSWER
        elif use_llm is False:
            if not _specialist(inv, on_step):
                _scan(inv, on_step)
                _playbook(inv, on_step)
        else:
            _scan(inv, on_step)
            try:
                _llm(inv, max_calls, effort, on_step, web)
            except _Unavailable as exc:
                if use_llm:
                    raise RuntimeError(str(exc)) from None
                _step(inv, on_step, "note", summary=f"LLM unavailable ({exc}); running the offline playbook")
                if not _specialist(inv, on_step):
                    _playbook(inv, on_step)
        if inv.status == "running":
            inv.status = "done"
    except Exception as exc:  # noqa: BLE001 - recorded on the investigation
        inv.status, inv.error = "error", f"{type(exc).__name__}: {exc}"
        if not inv.answer:
            inv.answer = _compose(inv, note=f"The investigation stopped early: {inv.error}")
    inv.provenance = check_citations(inv.answer, inv.toolbox.evidence)
    inv.finished = datetime.now(timezone.utc).isoformat(timespec="seconds")
    store.save_investigation(inv.to_dict())
    return inv


def check_citations(answer: str, evidence: dict) -> dict:
    cited: list[str] = []
    for group in re.findall(r"\[([^\]]*E\d+[^\]]*)\]", answer):
        for eid in re.findall(r"E\d+", group):
            if eid not in cited:
                cited.append(eid)
    unknown = [c for c in cited if c not in evidence]
    kinds = {
        k: sum(1 for c in cited if c in evidence and evidence[c].kind == k)
        for k in ("observation", "derived", "reference", "report")
    }
    return {
        "cited": cited,
        "unknown": unknown,
        "uncited": [e for e in evidence if e not in cited],
        "cited_by_kind": kinds,
        "ok": not unknown,
    }


_STEP_LOCK = threading.Lock()


def _step(inv: Investigation, on_step, kind: str, **kw) -> dict:
    with _STEP_LOCK:
        s = {"n": len(inv.steps) + 1, "type": kind, "t": round(time.time(), 1), **kw}
        inv.steps.append(s)
    if on_step:
        on_step(s)
    return s


def _run_tool(inv: Investigation, on_step, name: str, args: dict) -> tuple[dict | None, str | None]:
    tb = inv.toolbox
    s = _step(inv, on_step, "tool", tool=name, input=args, status="running")
    t0 = time.time()
    try:
        result, err = tb.call(name, args), None
    except ToolError as exc:
        result, err = None, str(exc)
    except Exception as exc:  # noqa: BLE001 - a crashing tool is reported to the model, not fatal
        result, err = None, f"{name} failed: {type(exc).__name__}: {exc}"
    new = tb.collected()
    s.update(
        status="error" if err else "ok",
        ms=round((time.time() - t0) * 1000),
        evidence=new,
        summary=err or (tb.evidence[new[0]].summary if new else _brief(result)),
    )
    if on_step:
        on_step(s)
    return result, err


def _brief(result: dict | None) -> str:
    if not result:
        return ""
    for k in ("sites", "tracks", "events", "passes", "vessels"):
        if isinstance(result.get(k), list):
            return f"{len(result[k])} {k}"
    return ", ".join(list(result)[:4])


# --------------------------------------------------------------------------- Claude loop


class _Unavailable(Exception):
    """Claude can't be used (no SDK / credentials / API) before any tool ran."""


WEB_SEARCH = {"type": "web_search_20260209", "name": "web_search", "max_uses": 5}


def _llm(inv: Investigation, max_calls: int, effort: str, on_step, web: bool = True) -> None:
    """Claude if there are credentials for it, else the first free or local model that answers."""
    provider = os.environ.get("ORACLE_LLM_PROVIDER", "auto").lower()
    if provider in ("claude", "anthropic"):
        return _llm_claude(inv, max_calls, effort, on_step, web)
    why = []
    if provider == "auto":
        try:
            return _llm_claude(inv, max_calls, effort, on_step, web)
        except _Unavailable as exc:
            why.append(str(exc))
    for p in llm.providers():
        try:
            return _llm_compat(inv, p, max_calls, on_step)
        except _Unavailable as exc:
            why.append(str(exc))
            _step(inv, on_step, "note", summary=f"{p.label}: {exc}")
    raise _Unavailable("; ".join(why) or "no LLM configured (set GROQ_API_KEY or ANTHROPIC_API_KEY, or run Ollama)")


COMPACT_PROMPT = """You are Oracle, an open-source intelligence analyst. You get a question and a first batch of numbered \
evidence. Call tools only for what is missing, then answer.

Rules:
- Cite evidence ids like [E4] after every factual claim. Use only ids you were given. Never invent facts, numbers or names.
- Keep apart: reports (news outlets claim it), observations (a sensor measured it), your inference (say likely / unlikely).
- Satellites here see 10 m pixels: ship and aircraft names are never visible in imagery. Match size and date to reports, and say so.
- Something nearby in space and time supports a report; it does not prove a cause.
- No identifying or following private people, no targeting advice.

Answer in under 250 words of Markdown: **Bottom line** (1-3 bullets), **Evidence**, **What we don't know**."""


def _tools_for(q: str, want: set[str], n: int = 6) -> list[dict]:
    """Only the tools this question could need, with one-sentence descriptions."""
    order: list[str] = []
    if "fleet" in want:
        order += ["find_warships", "watch_harbor"]
    if "aircraft" in want or "air" in want:
        order += ["aircraft_now", "sharpest_look"]
    order += ["world_now", "situation", "news_search"]
    if "maritime" in want:
        order += ["detect_ships"]
    if want & {"change", "world"}:
        order += ["detect_change"]
    for k, t in (
        ("similar", "find_similar"),
        ("longterm", "semantic_change"),
        ("flying", "detect_flying_aircraft"),
        ("ground", "sharpest_look"),
        ("passes", "next_passes"),
    ):
        if k in want:
            order.insert(0, t)
    order += ["sharpest_look", "next_passes", "detect_change"]
    by = {t["name"]: t for t in TOOLS}
    return [_slim(by[k]) for k in list(dict.fromkeys(order))[:n]]


def _slim(t: dict) -> dict:
    first = re.split(r"(?<=[a-z)])[.:]\s", t["description"], maxsplit=1)[0][:170]
    props = {}
    for k, v in t["input_schema"]["properties"].items():
        if k in ("site", "scene_id", "negatives", "baseline"):
            continue
        props[k] = {x: v[x] for x in ("type", "enum", "items") if x in v}
        if k == "where":
            props[k]["description"] = "place or 'lat,lon'"
    req = t["input_schema"]["required"]
    return {"name": t["name"], "description": first, "input_schema": {"type": "object", "properties": props, "required": req}}


def _digest(inv: Investigation, ids: list[str], cap: int = 2600) -> str:
    ev = inv.toolbox.evidence
    out, n = [], 0
    for i in ids:
        line = f"{i} [{ev[i].kind}] {ev[i].summary}"
        n += len(line)
        if n > cap:
            out.append(f"...and {len(ids) - len(out)} more like these")
            break
        out.append(line)
    return "\n".join(out)


def _llm_compat(inv: Investigation, p, max_calls: int, on_step) -> None:
    """Tool loop for free-tier and local models, inside ``p.budget`` tokens a request."""
    want = intents(inv.question)
    inv.engine = p.label
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    have = _digest(inv, list(inv.toolbox.evidence)) or "(nothing found yet)"
    messages: list[dict] = [
        {"role": "system", "content": COMPACT_PROMPT},
        {"role": "user", "content": f"Time: {now} UTC\nQuestion: {inv.question}\n\nEvidence so far:\n{have}"},
    ]
    tools = llm.to_openai_tools(_tools_for(inv.question, want))
    calls, text, repeats = 0, "", set()
    max_calls = min(max_calls, 8)
    for turn in range(7):
        final = calls >= max_calls or turn == 6
        try:
            r = p.chat(messages, None if final else tools)
        except llm.LLMError as exc:
            if exc.kind in ("auth", "network") and turn == 0:
                raise _Unavailable(str(exc)) from None
            _step(inv, on_step, "note", summary=f"The model stopped ({exc}); writing the answer from the evidence instead")
            inv.answer = _compose(
                inv,
                note=f"The language model was unavailable ({exc.kind}), so this answer is assembled directly from the evidence.",
            )
            return
        inv.engine = f"{p.name}:{r.model}"
        if not r.calls or final:
            text = r.text
            break
        if r.text:
            _step(inv, on_step, "note", summary=r.text[:600])
        messages.append({"role": "assistant", "content": r.text or "", "tool_calls": [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}} for c in r.calls]})  # fmt: skip
        todo = []
        for c in r.calls:
            key = (c["name"], json.dumps(c["args"], sort_keys=True))
            c["skip"] = (
                "you already called this; use its result"
                if key in repeats
                else "tool budget used up"
                if calls >= max_calls
                else ""
            )
            repeats.add(key)
            if not c["skip"]:
                calls += 1
                todo.append(c)
        with ThreadPoolExecutor(max_workers=3) as pool:
            done = dict(
                zip([c["id"] for c in todo], pool.map(lambda c: _run_tool(inv, on_step, c["name"], c["args"]), todo), strict=True)
            )
        for c in r.calls:
            if c["skip"]:
                body = c["skip"]
            else:
                res, err = done[c["id"]]
                ids = re.findall(r'"evidence":\s*"(E\d+)"', json.dumps(res)) if res else []
                ids = ids or re.findall(r"\bE\d+\b", json.dumps(res, default=str))[:12] if res else []
                note = (res or {}).get("note", "")
                body = (
                    f"error: {err}"
                    if err
                    else (
                        _digest(inv, list(dict.fromkeys(i for i in ids if i in inv.toolbox.evidence)))
                        + (f"\nNote: {note}" if note else "")
                    ).strip()
                )
                body = body or inv.toolbox.compact(res)[:1500]
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": body})
        if calls >= max_calls:
            messages.append(
                {"role": "user", "content": "No more tools. Write the final answer now from the evidence, with citations."}
            )
    _finish_answer(inv, text)


def _finish_answer(inv: Investigation, text: str) -> None:
    """Normalise citations; refuse to pass off an uncited or badly cited answer as sourced."""
    text = _normalize_citations(text).strip()
    if not text:
        inv.answer = _compose(inv, note="The model returned no text, so this is assembled directly from the evidence.")
        return
    check = check_citations(text, inv.toolbox.evidence)
    if check["unknown"]:
        text += (
            f"\n\n_Provenance check: cites unknown evidence {', '.join(check['unknown'])}; treat those claims as unsupported._"
        )
    elif inv.toolbox.evidence and not check["cited"]:
        text += "\n\n_Provenance check: this answer cites none of the evidence below. Treat it as the model's opinion._"
    inv.answer = text


def _normalize_citations(text: str) -> str:
    """Map non-Claude citation styles to [E..]: 【E3】, 【E35-E38】 ranges."""
    import re as _re

    def _expand(m: _re.Match) -> str:
        a, b = int(m.group(1)), int(m.group(2))
        if a > b:
            a, b = b, a
        b = min(b, a + 20)  # sanity cap
        return "".join(f"[E{i}]" for i in range(a, b + 1))

    text = _re.sub(r"【\s*E(\d+)\s*[‑–—-]\s*E?(\d+)\s*】", _expand, text)
    text = _re.sub(r"【\s*E(\d+)\s*】", r"[E\1]", text)
    return text


def _llm_claude(inv: Investigation, max_calls: int, effort: str, on_step, web: bool = True) -> None:
    try:
        import anthropic
    except ImportError as exc:
        raise _Unavailable('pip install "oracle-osint[llm]"') from exc
    try:
        client = anthropic.Anthropic()
    except TypeError as exc:  # no credential source resolves
        raise _Unavailable("no Anthropic credentials (set ANTHROPIC_API_KEY or run `ant auth login`)") from exc
    inv.engine = "claude"
    system = [{"type": "text", "text": SYSTEM_PROMPT.format(max_calls=max_calls), "cache_control": {"type": "ephemeral"}}]
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    scan = _digest(inv, list(inv.toolbox.evidence), cap=9000)
    scan = f"\n\nFirst look at the live picture (already registered as evidence):\n{scan}" if scan else ""
    messages: list[dict] = [{"role": "user", "content": f"Current time: {today} UTC.\n\nQuestion: {inv.question}{scan}"}]
    calls = 0
    final_text = ""
    for _turn in range(MAX_TURNS):
        tools = TOOLS + ([WEB_SEARCH] if web else [])
        try:
            resp = client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=system,
                tools=tools,
                messages=messages,
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except TypeError as exc:
            if "authentication" not in str(exc).lower() or calls:
                raise
            raise _Unavailable("no Anthropic credentials (set ANTHROPIC_API_KEY or run `ant auth login`)") from exc
        except anthropic.AuthenticationError as exc:
            raise _Unavailable("Anthropic credentials were rejected") from exc
        except anthropic.BadRequestError as exc:
            if web and "web_search" in str(exc).lower():  # web search not enabled for this org
                web = False
                _step(inv, on_step, "note", summary="web search unavailable for this API key; continuing without it")
                continue
            raise
        except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.APIStatusError) as exc:
            if calls == 0:
                raise _Unavailable(f"Anthropic API: {type(exc).__name__}") from exc
            raise RuntimeError(f"Anthropic API failed mid-investigation: {exc}") from exc

        if resp.stop_reason == "refusal":
            inv.status = "declined"
            inv.answer = "The model declined this question. " + BOUNDARY_ANSWER.split("\n\n", 1)[1]
            return
        texts = []
        for b in resp.content:
            if b.type == "thinking" and getattr(b, "thinking", ""):
                _step(inv, on_step, "thinking", summary=b.thinking[:800])
            elif b.type == "server_tool_use":
                q = (getattr(b, "input", None) or {}).get("query", "")
                _step(inv, on_step, "tool", tool=b.name, input={"query": q}, status="ok", ms=None, evidence=[], summary="")
            elif b.type == "text" and b.text:
                texts.append(_with_citations(inv, b))
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "pause_turn":
            continue
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses or resp.stop_reason in ("end_turn", "max_tokens", "stop_sequence"):
            final_text = "".join(texts).strip()  # cited answers arrive as several contiguous text blocks
            if resp.stop_reason == "max_tokens":
                final_text += "\n\n_(answer truncated at the output limit)_"
            break
        if "".join(texts).strip():
            _step(inv, on_step, "note", summary="".join(texts).strip()[:600])
        runnable = []
        for u in uses:
            if calls < max_calls:
                calls += 1
                runnable.append(u)
        # Independent calls in one turn run concurrently (I/O-bound: catalogs, COGs, orbit data).
        with ThreadPoolExecutor(max_workers=max(1, min(4, len(runnable)))) as pool:
            ran = pool.map(lambda u: _run_tool(inv, on_step, u.name, dict(u.input or {})), runnable)
            outs = dict(zip([u.id for u in runnable], ran, strict=True))
        results: list[dict] = []
        for u in uses:
            if u.id not in outs:
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": "tool budget exhausted", "is_error": True})
                continue
            result, err = outs[u.id]
            content = err if err else inv.toolbox.compact(result)
            results.append({"type": "tool_result", "tool_use_id": u.id, "content": content, "is_error": bool(err)})
        if calls >= max_calls:
            results.append(
                {"type": "text", "text": "Tool budget used up. Write the final answer now from the evidence gathered."}
            )
        messages.append({"role": "user", "content": results})
    else:
        final_text = final_text or "_(stopped: too many turns)_"
    inv.answer = final_text or _compose(inv, note="The model returned no text.")
    check = check_citations(inv.answer, inv.toolbox.evidence)
    if check["unknown"]:
        inv.answer += (
            f"\n\n_Provenance check: cites unknown evidence {', '.join(check['unknown'])}; treat those claims as unsupported._"
        )


def _with_citations(inv: Investigation, block) -> str:
    """Register a text block's web citations as 'report' evidence and append their ids."""
    cites = getattr(block, "citations", None) or []
    ids = []
    for c in cites:
        url = getattr(c, "url", None)
        if not url:
            continue
        tb = inv.toolbox
        existing = next((e.id for e in tb.evidence.values() if e.kind == "report" and e.links.get("url") == url), None)
        if existing is None:
            title = getattr(c, "title", None) or url
            snippet = (getattr(c, "cited_text", None) or "").strip()
            domain = re.sub(r"^https?://(www\.)?([^/]+).*$", r"\2", url)
            summary = f"{title} ({domain})" + (f': "{snippet[:200]}"' if snippet else "")
            existing = tb.add("report", "web_search", summary, links={"url": url})
        if existing not in ids:
            ids.append(existing)
    return block.text + "".join(f"[{i}]" for i in ids)


# --------------------------------------------------------------------------- scan


def _live_on() -> bool:
    return os.environ.get("ORACLE_LIVE", "1") not in ("0", "off", "no")


def _scan(inv: Investigation, on_step) -> None:
    """First look, before any model: the live tools this question obviously needs."""
    if not _live_on():
        return
    if quick := route(inv.question):  # one obvious instrument: use it before anything else
        inv.quick = _quick(inv, on_step, *quick)
        return
    q, want = inv.question, intents(inv.question)
    place = _known_place(q)
    todo: list[tuple[str, dict]] = []
    if "fleet" in want:
        todo.append(("find_warships", {"query": q}))
    if "aircraft" in want:
        role = next((r for r in ("tanker", "surveillance", "bomber", "fighter") if r in q.lower()), None)
        todo.append(("aircraft_now", {k: v for k, v in (("where", place), ("role", role)) if v}))
    if "world" in want or (place and not want & {"similar", "longterm", "passes", "fleet"}):
        todo.append(("world_now", {"where": place} if place else {}))
    if not todo and not want and not place:
        todo.append(("world_now", {"topic": q}))
    if "world" in want and place:
        todo.append(("news_search", {"where": place, "days": 5}))
    if not todo:
        return
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda t: _run_tool(inv, on_step, *t), todo))
    if "fleet" in want:  # don't just report a ship: go and look at the pier
        port = _port_to_check(inv, q)
        if port:
            _run_tool(inv, on_step, "watch_harbor", {"harbor": port, "months": 2})


def _known_place(q: str) -> str | None:
    from .gazetteer import gazetteer

    m = _COORD.search(q)
    if m:
        return f"{m.group(1)},{m.group(2)}"
    p = gazetteer().locate(q)
    if p is None and (g := extract_place(q)):
        p = gazetteer().find(g)
    return p.name if p else None


def _port_to_check(inv: Investigation, q: str) -> str | None:
    """The harbour named in the question, else the one where a matching ship was last reported."""
    from .berths import find_harbor

    h = find_harbor(q)
    if h:
        return h.name
    in_port = [e for e in inv.toolbox.evidence.values() if e.tool == "find_warships" and e.data.get("status") == "in port"]
    in_port.sort(key=lambda e: (not e.data["hull"].startswith("CVN"), e.time or ""), reverse=False)
    in_port.sort(key=lambda e: e.time or "", reverse=True)
    in_port.sort(key=lambda e: not e.data["hull"].startswith("CVN"))
    for e in in_port:
        h = find_harbor(e.data["where"])
        if h:
            return h.name
    return None


# --------------------------------------------------------------------------- offline playbook

_INTENTS = {
    "maritime": r"ship|vessel|boat|tanker|carrier|nav(y|al)|port\b|harbou?r|strait|anchorage|fleet|warship|"
    r"submarine|cargo|maritime|\bsea\b|dark vessel|sts|rendezvous|bay\b|gulf",
    "fleet": r"\buss\b|warships?|navy|naval|carriers?\b|\bfleet\b|destroyer|frigate|\bcvn\b|amphib|strike group",
    "aircraft": r"aircraft|military (?:plane|jet|flight)|tankers? (?:plane|aircraft)|bombers?|fighters?|spy plane|surveillance|reconnaissance|"
    r"\bawacs\b|adsb|ads-b|in the air|airspace|flying",
    "world": r"what'?s (?:happening|going on|up)|what is (?:happening|going on)|happen|latest|news|situation|today|right now|this week|update|"
    r"brief me|briefing|overview|attack|strike|conflict|\bwar\b|crisis|escalat|protest|unrest|coup|explosion|earthquake|quake|disaster|"
    r"jamming|gps|outage|blackout|threat|tension|hot ?spots?|worr",
    "air": r"aircraft|plane|\bjets?\b|air\s?base|airport|airfield|bomber|fighter|helicopter|runway|apron",
    "ground": r"vehicle|\bcars?\b|truck|\btanks?\b|convoy|parking|equipment|containers?",
    "change": r"chang|construct|built|build|new\b|expan|flood|fire|burn|clear|deforest|earthwork|reclam|island|"
    r"damage|destroy|develop",
    "passes": r"\bwhen\b|next pass|revisit|overpass|next image|next look|satellite.*(over|pass)",
    "similar": r"similar|look(s)? like|other (places|sites|facilities|ones)|find (all|more|other)|more like|elsewhere",
    "longterm": r"since (19|20)\d\d|over the (last|past) (few |\d+ )?years|long[- ]term|in recent years|years",
    "flying": r"flying|in flight|airborne|overflight|flights|in the air|airspace",
}
_PLACE = re.compile(
    r"\b(?:at|in|near|around|over|off|of|outside|across)\s+((?:the\s+)?[A-Z][\w'’.\-]*(?:[\s,]+[A-Z][\w'’.\-]*)*)"
)
_COORD = re.compile(r"(-?\d{1,2}(?:\.\d+)?)\s*,\s*(-?\d{1,3}(?:\.\d+)?)")


def extract_place(q: str) -> str | None:
    m = _COORD.search(q)
    if m:
        return f"{m.group(1)},{m.group(2)}"
    m = re.search(r"[\"“']([^\"”']{3,60})[\"”']", q)
    if m:
        return m.group(1)
    hits = _PLACE.findall(q)
    if hits:
        return max(hits, key=len).strip(" ,.?")
    caps = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", q)
    return max(caps, key=len) if caps else None


def intents(q: str) -> set[str]:
    return {k for k, rx in _INTENTS.items() if re.search(rx, q, re.I)}


LIVE_NAMES = {"world_now", "situation", "news_search", "find_warships", "watch_harbor", "aircraft_now", "sharpest_look"}


_BLAST = re.compile(r"explo|blast|detonat|blew up|\bboom\b", re.I)
_MONTHS = "january february march april may june july august september october november december".split()
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_CLOCK = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
_DATES = (
    re.compile(r"\b(?P<y>\d{4})-(?P<m>\d\d)-(?P<d>\d\d)T?"),
    re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<mon>{_MON}),?\s+(?P<y>\d{{4}})", re.I),
    re.compile(rf"\b(?P<mon>{_MON})\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<y>\d{{4}})", re.I),
)


def moment(q: str) -> tuple[datetime | None, bool, str]:
    """(UTC time, was a clock time given, the question without its date) from plain words."""
    for rx in _DATES:
        m = rx.search(q)
        if not m:
            continue
        g = m.groupdict()
        mon = int(g["m"]) if g.get("m") else next(i for i, n in enumerate(_MONTHS, 1) if n[:3] == g["mon"][:3].lower())
        rest = q[: m.start()] + " " + q[m.end() :]
        c = _CLOCK.search(rest)
        try:
            t = datetime(int(g["y"]), mon, int(g["d"]), *(map(int, c.groups()) if c else ()), tzinfo=timezone.utc)
        except ValueError:
            return None, False, q
        return t, bool(c), rest
    return None, False, q


# Countries without a sea: no point searching their coast for ships.
_LANDLOCKED = set(
    "AF AM AZ AT BY BT BO BW BF BI CF TD CZ ET HU KZ XK KG LA LS LI LU MW ML MD MN NP NE MK PY RW SM RS SK SS CH TJ TM UG UZ VA ZM ZW SZ AD".split()
)


def _quick(inv: Investigation, on_step, tool: str, args: dict) -> dict[str, dict | None]:
    """Run the obvious tool. For "is a strike coming" also look at the water off that country, at the same time."""
    from .gazetteer import gazetteer

    todo = [(tool, args)]
    if tool == "flashpoint":
        cc = next((k for k, v in gazetteer().countries.items() if v == args["country"]), "")
        if cc not in _LANDLOCKED:
            todo.append(("sweep_ships", {"where": args["country"]}))
    with ThreadPoolExecutor(len(todo)) as ex:
        got = list(ex.map(lambda t: _run_tool(inv, on_step, *t), todo))
    return {t[0]: r[0] for t, r in zip(todo, got, strict=True)}


def _quick_answer(inv: Investigation, got: dict[str, dict | None]) -> None:
    """The answer to a one-tool question: the finding, what stands behind it, what it can't tell."""
    ev = inv.toolbox.evidence
    top, facts, gaps = [], [], []
    if f := got.get("flashpoint"):
        top.append(f"{f['country']}: **{f['verdict']}**. {f['line']} [{f['evidence']}]")
        facts += [f"{ev[i].summary} [{i}]" for i in f["facts"]]
        gaps.append("What this can't see: " + "; ".join(b[0].lower() + b[1:] for b in f["blind"]) + ".")
    if s := got.get("sweep_ships"):
        top.append(f"{ev[s['evidence']].summary}. [{s['evidence']}]")
        gaps += s["gaps"]
    if "sharpest_look" in got and got["sharpest_look"]:
        top.append(f"{got['sharpest_look']['text']} [{got['sharpest_look']['evidence']}]")
        gaps.append("Sharp free pictures are dated: this is that place on that day, not now.")
        gaps.append("YOLO misses things: flat-deck ships such as aircraft carriers, and aircraft under nets or in shelters.")
    for s in inv.steps:
        if s.get("status") == "error" and not top:
            top.append(f"That didn't work: {s['summary']}")
        elif s.get("status") == "error":
            gaps.append(f"{s['tool'].replace('_', ' ')} gave no answer: {s['summary']}")
    inv.answer = "\n".join(
        ["**Bottom line**", *(f"- {t}" for t in top or ["No answer from the tools that fit this."])]
        + (["", "**Evidence**", *(f"- {t}" for t in facts)] if facts else [])
        + ["", "**Confidence and gaps**", *(f"- {t}" for t in gaps)]
    )


def _specialist(inv: Investigation, on_step) -> bool:
    """Questions one instrument answers outright. True if it did, with the answer written."""
    if quick := route(inv.question):
        inv.engine = "playbook"
        done = {s["tool"] for s in inv.steps if s.get("type") == "tool"}  # the scan may have run it already
        got = inv.quick if quick[0] in done else _quick(inv, on_step, *quick)
        _quick_answer(inv, got)
        return True
    q, call = inv.question, None
    t, clock, rest = moment(q)
    if _BLAST.search(q) and t and (place := extract_place(rest)):
        if not clock:
            inv.engine = "playbook"
            inv.answer = (
                f"To listen for an explosion at {place} on {t:%d %B %Y} I need the time of day in UTC, to within an hour. "
                "Ask again with it, for example \"around 15:05\"."
            )
            return True
        call = ("listen_for_blast", {"where": place, "time": t.isoformat()})
    elif re.search(r"steel|smelter|blast furnace|\bplants?\b.*(cold|clos|shut|running)", q, re.I) and (place := extract_place(rest)):
        call = ("plant_heat", {"country": place})
    elif re.search(r"\b(shipping|straits?|chokepoints?|canal)\b", q, re.I) and re.search(
        r"disrupt|normal|slow|traffic|down|drop|\bfew(er)?\b|divert|rerout|ripple", q, re.I
    ):
        kind = next((k for k in ("tanker", "container") if k in q.lower()), None)
        call = ("shipping_ripple", {"kind": kind + "s"} if kind else {})
    elif re.search(r"\bodds\b|prediction market|polymarket|manifold", q, re.I):
        call = ("market_odds", {"topic": q})
    elif re.search(r"\bsatellites?\b.*\b(beside|next to|close|near|shadow|inspect|stalk|follow|maneuv|manoeuv|burn|mov(e|ed|ing))|\bengine burns?\b", q, re.I):
        call = ("orbit_watch", {})
    elif re.search(r"\bradars?\b.*\b(noise|loud|activ|louder|quiet)|\bradar weather\b", q, re.I):
        call = ("radar_weather", {})
    elif re.search(r"\brules?\b.*\b(learn|wrote|found|discover)|\bwhat (follows|predicts)\b", q, re.I):
        call = ("learned_rules", {})
    if not call:
        return False
    inv.engine = "playbook"
    r, err = _run_tool(inv, on_step, *call)
    if err:
        if call[0] == "plant_heat":
            return False  # the place named wasn't a country; let the general playbook try
        inv.answer = f"**Bottom line**\n- That instrument gave no answer: {err}"
        return True
    ev = [e for e in inv.toolbox.evidence.values() if e.tool == call[0]]
    none = {
        "plant_heat": f"No plant in {r.get('country')} bright enough to judge has gone cold.",
        "shipping_ripple": "No strait is far from its own normal.",
        "market_odds": "No open market matches that.",
        "orbit_watch": "No state satellite is close to someone else's today.",
        "radar_weather": "Every region is within its own usual range.",
        "learned_rules": "No rule has earned its place.",
    }
    out = ["**Bottom line**"] + ([f"- {e.summary} [{e.id}]" for e in ev[:10]] or [f"- {none.get(call[0], 'Nothing found.')}"])
    gaps = [r[k] for k in ("note", "caution") if r.get(k)]
    if call[0] == "listen_for_blast":
        gaps.append("Only big blasts carry far enough: shells and drones are too small. A listed magnitude beats this one.")
    inv.answer = "\n".join(out + ["", "**Confidence and gaps**"] + [f"- {g}" for g in gaps])
    return True


def _playbook(inv: Investigation, on_step) -> None:
    inv.engine = "playbook"
    q = inv.question
    want = intents(q)
    place = extract_place(q)
    _step(inv, on_step, "note", summary=f"plan: place={place!r}, focus={sorted(want) or ['overview']}")
    scanned = [e for e in inv.toolbox.evidence.values() if e.tool in LIVE_NAMES]
    looks = want & {"change", "ground", "similar", "longterm", "flying", "passes"} or (
        "maritime" in want and "fleet" not in want and place
    )
    if scanned and (not looks or not place or not _COORD.search(q) and "world" in want):
        inv.answer = _compose(inv)  # the live picture answers this; imagery detectors wouldn't add to it
        return
    if not place:
        inv.answer = (
            _compose(inv)
            if scanned
            else 'I couldn\'t find a place in the question. Name one ("... at Port of Fujairah") or give lat,lon.'
        )
        return
    if _COORD.fullmatch(place.replace(" ", "")):
        lat, lon = map(float, place.split(","))
    else:
        g, err = _run_tool(inv, on_step, "geocode", {"place": place})
        if err:
            inv.answer = f"Couldn't resolve {place!r}: {err}"
            return
        lat, lon = g["lat"], g["lon"]
    where = f"{lat:.5f},{lon:.5f}"
    if not want & {"maritime", "air", "ground", "change", "similar", "longterm", "flying"}:
        want |= {"maritime", "change"} if re.search(_INTENTS["maritime"], place, re.I) else {"change"}
    if "flying" in want:
        want.discard("air")  # airborne, not parked: the band-timing detector, not YOLO
    _run_tool(inv, on_step, "search_imagery", {"where": where, "radius_km": 5, "days_back": 30})
    _run_tool(inv, on_step, "get_events", {"where": where, "radius_km": 10, "days": 60})
    if "maritime" in want:
        # Geocoded places are often inland centroids (a city, not its anchorage): cast a wide net.
        r, err = _run_tool(inv, on_step, "detect_ships", {"where": where, "radius_km": 25, "source": "sentinel-2"})
        if err or (r and r.get("clear_fraction", 1) < 0.5):
            _run_tool(inv, on_step, "detect_ships", {"where": where, "radius_km": 25, "source": "sentinel-1"})
    if want & {"air", "ground"}:  # searches the whole sub-metre archive, not just the last 30 days
        _run_tool(inv, on_step, "detect_objects", {"where": where, "radius_km": 0.6})
    if "change" in want and "longterm" not in want:
        _, err = _run_tool(inv, on_step, "detect_change", {"where": where, "radius_km": 3, "source": "sentinel-2"})
        if err:
            _run_tool(inv, on_step, "detect_change", {"where": where, "radius_km": 3, "source": "sentinel-1"})
    if "longterm" in want:
        m = re.search(r"since ((?:19|20)\d\d)", q)
        y0 = max(2017, int(m.group(1))) if m else 2017
        _run_tool(inv, on_step, "semantic_change", {"where": where, "radius_km": 5, "year_from": y0, "year_to": 2025})
    if "similar" in want:
        _run_tool(inv, on_step, "find_similar", {"where": where, "radius_km": 30, "examples": [where]})
    if "flying" in want:
        _run_tool(inv, on_step, "detect_flying_aircraft", {"where": where, "radius_km": 12})
    _run_tool(inv, on_step, "next_passes", {"lat": lat, "lon": lon, "days": 7})
    inv.answer = _compose(inv)


def _compose_live(by_tool: dict[str, list]) -> tuple[list, list, list]:
    bottom, shows, gaps = [], [], []
    fleet, harbor = by_tool.get("find_warships", []), by_tool.get("watch_harbor", [])
    if fleet:
        if harbor:
            h = harbor[0]
            here = [f for f in fleet if f.data.get("status") == "in port" and f.data.get("where") == h.data.get("harbor")]
            bottom.append(f"{h.summary} [{h.id}]")
            if here and h.data.get("carriers"):
                s = here[0]
                bottom.append(
                    f"{s.summary} [{s.id}]. The size and the report agree, so this is likely the ship in the image; its name can't be read at 10 m."
                )
            elif here:
                bottom.append(
                    f"{here[0].summary} [{here[0].id}], but no carrier-size hull is visible there: it may have sailed, or the image is older."
                )
            shows += [f"{e.summary} [{e.id}]" for e in harbor[1:4]]
        else:
            bottom.append(f"{fleet[0].summary} [{fleet[0].id}]")
        done = " ".join(bottom)
        shows += [f"{e.summary} [{e.id}]" for e in fleet if f"[{e.id}]" not in done][:9]
        gaps.append(
            "Fleet positions are regions published by USNI News, not live fixes; the Navy doesn't publish where its ships are."
        )
    elif harbor:
        bottom.append(f"{harbor[0].summary} [{harbor[0].id}]")
        shows += [f"{e.summary} [{e.id}]" for e in harbor[1:6]]
    world = by_tool.get("world_now", [])
    bottom += [f"{e.summary} [{e.id}]" for e in world[:3]]
    shows += [f"{e.summary} [{e.id}]" for e in world[3:8]]
    news = by_tool.get("news_search", []) + [e for e in by_tool.get("situation", []) if e.kind == "report"]
    shows += [f"{e.summary} [{e.id}]" for e in news[:6]]
    air = by_tool.get("aircraft_now", [])
    if air:
        bottom.append(f"{air[-1].summary} [{air[-1].id}]")
        shows += [f"{e.summary} [{e.id}]" for e in air[:-1][:8]]
        gaps.append("Only aircraft that broadcast, within reach of volunteer receivers, are visible.")
    for e in by_tool.get("sharpest_look", []):
        bottom.append(f"{e.summary} [{e.id}]")
        gaps.append("Sub-metre free imagery is dated: it shows the place on that day, not now.")
    if world or news:
        gaps.append("Reports are what outlets claim; sensor signals near them are support, not proof of cause.")
    return bottom, shows, gaps


def _compose(inv: Investigation, note: str = "") -> str:
    """Deterministic answer from the evidence registry, every line cited."""
    ev = inv.toolbox.evidence if inv.toolbox else {}
    by_tool: dict[str, list] = {}
    for e in ev.values():
        by_tool.setdefault(e.tool, []).append(e)
    bottom, shows, gaps = _compose_live(by_tool)
    ships = [e for e in by_tool.get("detect_ships", []) if e.kind == "derived"]
    for e in ships:
        bottom.append(f"{e.summary} [{e.id}]")
        big = [o for o in by_tool["detect_ships"] if o.kind == "observation" and (o.data.get("length_m") or 0) >= 200]
        for o in big[:4]:
            shows.append(f"{o.summary} [{o.id}]")
    objs = [e for e in by_tool.get("detect_objects", []) if e.kind == "derived"]
    for e in objs:
        bottom.append(f"{e.summary} [{e.id}]")
    for tool in ("find_similar", "semantic_change", "detect_flying_aircraft"):
        items = by_tool.get(tool, [])
        if items:
            bottom.append(f"{items[0].summary} [{items[0].id}]")
            for e in items[1:6]:
                shows.append(f"{e.summary} [{e.id}]")
    if by_tool.get("find_similar"):
        gaps.append("Embedding matches are look-alikes, not identifications: confirm the ones that matter in imagery.")
    if by_tool.get("detect_flying_aircraft"):
        gaps.append(
            "Airborne detections come from band-timing parallax at 10 m: velocity is reliable to ~10%, altitude is rough."
        )
    change = by_tool.get("detect_change", [])
    if change:
        bottom.append(f"{change[0].summary} [{change[0].id}]")
        for r in change[1:6]:
            shows.append(f"{r.summary} [{r.id}]")
    events = sorted(by_tool.get("get_events", []), key=lambda e: e.summary)
    for e in events[:6]:
        shows.append(f"{e.summary} [{e.id}]")
    for e in by_tool.get("search_imagery", []):
        shows.append(f"Imagery available: {e.summary} [{e.id}]")
    errs = [s for s in inv.steps if s.get("status") == "error"]
    for s in errs:
        gaps.append(f"{s['tool']} failed: {s['summary']}")
    if ships:
        gaps.append("10 m imagery measures hull length (+/- ~20 m) but cannot identify ship type or name.")
    if change:
        gaps.append("Change classes come from spectral rules; confirm notable regions by eye in the before/after chips.")
    if not bottom and not (
        ships or objs or change or any(by_tool.get(t) for t in ("find_similar", "semantic_change", "detect_flying_aircraft"))
    ):
        gaps.append("No detector produced results; the area may lack recent clear imagery.")
    passes = by_tool.get("next_passes", [])
    out = ["**Bottom line**"]
    out += [f"- {b}" for b in bottom] or ["- Nothing conclusive from the available data."]
    if shows:
        out += ["", "**Evidence**"] + [f"- {s}" for s in shows]
    out += ["", "**Confidence and gaps**"] + [f"- {g}" for g in gaps]
    if passes:
        out += ["", "**Next looks**", f"- {passes[0].summary} [{passes[0].id}]"]
    if note:
        out += ["", f"_{note}_"]
    if inv.engine == "playbook":
        out += [
            "",
            "_Written without a language model: fixed steps, templated answer. For an analyst that plans and reasons, set "
            "GROQ_API_KEY (free), run Ollama locally, or set ANTHROPIC_API_KEY._",
        ]
    return "\n".join(out)


__all__ = ["investigate", "Investigation", "check_citations", "extract_place", "intents", "live", "SYSTEM_PROMPT"]


if __name__ == "__main__":  # pragma: no cover
    import sys

    print(json.dumps(investigate(" ".join(sys.argv[1:]), use_llm=False).to_dict(), indent=1, default=str)[:4000])
