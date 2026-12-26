# Oracle

![Oracle: the world right now, ranked and fused](docs/world.jpg)

A free, global eye. Oracle reads the world's open feeds, works out what is happening and
where, points free satellites at it, and tells you what they saw, or that they saw nothing.
You can ask it anything in plain language and click every claim back to its evidence.

No accounts, no API keys, no paid data.

![Crystal: one prompt, labelled pictures back](docs/crystal.jpg)

**Lost in the menus? Use Crystal** (`http://127.0.0.1:8000/crystal`). One prompt. Type `ships off cuba`,
`is the us about to strike cuba` or `planes at geneva airport`, watch the pictures being searched, and get
labelled close-ups back. The map with all its views stays where it was.

1. **Watches the world live.** News, military aircraft, ships, heat from
   orbit, earthquakes, storms, GPS jamming and internet outages become one ranked list of
   *situations*, each with a severity, a confidence and how unusual it is for that place.
2. **Tasks the satellites by itself.** The top situations get a satellite check: before and
   after, tested against how much that place normally changes. No image yet? It says when
   the next free satellite passes.
3. **Finds the sharpest image of any point** and every earlier one: a time machine down to
   7 cm per pixel in some cities, with YOLO counting aircraft, ships and vehicles where the
   licence allows it.
4. **Finds the warships.** Last reported position of every US carrier and amphibious ship,
   and a berth-by-berth log of hull lengths in 23 naval harbours, measured from space.
5. **Guards places you care about.** Draw a zone; anything new inside it raises an alert.
6. **Forecasts.** *Tripwire* gives the chance that 25, 100 or 400 people are killed in the
   next two weeks in 29 hotspots, with its record printed next to it, misses included.
7. **Hunts dark ships.** Radar sees every big hull; subtract the ones that broadcast who they
   are, and what is left is silent.
8. **Sees damage through night and cloud.** Pick a place and a date since 2016: radar shows
   which buildings changed for good.
9. **Checks war clips.** Could this video be from where and when they say?
10. **Works while you sleep.** The night analyst weighs competing explanations for the open
    questions and leaves a morning brief.
11. **Plays any event as a film** over real 3D terrain, and saves it as a video.
12. **Hears explosions.** Public earthquake sensors place and size a big blast, reported or not.
13. **Feels the economy.** Which steelworks and smelters went cold, seen by their heat from
    orbit, and which straits carry fewer ships than usual.
14. **Bets against the crowd, on paper.** Prediction markets beside Oracle's own number, made
    without seeing the price and scored in public.
15. **Can't rewrite its past.** Everything it learns goes into a sealed record. Rewind to any
    moment and see only what was known then.
16. **Argues with itself.** The Skeptic attacks every conclusion: wrong pin, copied text, old
    story, threat instead of event. What it shakes goes to the satellites first.
17. **Watches space.** Which state satellite sits beside someone else's, which one moved, and
    which rockets a weather satellite saw leaving.
18. **Feels radar noise.** How loud each region's powerful radars are against its own past.
    Whole regions only, never a position.
19. **Teaches itself.** It writes rules about what follows what, seals its bets, keeps score
    and drops what fails.
20. **Investigates.** `oracle ask` plans, runs the tools and answers with numbered evidence.
   It runs on Claude, on Groq's free tier, on a local Ollama model, or with no model at all.
21. **Searches the planet like a database** (AlphaEarth embeddings), tracks objects across
   dates with a same-object probability, detects change, and spots aircraft in flight on
   10 m imagery.

| A situation, with its satellite check | Time machine: San Diego, 7 cm per pixel |
|---|---|
| ![Situation dossier](docs/situation.jpg) | ![Time machine](docs/timemachine.jpg) |

| A film: the Beirut port explosion, found by radar | Tripwire, with its record |
|---|---|
| ![Film](docs/film.jpg) | ![Tripwire](docs/tripwire.jpg) |

| Shockwave: the Beirut explosion, heard by 11 stations | Economy: Czech steel going cold, month by month |
|---|---|
| ![Shockwave](docs/shockwave.jpg) | ![Economy](docs/economy.jpg) |

| Space: who sits beside whose satellite today | A rocket leaving Vandenberg, seen by a weather satellite |
|---|---|
| ![Space](docs/space.jpg) | ![Launch Watch](docs/launch.jpg) |

Imagery in the screenshots: Copernicus Sentinel, Esri, Maxar/Vantor, Nearmap, Earthstar Geographics.

```
$ oracle ask "Are there large ships waiting off Fujairah?" --no-llm
  -> geocode {"place": "Fujairah"}                    ok 0.4s  Fujairah -> 25.41474,56.23137 [E1]
  -> search_imagery {..., "days_back": 30}            ok 16.7s 32 images: sentinel-1 18, sentinel-2 7, landsat 7 [E2]
  -> get_events {..., "days": 60}                     ok 0.0s  [sts_candidate] Unusually wide 222 x 82 m hull (possible rafted pair) [E3, E4]
  -> detect_ships {..., "radius_km": 25}              ok 53.3s 101 vessels in sentinel-2 2026-10-04 07:02Z [E5, E6, ...]
  -> next_passes {...}                                ok 0.1s  sentinel-2 2026-10-06T07:02Z, sentinel-1 2026-10-06T14:24Z [E21]

**Bottom line**
- 101 vessels in sentinel-2 2026-10-04 07:02Z (100% of area clear): 9 of 200 m or more,
  25 underway, 76 stationary or unknown [E5]
**What the imagery shows**
- 319 m vessel at 25.23811,56.41183 on 2026-10-04 07:02Z (sentinel-2), underway course 112 [E6]
- [sts_candidate] Unusually wide 222 x 82 m hull (possible rafted pair) ... [E3]
  ...
```

```
$ oracle sites preset chokepoints                 # 14 shipping chokepoints
$ oracle sweep --lookback 20                      # imagery -> detections -> tracks -> events
  Strait of Hormuz                 +5 images  +94 objects   90 tracks  +15 new events
  Suez Canal south anchorage       +5 images  +272 objects  205 tracks  +35 new events
$ oracle track T4348aa0879d                       # one anchored ship, radar + optical
  5 sightings 2026-08-23 .. 2026-09-15, sources ['sentinel-1', 'sentinel-2']
  2026-08-23T22:47Z sentinel-1  1.26049,103.87848  218 m  same-object p=1.0
  2026-08-27T03:37Z sentinel-2  1.26023,103.87938  122 m  same-object p=0.569
  2026-09-03T11:24Z sentinel-1  1.25954,103.87936  107 m  same-object p=0.608
  2026-09-04T22:47Z sentinel-1  1.25889,103.87913   90 m  same-object p=0.991
  2026-09-15T11:24Z sentinel-1  1.25840,103.87885  222 m  same-object p=0.957
$ oracle detect "32.1545,-110.8530" -r 0.6        # YOLO on 30 cm NAIP: aircraft boneyard
  100 objects in 151s: aircraft 61, vehicle 32, large-vehicle 5, helicopter 2
$ oracle brief --since 7d                         # ranked write-up of what changed
```

## What "free" can and can't get you

You can't get free sub-metre imagery of *any* point on *any* date. Commercial satellites
only image what someone pays for. Live video from space of any spot doesn't exist for the
public at any price. Oracle combines every free archive and picks the best:

| source | resolution | coverage | revisit | licence |
|---|---|---|---|---|
| `umbra` | **16-50 cm** radar | ~8,000 collects over selected ports, airbases, mines, disasters | some sites weekly, 2023+ | CC BY 4.0 |
| `wayback` | **15 cm-1 m** optical | most populated land: Esri's basemap archive (Maxar/Vantor, Airbus, aerial) | months to years, 2014+ | Esri ToU, *view only* |
| `maxar` | **30-50 cm** optical | ~60 disaster/crisis events, pre + post | event driven | CC BY-NC 4.0 |
| `naip` | **30-60 cm** aerial | continental US | every 2-3 years | public domain |
| `capella` | **0.5-1 m** radar | ~2,300 collects worldwide | irregular, 2020+ | CC BY 4.0 |
| `openaerialmap` | **3-50 cm** drone and aerial | scattered, often disasters | irregular | CC BY 4.0 (most) |
| `cems` | **0.4-4 m** optical, read from each file | worldwide disaster/crisis activation areas (Copernicus EMS Rapid Mapping: WorldView, Pléiades Neo, Legion, GeoEye, SkySat) | one-off pre/post-event collects | Copernicus EMS / EC reuse notice |
| `ortho-fr`, `ortho-es`, `ortho-ch`, `ortho-at`, `ortho-nl`, `ortho-jp` | **8-50 cm** aerial | France, Spain, Switzerland, Austria, Netherlands, Japan (national orthophoto mosaics) | per national survey | open government licences, *view only* |
| `sentinel-2` | 10 m optical | **everywhere**, land + coastal seas | **2-3 days**, 2015+ | Copernicus open |
| `sentinel-1` | 10 m radar (through cloud, at night) | everywhere | 6-12 days, 2014+ | Copernicus open |
| `landsat` | 30 m optical | everywhere | 8 days, 1982+ | public domain |

So the realistic global loop is **maritime**: Sentinel-1/2 every few days everywhere,
plus sub-metre radar where Umbra/Capella task it. **Object detection** (aircraft, cars)
needs sub-metre optical imagery: Maxar event data, NAIP (US), or imagery you supply
with `oracle detect --file`.

## Install

Python 3.10+. Wheels bundle GDAL/PROJ, so you don't need any system packages.

```
git clone https://github.com/overlordxrz-source/oracle && cd oracle
python -m venv .venv && . .venv/bin/activate
pip install -e ".[all]"     # or: -e .  (core) | ".[ai]" (YOLO, super-res) | ".[embed]" (AlphaEarth) | ".[llm]" (Claude) | ".[clip]" (video checks)
oracle serve                # http://127.0.0.1:8000
```

**The language model is optional.** Oracle uses the first of these it finds:

| set up | what you get |
|---|---|
| `ANTHROPIC_API_KEY` (paid) | Claude: the strongest agent, with web search |
| `GROQ_API_KEY` (free account) | Groq's free models; Oracle fits each request in their 8,000 tokens a minute and rotates between models |
| [Ollama](https://ollama.com) running, e.g. `ollama pull qwen3` | a local model: private, no limits |
| `ORACLE_LLM_BASE` + `ORACLE_LLM_MODEL` | any other OpenAI-compatible server |
| nothing | an offline playbook that runs the same tools and writes a plain answer |

`ORACLE_LLM_PROVIDER=claude|groq|ollama|custom` forces one. `oracle doctor` checks your setup: acceleration, model choice, credentials, storage,
and whether every data source is reachable.

### Hardware: it adapts on its own

YOLO picks the device and model size automatically:

| machine | device | default model |
|---|---|---|
| NVIDIA GPU | `cuda:0` | `yolo11x-obb` (largest, most accurate) |
| **Apple Silicon (M1-M5)** | `mps` (Metal) | `yolo11x-obb` |
| CPU only | `cpu` | `yolo11l-obb` (found 256 cars vs 161 for `s`) |

On a Mac, `pip install -e ".[all]"` installs a PyTorch build with Metal support, and
Oracle sets `PYTORCH_ENABLE_MPS_FALLBACK=1` so the few unsupported ops fall back to the
CPU. A **MacBook Air has no fan**: a single detection is fast, but a long sweep of
YOLO sites will throttle after several minutes. For sustained runs use
`ORACLE_YOLO_MODEL=yolo11l-obb.pt` (or `--model`). Super-resolution also runs on the Apple GPU. The ship,
change, embedding and aircraft-in-flight analyses don't need a GPU at all; they're
I/O-bound.

Overrides: `ORACLE_DEVICE=cpu|mps|cuda:0`, `ORACLE_YOLO_MODEL=<weights>`,
`ORACLE_DB=<path>`, `ORACLE_CACHE=<dir>`.

## Crystal (`/crystal`)

One prompt instead of twenty views. It reads fast lower-case typing, picks the instrument, and shows its work:
each picture appears as it is searched and every find gets a box with its kind, size and confidence.
Then a short answer, the evidence with its sources, what it can't tell you, and a sheet of close-ups. Scroll on
the big picture to zoom, drag to move.

| You type | Oracle does |
|---|---|
| `ships off cuba`, `boats in the black sea` | **Sweep**: every ship over 90 m in open water, from the newest clear pictures |
| `is the us about to strike cuba` | **Flashpoint**: talk against movement, plus a sweep of the water around it |
| `show me norfolk naval station`, `planes at geneva airport` | The sharpest free picture, with YOLO on it |
| anything else | The full Oracle agent |

"Live" means the detecting is live. The pictures are hours to months old, and each one carries its date.

### Sweep

Reads a whole coast at 20 m, keeps bright spots that stand alone, and checks the brightest 25 per picture at
10 m. Most lone bright spots at sea are small clouds, surf or seaweed, so each find gets a ship score from its brightness, edge,
colour and shape, fitted on 99 ships and 29 look-alikes labelled by eye. On examples it hadn't seen, 96 of 100
rated 50% or more were ships. Checked by eye afterwards: 13 of 15 hits off Cuba and about 18 of 24 off Taiwan were ships;
wind turbines, platforms and the odd cloud made up the rest. It needs about 3 GB of memory and 40 to 80 seconds.

### Flashpoint

Is it about to happen, or is it only talk? For one country it sets what people *say* (prediction markets, headlines)
against what *moves* (warships reported nearby, military aircraft against Oracle's own earlier looks, GPS interference against the week
before, internet outages), gives one verdict, and lists what it is blind to. The market price comes with a
track record: of 55 past strike and invasion questions priced 10-30% six days before their deadline, 11 came
true, from 6 separate crises (`python scripts/build_flash_track.py` rebuilds the table). Countries only: it names no targets
and no unit positions.

### YOLO on aerial photos

France, Spain, Switzerland, Austria and the Netherlands publish open aerial photos of 8 to 30 cm. Crystal reads one
square into memory, searches it and keeps only what it found. France pixelates its military sites in these photos; Oracle notices, says
so and shows Esri's view instead.

## The console (`oracle serve`)

A dark, minimal, full-screen map. The basemap is dimmed so detections and change stand
out. The command bar (⌘K or `/`) does two things: type a question and Oracle
**investigates**, or type a place or `lat,lon` and it **goes** there. The views sit in a
slim dock on the left:

- **World.** The living globe. Situations in a ranked list and on the map, with military
  aircraft, ships and imaging satellites moving in real time. Open one for its reports, the
  sensors that agree, the before/after swipe and the test behind the verdict. A slider
  replays the last week (only the hours Oracle was running). *Tour* flies you through the top.
- **Any point.** Click anywhere: what is near it, when free satellites pass, the time
  machine, the sharpest image with YOLO, and the newest Sentinel-2 pass AI-sharpened.
- **Fleet.** Carriers and amphibious ships where they were last reported, and the harbour
  census.
- **Watch.** Your zones and their alerts.
- **Brief.** Last night's open questions, each explanation with its share, the evidence, and
  what would settle it. *Play the brief* flies you through it.
- **Tripwire.** The hotspots ranked, what is off normal there today, and the score sheet.
- **Dark ships.** Hunt a watched strait, or follow silent hulls over three passes.
- **Damage.** Radar before and after a date, on the map or as a film.
- **Clip check.** Drop in a photo or video with its claimed place and time.
- **Shockwave.** Give a place and a rough time; see who felt it and play the wave outward.
- **Economy.** Straits against their own past year, and a country's plants by their heat.
- **Odds.** What the markets moved on since yesterday, Oracle's own number, and the score.
- **Rewind.** Drag back to a moment. *Check the record* proves nothing was changed since.
- **3D** (top right) puts real terrain under everything. *Play as film* in any situation
  tells it in shots: the globe, the reports, the satellite crossing, before, after, verdict.
- **Basemaps.** *Sharpest* (Esri), *Yesterday* (NASA, 250 m, the whole planet daily) and
  *Lights* (night lights).
- **Ask.** Live investigation: every tool call appears as it runs, with its inputs,
  timing, result and the evidence it produced. Thinking summaries appear too when
  Claude is the engine. The answer's citations are pills: click one to fly to it and
  open the evidence (the detection chip, or before/after crops for a change). Evidence
  with a location is plotted on the map. A provenance line counts cited, uncited and
  unknown evidence. Past investigations are kept.
- **Change.** Pick optical or radar and a recent or same-season-last-year baseline,
  then run on the selected area. Change regions are drawn on the map by kind, and each
  opens a before/after pair.
- **Discover.** Foundation-model search. *Find similar*: click one or more example
  places on the map, and every look-alike in the area lights up, ranked. *Long-term
  change*: what changed between any two years since 2017. *Embedding map*: the 64
  learned dimensions as false colour (or k-means segments), showing structure no
  single image shows.
- **Imagery.** Search all archives for the area you clicked or typed. Results are
  ranked, and a **timeline** shows every scene by source and date: click a scene,
  step with ←/→, **play** through them, or **blink** (B) between two dates to spot
  changes. Any scene streams onto the map at full resolution from its COG. Scene
  cards also have **Find ships / Detect objects** and **PNG / GeoTIFF** export, and
  Sentinel-2 cards add **Enhance ×4** (a 2.5 m AI view, labelled as such) and
  **Planes in flight**.
- **Objects.** Everything the detectors found in view, clustered so tens of thousands
  stay fast. Filter by class and confidence; click one for an image chip, its size,
  heading, wake, AIS match or dark flag, and its track.
- **Tracks.** Objects seen more than once. The inspector shows a chip for every
  sighting with a *same-object* probability bar for each link, plus the "possibly
  also" alternatives the tracker considered.
- **Sites.** Watched places with severity badges and per-image activity bars (cloudy
  passes are dimmed). Load presets (chokepoints, naval bases, US airbases), add a
  site, sweep one site or all of them, or show a site's **pattern of life**: a heatmap
  of where its vessels, aircraft or vehicles usually are.
- **Events.** Ranked events (click to fly there) and a one-click brief.

Selecting an area also shows the **next free looks**: when Sentinel-2, Sentinel-1 and
Landsat will next pass over it.

The server binds to 127.0.0.1. Endpoints that read imagery only accept URLs from the
public data buckets the sources use (an allowlist), so they can't be used to fetch
arbitrary URLs.

## CLI

```
# the live world
oracle world     [WHERE] [-r KM] [--kind conflict] [-n 20]   # what is happening right now
oracle sharp     WHERE [--no-yolo]                # every sub-metre image of a point, YOLO on the best
oracle fleet                                      # US carriers and amphibious ships, last reported
oracle berths    [HARBOUR] [--months 6] [-o x.png] # every hull in a naval harbour, over time

# forecasts, dark ships, damage, clips
oracle flash Cuba                                 # about to happen, or only talk?
oracle coast Cuba                                  # every ship over 90 m off a whole country
oracle tripwire  [--offline]                      # how deadly the next two weeks will be, 29 hotspots
oracle dark      [WATER] [--passes 3]             # ships radar sees that don't broadcast
oracle blast     WHERE DATE [-r 2]                # buildings that changed for good after a date
oracle clip      FILE [--where W] [--when T] [--shadow 1.4]
oracle night     [--last] [--plain]               # work through the open questions now

# explosions, economy, odds, the record
oracle listen    WHERE TIME                       # was there a big blast? place, time, size
oracle pulse     COUNTRY                          # which plants went cold, and when
oracle ripple    [all|tankers|containers]         # straits off their normal, and what moved with them
oracle odds                                       # prediction markets beside Oracle's own forecasts
oracle blackbox  [status|verify|at|export|anchor] # the sealed record
oracle ear       WHERE TIME [--slack MIN]         # was that blast heard through the air as well?

# space, radar noise, self-taught rules
oracle orbits                                     # satellites beside someone else's, moving, burning
oracle launch    PAD TIME                         # did a weather satellite see the rocket go?
oracle radar                                      # each region's radar noise against its own past
oracle rules                                      # what Oracle worked out by itself, and its score

# imagery
oracle search    WHERE [-r KM] [--days N | --start D --end D | --date D] [-s a,b] [--max-cloud P] [--sort best|resolution|date|cloud]
oracle fetch     WHERE [...] [-n 3] [--res M] [--format png,tif] [--enhance]
oracle history   WHERE                            # every sub-metre Wayback capture at a point
oracle timelapse WHERE --start D --end D --every week|month|quarter|year -o out.gif
oracle index     [--refresh]                      # (re)crawl Maxar/Capella/Umbra catalogs

# detection
oracle ships     WHERE [-r KM] [--days N] [-s sentinel-2|sentinel-1|umbra|capella] [--min-length M]
oracle detect    WHERE | --file my.tif [--classes aircraft,helicopter] [--prompt "fighter jet,truck"]
                 [--model yolo11s-obb.pt] [--no-vehicles] [--site NAME]

# ask (the agent)
oracle ask       "QUESTION" [--llm | --no-llm] [--no-web] [--max-calls 20] [--effort high] [-v] [--json inv.json]

# foundation model (AlphaEarth embeddings), super-resolution, aircraft in flight
oracle similar   AREA --like "lat,lon" [--like ...] [--unlike ...] [-r 20] [--year 2025]
oracle evolve    WHERE [-r 5] --from 2017 --to 2025       # long-term change between years
oracle embed     WHERE [--year 2025] [--segments 8]       # false-colour embedding map
oracle enhance   WHERE [-r 1.5] [--date D]                # 10 m -> 2.5 m (view only, not evidence)
oracle airborne  WHERE [-r 10] [--date D] [--images 3]    # aircraft in flight: speed, heading

# change, orbits
oracle change    WHERE [-r KM] [-s sentinel-2|sentinel-1] [--after D] [--before D] [--baseline recent|anniversary] [--site S]
oracle passes    WHERE [--days 7] [--families sentinel-2,sentinel-1,landsat] [--all]

# intelligence loop
oracle sites     add NAME WHERE [-r KM] [--kind maritime|naval|airbase|ground] | list | rm NAME
oracle sites     preset chokepoints|naval-bases|airbases-us|all
oracle sweep     [--sites a,b] [--lookback 30] [--loop 21600] [--webhook URL] [--brief brief.md]
oracle tracks    [--site S] [--min-obs 3] [--status active|departed|lost]
oracle track     ID                               # every sighting + same-object probabilities
oracle events    [--since 7d] [--site S] [--min-severity 0.5]
oracle brief     [--since 7d] [--llm | --no-llm] [-o brief.md]
oracle ais       load positions.csv [--bbox w,s,e,n] [--start D --end D]
oracle db                                         # database location + counts
oracle doctor                                     # hardware, models, credentials, network
```

`WHERE` = `lat,lon` | `west,south,east,north` | a place name (OpenStreetMap geocoding).
A "global watcher" is just `oracle sweep --loop 21600 --webhook ...` running somewhere.
It posts new high-severity events to Discord or Slack.

## How it works

```
 archives ──search──▶ scenes ──detectors──▶ observations ──tracker──▶ tracks ──analytics──▶ events ──▶ brief
 (8 free)            (ranked)  ships S2/SAR   (SQLite+R*Tree)  same-object p   arrivals, anomalies,   Claude /
                               YOLO-OBB                        per link        dark vessels, ...      built-in
```

### The live world

- **Reading.** Headlines from 14 newsrooms and GDELT are placed on
  the map with an offline gazetteer (GeoNames) and sorted into conflict, maritime, unrest,
  disaster and so on. Reports of one event are grouped by wording, place and time.
- **Confidence** rises with *independent* outlets (copies of one wire story count once) and
  with sensors that agree: new heat, quakes, jamming. Each is weighted, none is proof.
- **Unusual** compares with how often that part of the world normally makes such news.
- **The satellite verdict** asks: did this place change more than it usually does? The first
  clear image after the event and up to six ordinary earlier ones all face the same test. The
  event has to beat every one of them by a wide margin, and must not look like the same weeks
  of earlier years (flooded rice fields, winter marshes). "Confirmed" also needs a later image
  that still shows it; "likely" is one image so far.

How well does the verdict work? `python scripts/validate_looks.py` runs it on known events
and on the same places on ordinary days. Results on 24 December 2026:

| 28 places, judged with free 10 m imagery | flagged | nothing seen | no usable image |
|---|---|---|---|
| **Real events**, places used for tuning (14) | 6 | 6 | 2 |
| **Real events**, places held out (14) | 9 | 1 | 4 |
| Same places, one year earlier (28) | 3 | 21 | 4 |
| Same places, two years earlier (28) | 3 | 20 | 5 |

So it saw 15 of the 22 events it could judge, and raised a flag on 6 of 47 ordinary
days (13%). Most of those six are farmland being flooded, burnt or ploughed; the
ground did change, but no event caused it. Read a flag as "go and look", not as proof. The
"same season" rule was added after a first run of this test, so the one-year-earlier row
is slightly flattering; the two-years-earlier row was run only once.

It sees burn scars, big floods and large depot fires. It missed the Beirut port blast, the
Derna flood and the Moss Landing battery fire: single buildings, short floods and anything
under cloud are beyond free 10 m imagery. "Nothing seen" is **not** evidence that nothing happened.

### Tripwire: a forecast that shows its record

Ridge logistic regressions on deaths already known (UCDP, which lags by weeks) and on daily
news counts per kind of event (GDELT). GPS jamming, internet outages and shipping were
tested too and added nothing, so they are only shown, not used. Replayed day by day from
July 2023 to November 2026 over 29 hotspots, never seeing the future:

| in the next 14 days | happens | AUC | Brier score | always saying the average |
|---|---|---|---|---|
| 25 or more killed | 57% | 0.92 | 0.114 | 0.245 |
| 100 or more | 30% | 0.89 | 0.123 | 0.210 |
| 400 or more | 9% | 0.92 | 0.043 | 0.082 |

When it said about 81% for "100 or more", it happened 83% of the time. **Most of that skill
is knowing which wars go on.** Sudden escalations are another matter: the *off its normal*
alarm had the place in its top three the day before 7 of 39 of them, against 4 by luck
(p = 0.10). It missed 7 October 2023, the offensive that toppled Assad and the fall of
El Fasher. Rebuild it with `python scripts/build_tripwire.py`.

### Dark ships

Sentinel-1 finds the hulls. Each broadcast is moved to where the radar would have drawn it (a
moving ship appears beside its wake) and matched. What stays unmatched must also
echo in the second polarisation, be absent from earlier passes on the same orbit, and lie
where other ships *were* heard; otherwise it is called small, fixed or unknown, not dark.
Against complete Danish AIS on two days, 18 radar images of six straits:

- 208 of 210 ships of 50 m or more in open view were found and named (99%).
- Had those ships been silent, 206 of 232 (89%) would have been called dark.
- 8 hulls were called dark, in waters where nearly every ship broadcasts: about
  0.4 per image, so treat one dark hull as a lead, not a finding.
- No broadcast was wrongly called fake. The motion correction cut the typical gap between
  hull and broadcast from 268 m to 76 m.

A ship can only be called dark where Oracle was recording broadcasts when the radar passed.
The Finnish waters need no key; Hormuz, the Red Sea and the others need a free
aisstream.io key. Leave `oracle serve` running. Check it with
`scripts/validate_darkfleet.py`.

### Blast radar: damage from Sentinel-1

A per-pixel test on each orbit track, after the
[Pixel-Wise T-Test](https://arxiv.org/abs/2405.06323): a year of passes before the date, the
two newest after it, on built-up ground only. The threshold comes from the same place: the
test is repeated on four quiet dates with the same gap. Against the UN's building by
building damage maps (0.5 is a coin flip, 1.0 perfect):

| Gaza City | Jabalia | Khan Yunis | Deir al-Balah | Rafah | Chernihiv | Irpin | Hostomel |
|---|---|---|---|---|---|---|---|
| 0.75 | 0.76 | 0.72 | **0.59** | 0.75 | 0.82 | 0.84 | 0.78 |

Settings were chosen on part of Gaza; Rafah and the Ukrainian towns were kept aside.
Twelve quiet cities raised no alarm. It marks the worst blocks, not all: about a fifth of the
badly damaged ones in the Ukrainian towns, 4-69% in Gaza. **"Nothing stands out" doesn't
mean nothing was hit.** Building sites look like damage too.

### Clip check

Each test asks one narrow question and says *fits*, *contradicts* or *can't tell*: the
file's own time and position, whether the footage was checked here before with another
story, sunlight at the claimed hour, the weather on record, and the sun height a shadow
implies. Oracle never calls a clip genuine; the best result is that nothing contradicts it.
The footage is deleted after the check.

The skyline test only draws the real hills over the picture for you to compare. As a
judge it failed: on 16 street photos with known positions it recognised the true place once,
and a wrong place once. So it has no vote.

### Shockwave

Downloads the raw shaking from up to 32 open stations, then asks which point and second
explain the most arrivals at once. The same search on shuffled data says how good a match
luck can make. If nothing is found it says how big a blast it *would* have heard.

| Test | Result |
|---|---|
| 32 US quarry and mine blasts not used for tuning | 26 found, none misplaced; typical miss 2.8 km and 0.75 s |
| 32 quiet moments at the same places | 2 false alarms, both below magnitude 1 |
| 31 events in eastern Europe | above its own stated limit it heard 13 of 15, though one fix was 72 km off and one was a neighbouring blast; below the limit, 1 of 16 |
| Beirut 2020, Nord Stream 2022 (two), Toropets 2024 | all heard, 4 to 54 km off |

Read "likely within" loosely. It held for 96% and 92% of the US blasts, but those tests helped
set it, and Beirut missed: 33 km off with 27 stated, because most stations were far away.
Magnitudes run about 0.4 low. Shells, drones and most missiles are too small to hear, and
Ukraine has few open stations. It can't tell a blast from a shallow earthquake.

**The second ear.** Where microphone arrays for very low sound are open (Romania, Hungary,
Germany), Oracle asks whether the blast also came through the air from the right direction at
the right time. Of ten known blasts in Ukraine and Russia it heard one, the Khmelnytskyi depot
of May 2023, at all three arrays, up to 964 km away. The wind decides who hears, so silence
means little. On quiet days 0 to 5% of random places also pass, so it never claims better than 3%.

### The Skeptic

Every situation is attacked with rules, no language model needed. We planted errors in 109 real
stories. Half were used to write the rules; these are the scores on the other half:

| Planted error | Doubted |
|---|---|
| Many copies of one text | 93% |
| An old story told as new | 69% |
| Pin moved to another country | 65% |
| A drill, film or figure of speech, worded in new ways | 40% |
| Nothing planted | 9%, some of them rightly: a bombing in Pakistan that Oracle had pinned in Afghanistan |

A doubted story sinks in the list and gets the next satellite look. One seen from orbit is doubted less.

### Space: Orbit Watch and Launch Watch

*Orbit Watch* keeps the public orbit of every satellite from the day you start it. Neighbours are
state craft within about 90 km of someone else's, by today's orbits. Engine burns are steps in
height that drag can't explain. Checked against operators' own logs, for satellites it was not
tuned on, it found 41 of 64 burns of SPOT-2, 11 of 21 of SPOT-5 and 12 of 34 of Envisat (counting
those over 25 m), usually a day later, with about one unexplained alarm a year each.

*Launch Watch* looks for a spot that turns warm in a water-vapour band and a heat band at once:
a rocket plume, above most of the weather. The rule was set on 2025 and then tried once on 2026:

| 2026 | Seen |
|---|---|
| American launches with a picture 60 to 190 s after liftoff | 44 of 54 |
| All American launches | 45 of 97 |
| East Asian launches with such a picture | 4 of 24 |
| All East Asian launches | 7 of 91 |
| North Korean missile launches | 0 of 9 |
| False alarms at quiet times, American sites | 0 of 119 |
| False alarms at quiet times, East Asian sites | 0 of 108 |

So it is good over America and poor over Asia, where pictures come every 10 minutes and rockets
are smaller. No free weather satellite covers Europe, Russia or the Middle East without an account.
`ORACLE_PADS=canaveral,vandenberg` watches those sites all the time, at up to 1 GB a day each.

### Radar Weather

Powerful C-band radars on the ground spoil Sentinel-1's own picture, and ESA notes it in every
file. Oracle counts the spoiled share per region per 12 days. Eastern Ukraine went from 0.9% in
December 2021 to about 22% now; the Sahara and the Amazon stay near zero. Weather radars and radio
links count too. Oracle refuses any box under 3 degrees: this is a mood, not a map of radars.

### The loop that teaches itself

Each week Oracle marks what was unusual in 227 series (deaths, news, jamming, outages, ships). It
writes rules of the form "after this, that", lets each bet every week, and keeps only those that
beat the plain habit of the place. Replayed over July 2023 to December 2026 it wrote 560 rules and
kept 31. Fed 25 shuffled histories it kept 16 on average and never more than 24, so there is
something real in it and **about half the kept rules are luck**. Its forecasts were 6% better than
the plain ones, but 2 of 25 shuffled runs did as well. Only the bets it seals from now on count.

### Pulse and Ripple

*Pulse* follows NASA's nightly heat detections at each plant and raises an alarm when the
dark spell is longer than cloud (measured at each site) and the plant's own habits explain.
Port Talbot's last glow was 28 September 2024, two days before its last iron; Ostrava's was
23 October 2023, the day its furnace stopped. Replayed over the UK, Czechia, Poland,
Slovakia and Italy it raised 22 alarms in about 265 plant-years. **Only three were closures.**
Most of the rest were plants that later came back, so an alarm means "stopped", not "closed".
As a guide to a country's metal output it is weak (correlation 0.33), so it isn't sold as one.
The open archive ends about a year back.

*Ripple* compares ships through 28 straits with each one's own past year (IMF PortWatch). By
26 December 2023 it flagged Bab el-Mandeb at −29%; by 1 February 2024, −56%, with Suez at −47%
and the Cape of Good Hope at +61%. It lists straits that have moved together more than chance
allows. There are few, and a shared habit is not a cause.

### Odds and the black box

*Odds* reads Polymarket and Manifold and never trades. A language model gets the question, the
rules and Oracle's evidence, but not the price. Only its first number counts, and there is no
verdict before 30 answered questions. **None have been answered yet, so nothing shows that
Oracle is any good at this.** It needs a model: Groq's free tier, Ollama or Claude.

The *black box* is an append-only log where every entry carries the hash of the one before, so
a later edit breaks the chain. It stores when a thing happened and, separately, when Oracle
learned it, which is what a fair backtest needs. `oracle blackbox export` writes JSON lines for
other tools. A chain alone can't stop someone rebuilding the whole file; `anchor` closes that
gap by sending only the latest hash to OpenTimestamps, and runs only when you ask.

### Night analyst

At 05:00 it takes up to six open questions: hotspots off their normal, reports one source
carries, strikes old enough for radar to judge. Each explanation starts even, and every piece
of evidence shifts the shares by a written-down factor (`oracle/live/night.py`). Those
factors are judgement, not measured odds, so read the shares as a ranking. A language model
only writes the summary, and none is needed.

### Detectors

- **Ships, Sentinel-2.**
  - **Water mask:** ESA's scene classification, with ship-sized "holes" put back
    (unless they're vegetated islands).
  - **Candidates:** blobs k sigma brighter than the local water in near-IR.
  - **Hull test:** long blobs must be thin; the spine must be straight (hulls stay
    within 2-5 m of a line, cloud streaks wander 7-25 m); and the spectrum must look
    like paint (brighter than water in red; flat, puffy blobs are cloud).
  - **Validation:** tuned on the Malacca and Singapore straits and the Andaman Sea.
    Every hull of 150 m or more was kept, and 5 of 6 cloud and surf look-alikes were
    rejected.
  - **Motion:** a foam wake (bright in blue, dark in NIR) behind the hull marks a ship
    underway and gives its heading. In Malacca, every underway tanker read 306-310°,
    matching the imagery.
- **Ships, radar (Sentinel-1, Umbra, Capella).** Water comes from the **ESA
  WorldCover** 10 m land mask. A backscatter threshold fails on wind-roughened sea:
  at Hormuz it found 0-4 ships per image, while the land mask found 5-14. Detection
  is a local-contrast (CFAR-style) test in dB.
- **Objects, YOLO11-OBB (DOTA).** Detects planes, ships, small and large vehicles,
  helicopters and storage tanks as oriented, georeferenced boxes. YOLO is
  scale-sensitive, so Oracle runs two passes and measured where each works:

  | target | best resolution | measured result |
  |---|---|---|
  | aircraft | 0.6-0.9 m/px | 65-68 aircraft at the Davis-Monthan boneyard, vs 57 at native 0.3 m |
  | cars | upsampled to ~0.15 m/px | 256 at 0.13 m in a Tucson lot, vs 0 at 0.3 m |

  `yolo11l-obb` is the default because it found the most cars (256 vs 161 for
  `yolo11s-obb`). `--prompt` switches to **YOLO-World** open-vocabulary detection.
  It's zero-shot on overhead views, so treat it as a lead generator: it found 7 of
  ~30 planes. Known weak spot: cars parked bumper-to-bumper on hazy imagery.

### Rejected on purpose: ship speed from one Sentinel-2 image

Sentinel-2 bands are captured up to 2.6 s apart: B08 at +0.264 s, B03 at +0.527 s
and B04 at +1.005 s after B02 (Binet et al., ISPRS 2022). So moving objects shift
between bands. That works for aircraft, which shift ~200 m. For ships, Oracle measured
it and rejected it:

- **Visible bands:** hull paint and foam change the ship's shape from band to band by
  more than the ~1 pixel of motion, so errors were 6-19 kn.
- **Red-edge bands:** they agree with each other, but band-to-band misregistration
  still made **anchored** ships read 1-13 kn.

Speeds come from the tracker (position change between sightings) or from AIS instead.
For aircraft the same effect is large and clean, and Oracle uses it: see *Aircraft in
flight* below.

### The tracker: "is this the same object, and how sure are we?"

For every existing track T and new observation o, Oracle computes a likelihood ratio:
*o is T seen again* vs *o is an unrelated object somewhere in the site*. It multiplies:

- **Kinematics.** T either stayed put (a Gaussian on both position errors) or moved.
  If T has a measured velocity, Oracle dead-reckons with growing uncertainty;
  otherwise any point within max-speed × Δt is equally likely. A wake heading that
  agrees with the displacement boosts the score.
- **Attributes.** Length must agree within each sensor's error (radar's error is
  wide, because side-lobes inflate lengths). Parked objects must keep their
  orientation.
- **Persistence.** The prior odds that the object is still there after Δt (vessels:
  days; vehicles: hours to days; aircraft: weeks).

Each pair's ratio is normalised against every competing track, every competing
observation and "new object", which gives a probability. The final assignment is the
global optimum (the Hungarian algorithm). Links under 50% start a new track, and the
near-misses are kept as "possibly also" alternatives. A track only counts as
**departed** after it's missed in two passes that were actually clear (Oracle records
how much of each pass was cloud-free), so a cloudy image doesn't "lose" anything.
Tracks are rebuilt deterministically on every sweep.

### Events and briefs

Each site is judged against its **own** history:

- **Arrivals:** only counted after a clear baseline image.
- **Count anomalies:** a robust z-score against the site's own counts per class and
  sensor.
- **Busy sites:** in a crowded anchorage, turnover is rolled up into one event and
  down-weighted.
- **Other events:** dark vessels (when AIS is loaded), fast movers, ships loitering
  14+ days, and a task-group hint.

Briefs are built from a compact digest (counts vs baseline, top events, notable
tracks, data gaps):

- **With Claude** (`claude-opus-5-5`): an analyst-style brief with a bottom line up
  front and calibrated estimative language, tied to the digest's numbers. It's told
  not to identify specific vessels or units unless AIS did, and not to speculate on
  intent. Server-side refusal fallbacks are enabled.
- **Without:** the same digest as a Markdown report.

### Change detection: "what is physically different?"

Detectors only find classes they were trained on. Change detection finds what's new
whatever it is: earthworks, a new pier, a flooded field, a burn scar.

- **Optical (Sentinel-2, 6 bands, 10 m).** Up to three clear earlier images are
  composited per pixel (median, with cloud, shadow and snow masked by the scene
  classification) into a **baseline**. Two-date differencing is noisy (haze, a parked
  ship, one bad pixel); a multi-date baseline cancels most of that. For each index
  (NDVI, MNDWI, NBR, brightness, SWIR) the difference becomes a **robust z-score
  against the whole area**, so scene-wide shifts from season, sun or atmosphere cancel
  out. Classes, in priority order:
  - `new_water` and `water_loss`: need the water index and SWIR to agree, which keeps
    out glint, plumes and algae;
  - `burn`: a large NBR drop where the ground got darker (char), unlike cleared soil,
    which brightens;
  - `vegetation_loss`;
  - `new_bright_surface`: needs SWIR to brighten too, which haze can't do;
  - `surface_change`: change-vector magnitude over the haze-robust bands.

  Ship-shaped "water loss" is dropped, because ships have their own detector.
  `--baseline anniversary` compares with the same season last year, so harvests and
  leaf-fall don't read as change.
- **Radar (Sentinel-1, VV+VH).** Speckle is suppressed with 5×5 multilooking plus a
  temporal mean over the baseline. Change is a log-ratio of at least 3 dB plus a
  robust-z test, split into `radar_increase` (new structures, vehicles, containers) and
  `radar_decrease` (removal, flooding). The sea is masked with WorldCover, and the
  baseline prefers images from the same orbit direction as the newest image.
- **Measured.** At Palm Jebel Ali (active construction), optical and radar both
  concentrated change on the island's trunk. Zooming in on the top optical region
  showed new dark excavation and a newly filled basin. The first version also flagged
  turbid lagoon water as "water loss"; the SWIR test now removes that. The port of
  Fujairah came back with no change across two weeks.

### Pattern of life

- **Ship-to-ship (STS) rendezvous.** Two hulls lying alongside: centres closer than
  their combined beams plus ~60 m, parallel within 25°, overlapping along their
  length, and not one ship passing the other. On 10 m imagery a rafted pair can merge
  into one unusually wide hull, so those are flagged too. A pair seen together on
  several dates scores higher. Crowded anchorages score lower, because rafting there
  is routine.
- **Unusual location.** A kernel density of where each class has been in every
  earlier clear image covering the spot (vessels ~300 m, aircraft ~60 m, vehicles
  ~25 m). A new *stationary* object where history expects under 0.02 objects per look
  is flagged: a ship anchored in a lane nobody anchors in, or aircraft on an apron
  that's always empty. It needs 6+ clear looks first, so it stays silent at new sites.
- **Collection planning.** Public TLEs (CelesTrak, with a mirror and a 12 h cache)
  are propagated with SGP4. Each closest approach is checked against the real imaging
  geometry: a 290 km nadir swath for Sentinel-2, 185 km for Landsat, descending
  daylight passes only, and Sentinel-1's right-looking 345-617 km radar swath. The
  predicted Sentinel-2A pass over Hormuz at 07:02 UTC and the Sentinel-2B pass over
  Singapore at 03:37 UTC both match the archive's acquisition times.

### Planetary search with a foundation model (AlphaEarth Foundations)

AlphaEarth Foundations (Google DeepMind, 2025) compresses a year of Sentinel-1/2,
Landsat, elevation, climate and other data into a 64-number embedding for every 10 m
pixel on land and coastal water. The annual embeddings for 2017-2025 are public as
COGs on Source Cooperative (CC BY 4.0), and Oracle reads them directly.

- **Reading.** A 78 MB tile index is downloaded once and turned into a local R*Tree.
  The COGs are stored bottom-up with one band per dimension, so Oracle reads band
  pairs in parallel (10× faster than serial), flips them, de-quantises the int8 values
  (`sign(v)·(v/127.5)²`) and reprojects. Full-resolution blocks are cached on disk
  (default cap 4 GB, `ORACLE_AEF_CACHE_GB`). The first look at an area costs a few
  hundred MB of download; repeats are instant. A two-year comparison went from 77 s
  cold to 7.6 s warm.
- **Similarity.** Raw cosine similarity is nearly useless for search. Every pixel
  shares a large common component, so in the UAE desert the median pixel scored 0.79
  against a solar farm and plain sand reached 0.98. Oracle **whitens** first: it
  centres on the area's own mean embedding and scales by its principal components.
  Then the solar park scored 0.96, the median pixel −0.02, and the best non-solar
  look-alike 0.56: the right answer, "there's no other solar plant in this 90 km box".
  With 3+ examples (or counter-examples) a small logistic probe on the whitened
  features takes over. The rest of the example's own facility is never reported as a
  discovery.
- **Measured.** From one tank farm at Fujairah, the top three matches were all other
  tank farms, including a separate terminal 11 km north. Lower in the list, tower
  blocks whose round shadows resemble tanks scored 0.82-0.86, so treat ≥ 0.7 as "worth
  checking" and 0.85+ as strong.
- **Long-term change** is the cosine distance between two years' embeddings, with a
  robust z-score over the area. At the Expo 2020 Dubai site, 2017 → 2021 flagged a
  654 ha region centred on the Expo grounds (distance 0.69), with 20.5% of the 6 km
  box changed. Because each embedding summarises a whole year, it's immune to clouds
  and seasons. That's also why it can't see last week (use `oracle change` for that).

### Aircraft in flight

Sentinel-2 records its bands at slightly different moments: NIR 0.264 s, green
0.527 s and red 1.005 s after blue. A jet at 230 m/s moves 23 pixels between blue and
red, so it appears as four blobs on a straight line, spaced exactly 0 : 0.263 : 0.524
: 1. Oracle looks for that spacing. It also requires each blob to be *absent* from
the other bands at that spot: a rooftop is bright in every band at once, a moving
aircraft never is. The first version without that test found 11,455 "aircraft" in
one Dubai scene. With it there were zero false positives in four scenes, and four
real aircraft:

- one on the DXB runway at 164 kn, heading 123°, along runway 12/30 (a takeoff or
  landing roll);
- one on final approach to runway 12, heading 121°;
- two departures or arrivals over the Gulf.

Altitude adds parallax against the satellite's track: about 8.4 m/s of apparent speed
per km of height. The track direction comes from SGP4 on the satellite's TLE at the
image time. When the fuselage heading can be measured, speed and altitude are solved
separately. At 10 m an airliner is only 4-7 pixels, so Oracle only trusts a clearly
elongated blob. A looser test produced a 9 km altitude for a departure that was
certainly about 1 km up. Otherwise it reports the apparent velocity plus the range of
true speeds for 0-11 km altitude.

### Super-resolution (look, don't cite)

`Enhance ×4` runs ESA OpenSR's **SEN2SR** (Aybar et al., 2025), trained on
Sentinel-2/NAIP pairs, on the red, green, blue and NIR bands: 10 m → 2.5 m.
- **Variants.** The 2.3 MB CNN "lite" model runs anywhere: CPU, Apple GPU, CUDA. The
  Mamba "full" model is used when CUDA and `mamba_ssm` are available.
- **Tiling.** Tiles overlap with feathered blending, so there are no seams.
- **Constraint.** The model's hard-constraint layer forces the output, averaged back
  to 10 m, to equal the input: measured error 0.0014 reflectance at Jebel Ali. So it
  can't invent reflectance, but it does invent plausible sub-pixel *structure*.
- **Use.** Oracle shows it labelled as AI-enhanced and never feeds it to a detector
  or cites it as evidence.

### The Oracle agent and provenance

`oracle ask` (or the command bar) runs an investigation:

- **With Claude** (`claude-opus-5-5`, adaptive thinking, server-side refusal
  fallbacks): a manual tool-use loop over 17 tools.
  - **The tools:** geocode, search_imagery, detect_ships, detect_objects,
    detect_change, find_similar, semantic_change, detect_flying_aircraft,
    query_objects, get_tracks, get_track, get_events, next_passes, wayback_history,
    list_sites, monitor_site and ais_positions.
  - **How it runs:** the model plans, starts with cheap queries, runs detectors on
    the newest clear image, corroborates important claims with a second date or
    sensor, and stops when the question is answered. Independent calls in one turn
    run **in parallel**, and evidence is attributed to the right call even then. A
    tool-call budget caps the run (default 20).
  - **Web search** (Claude's server-side tool) adds context: what a facility is, or
    what's been reported there. Every web citation becomes numbered `report` evidence
    with its URL, kept separate from what the imagery shows. Turn it off with
    `--no-web`; if the API key doesn't allow web search, Oracle continues without it.
- **With a free or local model**: the same loop in short form. Oracle reads the live world
  first, sends only the tools the question needs, trims old results to fit the limit, and
  waits or switches model when the provider says so.
- **Offline playbook.** The same tools in a fixed order chosen from keywords in the
  question, with a templated answer.
- **Evidence.** Every fact a tool returns is registered as evidence and labelled:
  - `observation`: one detection in one image, with its chip;
  - `derived`: an algorithm's output, such as tracks, change regions or events;
  - `reference`: a catalog, orbital or gazetteer fact;
  - `report`: open-source reporting found by web search, with its URL.

  The answer has to cite the ids. Afterwards Oracle checks every citation against
  the registry and flags any it doesn't know as unsupported. Investigations are
  stored with their full step trace.
- **Boundary.** Oracle works on places and objects, never people. Questions about
  following a person, reading licence plates, facial recognition or someone's home
  are declined before any tool runs, and the model is told the same.

### AIS: dark-vessel detection

`oracle ais load file.csv` accepts NOAA MarineCadastre (US, free), the Danish Maritime
Authority (free), aisstream.io dumps, Global Fishing Watch exports and most commercial
exports. Each detection is matched to AIS tracks interpolated to the image time, with
distance and length likelihoods. A big hull with **no AIS nearby where AIS coverage
exists** is flagged dark.

## Limits (read before concluding anything)

- **YOLO misses aircraft carriers.** Its training pictures hold almost none, and flat decks look like piers. At Norfolk
  it boxed one of two. The berth log measures hulls instead and does see them.
- **The sweep misses things too**: ships under 90 m, under cloud, near bright shores, and dim grey hulls under about
  110 m. A moving ship is measured with part of its wake.
- **Situations are news, sorted by machine.** Headlines can be wrong, mislocated or
  propaganda. Read the reports before you believe a dot.
- **No feed is complete.** Many military aircraft fly without a transponder. Without a
  key, ships on the live map cover the Baltic only; a free aisstream.io key
  (`AISSTREAM_API_KEY`) adds coastal waters elsewhere. Fleet positions are
  reported regions, up to a week old.
- **"Any time" means any time someone took an image.** Sub-metre views are usually months
  old. The newest view of most places is a 10 m Sentinel-2 pass a few days old.
- 10 m pixels can't identify a ship type. A carrier, a VLCC and a large container ship
  look alike. Lengths include wake, about ±20 m on Sentinel-2 and more on radar.
- Track probabilities are model outputs, not identification. In busy straits with 5-day
  gaps, most ships will rightly get *low* link probabilities.
- Free sub-metre imagery is patchy. Airbase monitoring outside the US needs Maxar
  event imagery or your own imagery.
- There will be false positives (surf lines, the odd cloud streak, platforms, wind
  farms) and misses (small, dark and wooden boats). Use the image chips.
- Wayback releases are mosaics. Check the capture date at your exact point.
- **Forecasts, damage, ships, clips:** UCDP GED (CC BY 4.0), IMF PortWatch, UNOSAT damage
  maps and Danish Maritime Authority AIS (for validation), Open-Meteo weather (CC BY 4.0),
  Mapzen terrain tiles on AWS, `JianyuanWang/skyseg` sky model (MIT), Panoramax street photos
  (for validation).
- **Explosions, economy, odds:** EarthScope, GEOFON, ORFEUS and other FDSN data centres, USGS
  and EMSC catalogues, NASA FIRMS archive, IMF PortWatch, Wikidata (CC0), Polymarket and
  Manifold public APIs.
- **Live feeds:** GDELT, GeoNames (CC BY 4.0), adsb.lol (ODbL), Fintraffic Digitraffic
  (CC BY 4.0), NASA FIRMS and GIBS, USGS, GDACS, gpsjam.org, IODA, CelesTrak and USNI News.
- **Licences:** AlphaEarth embeddings are CC BY 4.0 ("The AlphaEarth Foundations
  Satellite Embedding dataset is produced by Google and Google DeepMind."). SEN2SR
  weights are CC0. Maxar Open Data is non-commercial. Esri imagery is display-only, with
  attribution. Capella, Umbra and WorldCover are CC BY 4.0. Ultralytics code and weights
  are **AGPL-3.0**.
- Change classes are spectral rules, not a trained classifier. "New bright surface"
  can be construction, or a stockpile, or a field after harvest. Always look at the
  before/after chips. Radar change on slopes and buildings is unreliable if the
  baseline mixes orbit directions (Oracle notes it when it does).
- "Likely" passes mean the geometry *allows* an acquisition. Sentinel-1 also depends
  on ESA's acquisition plan.
- Embedding matches are look-alikes, not identifications: a tower block's shadows can
  resemble a tank farm. Embeddings are annual, so they describe what a place *was*
  that year.
- Super-resolution makes edges crisper, not more truthful: it is nowhere near a real 2.5 m
  camera. Super-resolved pixels are a model's guess at sub-pixel detail: for looking, never
  for counting or citing.
- Aircraft-in-flight altitudes are rough; apparent velocity is the solid measurement.
- The agent is only as good as its tools and data. It can pick a poor area: geocoders
  return city centroids, not anchorages, which is why the playbook searches 25 km for
  maritime questions. Read the step trace. Claims it can't cite are flagged.
- **Use it for research, journalism and situational awareness on public data.** It
  works on places and objects. It isn't built to follow individuals, and the agent
  declines such questions: satellite views can't identify people or plates, and don't
  point it at someone's home.

## Tests

```
pip install -e ".[dev]"
pytest              # offline tests: Crystal, Flashpoint, the sweep, launches, orbits, radar noise, second ear, the Skeptic, the rule loop, shockwave, pulse, ripple, odds, black box, tripwire, dark ships, blast radar, clip check, live fusion, satellite verdict, free-LLM limits,
                    # detectors, tracker, events, AIS, store, API, briefs, orbits,
                    # STS/unusual-location, change classes, embeddings search/change/index,
                    # super-resolution tiling, aircraft-in-flight physics, agent loop (mocked
                    # Claude: parallel tools, web citations), playbook
pytest -m live      # smoke tests against the real catalogs
```
