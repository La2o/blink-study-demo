// Version C page (closure.html): every eye closure is found, measured and classified on its own, plus a blink
// counter. Detector, features and scoring live in closure.mjs (ported from the study's Python); this file is the
// page: sources, the 10 frames/s tick, the method selector, the log, the summary and the CSV files.
// The host lets browsers keep scripts for ten minutes. Each release changes this number here and in closure.html.
import {ClosureTracker, measure, isValid, checkPayload, featureVector, scorePayload, RULES, OUTLINES, MOUTH_POINTS,
  FEATURES, MEASURES} from "./closure.mjs?v=c1";
import {drawEye, drawClosures} from "./plots.mjs?v=c1";
const BUILD = "c1";

const $ = id => document.getElementById(id);
const SDK = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21";
const MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const SOURCE_NAMES = {example: "Drawing, not your camera", camera: "Live camera", file: "Local video"};
const BUTTON_NAMES = {example: "Play example", camera: "Start camera", file: "Choose video"};
const EMPTY_HELP = {
  camera: ["Camera preview", "Face the camera in steady light, then start capture."],
  file: ["Video preview", "Choose a video showing one face. It is processed in this browser and never uploaded."]
};
// The study's settings (common.py), used only if models_c.json cannot be loaded: closures, the two rules and the
// long-closure warning still work, without models or blink counter.
const FALLBACK = {detector: {fps: 10, close: .70, reopen: .75, open_level: .90, deep_level: .30, pre_search_s: .5,
  post_search_s: 1, track_margin_s: 1, before_s: 1, after_s: .5, warm_up_s: 30, ear_range: [0, .8], mar_range: [.05, 3]},
  long_closure_s: .83, slow_speed: .55, models: [], left_out: [],
  rules: [{id: "length", name: "No model: closure of 0.83 s or more", numbers: {}},
    {id: "slow", name: "No model: slow blink (EAR range below 0.55 per second)", numbers: {}}]};
const FAMILY_NAMES = {LR: "Logistic regression", DT: "Decision tree", HGB: "Gradient boosting", RF: "Random forest",
  SVM: "Support-vector machine", KNN: "k-nearest neighbours"};
const FEATURE_SET_TEXT = {all: "the 16 eye features of the closure",
  face: "the eye features plus head movement, brows, squint and jaw around the closure"};
// ?speed=N plays the example N times faster (a test aid). The example's warm-up always runs six times faster.
const SPEED = Math.min(50, Math.max(1, Number(new URLSearchParams(location.search).get("speed")) || 1));
const WARM_UP_SPEED = 6;

let catalog = FALLBACK, detector = FALLBACK.detector, loaded = false;
let methods = [], method = "", counter = null;
let source = "example", active = false, generation = 0, timer = null, animation = null, stream = null;
let landmarker = null, objectUrl = null, fileName = "", video = $("video"), visionPromise = null;
// Session state: the tracker keeps every frame; `seen` holds the counted closures in order, `log` the described ones.
let tracker = null, seen = [], log = [], lost = 0, lastSlot = null, now = 0, warmAt = null, frameSource = "";
let lastEar = .30;
const startButton = $("start"), stopButton = $("stop"), stage = $("stage");

// Keep the screen on while a session runs (phones dim and lock within seconds otherwise). Optional everywhere.
let wakeLock = null;
async function holdScreen() {
  if (wakeLock || !navigator.wakeLock) return;
  try {
    const lock = await navigator.wakeLock.request("screen");
    lock.addEventListener("release", () => {if (wakeLock === lock) wakeLock = null;});
    if (!active) {lock.release().catch(() => {}); return;}
    wakeLock = lock;
  } catch {}
}
function releaseScreen() {const lock = wakeLock; wakeLock = null; if (lock) lock.release().catch(() => {});}
document.addEventListener("visibilitychange", () => {if (document.visibilityState === "visible" && active) holdScreen();});

// ---- small helpers -------------------------------------------------------------------------------------------
const fps = () => detector.fps;
const clock = seconds => {
  const s = Math.max(0, Math.floor(seconds));
  return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
};
function timestamp(t) {
  const cs = Math.max(0, Math.round(t * 100));
  return String(Math.floor(cs / 6000)).padStart(2, "0") + ":" + String(Math.floor(cs / 100) % 60).padStart(2, "0") +
    "." + String(cs % 100).padStart(2, "0");
}
const pct = (x, digits = 1) => (100 * x).toFixed(digits) + " %";
const num = (x, digits = 3) => Number.isFinite(x) ? x.toFixed(digits) : "—";
function csvDownload(name, text) {
  const url = URL.createObjectURL(new Blob([text], {type: "text/csv;charset=utf-8"}));
  const link = document.createElement("a"); link.href = url; link.download = name; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function announce(message) {$("sr-status").textContent = message;}
function notice(message = "") {$("notice").textContent = message; $("notice").hidden = !message;}
const current = () => methods.find(m => m.key === method) || null;

// ---- the example: a drawing, not a recording --------------------------------------------------------------
// 100 s at 10 frames/s. The first 30 s are the warm-up (calibration only, shown six times faster); after it,
// ordinary blinks, a few slow and long closures, and at 69 s a short tracking loss that cuts a closure.
const EXAMPLE_SECONDS = 100;
const EXAMPLE_CLOSURES = [[2.0, .2], [5.5, .25], [9.0, .2], [12.5, .3], [16.0, .2], [19.5, .25], [23.0, .2], [26.5, .25],
  [31.0, .2], [33.6, .25], [36.4, .3], [39.0, .2], [41.5, 1.1], [45.0, .25], [47.8, .3], [50.5, .6], [53.2, .2],
  [55.8, .25], [58.0, 1.3], [61.5, .3], [64.0, .25], [66.4, .45], [68.8, .5], [72.0, .3], [74.5, .2], [77.0, 1.6],
  [80.5, .35], [83.0, .25], [85.6, .3], [88.0, 1.05], [91.5, .25], [94.0, .3], [96.5, .2]];
const EXAMPLE_LOST = [[69.0, 69.6]];
function exampleMeasures(t) {
  const out = {face: !EXAMPLE_LOST.some(([a, b]) => t >= a - 1e-9 && t < b - 1e-9)};
  if (!out.face) {for (const c of MEASURES) out[c] = NaN; return out;}
  const open = .30 + .004 * Math.sin(3.7 * t) + .002 * Math.sin(9 * t) - (t > 60 ? .015 * Math.min(1, (t - 60) / 30) : 0);
  let shut = 0, nod = 0;
  for (const [start, length] of EXAMPLE_CLOSURES) {
    if (t < start - 1e-9 || t > start + length + 1e-9) continue;
    const ramp = Math.min(length >= .8 ? .25 : .12, length / 2);
    const depth = Math.max(0, Math.min((t - start) / ramp, (start + length - t) / ramp, 1));
    shut = Math.max(shut, Math.sin(depth * Math.PI / 2));
    if (length >= .8) nod = Math.max(nod, depth);
  }
  out.ear = open - .225 * shut;
  out.ear_left = out.ear * (1 + .03 * Math.sin(.4 * t));
  out.ear_right = 2 * out.ear - out.ear_left;
  out.mar = .55 + .012 * Math.sin(.7 * t);
  out.blink = .08 + .8 * shut + .02 * Math.sin(1.3 * t);
  out.look = .30 + .25 * shut;
  out.pitch = -9 + 1.2 * Math.sin(.21 * t) - 5 * nod;
  out.yaw = 2.5 * Math.sin(.13 * t);
  out.roll = 1.2 * Math.sin(.09 * t + 1);
  out.brow = -.04 + .03 * Math.sin(.3 * t) - .05 * shut;
  out.squint = .22 + .3 * shut;
  out.jaw = .02 + .01 * Math.sin(.5 * t);
  out.face_px = 118 + 2 * Math.sin(.05 * t);
  return out;
}

// ---- methods: two rules, then every model of models_c.json ------------------------------------------------
function buildMethods(data) {
  methods = [];
  for (const r of data.rules || []) {
    if (RULES[r.id]) methods.push({key: "rule:" + r.id, id: r.id, kind: "rule", name: r.name, entry: r});
    else console.info("rule without a definition on this page:", r.id);
  }
  for (const m of data.models || []) {
    const item = {key: "model:" + m.id, id: m.id, kind: "model", name: m.name, entry: m, payload: null, loading: null, error: ""};
    try {
      if (m.payload) item.payload = checkPayload(m.payload);
      else if (!/^[\w.-]+\.json$/.test(m.file || "")) throw new Error("no model file named");
    } catch (error) {item.error = error.message;}
    methods.push(item);
  }
  counter = null;
  try {if (data.counter) counter = checkPayload(data.counter.payload);} catch (error) {console.info("blink counter unavailable", error.message);}
  const group = $("method-switch");
  group.replaceChildren();
  for (const m of methods) {
    const label = document.createElement("label"), input = document.createElement("input"), span = document.createElement("span");
    input.type = "radio"; input.name = "method"; input.value = m.key; input.disabled = !!m.error;
    span.textContent = m.name;
    input.addEventListener("change", () => {if (input.checked) selectMethod(m.key);});
    label.append(input, span); group.append(label);
  }
  const first = methods.find(m => !m.error);
  method = first ? first.key : "";
  const input = group.querySelector('input[value="' + method + '"]');
  if (input) input.checked = true;
  const left = data.left_out || [];
  $("left-out").hidden = !left.length;
  $("left-out").replaceChildren();
  if (left.length) {
    const head = document.createElement("strong");
    head.textContent = "Not in this demo: ";
    $("left-out").append(head, left.map(x => x.name + " (" + x.why + ")").join("; ") + ".");
  }
}
// Download a large model only when it is picked; keep it for the rest of the visit.
function loadModel(m) {
  if (m.payload) return Promise.resolve(m.payload);
  if (!m.loading) {
    m.error = "";
    m.loading = (async () => {
      const response = await fetch("./" + m.entry.file + "?v=" + BUILD, {cache: "no-cache"});
      if (!response.ok) throw new Error("HTTP " + response.status);
      const data = await response.json();
      if (!data || data.schema !== catalog.schema || data.id !== m.id) throw new Error("not this model's file");
      m.payload = checkPayload(data.payload);
      return m.payload;
    })().catch(error => {m.error = error.message; throw error;}).finally(() => {m.loading = null;});
  }
  return m.loading;
}
// Score and decision of one described closure under method m (cached); null when not scored.
function judge(entry, m = current()) {
  if (!entry || entry.censored || !m) return null;
  if (!(m.key in entry.scores)) {
    if (m.kind === "rule") entry.scores[m.key] = RULES[m.id](entry.f, catalog);
    else if (m.payload) {
      const score = scorePayload(m.payload, featureVector(m.payload, entry.f));
      entry.scores[m.key] = {score, drowsy: score >= m.payload.threshold};
    } else return null;
  }
  return entry.scores[m.key];
}
function scoreText(m, r) {
  if (!r) return "—";
  if (m.kind === "rule") return m.id === "length" ? r.score.toFixed(2) + " s" : r.score.toFixed(2) + " /s";
  return m.payload.family === "SVM" ? "score " + r.score.toFixed(2) : pct(r.score);
}
function thresholdText(m) {
  if (m.kind === "rule") return m.id === "length" ? "Drowsy closure when it lasts " + catalog.long_closure_s + " s or more." :
    "Drowsy closure when the blink speed of the original notebook (EAR range around the closure per second of closure) is below " +
      catalog.slow_speed + " per second.";
  const p = m.payload;
  return p.family === "SVM" ? "Drowsy closure when its score (a decision value, not a probability) is " + p.threshold.toFixed(3) + " or more." :
    "Drowsy closure when its score (probability) is " + pct(p.threshold) + " or more.";
}
// One dataset's numbers, worded as shares of closures and alarms per minute (labels are per recording).
// A rule has no training and a fixed level, so its numbers simply cover every closure.
function datasetText(name, n, rule) {
  const how = rule ? "every closure; the rule has nothing to fit" :
    n.scored === "rotating check" ? "rotating check: every person tested by a model that never saw them" : n.scored || "";
  const alertOnly = n.called_share_drowsy === null && n.alarms_per_min_drowsy === null;
  const tag = [how, alertOnly ? "alert only" : ""].filter(Boolean).join("; ");
  const parts = [], has = x => typeof x === "number";
  if (has(n.called_share_drowsy) && has(n.called_share_alert))
    parts.push("called drowsy for " + pct(n.called_share_drowsy) + " of closures in drowsy recordings and " + pct(n.called_share_alert) + " in alert recordings");
  else if (has(n.called_share_alert)) parts.push("called drowsy for " + pct(n.called_share_alert) + " of closures");
  else if (has(n.called_share_drowsy)) parts.push("called drowsy for " + pct(n.called_share_drowsy) + " of closures in drowsy recordings");
  if (has(n.alarms_per_min_alert) && has(n.alarms_per_min_drowsy))
    parts.push(n.alarms_per_min_alert.toFixed(2) + " alarms per minute when alert, " + n.alarms_per_min_drowsy.toFixed(2) + " when drowsy");
  else if (has(n.alarms_per_min_alert)) parts.push(n.alarms_per_min_alert.toFixed(2) + " alarms per minute");
  else if (has(n.alarms_per_min_drowsy)) parts.push(n.alarms_per_min_drowsy.toFixed(2) + " alarms per minute when drowsy");
  return name + (tag ? " (" + tag + ")" : "") + ": " + (parts.length ? parts.join("; ") : "numbers pending") + ".";
}
function fact(label, text) {
  const div = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
  dt.textContent = label; dd.textContent = text; div.append(dt, dd);
  return div;
}
// The selected method, described from models_c.json only.
function showMethod() {
  const m = current(), facts = $("method-facts"), box = $("method-numbers");
  facts.replaceChildren(); box.replaceChildren();
  $("model-status").hidden = true;
  if (!m) {$("model-name").textContent = loaded ? "No method available" : "Loading…"; $("model-description").textContent = ""; $("method-line").textContent = ""; return;}
  $("model-name").textContent = m.name;
  const e = m.entry;
  if (m.kind === "rule") {
    $("model-description").textContent = "No model: a fixed rule from the original blink-rate notebook. " + thresholdText(m);
    $("method-line").textContent = thresholdText(m);
    facts.append(fact("Trained on", "Nothing: the rule has no training."));
  } else {
    const fs = e.feature_set, count = m.payload ? " (" + m.payload.features.length + " values)" : "";
    $("model-description").textContent = (FAMILY_NAMES[e.family] || e.family) + " on " + (FEATURE_SET_TEXT[fs] || "feature set " + fs) + count + "." +
      (m.payload ? " " + thresholdText(m) : "");
    facts.append(fact("Feature set", fs + (fs === "all" ? " = 16 eye features" : fs === "face" ? " = eye + head, brows, squint, jaw" : "")));
    facts.append(fact("Trained on", e.trained_on || "—"));
    if (e.note) facts.append(fact("Note", e.note));
    if (e.file) facts.append(fact("Model file", e.file_mb + " MB, downloaded only when this method is picked"));
    let line = m.payload ? thresholdText(m) : "";
    if (m.loading) line = "Loading (" + e.file_mb + " MB)…";
    else if (m.error) line = m.name + " could not be loaded (" + m.error + ").";
    $("method-line").textContent = line;
    if (m.error) {$("model-status").hidden = false; $("model-status").textContent = "This method is unavailable: " + m.error + ".";}
  }
  const numbers = e.numbers || {}, names = Object.keys(numbers);
  if (!names.length) {
    const p = document.createElement("p"); p.className = "pending"; p.textContent = "Numbers pending.";
    box.append(p);
  }
  for (const d of names) {const p = document.createElement("p"); p.textContent = datasetText(d, numbers[d], m.kind === "rule"); box.append(p);}
  const caveat = document.createElement("p");
  caveat.className = "method-caveat";
  caveat.textContent = "Drowsy or alert is known per recording, not per closure, so these are shares of closures and alarm rates, " +
    "not sensitivity or specificity." + (catalog.provisional ? " Provisional model file (built " + catalog.built + ")." : "");
  box.append(caveat);
  showLastDecision();
}
async function selectMethod(key) {
  method = key;
  const m = current();
  showMethod(); renderLog(); updateSummary(); draw();
  if (m && m.kind === "model" && !m.payload) {
    const pending = loadModel(m);
    showMethod(); renderLog();
    try {await pending;} catch (error) {console.info("model file unavailable", error.message);}
    if (method === key) {showMethod(); renderLog(); updateSummary(); draw();}
  }
}
function showCounter() {
  const c = catalog.counter;
  if (!counter || !c) {$("counter-description").textContent = "The blink counter could not be loaded."; $("counter-check").textContent = ""; return;}
  $("counter-description").textContent = "A " + (FAMILY_NAMES[counter.family] || counter.family).toLowerCase() + " on the " +
    counter.features.length + " eye features of each closure counts it as a blink when its score is " + counter.threshold +
    " or more. Closures cut by tracking are not counted. Blinks per minute appear after one minute of detection.";
  $("counter-check").textContent = Number.isFinite(c.f1_10fps) ? "Checked against " + c.marked_blinks +
    " hand-marked Eyeblink8 blinks at 10 frames/s: F1 " + c.f1_10fps.toFixed(2) + "." : "Its check against hand-marked blinks is pending.";
}
function showReferenceNote() {
  const live = catalog.live_reference;
  $("reference-note").textContent = "Reference EAR: the median EAR of the valid frames seen so far. For the first " +
    detector.warm_up_s + " s of valid video the page only calibrates." + (live && Number.isFinite(live.share_found_live) ?
      " Offline check on UTA-RLDD: this running reference finds " + pct(live.share_found_live) + " of the closures that the whole-recording reference finds, plus " +
      pct(live.share_extra_live) + " extra." : "");
}

// ---- one frame -------------------------------------------------------------------------------------------
function newSession() {
  tracker = new ClosureTracker(detector, {longS: catalog.long_closure_s});
  seen = []; log = []; lost = 0; lastSlot = null; now = 0; warmAt = null; frameSource = source; lastEar = .30;
}
function observe(t, m, render = true) {
  const slot = Math.round(t * fps());
  if (lastSlot !== null && slot > lastSlot + 1) lost += (slot - lastSlot - 1) / fps();   // skipped ticks: tracking lost
  lastSlot = slot;
  const frame = {t, valid: isValid(m, detector)};
  for (const c of MEASURES) frame[c] = m[c];
  if (!frame.valid) lost += 1 / fps();
  else lastEar = m.ear;
  const events = tracker.push(frame);
  now = t;
  if (warmAt === null && tracker.warm) warmAt = t;
  handle(events);
  if (render) refresh();
}
function refresh() {
  if (!tracker || !tracker.length) return;
  $("timecode").textContent = timestamp(now);
  $("download-frames").disabled = false;
  readout(); updateSummary(); updateProgress(); draw();
}
function handle(events) {
  let logChanged = false;
  for (const ev of events) {
    const c = ev.closure;
    if (ev.type === "start") seen.push(c);
    if (ev.type === "long") announce("Long closure at " + timestamp(c.onset) + ".");
    if (ev.type === "final") {
      const entry = {c, f: c.features, censored: c.censored, cutBySessionEnd: !!c.cutBySessionEnd, counter: null, scores: {}};
      if (!entry.censored && counter) {
        const score = scorePayload(counter, featureVector(counter, entry.f));
        entry.counter = {score, blink: score >= counter.threshold};
      }
      c.entry = entry; log.push(entry); logChanged = true;
    }
  }
  if (logChanged) {renderLog(); showLastDecision();}
}

// ---- readout, summary, log -------------------------------------------------------------------------------
function phaseOf() {
  if (!tracker || !tracker.length) return "ready";
  if (!tracker.seg.valid[tracker.length - 1]) return "lost";
  if (!tracker.warm) return "calibrating";
  const c = tracker.open;
  return c && c.counted ? (c.long ? "long" : "closure") : "open";
}
function readout() {
  const phase = phaseOf(), S = tracker.seg, n = tracker.length - 1, c = tracker.open;
  const valid = S.valid[n], length = c && c.counted ? (c.j - c.i + 1) / fps() : 0;
  const labels = {ready: "Ready", lost: "Tracking lost", calibrating: "Calibrating", open: "Eyes open",
    closure: "Closure in progress", long: "Long closure"};
  $("phase").textContent = labels[phase];
  $("phase").className = "phase" + (phase === "long" ? " flagged" : phase === "open" ? " tracking" : phase === "calibrating" ? " calibrating" : "");
  const detail = {
    lost: "No valid face measurement (face found, EAR and mouth ratio in range). A closure here is cut by tracking.",
    calibrating: "Learning this person's open-eye EAR. Closures are not detected until " + detector.warm_up_s + " s of valid video.",
    open: "Waiting for the eye ratio to fall to " + detector.close.toFixed(2) + " of the reference.",
    closure: "The closure ends before the first frame back at " + detector.reopen.toFixed(2) + " of the reference; it is classified 1 s later.",
    long: "Eyes closed for at least " + catalog.long_closure_s + " s. This warning does not depend on any model."}[phase];
  $("phase-detail").textContent = detail;
  $("elapsed").textContent = length ? length.toFixed(1) + " s" : "—";
  $("ear").textContent = valid ? num(S.ear[n]) : "—";
  $("rel").textContent = valid ? num(S.rel[n], 2) : "—";
  $("reference").textContent = num(S.reference[n]);
  $("pitch").textContent = valid && Number.isFinite(S.pitch[n]) ? S.pitch[n].toFixed(1) + "°" : "—";
  const warm = Math.min(tracker.validSeconds, detector.warm_up_s);
  $("warm").textContent = warm.toFixed(0) + " of " + detector.warm_up_s + " s" + (tracker.warm ? " · done" : "");
  $("warm-fill").style.width = (100 * warm / detector.warm_up_s).toFixed(1) + "%";
  $("calibration").dataset.done = String(tracker.warm);
  // stage overlay
  $("hud-ear").textContent = "EAR " + (valid ? num(S.ear[n]) : "—");
  $("hud-rel").textContent = "Relative " + (valid ? num(S.rel[n], 2) : "—");
  $("hud-blinks").textContent = "Blinks " + log.filter(e => e.counter && e.counter.blink).length;
  const banner = $("hud-banner");
  const kinds = {lost: ["lost", "TRACKING LOST"], calibrating: ["calibrating", "CALIBRATING " + warm.toFixed(0) + " / " + detector.warm_up_s + " s"],
    open: ["open", "EYES OPEN"], closure: ["closure", "CLOSURE " + length.toFixed(1) + " s"], long: ["flagged", "LONG CLOSURE " + length.toFixed(1) + " s"]};
  const [kind, text] = kinds[phase] || ["open", ""];
  banner.hidden = phase === "ready"; banner.dataset.kind = kind; banner.textContent = text;
  stage.classList.toggle("flagged", phase === "long");
}
function idleReadout() {
  $("phase").textContent = "Ready"; $("phase").className = "phase";
  $("phase-detail").textContent = source === "example" ? "Play the example: 30 s of calibration (shown faster), then blinks, slow and long closures." :
    "The readout updates when a face is visible.";
  for (const id of ["elapsed", "ear", "rel", "reference", "pitch"]) $(id).textContent = "—";
  $("warm").textContent = "0 of " + detector.warm_up_s + " s"; $("warm-fill").style.width = "0"; $("calibration").dataset.done = "false";
  $("hud-ear").textContent = "EAR —"; $("hud-rel").textContent = "Relative —"; $("hud-blinks").textContent = "Blinks 0";
  $("hud-banner").hidden = true; stage.classList.remove("flagged");
}
function updateSummary() {
  const m = current(), t = tracker && tracker.length ? now + 1 / fps() : 0;
  const ended = seen.filter(c => c.ended), blinks = log.filter(e => e.counter && e.counter.blink).length;
  $("sum-time").textContent = t ? t.toFixed(1) + " s" : "—";
  $("sum-closures").textContent = String(ended.length);
  $("sum-blinks").textContent = counter ? String(blinks) : "—";
  const detecting = warmAt === null ? 0 : now - warmAt;
  $("sum-rate").textContent = counter && detecting >= 60 ? (blinks / (detecting / 60)).toFixed(1) : "—";
  $("sum-long-unit").textContent = "≥ " + catalog.long_closure_s + " s";
  $("sum-long").textContent = String(seen.filter(c => c.long).length);
  const judged = log.map(e => judge(e, m)), waiting = m && m.kind === "model" && !m.payload && log.some(e => !e.censored);
  $("sum-drowsy").textContent = waiting ? "…" : String(judged.filter(r => r && r.drowsy).length);
  $("sum-cut").textContent = String(log.filter(e => e.censored).length);
  $("sum-lost").textContent = lost.toFixed(1) + " s";
}
function clearSummary() {
  for (const id of ["sum-time", "sum-closures", "sum-blinks", "sum-rate", "sum-long", "sum-drowsy", "sum-cut", "sum-lost"]) $(id).textContent = "—";
  $("sum-long-unit").textContent = "≥ " + catalog.long_closure_s + " s";
}
function decisionOf(entry, m) {
  if (entry.censored) return {text: entry.cutBySessionEnd ? "cut by session end" : "cut by tracking", cls: "muted"};
  const r = judge(entry, m);
  if (r) return r.drowsy ? {text: "drowsy closure", cls: "drowsy"} : {text: "ordinary blink", cls: ""};
  if (!m) return {text: "—", cls: "muted"};
  return {text: m.error ? "unavailable" : "loading…", cls: "muted"};
}
function renderLog() {
  const body = $("log-body"), m = current();
  body.replaceChildren();
  if (!log.length) {
    const row = body.insertRow(), cell = row.insertCell();
    cell.colSpan = 5; cell.className = "empty";
    cell.textContent = tracker && tracker.length && !tracker.warm ? "Calibrating: no closures yet." : "No closures yet.";
  }
  for (const entry of [...log].reverse()) {
    const row = body.insertRow(), d = decisionOf(entry, m);
    row.insertCell().textContent = timestamp(entry.c.onset);
    row.insertCell().textContent = entry.f.duration_s.toFixed(1) + " s";
    row.insertCell().textContent = entry.censored ? "—" : entry.counter ? (entry.counter.blink ? "yes" : "no") : "—";
    row.insertCell().textContent = entry.censored || !m ? "—" : scoreText(m, judge(entry, m));
    const cell = row.insertCell();
    cell.textContent = d.text; if (d.cls) cell.className = d.cls;
  }
  $("download-closures").disabled = !log.length;
}
function showLastDecision() {
  const entry = log[log.length - 1], m = current(), box = $("last-decision");
  if (!entry || !m) {box.hidden = true; return;}
  const d = decisionOf(entry, m);
  box.hidden = false;
  box.textContent = "Latest closure at " + timestamp(entry.c.onset) + " · " + entry.f.duration_s.toFixed(1) + " s · " +
    (entry.censored ? d.text : (entry.counter ? (entry.counter.blink ? "blink" : "not a blink") + " · " : "") +
      scoreText(m, judge(entry, m)) + " · " + d.text) + ".";
}
function updateProgress() {
  if (source !== "file") return;
  const total = video.duration;
  if (!Number.isFinite(total) || total <= 0) return;
  const fraction = Math.min(1, video.currentTime / total);
  $("progress-fill").style.width = (fraction * 100).toFixed(1) + "%";
  $("progress").setAttribute("aria-valuenow", String(Math.round(fraction * 100)));
  $("transport-info").textContent = fileName + " · " + clock(video.currentTime) + " / " + clock(total);
}

// ---- drawing ---------------------------------------------------------------------------------------------
function surface(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  if (width < 1 || height < 1) return null;
  const ratio = Math.min(devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio); canvas.height = Math.round(height * ratio);
  }
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0); g.clearRect(0, 0, width, height);
  return [g, width, height];
}
// Frames of the last eight seconds: [t, rel or NaN when not valid].
function windowSamples() {
  if (!tracker || !tracker.length) return [];
  const S = tracker.seg, out = [];
  for (let n = tracker.length - 1; n >= 0 && S.t[n] >= now - 8.2; n--) out.unshift([S.t[n], S.valid[n] ? S.rel[n] : NaN]);
  return out;
}
// Relative EAR with the close and reopen lines (the plot of plots.mjs shows absolute EAR, so this page has its own).
function drawTrace(samples) {
  const frame = surface($("trace"));
  if (!frame) return;
  const [g, w, h] = frame, left = 42, top = 8, right = w - (w < 420 ? 30 : 68), bottom = h - 6;
  const start = Math.max(0, now - 8), ceil = 1.4;
  const px = t => left + (t - start) / 8 * (right - left), py = v => bottom - Math.max(0, Math.min(v, ceil)) / ceil * (bottom - top);
  // tracking lost: hatched
  let from = null;
  const spans = [];
  for (const [t, v] of samples) {
    if (!Number.isFinite(v)) {if (from === null) from = t;} else if (from !== null) {spans.push([from, t]); from = null;}
  }
  if (from !== null) spans.push([from, now + .1]);
  for (const [a, b] of spans) {
    const x0 = px(Math.max(a, start)), width = Math.max(2, px(b) - x0);
    g.fillStyle = "#e6ece8"; g.fillRect(x0, top, width, bottom - top);
  }
  g.font = "12px Consolas, monospace"; g.textAlign = "right"; g.textBaseline = "middle";
  for (const v of [0, .5, 1]) {
    g.strokeStyle = "#d8e2dc"; g.lineWidth = 1; g.beginPath(); g.moveTo(left, py(v)); g.lineTo(right, py(v)); g.stroke();
    g.fillStyle = "#506965"; g.fillText(v.toFixed(1), left - 6, py(v));
  }
  const warm = tracker && tracker.warm;
  let path = null, previous = -Infinity;
  g.lineWidth = 2.4; g.strokeStyle = warm ? "#167660" : "#8fb1a6";
  for (const [t, v] of samples) {
    if (!Number.isFinite(v) || t - previous > .15) {if (path) g.stroke(path); path = null;}
    if (Number.isFinite(v)) {
      if (!path) {path = new Path2D(); path.moveTo(px(t), py(v));} else path.lineTo(px(t), py(v));
    }
    previous = t;
  }
  if (path) g.stroke(path);
  const wide = w >= 420;
  g.font = "10px Consolas, monospace"; g.textAlign = "left"; g.setLineDash([5, 4]); g.lineWidth = 1.3;
  for (const [value, colour, word, above] of [[detector.reopen, "#3a6f9a", "reopen", true], [detector.close, "#b4472a", "close", false]]) {
    const y = py(value);
    g.strokeStyle = colour; g.beginPath(); g.moveTo(left, y); g.lineTo(right, y); g.stroke();
    g.fillStyle = colour; g.textBaseline = above ? "bottom" : "top";
    g.fillText(wide ? value.toFixed(2) + " " + word : value.toFixed(2), right + 4, above ? y + 1 : y);
  }
  g.setLineDash([]);
}
function draw() {
  if (source === "example") drawEye($("illustration"), lastEar);
  const samples = windowSamples(), m = current();
  drawTrace(samples);
  const items = seen.filter(c => !c.ended || c.end >= now - 8.5).map(c => {
    const r = c.entry ? judge(c.entry, m) : null;
    return {onset: c.onset, end: c.ended ? c.end : now + 1 / fps(), long: c.long, flagged: !!(r && r.drowsy), checkpoint: null};
  });
  drawClosures($("states"), samples.map(([t, v]) => [t, Number.isFinite(v) ? 1 : NaN]), items, now);
}
function drawOverlay(points, width, height) {
  const canvas = $("overlay");
  if (canvas.width !== width || canvas.height !== height) {canvas.width = width; canvas.height = height;}
  const g = canvas.getContext("2d");
  g.clearRect(0, 0, width, height);
  if (!points) return;
  g.lineWidth = Math.max(1.3, width / 700); g.strokeStyle = "#c4ff89"; g.fillStyle = "#e0ffb5";
  for (const eye of OUTLINES) {
    g.beginPath();
    eye.forEach((id, i) => {const {x, y} = points[id]; if (i) g.lineTo(x * width, y * height); else g.moveTo(x * width, y * height);});
    g.closePath(); g.stroke();
  }
  for (const id of MOUTH_POINTS) {
    const {x, y} = points[id]; g.beginPath(); g.arc(x * width, y * height, Math.max(1.4, width / 480), 0, Math.PI * 2); g.fill();
  }
}

// ---- sources and the session -----------------------------------------------------------------------------
function showStage(live = false) {
  const example = source === "example";
  $("illustration").hidden = !example;
  $("footage").hidden = !live;
  $("empty-state").hidden = example || live;
  stage.classList.toggle("mirror", live && source === "camera");
  if (!example) {$("empty-title").textContent = EMPTY_HELP[source][0]; $("empty-help").textContent = EMPTY_HELP[source][1];}
  $("source-label").textContent = SOURCE_NAMES[source];
  $("hud").hidden = !(example || live);
  $("progress").hidden = !(live && source === "file");
  if (!live) stage.classList.remove("flagged");
}
function releaseMedia() {
  if (timer !== null) clearTimeout(timer);
  if (animation !== null) cancelAnimationFrame(animation);
  timer = null; animation = null;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.pause(); video.srcObject = null;
  if (video.hasAttribute("src")) {video.removeAttribute("src"); video.load();}
  const next = video.cloneNode(false);          // a fresh element isolates stale media events
  video.replaceWith(next); video = next; quietInline(video);
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  if (landmarker) landmarker.close();
  landmarker = null;
}
function quietInline(element) {
  element.muted = true; element.defaultMuted = true; element.playsInline = true;
  element.setAttribute("muted", ""); element.setAttribute("playsinline", "");
}
// End of a session: the closure in progress is cut, every pending closure is described and scored.
function finish(message = "") {
  const wasActive = active;
  generation++; active = false;
  releaseScreen();
  if (tracker && tracker.length && wasActive) {
    if (tracker.open) tracker.open.cutBySessionEnd = true;
    handle(tracker.flush());
    readout(); updateSummary(); draw();
    const blinks = log.filter(e => e.counter && e.counter.blink).length;
    announce("Session finished. " + seen.length + " closures, " + blinks + " blinks.");
  }
  releaseMedia(); showStage();
  startButton.disabled = !loaded; startButton.textContent = BUTTON_NAMES[source];
  stopButton.hidden = true;
  if (message) $("transport-info").textContent = message;
}
function clearSession() {
  tracker = null; seen = []; log = []; lost = 0; now = 0; warmAt = null; lastEar = .30;
  idleReadout(); clearSummary(); renderLog(); showLastDecision();
  $("progress-fill").style.width = "0"; $("progress").setAttribute("aria-valuenow", "0");
  $("timecode").textContent = timestamp(0);
  $("download-frames").disabled = true; $("download-closures").disabled = true;
}
function selectSource(value) {
  finish(); source = value;
  clearSession();
  startButton.textContent = BUTTON_NAMES[source];
  $("transport-info").textContent = {example: "Synthetic trace · " + EXAMPLE_SECONDS + " s", camera: "Camera permission required", file: "One face per video"}[source];
  notice(); showStage(); draw();
}
async function visionRuntime() {
  if (!visionPromise) {
    visionPromise = (async () => {
      const {FilesetResolver, FaceLandmarker} = await import(SDK + "/vision_bundle.mjs");
      const fileset = await FilesetResolver.forVisionTasks(SDK + "/wasm");
      return {FaceLandmarker, fileset};
    })().catch(error => {visionPromise = null; throw error;});
  }
  return visionPromise;
}
// The example is fed on its own clock (a timer, so it also runs in a background tab), frame by frame at 10/s.
function exampleLoop(id) {
  let last = performance.now(), signal = 0, i = 0;
  function tick() {
    if (id !== generation) return;
    const time = performance.now(), dt = (time - last) / 1000;
    last = time;
    signal = Math.min(EXAMPLE_SECONDS, signal + dt * SPEED * (tracker.warm ? 1 : WARM_UP_SPEED));
    while (i / fps() <= signal + 1e-9 && id === generation) {observe(i / fps(), exampleMeasures(i / fps()), false); i++;}
    refresh();
    if (signal >= EXAMPLE_SECONDS) finish("Example complete");
    else timer = setTimeout(tick, 50);
  }
  timer = setTimeout(tick, 50);
}
// Camera and video: one frame per 0.1 s tick (the tick logic of app.mjs), each detected on its own (IMAGE mode).
function trackVideo(id) {
  const element = video;
  let nextTime = 0, firstTime = null, lastTime = -1;
  function schedule() {
    if (id !== generation) return;
    if (element.requestVideoFrameCallback) element.requestVideoFrameCallback((time, meta) => tick(frameClock(time, meta)));
    else animation = requestAnimationFrame(time => tick(frameClock(time, null)));
  }
  // A live camera uses the wall clock (iPhone Safari's camera frame times can stall); a file its own frame times.
  function frameClock(time, meta) {
    if (source === "camera") return time / 1000;
    return meta && meta.mediaTime > lastTime ? meta.mediaTime : element.currentTime;
  }
  function tick(mediaTime) {
    if (id !== generation || element.ended) return;
    if (element.readyState >= 2 && mediaTime > lastTime) {
      if (firstTime === null) firstTime = source === "camera" ? mediaTime : 0;
      const t = Math.max(0, mediaTime - firstTime);
      if (t + .0005 >= nextTime) {
        const slot = Math.floor((t + .0005) * fps());
        try {
          const result = landmarker.detect(element);
          const w = element.videoWidth, h = element.videoHeight, m = measure(result, w, h);
          drawOverlay(m.face ? result.faceLandmarks[0] : null, w, h);
          observe(slot / fps(), m);
        } catch (error) {
          finish("Tracking stopped"); notice("Face tracking failed. " + error.message); return;
        }
        nextTime = (slot + 1) / fps();
      }
      lastTime = mediaTime;
    }
    schedule();
  }
  schedule();
}
async function start(file = null) {
  finish();
  const id = generation;
  clearSession(); newSession(); notice(); draw();
  active = true; holdScreen();
  fileName = file ? file.name : "";
  startButton.disabled = true; stopButton.hidden = false;
  showStage();
  if (source === "example") {
    startButton.textContent = "Playing example";
    $("transport-info").textContent = "Synthetic trace · " + EXAMPLE_SECONDS + " s" + (SPEED > 1 ? " · " + SPEED + "× speed" : "");
    exampleLoop(id);
    return;
  }
  startButton.textContent = "Loading…";
  let stageName = "landmark tracker";
  try {
    if (source === "camera") {
      stageName = "camera";
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error("Open this page over HTTPS or on localhost in a camera-enabled browser.");
      $("transport-info").textContent = "Requesting camera permission";
      const capture = await navigator.mediaDevices.getUserMedia({video: {facingMode: "user", width: {ideal: 640}, height: {ideal: 480}}, audio: false});
      if (id !== generation) {capture.getTracks().forEach(track => track.stop()); return;}
      stream = capture; video.srcObject = capture;
      const track = capture.getVideoTracks()[0];
      if (track) track.addEventListener("ended", () => {if (id === generation) finish("Camera disconnected");}, {once: true});
    } else {
      objectUrl = URL.createObjectURL(file); video.src = objectUrl;
    }
    stageName = "landmark tracker";
    $("transport-info").textContent = "Loading landmark tracker";
    const {FaceLandmarker, fileset} = await visionRuntime();
    if (id !== generation) return;
    // IMAGE mode: every frame on its own, as in the study (VIDEO mode smooths landmarks between frames).
    // Confidence limits as in the study's measure_face.py.
    const created = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: {modelAssetPath: MODEL, delegate: "CPU"}, runningMode: "IMAGE", numFaces: 1,
      outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
      minFaceDetectionConfidence: .3, minFacePresenceConfidence: .3});
    if (id !== generation) {created.close(); return;}
    landmarker = created;
    stageName = "video playback";
    const element = video;
    video.addEventListener("ended", () => {
      if (id !== generation) return;
      finish("Video complete" + (Number.isFinite(element.duration) ? " · " + clock(element.duration) : ""));
    }, {once: true});
    video.addEventListener("error", () => {
      if (id === generation) {finish("Video could not play"); notice("This browser cannot decode this video. Try an MP4 (H.264) or WebM file.");}
    }, {once: true});
    quietInline(video);
    showStage(true);
    await video.play();
    if (id !== generation) return;
    startButton.textContent = source === "camera" ? "Camera active" : "Playing video";
    $("transport-info").textContent = source === "camera" ? "Live capture · 10 frames/s" :
      file.name + " · 00:00 / " + (Number.isFinite(video.duration) ? clock(video.duration) : "--:--");
    trackVideo(id);
  } catch (error) {
    if (generation !== id) return;
    finish("Session could not start");
    const reason = {NotAllowedError: "Permission was declined. Allow camera access and try again.",
      NotFoundError: "No available camera was found.", NotReadableError: "The camera is busy or unavailable.",
      NotSupportedError: "This browser cannot decode this video. Try an MP4 (H.264) or WebM file."}[error.name];
    notice(reason || ("Unable to start " + stageName + ". " + error.message));
  }
}

// ---- CSV files -------------------------------------------------------------------------------------------
const cell = v => typeof v === "number" ? (Number.isFinite(v) ? String(v) : "") : typeof v === "boolean" ? (v ? "1" : "0") : v === null || v === undefined ? "" : String(v);
$("download-frames").addEventListener("click", () => {
  if (!tracker || !tracker.length) return;
  const S = tracker.seg, cols = ["t", "valid", "ear", "rel", "reference", ...MEASURES.filter(c => c !== "ear")];
  const label = frameSource === "example" ? "synthetic_example" : frameSource;
  const lines = [cols.join(",") + ",source"];
  for (let n = 0; n < tracker.length; n++) lines.push(cols.map(c => cell(S[c][n])).join(",") + "," + label);
  csvDownload("blink-study-c-frames-" + frameSource + ".csv", lines.join("\r\n") + "\r\n");
});
$("download-closures").addEventListener("click", () => {
  if (!log.length) return;
  const m = current(), label = frameSource === "example" ? "synthetic_example" : frameSource;
  const features = FEATURES.filter(f => f !== "duration_s");
  const lines = [["onset_s", "end_s", "duration_s", "censored", "counter_score", "blink", "method", "score", "decision", ...features, "source"].join(",")];
  for (const e of log) {
    const r = judge(e, m), d = decisionOf(e, m);
    lines.push([cell(e.f.t_start), cell(e.f.t_end), cell(e.f.duration_s), cell(e.censored), cell(e.counter && e.counter.score),
      e.counter ? (e.counter.blink ? "yes" : "no") : "", '"' + (m ? m.name : "") + '"', cell(r && r.score), d.text,
      ...features.map(f => cell(e.f[f])), label].join(","));
  }
  csvDownload("blink-study-c-closures-" + frameSource + ".csv", lines.join("\r\n") + "\r\n");
});

// ---- start-up ------------------------------------------------------------------------------------------
async function loadCatalog() {
  try {
    const limit = new AbortController(), wait = setTimeout(() => limit.abort(), 15000);
    const response = await fetch("./models_c.json?v=" + BUILD, {cache: "no-cache", signal: limit.signal}).finally(() => clearTimeout(wait));
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    if (!data || data.schema !== "blink-study-c-1" || !data.detector || !Array.isArray(data.models) || !Array.isArray(data.rules))
      throw new Error("not a compatible models file");
    catalog = data; detector = data.detector;
  } catch (error) {
    console.info("models_c.json unavailable", error.message);
    catalog = FALLBACK; detector = FALLBACK.detector;
    notice("Models could not be loaded (" + error.message + "). Only the two rules are available; the blink counter is off.");
  }
  buildMethods(catalog);
  loaded = true;
  showMethod(); showCounter(); showReferenceNote(); clearSummary(); renderLog(); idleReadout();
  if (!active) startButton.disabled = false;
}
document.querySelectorAll('input[name="source"]').forEach(input => {
  input.addEventListener("change", () => {if (input.checked) selectSource(input.value);});
});
startButton.addEventListener("click", () => {if (source === "file") $("video-file").click(); else start();});
stopButton.addEventListener("click", () => finish("Session stopped"));
$("video-file").addEventListener("change", event => {
  const file = event.target.files[0]; event.target.value = "";
  if (file) start(file);
});
window.addEventListener("pagehide", () => finish());
new ResizeObserver(draw).observe(document.querySelector(".workspace"));
$("build").textContent = "Version C, build " + BUILD + ".";
selectSource("example");
loadCatalog();
