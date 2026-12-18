// The host lets browsers keep scripts for ten minutes. Each release changes this number here and in
// index.html, so a phone can never pair a new page with an old script.
import {exampleRatios, EXAMPLE_SECONDS, OUTLINES, MOUTH_POINTS} from "./signals.mjs?v=13";
import {drawEye, drawClosures} from "./plots.mjs?v=13";
import {ForeheadPulse} from "./forehead.mjs?v=13";
import {StateMonitor, checkStateCatalog, decide, FPS, UPDATE_FRAMES} from "./state.mjs?v=13";
import {ClosureTracker, MEASURES, measure, isValid, checkPayload, decide as decideClosure, RULES} from "./closure.mjs?v=13";
const BUILD = "13";
const UPDATE_SECONDS = UPDATE_FRAMES / FPS;

const $ = id => document.getElementById(id);
const SDK = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21";
const MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
const SOURCE_NAMES = {example:"Drawing, not your camera", camera:"Live camera", file:"Local video"};
const BUTTON_NAMES = {example:"Play example", camera:"Start camera", file:"Choose video"};
const EMPTY_HELP = {
  camera:["Camera preview", "Face the camera in steady light, then start capture."],
  file:["Video preview", "Choose a video showing one face. Playback stays on your device."]
};
// ---- One closure: the report's one-closure decision (does this closure come from an alert or a drowsy recording?)
// The detector and the seven models come from closure_models.json. If that file cannot be loaded the page still
// finds closures and warns on a long one, with the study's detector settings below (no method is available then).
const FALLBACK_DETECTOR = {fps:10, close:.70, reopen:.75, open_level:.90, deep_level:.30, pre_search_s:.5, post_search_s:1,
  track_margin_s:1, before_s:1, after_s:.5, warm_up_s:30, ear_range:[0, .8], mar_range:[.05, 3]};
let ccat = {long_closure_s:.83, slow_speed:.55, rules:[], models:[]};
let detector = FALLBACK_DETECTOR, cmethods = [], cmethod = "length", loadingDefault = true;
const FAMILY_TEXT = {LR:"A logistic regression", KNN:"A k-nearest-neighbours model", DT:"A decision tree", LSVM:"A linear support-vector machine",
  SVM:"A support-vector machine with an RBF kernel", RF:"A random forest", HGB:"A gradient-boosting model"};
const WARM_UP_SPEED = 6;   // the example's calibration runs six times faster than real time
let source = "example", active = false, generation = 0, animation = null, stream = null, landmarker = null, objectUrl = null;
let rows = [], now = 0, lastEar = .325, showPreview = true, fileName = "";
let video = $("video"), visionPromise = null;
// Session state: the tracker keeps every frame; `seen` holds the counted closures in order (the one in progress
// included), `log` the ones whose measurements are complete (about 1 s after they end).
let tracker = null, seen = [], log = [], lost = 0, lastSlot = null, warmAt = null;
const startButton = $("start"), stopButton = $("stop"), stage = $("stage");
const method = () => cmethods.find(m => m.id === cmethod) || null;

// Keep the screen on while a session runs: phones dim and lock within seconds otherwise.
// Optional everywhere; a browser without the Wake Lock API, or one that refuses, just carries on.
let wakeLock = null;
async function holdScreen() {
  if (wakeLock || !navigator.wakeLock) return;
  try {
    const lock = await navigator.wakeLock.request("screen");
    lock.addEventListener("release", () => {if (wakeLock === lock) wakeLock = null;});
    if (!active) {lock.release().catch(() => {}); return;}   // the session ended while the request was pending
    wakeLock = lock;
  } catch {}
}
function releaseScreen() {
  const lock = wakeLock; wakeLock = null;
  if (lock) lock.release().catch(() => {});
}
// The system drops the lock when the page is hidden; take it again when the viewer returns.
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && active) holdScreen();
});

const clock = seconds => {
  const s = Math.max(0, Math.floor(seconds));
  return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
};
function csvDownload(name, text) {
  const url = URL.createObjectURL(new Blob([text],{type:"text/csv;charset=utf-8"}));
  const link = document.createElement("a");link.href = url;link.download = name;link.click();
  setTimeout(() => URL.revokeObjectURL(url),1000);
}
function announce(message) {$("sr-status").textContent = message;}
function timestamp(t) {
  const cs = Math.max(0, Math.round(t * 100));
  return String(Math.floor(cs / 6000)).padStart(2, "0") + ":" +
    String(Math.floor(cs / 100) % 60).padStart(2, "0") + "." + String(cs % 100).padStart(2, "0");
}
function notice(message = "") {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}
const pct = x => (100 * x).toFixed(0) + " %";

// ---- the drawn example: a drawing, not a recording ---------------------------------------------------------
// The eye ratio and mouth ratio are the drawing of signals.mjs (they also feed the Last minute panel). The other
// measures the closure features need (eyelid blink score, downward gaze) are drawn from the same closures.
function exampleMeasures(t) {
  const [ear, mar] = exampleRatios(t);
  const shut = Math.max(0, Math.min(1, (.31 - ear) / .2));
  const out = {face:true};
  for (const c of MEASURES) out[c] = NaN;
  Object.assign(out, {ear, ear_left:ear, ear_right:ear, mar, blink:.08 + .8 * shut, look:.30 + .25 * shut});
  return out;
}

// ---- methods: two rules, then the seven models of closure_models.json ------------------------------------
function buildMethods(data) {
  cmethods = [];
  for (const r of data.rules || []) {
    if (RULES[r.id]) cmethods.push({id:r.id, kind:"rule", name:r.name, entry:r});
    else console.info("rule without a definition on this page:", r.id);
  }
  for (const m of data.models || []) {
    const item = {id:m.id, kind:"model", name:m.name, entry:m, payload:null, loading:null, error:""};
    try {
      if (m.payload) item.payload = checkPayload(m.payload);
      else if (!/^[\w.-]+\.json$/.test(m.file || "")) throw new Error("no model file named");
    } catch (error) {item.error = error.message;}
    cmethods.push(item);
  }
  document.querySelectorAll('input[name="method"]').forEach(input => {
    const m = cmethods.find(x => x.id === input.value);
    input.disabled = !m || !!m.error;
  });
}
// The larger models (KNN, SVM, random forest) are separate files, fetched only when picked.
function loadModel(m) {
  if (m.payload) return Promise.resolve(m.payload);
  if (!m.loading) {
    m.error = "";
    m.loading = (async () => {
      const response = await fetch("./" + m.entry.file + "?v=" + BUILD, {cache:"no-cache"});
      if (!response.ok) throw new Error("HTTP " + response.status);
      const data = await response.json();
      if (!data || data.schema !== ccat.schema || data.id !== m.id) throw new Error("not this model's file");
      m.payload = checkPayload(data.payload);
      return m.payload;
    })().catch(error => {m.error = error.message; throw error;}).finally(() => {m.loading = null;});
  }
  return m.loading;
}
// The call of method m on one described closure (cached); null when the closure is not judged (yet).
function judge(c, m = method()) {
  if (!c || !c.features || c.censored || !m) return null;
  c.calls = c.calls || {};
  if (!(m.id in c.calls)) {
    if (m.kind === "rule") c.calls[m.id] = RULES[m.id](c.features, ccat);
    else if (m.payload) c.calls[m.id] = decideClosure(m.payload, c.features);
    else return null;
  }
  return c.calls[m.id];
}
const callText = r => r.drowsy ? "like closures from drowsy recordings" : "like closures from alert recordings";
function scoreText(m, r) {
  if (!r) return "—";
  if (m.kind === "rule") return m.id === "length" ? r.score.toFixed(2) + " s" : r.score.toFixed(2) + " /s";
  return m.payload.family === "SVM" || m.payload.family === "LSVM" ? "value " + r.score.toFixed(2) : pct(r.score);
}
function cvLine(cv) {
  return cv && [cv.ba, cv.sensitivity, cv.specificity].every(Number.isFinite) ?
    "Tested on unseen people: balanced accuracy " + cv.ba.toFixed(2) + ", sensitivity " + pct(cv.sensitivity) + ", specificity " +
      pct(cv.specificity) + (Number.isFinite(cv.auc) ? ", AUC " + cv.auc.toFixed(2) : "") + "." : "Tested figures are unavailable.";
}
function thresholdText(m) {
  if (m.kind === "rule") return m.id === "length" ? "Drowsy-like when the closure lasts " + ccat.long_closure_s + " s or more." :
    "Drowsy-like when the blink speed of the original notebook (EAR range around the closure per second of closure) is below " +
      ccat.slow_speed + " per second.";
  const p = m.payload;
  if (!p) return "";
  return p.family === "SVM" || p.family === "LSVM" ? "Drowsy-like when its decision value (not a probability) is above " + p.threshold + "." :
    "Drowsy-like when its score is above " + p.threshold + ".";
}
// The selected method: figures, description, and what is loading.
function showMethod() {
  const m = method();
  $("model-status").hidden = true;
  if (!m) {
    $("method-line").textContent = loadingDefault ? "" : "No closure method is available.";
    $("method-readout").textContent = "";
    $("model-name").textContent = loadingDefault ? "Loading…" : "No method available";
    $("model-description").textContent = "";
    showLastDecision();
    return;
  }
  const e = m.entry;
  let line = cvLine(e.cv);
  if (m.loading) line = "Loading (" + e.file_mb + " MB)… " + line;
  else if (m.error) line = m.name + " could not be loaded (" + m.error + ").";
  $("method-line").textContent = line;
  $("method-readout").textContent = "Method: " + m.name;
  $("model-name").textContent = m.name;
  const trained = ccat.trained_on ? " Trained on " + ccat.trained_on.closures.toLocaleString("en-US") + " closures of " +
    ccat.trained_on.participants + " UTA-RLDD participants." : "";
  $("model-description").textContent = (m.kind === "rule" ? "No model: a fixed rule. " + thresholdText(m) :
    (FAMILY_TEXT[e.family] || e.family) + " (" + e.setting + ") on the 16 measurements of one closure. " + thresholdText(m) + trained) +
    " It is applied when a closure ends; during a closure only the length rule warns.";
  if (m.error) {$("model-status").hidden = false; $("model-status").textContent = "This method is unavailable: " + m.error + ".";}
  showLastDecision();
}
// A change applies to every closure of the session at once; a large model is fetched first, and the previous
// choice keeps working if that fails.
async function selectMethod(id) {
  const m = cmethods.find(x => x.id === id);
  if (!m) return;
  const previous = cmethod;
  cmethod = id;
  showMethod(); renderLog(); updateSummary(); draw(); safeLink();
  if (m.kind === "model" && !m.payload) {
    try {await loadModel(m);}
    catch (error) {
      console.info("model file unavailable", error.message);
      if (cmethod === id) {
        cmethod = previous;
        const input = document.querySelector('input[name="method"][value="' + previous + '"]');
        if (input) input.checked = true;
        showMethod();
        $("method-line").textContent = m.name + " could not be loaded (" + error.message + "). Back to " + (method() ? method().name : "the previous method") + ".";
      }
    }
    if (cmethod === id) showMethod();
    renderLog(); updateSummary(); draw(); safeLink();
  }
}
async function loadClosureCatalog() {
  try {
    const limit = new AbortController(), timer = setTimeout(() => limit.abort(), 10000);
    const response = await fetch("./closure_models.json?v=" + BUILD, {cache:"no-cache", signal:limit.signal}).finally(() => clearTimeout(timer));
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    const d = data && data.detector;
    if (!data || data.schema !== "blink-study-e-closure-1" || !d || d.fps !== 10 || !Number.isFinite(d.close) || !Number.isFinite(d.reopen) ||
        !Number.isFinite(d.warm_up_s) || !Number.isFinite(data.long_closure_s) || !Array.isArray(data.models)) throw new Error("not a compatible closure_models.json");
    ccat = data; detector = d;
    buildMethods(data);
    previewCache = null;
    if (!method()) cmethod = (cmethods.find(m => !m.error) || {}).id || "";
  } catch (error) {
    console.info("closure_models.json unavailable", error.message);
    const message = "The closure methods could not be loaded (" + error.message + "). Closures are still found and a long one still warns, but no method can judge them.";
    $("model-status").hidden = false; $("model-status").textContent = message;
    notice(message);
  }
}

// ---- one frame ------------------------------------------------------------------------------------------
function newSession() {
  tracker = new ClosureTracker(detector, {longS:ccat.long_closure_s});
}
// m: the measures of the frame (closure.mjs measure(), or the drawing); ear and mar: the eye and mouth ratios
// that feed the Last minute panel (null when no face was found).
function observe(t, m, ear, mar) {
  const slot = Math.round(t * 10);
  if (lastSlot !== null && slot > lastSlot + 1) lost += (slot - lastSlot - 1) / 10;   // skipped ticks: tracking lost
  lastSlot = slot;
  const frame = {t, valid:isValid(m, detector)};
  for (const c of MEASURES) frame[c] = m[c];
  if (!frame.valid) lost += .1;
  else lastEar = m.ear;
  rows.push([t, ear, mar]); now = t;
  const events = tracker.push(frame);
  if (warmAt === null && tracker.warm) warmAt = t;
  handle(events);
  $("timecode").textContent = timestamp(t);
  $("download").disabled = false;
  readout(); updateHud(); updateSummary(); updateProgress();
  draw();
  // The minute readout is separate from the closure path: an error there must not stop closure tracking.
  try {
    const fresh = stateMonitor.push(t, ear, mar);
    if (!stateMonitor.window) minutes = [];   // the minute collection started again
    else if (fresh) minutes.push(stateMonitor.window);
    if (fresh && stateMonitor.window) safeSound(soundMinute);
    if (fresh) announceState();
    renderState();
  } catch (error) {console.warn("Minute readout", error);}
  safeLink();
}
function handle(events) {
  let logChanged = false;
  for (const ev of events) {
    const c = ev.closure;
    if (ev.type === "start") seen.push(c);
    if (ev.type === "long") {   // early warning while the eyes are still shut: the length rule only
      announce("Long closure at " + timestamp(c.onset) + ".");
      safeSound(() => beepClosure("Long eye closure."));
    }
    if (ev.type === "final") {
      log.push(c); logChanged = true;
      const m = method(), r = judge(c, m);
      if (m && r) announce("Closure at " + timestamp(c.onset) + " looks " + callText(r) + ".");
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
  if (!tracker || !tracker.length) return;
  const phase = phaseOf(), S = tracker.seg, n = tracker.length - 1, c = tracker.open;
  const valid = S.valid[n], length = c && c.counted ? (c.j - c.i + 1) / 10 : 0, long = ccat.long_closure_s;
  const labels = {lost:"Tracking lost", calibrating:"Calibrating", open:"Eyes open", closure:"Closure in progress", long:"Long closure"};
  $("phase").textContent = labels[phase];
  $("phase").className = "phase" + (phase === "long" ? " flagged" : phase === "open" ? " tracking" : "");
  $("phase-detail").textContent = {
    lost:"No valid face measurement (face found, eye and mouth ratio in range). A closure here is cut by tracking.",
    calibrating:"Learning this person's open-eye level. Closures are not detected until " + detector.warm_up_s + " s of valid video.",
    open:"Waiting for the eye ratio to fall to " + detector.close.toFixed(2) + " of the open-eye level.",
    closure:"The closure ends before the first frame back at " + detector.reopen.toFixed(2) + " of the open-eye level; it is judged about 1 s later, when its measurements are complete.",
    long:"Eyes closed for at least " + long + " s. This warning does not depend on any model."}[phase];
  $("elapsed").textContent = length ? length.toFixed(2) + " s" : "—";
  $("checkpoint-fill").style.width = Math.min(100, length / long * 100) + "%";
  $("ear").textContent = valid ? S.ear[n].toFixed(3) : "—";
  $("mar").textContent = valid && Number.isFinite(S.mar[n]) ? S.mar[n].toFixed(3) : "—";
  $("score").textContent = valid ? S.rel[n].toFixed(2) : "—";
}
function updateHud() {
  const phase = phaseOf(), S = tracker.seg, n = tracker.length - 1, c = tracker.open;
  const valid = S.valid[n], length = c && c.counted ? (c.j - c.i + 1) / 10 : 0;
  const lastEnded = [...seen].reverse().find(x => x.ended);
  $("hud-ear").textContent = "EAR " + (valid ? S.ear[n].toFixed(3) : "—");
  $("hud-count").textContent = "Closures " + seen.length;
  $("hud-last").textContent = "Last " + (lastEnded ? lastEnded.duration.toFixed(2) + " s" : "—");
  const warm = Math.min(tracker.validSeconds, detector.warm_up_s);
  const kinds = {lost:["lost", "TRACKING LOST"], calibrating:["lost", "CALIBRATING " + warm.toFixed(0) + " / " + detector.warm_up_s + " s"],
    open:["open", "EYES OPEN"], closure:["closure", "CLOSURE " + length.toFixed(2) + " s"], long:["flagged", "LONG CLOSURE " + length.toFixed(2) + " s"]};
  const [kind, text] = kinds[phase];
  const banner = $("hud-banner");
  banner.hidden = false; banner.dataset.kind = kind; banner.textContent = text;
  stage.classList.toggle("flagged", phase === "long");
}
function resetHud() {
  $("hud-ear").textContent = "EAR —"; $("hud-count").textContent = "Closures 0"; $("hud-last").textContent = "Last —";
  $("hud-banner").hidden = true; stage.classList.remove("flagged");
}
function updateSummary() {
  if (!tracker || !tracker.length) return;
  const m = method(), t = now + .1, detecting = warmAt === null ? 0 : now - warmAt + .1;
  const ended = seen.filter(c => c.ended);
  const longest = seen.reduce((best, c) => Math.max(best, c.ended ? c.duration : (c.j - c.i + 1) / 10), 0);
  $("sum-time").textContent = t.toFixed(1) + " s";
  $("sum-count").textContent = String(seen.length);
  // A rate from a few seconds of data is meaningless, so wait for 5 s after the calibration.
  $("sum-rate").textContent = detecting >= 5 ? (seen.length / (detecting / 60)).toFixed(1) : "—";
  $("sum-long-unit").textContent = "≥ " + ccat.long_closure_s + " s";
  $("sum-long").textContent = String(seen.filter(c => c.long).length);
  const waiting = m && m.kind === "model" && !m.payload && log.some(c => !c.censored);
  $("sum-flagged").textContent = !m ? "—" : waiting ? "…" : String(log.filter(c => { const r = judge(c, m); return r && r.drowsy; }).length);
  $("sum-longest").textContent = seen.length ? longest.toFixed(2) + " s" : "—";
  $("sum-closed").textContent = detecting > 0 ? (100 * Math.min(1, seen.reduce((s, c) => s + (c.ended ? c.duration : (c.j - c.i + 1) / 10), 0) / detecting)).toFixed(1) + " %" : "—";
  $("sum-lost").textContent = lost.toFixed(1) + " s";
}
function clearSummary() {
  for (const id of ["sum-time","sum-count","sum-flagged","sum-long","sum-closed","sum-longest","sum-rate","sum-lost"]) $(id).textContent = "—";
  $("sum-long-unit").textContent = "≥ " + ccat.long_closure_s + " s";
  renderLog();
}
function callCell(c, m) {
  if (c.censored) return {text:c.cutBySessionEnd ? "cut by session end" : "cut by tracking", cls:"muted"};
  const r = judge(c, m);
  if (r) return {text:callText(r), cls:r.drowsy ? "flag" : ""};
  if (!m) return {text:"—", cls:"muted"};
  return {text:m.error ? "unavailable" : "loading…", cls:"muted"};
}
function renderLog() {
  const body = $("log-body"), m = method();
  body.replaceChildren();
  if (!log.length) {
    const row = body.insertRow(), cell = row.insertCell();
    cell.colSpan = 5; cell.className = "empty";
    cell.textContent = tracker && tracker.length && !tracker.warm ? "Calibrating: no closures yet." : "No closures yet.";
  }
  for (const c of [...log].reverse()) {
    const row = body.insertRow(), d = callCell(c, m);
    row.insertCell().textContent = timestamp(c.onset);
    row.insertCell().textContent = c.features.duration_s.toFixed(2) + " s";
    row.insertCell().textContent = m ? m.name : "—";
    row.insertCell().textContent = c.censored || !m ? "—" : scoreText(m, judge(c, m));
    const cell = row.insertCell();
    cell.textContent = d.text; if (d.cls) cell.className = d.cls;
  }
  $("download-events").disabled = !log.length;
}
function showLastDecision() {
  const c = log[log.length - 1], m = method(), box = $("last-decision");
  if (!c || !m) {box.hidden = true; return;}
  const d = callCell(c, m);
  box.hidden = false;
  box.textContent = "Latest closure at " + timestamp(c.onset) + " · " + c.features.duration_s.toFixed(2) + " s · " +
    (c.censored ? d.text : (m.id === "length" ? "" : scoreText(m, judge(c, m)) + " · ") + d.text) + ".";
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
// Frames of the last eight seconds: [t, relative eye ratio, or NaN when the frame is not valid].
function windowSamples() {
  if (!tracker || !tracker.length) return [];
  const S = tracker.seg, out = [];
  for (let n = tracker.length - 1; n >= 0 && S.t[n] >= now - 8.2; n--) out.unshift([S.t[n], S.valid[n] ? S.rel[n] : NaN]);
  return out;
}
// The relative eye ratio (eye ratio / open-eye level) with the close and reopen lines of the detector.
function drawRelTrace(canvas, samples, until, warm) {
  const frame = surface(canvas);
  if (!frame) return;
  const [g, w, h] = frame, left = 42, top = 8, right = w - (w < 420 ? 30 : 68), bottom = h - 6;
  const start = Math.max(0, until - 8), ceil = 1.4;
  const px = t => left + (t - start) / 8 * (right - left), py = v => bottom - Math.max(0, Math.min(v, ceil)) / ceil * (bottom - top);
  let from = null;
  const spans = [];
  for (const [t, v] of samples) {
    if (!Number.isFinite(v)) {if (from === null) from = t;} else if (from !== null) {spans.push([from, t]); from = null;}
  }
  if (from !== null) spans.push([from, until + .1]);
  for (const [a, b] of spans) {
    const x0 = px(Math.max(a, start)), width = Math.max(2, px(b) - x0);
    g.fillStyle = "#e6ece8"; g.fillRect(x0, top, width, bottom - top);
  }
  g.font = "12px Consolas, monospace"; g.textAlign = "right"; g.textBaseline = "middle";
  for (const v of [0, .5, 1]) {
    g.strokeStyle = "#d8e2dc"; g.lineWidth = 1; g.beginPath(); g.moveTo(left, py(v)); g.lineTo(right, py(v)); g.stroke();
    g.fillStyle = "#506965"; g.fillText(v.toFixed(1), left - 6, py(v));
  }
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
// The first eight seconds of the drawing, shown before Play: the open-eye level is taken as the median of these
// eight seconds (no calibration here), and the closures are found by the same tracker.
let previewCache = null;
function preview() {
  if (previewCache) return previewCache;
  const frames = Array.from({length:81}, (_, i) => exampleMeasures(i / 10));
  const ears = frames.map(f => f.ear).sort((a, b) => a - b), reference = ears[Math.floor(ears.length / 2)];
  const tr = new ClosureTracker(detector, {references:{reference, ref_blink:NaN, ref_mar:NaN, ref_squint:NaN}, longS:ccat.long_closure_s});
  const closures = [], samples = [];
  frames.forEach((f, i) => {
    const frame = {t:i / 10, valid:isValid(f, detector)};
    for (const c of MEASURES) frame[c] = f[c];
    for (const ev of tr.push(frame)) if (ev.type === "start") closures.push(ev.closure);
    samples.push([i / 10, f.ear / reference]);
  });
  tr.flush();
  previewCache = {samples, items:closures.map(c => ({onset:c.onset, end:c.ended ? c.end : 8, long:c.long, flagged:false, checkpoint:null}))};
  return previewCache;
}
function draw() {
  if (source === "example") drawEye($("illustration"), lastEar);
  let samples, items, until;
  if (showPreview) {({samples, items} = preview()); until = 8;}
  else {
    samples = windowSamples(); until = now;
    const m = method();
    items = seen.filter(c => !c.ended || c.end >= now - 8.5).map(c => {
      const r = judge(c, m);
      return {onset:c.onset, end:c.ended ? c.end : now + .1, long:c.long, flagged:!!(r && r.drowsy), checkpoint:null};
    });
  }
  drawRelTrace($("trace"), samples, until, showPreview || (tracker && tracker.warm));
  drawClosures($("states"), samples.map(([t, v]) => [t, Number.isFinite(v) ? 1 : NaN]), items, until);
}
function showStage(live = false) {
  const example = source === "example";
  $("illustration").hidden = !example;
  $("footage").hidden = !live;
  $("empty-state").hidden = example || live;
  stage.classList.toggle("mirror", live && source === "camera");
  if (!example) {
    $("empty-title").textContent = EMPTY_HELP[source][0];
    $("empty-help").textContent = EMPTY_HELP[source][1];
  }
  $("source-label").textContent = SOURCE_NAMES[source];
  $("pulse-readout").hidden = example;
  $("hud").hidden = !(example || live);
  $("progress").hidden = !(live && source === "file");
  if (!live) stage.classList.remove("flagged");
}
function idleMeasurements() {
  $("phase").textContent = "Ready";
  $("phase").className = "phase";
  $("phase-detail").textContent = source === "example" ?
    "Play the example: about " + detector.warm_up_s + " s of calibration (shown faster), then blinks, slow and long closures, then a drawn minute for the Last minute panel." :
    "The readout updates when a face is visible.";
  for (const id of ["ear", "mar", "score", "elapsed"]) $(id).textContent = "—";
  $("checkpoint-fill").style.width = "0";
  $("pulse-bpm").textContent = "—";
  $("pulse-status").textContent = "Experimental forehead estimate from a 30-second window. The eye classifier uses facial geometry.";
  showMethod();
}
function clearTrace() {
  tracker = null; seen = []; log = []; lost = 0; lastSlot = null; warmAt = null;
  rows = []; now = 0; lastEar = .325; showPreview = false;
  stateMonitor = new StateMonitor(); minutes = [];
  silenceSound();
  resetHud(); clearSummary();
  $("progress-fill").style.width = "0"; $("progress").setAttribute("aria-valuenow", "0");
  $("timecode").textContent = timestamp(0);
  $("download").disabled = true;
  $("last-decision").hidden = true;
  idleMeasurements();
  renderState();
}
function releaseMedia() {
  if (animation !== null) cancelAnimationFrame(animation);
  animation = null;
  if (stream) stream.getTracks().forEach(track => track.stop());
  stream = null;
  video.pause();
  video.srcObject = null;
  if (video.hasAttribute("src")) {video.removeAttribute("src"); video.load();}
  // A fresh element isolates stale 'ended', 'loadeddata' and decoder events.
  const next = video.cloneNode(false);
  video.replaceWith(next); video = next;
  quietInline(video);
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = null;
  if (landmarker) landmarker.close();
  landmarker = null;
}
// End of a session: the closure in progress is cut here, and every pending closure is described.
function finish(message = "") {
  const wasActive = active;
  generation++; active = false;
  releaseScreen(); syncCameraShortcut();
  if (wasActive && tracker && tracker.length) {
    if (tracker.open) tracker.open.cutBySessionEnd = true;
    handle(tracker.flush());
    readout(); updateHud(); updateSummary(); renderLog();
    const drowsy = log.filter(c => { const r = judge(c); return r && r.drowsy; }).length;
    announce("Session finished. " + seen.length + " closures, " + drowsy + " called like closures from drowsy recordings.");
  }
  releaseMedia(); showStage();
  startButton.disabled = loadingDefault; startButton.textContent = BUTTON_NAMES[source];
  stopButton.hidden = true;
  if (message) $("transport-info").textContent = message;
  renderState(); safeLink();
}
// Muted and inline are set as properties as well as attributes: an element made by cloneNode keeps
// the attributes but not the muted state, and iPhone only starts muted, inline video without a tap.
function quietInline(element) {
  element.muted = true; element.defaultMuted = true; element.playsInline = true;
  element.setAttribute("muted", ""); element.setAttribute("playsinline", "");
}
function syncCameraShortcut() {$("use-camera").hidden = source !== "example" || active;}
function selectSource(value) {
  finish(); source = value;
  clearTrace();
  showPreview = source === "example";
  startButton.textContent = BUTTON_NAMES[source];
  $("transport-info").textContent = {example:"Synthetic trace · " + EXAMPLE_SECONDS + " s",camera:"Camera permission required",file:"One face per video"}[source];
  $("trace-sub").textContent = showPreview ? "Preview of the first eight illustrative seconds" :
    "Eye ratio relative to this person’s open eye, and closure state, over the last eight seconds";
  notice(); showStage(); draw(); syncCameraShortcut();
}
function drawOverlay(points, width, height) {
  const canvas = $("overlay");
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width; canvas.height = height;
  }
  const g = canvas.getContext("2d");
  g.clearRect(0,0,width,height);
  if (!points) return;
  g.lineWidth = Math.max(1.3, width / 700);
  g.strokeStyle = "#c4ff89";g.fillStyle = "#e0ffb5";
  for (const eye of OUTLINES) {
    g.beginPath();
    eye.forEach((id,i) => {
      const {x,y} = points[id];
      if (i) g.lineTo(x * width, y * height);
      else g.moveTo(x * width, y * height);
    });
    g.closePath();g.stroke();
  }
  for (const id of MOUTH_POINTS) {
    const {x,y} = points[id];g.beginPath();
    g.arc(x * width, y * height, Math.max(1.4, width / 480), 0, Math.PI*2);g.fill();
  }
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
// The drawing plays on its own clock; the calibration at the start runs six times faster than real time.
function exampleLoop(id) {
  let last = null, signal = 0, i = 0;
  function tick(clockMs) {
    if (id !== generation) return;
    if (last === null) last = clockMs;
    const dt = (clockMs - last) / 1000;
    last = clockMs;
    signal = Math.min(EXAMPLE_SECONDS, signal + dt * (tracker.warm ? 1 : WARM_UP_SPEED));
    while (i / 10 <= signal + 1e-9 && id === generation) {
      const t = i / 10, [ear, mar] = exampleRatios(t);
      observe(t, exampleMeasures(t), ear, mar); i++;
    }
    if (id !== generation) return;
    if (signal >= EXAMPLE_SECONDS) finish("Example complete");
    else animation = requestAnimationFrame(tick);
  }
  animation = requestAnimationFrame(tick);
}
function trackVideo(id) {
  const element = video;
  const pulse = new ForeheadPulse();
  let pulseFace = null, faceTime = -Infinity;
  let nextTime = 0, firstTime = null, lastTime = -1;
  function schedule() {
    if (id !== generation) return;
    if (element.requestVideoFrameCallback) element.requestVideoFrameCallback((now,meta) => tick(frameClock(now,meta)));
    else animation = requestAnimationFrame(now => tick(frameClock(now,null)));
  }
  // Seconds on a clock that always moves forward. A live camera uses the wall clock: iPhone Safari
  // reports a frame timestamp for camera streams that does not advance, which froze tracking on the
  // first frame. A file uses the frame's own timestamp, or the playback position if that stalls.
  function frameClock(now, meta) {
    if (source === "camera") return now / 1000;
    return meta && meta.mediaTime > lastTime ? meta.mediaTime : element.currentTime;
  }
  function tick(mediaTime) {
    if (id !== generation || element.ended) return;
    if (element.readyState >= 2 && mediaTime > lastTime) {
      if (firstTime === null) firstTime = source === "camera" ? mediaTime : 0;
      const t = Math.max(0, mediaTime - firstTime);
      if (t + .0005 >= nextTime) {
        // One frame per 0.1 s slot (the slot's start is its time), each detected on its own (IMAGE mode).
        const slot = Math.floor((t + .0005) * 10);
        try {
          const result = landmarker.detect(element);
          const face = result.faceLandmarks[0];
          const w = element.videoWidth, h = element.videoHeight;
          // The minute models were trained on this measurement (sub-pixel landmarks, standard lid pairing), so
          // the Last minute panel gets the same eye and mouth ratios as the closure tracker.
          const m = measure(result, w, h);
          const usable = isValid(m, detector);
          const ear = usable ? m.ear : null, mar = usable ? m.mar : null;
          pulseFace = usable ? face : null;
          faceTime = t;
          drawOverlay(face || null, w, h);
          observe(slot / 10, m, ear, mar);
        } catch (error) {
          finish("Tracking stopped");notice("Face tracking failed. " + error.message);return;
        }
        nextTime = (slot + 1) / 10;
      }
      try {
        const estimate = pulse.step(t, element, t - faceTime <= .15 ? pulseFace : null);
        $("pulse-bpm").textContent = Number.isFinite(estimate.bpm) ? Math.round(estimate.bpm) + " bpm" : "—";
        $("pulse-status").textContent = estimate.status;
      } catch {
        pulse.reset("Forehead sampling unavailable");
        $("pulse-bpm").textContent = "—";
        $("pulse-status").textContent = "Forehead sampling unavailable";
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
  clearTrace(); newSession(); notice(); draw(); active = true; renderState();
  holdScreen(); syncCameraShortcut();
  $("trace-sub").textContent = "Eye ratio relative to this person’s open eye, and closure state, over the last eight seconds";
  fileName = file ? file.name : "";
  startButton.disabled = true;
  stopButton.hidden = false;
  if (source === "example") {
    startButton.textContent = "Playing example";
    $("transport-info").textContent = "Synthetic trace · " + EXAMPLE_SECONDS + " s";
    exampleLoop(id);
    return;
  }
  startButton.textContent = "Loading…";
  let stageName = "landmark tracker";
  try {
    if (source === "camera") {
      stageName = "camera";
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("Open this page over HTTPS or on localhost in a camera-enabled browser.");
      $("transport-info").textContent = "Requesting camera permission";
      const capture = await navigator.mediaDevices.getUserMedia({video:{facingMode:"user",width:{ideal:640},height:{ideal:480}},audio:false});
      if (id !== generation) {capture.getTracks().forEach(track => track.stop());return;}
      stream = capture; video.srcObject = capture;
      capture.getVideoTracks()[0]?.addEventListener("ended", () => {
        if (id === generation) finish("Camera disconnected");
      }, {once:true});
    } else {
      objectUrl = URL.createObjectURL(file); video.src = objectUrl;
    }
    stageName = "landmark tracker";
    $("transport-info").textContent = "Loading landmark tracker";
    const {FaceLandmarker,fileset} = await visionRuntime();
    if (id !== generation) return;
    // IMAGE mode with the eyelid scores and head pose on: every frame on its own, as in the study.
    const tracker2 = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions:{modelAssetPath:MODEL,delegate:"CPU"},runningMode:"IMAGE",numFaces:1,
      outputFaceBlendshapes:true,outputFacialTransformationMatrixes:true,
      minFaceDetectionConfidence:.3,minFacePresenceConfidence:.3
    });
    if (id !== generation) {tracker2.close();return;}
    landmarker = tracker2;
    stageName = "video playback";
    const element = video;
    video.addEventListener("ended", () => {
      if (id !== generation) return;
      const total = element.duration;
      finish("Video complete" + (Number.isFinite(total) ? " · " + clock(total) : ""));
    },{once:true});
    video.addEventListener("error", () => {
      if (id === generation) {finish("Video could not play");notice("Try an MP4 or WebM file supported by this browser.");}
    },{once:true});
    quietInline(video);
    showStage(true);   // visible before playback starts: iPhone does not decode a hidden video
    await video.play();
    if (id !== generation) return;
    startButton.textContent = source === "camera" ? "Camera active" : "Playing video";
    $("transport-info").textContent = source === "camera" ? "Live capture · target 10 Hz" :
      file.name + " · 00:00 / " + (Number.isFinite(video.duration) ? clock(video.duration) : "--:--");
    trackVideo(id);
  } catch (error) {
    if (generation !== id) return;
    finish("Session could not start");
    const reason = {NotAllowedError:"Permission was declined. Allow camera access and try again.",
      NotFoundError:"No available camera was found.",NotReadableError:"The camera is busy or unavailable."}[error.name];
    notice(reason || ("Unable to start " + stageName + ". " + error.message));
  }
}
// Last minute: alert or drowsy. One minute of eye signal (600 frames at 10 frames/s, Version E: the 10-s clips
// joined, so closures are followed across clip edges) judged by a fixed rule or by one of seven models. Methods and cross-validated figures come from state_models.json.
// It has its own method selector and never changes the closure detection above.
let stateCatalog = null, stateInfo = null, stateMethod = "r2", stateError = "";
let stateMonitor = new StateMonitor();
let drawnMinute = null;   // the drawing's first minute, shown as a preview before the example is played
function stateDescription(m) {
  const det = stateInfo.detector;
  if (m.kind === "rule" && m.feature === "det_longest_s")
    return "No machine learning. Drowsy if any eye closure in the minute lasts " + m.at_least.toFixed(1) + " s or more (closed at eye aspect ratio, EAR ≤ " +
      det.closes_at_or_below.toFixed(2) + " until it is back to " + det.reopens_at_or_above.toFixed(2) + ").";
  if (m.kind === "rule")
    return "No machine learning. Drowsy if the eyes are closed (eye aspect ratio, EAR ≤ " + det.closes_at_or_below.toFixed(2) + ") in " + pct(m.at_least) +
      " or more of the minute’s usable frames (percentage of eyelid closure, PERCLOS).";
  const on = m.name + " on " + m.payload.features.length + " eye measures of the minute. ";
  if (m.payload.family === "Linear SVM") return on + "Drowsy when its decision value is above 0 (it gives no probability).";
  if (m.payload.family === "KNN") return on + "Drowsy when more than half of the " + m.payload.k + " most similar minutes from the training people were drowsy.";
  if (m.payload.family === "Decision tree") return on + "Drowsy when the drowsy share of its leaf (its score) is above " + m.payload.threshold.toFixed(2) + ".";
  return m.name + " on " + m.payload.features.length + " eye measures of the minute. Drowsy when its score is " +
    m.payload.threshold.toFixed(2) + " or more.";
}
// What the score of a model is called, and how it is compared with its threshold (a strict model: above it).
const scoreName = m => ({"Linear SVM":"Decision value", KNN:"Drowsy share of the " + m.payload.k + " nearest", "Decision tree":"Score (drowsy share in the leaf)"}[m.payload.family] || "Score");
const cutText = m => m.payload.strict ? "drowsy above " + m.payload.threshold.toFixed(2) : "drowsy at " + m.payload.threshold.toFixed(2) + " or more";
function stateValue(m, r) {
  if (m.kind === "model") return scoreName(m) + " " + r.score.toFixed(3) + " · " + cutText(m);
  if (m.feature === "det_longest_s") return "Longest closure " + r.value.toFixed(1) + " s · drowsy at " + m.at_least.toFixed(1) + " s or more";
  return "Eyes closed in " + (100 * r.value).toFixed(1) + " % of usable frames · drowsy at " + pct(m.at_least) + " or more";
}
function renderState() {
  const m = stateCatalog && stateCatalog.get(stateMethod);
  const result = $("state-result"), detail = $("state-detail"), span = $("state-window"), progress = $("state-progress");
  if (!m) {
    $("state-rule").textContent = ""; $("state-cv").textContent = ""; span.textContent = ""; progress.hidden = true;
    result.dataset.kind = "none"; result.textContent = stateError ? "Unavailable" : "Loading…";
    detail.textContent = stateError ? "The minute readout could not be loaded (" + stateError + ")." : "";
    return;
  }
  $("state-rule").textContent = stateDescription(m);
  const cv = m.cv;
  $("state-cv").textContent = cv && [cv.ba, cv.sensitivity, cv.specificity].every(Number.isFinite) ?
    "Tested on unseen people: balanced accuracy " + cv.ba.toFixed(2) + ", sensitivity " + pct(cv.sensitivity) + ", specificity " +
      pct(cv.specificity) + (Number.isFinite(cv.auc) ? ", AUC " + cv.auc.toFixed(2) : "") + "." :
    "Cross-validated figures are unavailable.";
  const preview = !stateMonitor.window && source === "example" && !active && !rows.length && drawnMinute !== null;
  const r = (preview ? drawnMinute : stateMonitor).result(m);
  const drawing = source === "example" ? " Drawing, not real data." : "";
  if (!r) {
    const seconds = Math.floor(stateMonitor.collected);
    result.dataset.kind = "collecting"; result.textContent = "Collecting: " + seconds + " of 60 s";
    detail.textContent = active ? "A result appears after one full minute, then every 10 s." :
      source === "example" ? "Play the example to fill the minute." : "Needs one minute of camera or video, collected while the session runs.";
    progress.hidden = false; $("state-fill").style.width = (100 * seconds / 60).toFixed(1) + "%";
    span.textContent = (rows.length && !active ? "The session ended before a full minute." : "") + drawing;
    return;
  }
  progress.hidden = true;
  if (r.status === "ok") {
    result.dataset.kind = r.drowsy ? "drowsy" : "alert"; result.textContent = r.drowsy ? "DROWSY" : "ALERT";
    detail.textContent = stateValue(m, r);
  } else {
    result.dataset.kind = "lost"; result.textContent = "Not enough valid frames";
    detail.textContent = "Only " + pct(r.features.valid_share) + " of this minute’s frames were usable (face found, eye ratio in range); " +
      pct(stateInfo.min_valid_share) + " are needed.";
  }
  span.textContent = (preview ? "Preview of the drawing’s first minute, 00:00–01:00. Play the example to watch it fill." :
    "Minute " + clock(r.start) + "–" + clock(r.end) + " · " + pct(r.features.valid_share) + " usable frames · " +
      (active ? "updates every 10 s." : "session ended.")) + drawing;
}
function announceState() {
  const m = stateCatalog && stateCatalog.get(stateMethod), r = m && stateMonitor.result(m);
  if (r) announce("Last minute, " + m.name + ": " + (r.status === "ok" ? (r.drowsy ? "drowsy." : "alert.") : "not enough valid frames."));
}
// From one closure to the minute. Joins the closures of this session (called by the method chosen in the top
// panel) with the minute readings (decide() on each full minute's features) of the method chosen in the Last
// minute panel. Nothing is computed in a new way: counts come from the closure tracker and StateMonitor.
// An error here must not stop closure tracking.
let minutes = [];   // every full-minute window of this session, in time order (same objects as stateMonitor.window)
const minuteResults = new WeakMap();   // window -> {method id: result}, so a long session scores each minute once
function minuteResult(m, w) {
  let byMethod = minuteResults.get(w);
  if (!byMethod) minuteResults.set(w, byMethod = {});
  if (!byMethod[m.id]) byMethod[m.id] = w.enough ? {...w, status:"ok", ...decide(m, w.features)} : {...w, status:"insufficient"};
  return byMethod[m.id];
}
// Called drowsy-like by the method chosen in the top panel (null: not judged), and the long-closure mark.
const calledDrowsy = c => { const r = judge(c); return !!(r && r.drowsy); };
const isFlagged = c => c.long || calledDrowsy(c);
function drawLink(canvas, span, closures, readings) {
  const css = canvas.clientWidth, height = canvas.clientHeight;
  if (!css || !height) return;
  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(css * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(css * ratio); canvas.height = Math.round(height * ratio);
  }
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, css, height);
  const left = 2, right = css - 2, x = t => left + (right - left) * Math.min(1, Math.max(0, t / span));
  const closureTop = 4, closureBottom = 40, minuteTop = 50, minuteBottom = 74;
  g.fillStyle = "#f1f5f2"; g.fillRect(left, closureTop, right - left, closureBottom - closureTop);
  g.fillRect(left, minuteTop, right - left, minuteBottom - minuteTop);
  const step = span <= 120 ? 10 : span <= 600 ? 60 : 300;
  g.strokeStyle = "#d5deda"; g.fillStyle = "#526769"; g.lineWidth = 1; g.font = "11px 'IBM Plex Mono',Consolas,monospace";
  g.textBaseline = "alphabetic";
  const every = span <= 120 ? 20 : step;   // label every second tick on a short axis
  for (let t = 0; t <= span + 1e-6; t += step) {
    const px = Math.round(x(t)) + .5;
    g.beginPath(); g.moveTo(px, closureTop); g.lineTo(px, minuteBottom + 3); g.stroke();
    if (t % every === 0) {
      g.textAlign = t === 0 ? "left" : t >= span - 1e-6 ? "right" : "center";
      g.fillText(clock(t), px, height - 6);
    }
  }
  for (const r of readings) {
    const x0 = x(Math.max(0, r.end - UPDATE_SECONDS)), x1 = x(r.end);
    g.fillStyle = r.status !== "ok" ? "#aebbb6" : r.drowsy ? "#a3281f" : "#348064";
    g.fillRect(x0 + .5, minuteTop + 2, Math.max(1, x1 - x0 - 1), minuteBottom - minuteTop - 4);
  }
  for (const c of closures) {
    const flagged = isFlagged(c);
    g.fillStyle = flagged ? "#c8372d" : "#167660";
    g.fillRect(Math.round(x(c.onset)) - (flagged ? 1 : 0), flagged ? closureTop + 2 : closureTop + 16, flagged ? 3 : 2, flagged ? closureBottom - closureTop - 2 : closureBottom - closureTop - 16);
  }
}
function linkRow(label, value) {
  const row = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
  dt.textContent = label; dd.textContent = value; row.append(dt, dd);
  return row;
}
function renderLink() {
  const m = stateCatalog && stateCatalog.get(stateMethod), cm = method();
  const status = $("link-status"), bar = $("link-progress"), drivers = $("link-drivers"), session = $("link-session");
  const closures = seen, readings = m ? minutes.map(w => minuteResult(m, w)) : [];
  const latest = readings[readings.length - 1];
  const span = Math.max(60, Math.ceil(Math.max(now + .1, latest ? latest.end : 0) / 10) * 10);
  drawLink($("link-canvas"), span, closures, readings);
  $("link-canvas").setAttribute("aria-label", "Timeline of " + closures.length + " closures and " + readings.length + " minute readings over " + span + " seconds");
  $("link-caption").textContent = "Closure marks sit at their onset; tall red marks are long closures (" + ccat.long_closure_s + " s or more) or closures called like drowsy recordings" +
    (cm ? " by " + cm.name : "") + ". Each minute segment is one reading: it ends when the reading was made and spans the 10 s since the previous one, while the reading itself judges the minute before." +
    (m ? " Minute method: " + m.name + "." : "");
  drivers.replaceChildren(); session.replaceChildren();
  if (!m) {
    bar.hidden = true; status.dataset.kind = "none";
    status.textContent = stateError ? "Unavailable" : "Loading…";
    return;
  }
  const judged = closures.filter(c => c.final && !c.censored), called = judged.filter(calledDrowsy).length;
  const drowsy = readings.filter(r => r.status === "ok" && r.drowsy).length;
  const unscored = readings.filter(r => r.status !== "ok").length;
  if (!latest) {
    const seconds = Math.floor(stateMonitor.collected);
    status.dataset.kind = "collecting"; status.textContent = "Collecting: " + seconds + " of 60 s";
    bar.hidden = false; $("link-fill").style.width = (100 * seconds / 60).toFixed(1) + "%";
    drivers.append(linkRow("Latest minute", "waiting for the first full minute"));
  } else {
    bar.hidden = true;
    status.dataset.kind = latest.status !== "ok" ? "lost" : latest.drowsy ? "drowsy" : "alert";
    status.textContent = "Latest minute " + clock(latest.start) + "–" + clock(latest.end) + ": " +
      (latest.status !== "ok" ? "not enough usable frames" : latest.drowsy ? "drowsy" : "alert");
    const f = latest.features, inside = closures.filter(c => c.onset >= latest.start && c.onset < latest.end);
    drivers.append(linkRow("Closures in the minute", String(inside.length)));
    drivers.append(linkRow("Called like drowsy recordings" + (cm ? " by " + cm.name : ""), String(inside.filter(calledDrowsy).length)));
    drivers.append(linkRow("Long closures (" + ccat.long_closure_s + " s or more)", String(inside.filter(c => c.long).length)));
    drivers.append(linkRow("Longest closure", Number.isFinite(f.det_longest_s) ? f.det_longest_s.toFixed(1) + " s" : "—"));
    drivers.append(linkRow("PERCLOS", Number.isFinite(f["abs_share_0.20"]) ? (100 * f["abs_share_0.20"]).toFixed(1) + " %" : "—"));
    if (latest.status !== "ok") drivers.append(linkRow(m.name, "not scored: " + pct(f.valid_share) + " usable, " + pct(stateInfo.min_valid_share) + " needed"));
    else if (m.kind === "model") drivers.append(linkRow(m.name + " " + scoreName(m).toLowerCase(), latest.score.toFixed(3) + " · " + cutText(m)));
    else if (m.feature === "det_longest_s") drivers.append(linkRow("Rule value", latest.value.toFixed(1) + " s · drowsy at " + m.at_least.toFixed(1) + " s or more"));
    else drivers.append(linkRow("Rule value", (100 * latest.value).toFixed(1) + " % · drowsy at " + pct(m.at_least) + " or more"));
  }
  session.append(linkRow("Minute readings drowsy", drowsy + " of " + readings.length + (unscored ? " (" + unscored + " not enough usable frames)" : "")));
  session.append(linkRow("Closures called like drowsy recordings", called + " of " + judged.length));
  session.append(linkRow("Time analysed", (tracker && tracker.length ? now + .1 : 0).toFixed(1) + " s"));
}
// Called wherever the session state changes; never lets an error in this panel reach the closure code.
function safeLink() {
  try {renderLink();} catch (error) {console.warn("Closure to minute panel", error);}
}
// Alert sound (optional, off by default). Generated beeps with the Web Audio API: no file, no network, no speech.
// The AudioContext is made or resumed only inside a click (the switch, Play, Use my camera, Choose video), so
// autoplay rules are met. Closure beep: one high tone. Minute beep: two lower tones, falling.
// An error here must not reach closure tracking or the minute readout, so every call goes through safeSound().
let soundOn = false, audioCtx = null;
const voices = new Set();
function safeSound(fn) {
  try {fn();} catch (error) {console.warn("Alert sound", error);}
}
function audioContext() {
  if (!audioCtx) {
    const Context = window.AudioContext || window.webkitAudioContext;
    if (!Context) return null;
    audioCtx = new Context();
  }
  return audioCtx;
}
// Run fn(ctx) once the context is running; a context the browser still blocks is skipped, never queued.
function withAudio(fn) {
  const ctx = audioContext();
  if (!ctx) return;
  if (ctx.state === "running") fn(ctx);
  else ctx.resume().then(() => {if (ctx.state === "running") fn(ctx);}).catch(() => {});
}
function tone(ctx, freq, delay, length) {
  const osc = ctx.createOscillator(), gain = ctx.createGain(), t0 = ctx.currentTime + delay, fade = .02;
  osc.type = "sine"; osc.frequency.value = freq;
  gain.gain.setValueAtTime(0, t0);
  gain.gain.linearRampToValueAtTime(.2, t0 + fade);
  gain.gain.setValueAtTime(.2, t0 + length - fade);
  gain.gain.linearRampToValueAtTime(0, t0 + length);
  osc.connect(gain); gain.connect(ctx.destination);
  voices.add(osc);
  osc.onended = () => {voices.delete(osc); osc.disconnect(); gain.disconnect();};
  osc.start(t0); osc.stop(t0 + length + .02);
}
// Each alert is a beep, then one spoken phrase (built-in browser speech, local English voice only).
const beepTest = () => soundOn && (withAudio(ctx => tone(ctx, 660, 0, .15)), sayAlert("test", "Alert sound on.", 0));
const beepClosure = text => soundOn && (withAudio(ctx => tone(ctx, 880, 0, .22)), sayAlert("closure", text, 260));
const beepMinute = () => soundOn && (withAudio(ctx => {tone(ctx, 440, 0, .28); tone(ctx, 330, .34, .34);}),
  sayAlert("minute", "The last minute reads drowsy.", 720));
// Speech. Never queued: a new alert first cancels anything still pending or being spoken. A minute phrase has
// priority: a closure phrase is dropped (its beep still plays) while a minute phrase is pending or speaking.
let voice = null;
const speech = {kind:null, timer:null, speaking:false, utterance:null};
function pickVoice() {
  const synth = window.speechSynthesis;
  if (!synth) {voice = null; return;}
  const english = synth.getVoices().filter(v => /^en([-_]|$)/i.test(v.lang));
  voice = english.find(v => v.localService) || null;
}
function sayAlert(kind, text, delay) {
  const synth = window.speechSynthesis;
  if (!soundOn || !synth || !voice) return;
  if (kind === "closure" && speech.kind === "minute" && (speech.timer !== null || speech.speaking)) return;
  silenceSpeech();
  speech.kind = kind;
  const say = () => {
    speech.timer = null;
    const u = new SpeechSynthesisUtterance(text);
    u.voice = voice; u.lang = voice.lang; u.rate = 1; u.volume = .8;
    const done = () => {if (speech.utterance === u) {speech.speaking = false; speech.kind = null; speech.utterance = null;}};
    u.onend = done; u.onerror = done;
    speech.utterance = u; speech.speaking = true;
    synth.speak(u);
  };
  if (delay > 0) speech.timer = setTimeout(() => safeSound(say), delay);   // after the beep
  else say();   // inside the click that switched the sound on, so the browser lets speech start
}
function silenceSpeech() {
  if (speech.timer !== null) clearTimeout(speech.timer);
  speech.timer = null; speech.speaking = false; speech.kind = null; speech.utterance = null;
  if (window.speechSynthesis) safeSound(() => window.speechSynthesis.cancel());
}
// Stops everything still sounding (Stop, a new session, leaving the page, switching the sound off).
function silenceSound() {
  for (const osc of [...voices]) safeSound(() => osc.stop());
  voices.clear();
  silenceSpeech();
}
function wakeSound() {
  if (soundOn) safeSound(() => {const ctx = audioContext(); if (ctx && ctx.state === "suspended") ctx.resume().catch(() => {});});
}
// The latest minute reading of the selected method turned drowsy: it is drowsy and the reading before it
// (if any) was not (alert, or not enough usable frames). Not repeated while it stays drowsy.
function soundMinute() {
  const m = stateCatalog && stateCatalog.get(stateMethod), n = minutes.length;
  if (!m || !n) return;
  const r = minuteResult(m, minutes[n - 1]), before = n > 1 ? minuteResult(m, minutes[n - 2]) : null;
  if (r.status === "ok" && r.drowsy && !(before && before.status === "ok" && before.drowsy)) beepMinute();
}
const SOUND_LINE = "Beeps and says what was read on a long closure (0.83 s or more), and when the minute reading turns drowsy. The calls of the models make no sound.";
function showSound() {
  $("sound-label").textContent = "Alert sound: " + (soundOn ? "on" : "off");
  $("sound-help").textContent = soundOn && !voice ?
    "Beep only: this browser has no local English voice." : SOUND_LINE;
}
(function setupSound() {
  const box = $("sound");
  if (!(window.AudioContext || window.webkitAudioContext)) {
    box.disabled = true; $("sound-label").textContent = "Alert sound: not available in this browser"; return;
  }
  box.checked = false;
  safeSound(() => {
    pickVoice();
    if (window.speechSynthesis) window.speechSynthesis.addEventListener("voiceschanged", () => {pickVoice(); showSound();});
  });
  showSound();
  box.addEventListener("change", () => {
    soundOn = box.checked; showSound();
    if (soundOn) safeSound(() => {wakeSound(); beepTest();});   // one short test beep, inside the click
    else silenceSound();
  });
})();
async function loadStateModels() {
  try {
    const limit = new AbortController(), timer = setTimeout(() => limit.abort(), 10000);
    const response = await fetch("./state_models.json?v=" + BUILD, {cache:"no-cache", signal:limit.signal}).finally(() => clearTimeout(timer));
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    const methods = checkStateCatalog(data);
    const drawn = new StateMonitor();
    for (let i = 0; i < 600; i++) drawn.push(i / 10, ...exampleRatios(i / 10));
    stateCatalog = methods; stateInfo = data; drawnMinute = drawn;
    document.querySelectorAll('input[name="state-method"]').forEach(input => {input.disabled = !methods.has(input.value);});
    if (!methods.has(stateMethod)) {
      stateMethod = methods.keys().next().value;
      const input = document.querySelector('input[name="state-method"][value="' + stateMethod + '"]');
      if (input) input.checked = true;
    }
    if (Number.isInteger(data.trained_on?.participants)) $("state-note").textContent = "Research prototype, learned from " +
      data.trained_on.participants + " volunteers filmed at home on 10 frames/s video. Version E: the 10-s clips are joined into one minute. Not a safety device.";
  } catch (error) {
    stateCatalog = null; stateError = error.message;
    console.info("state_models.json unavailable", error.message);
  }
  renderState(); safeLink();
}
document.querySelectorAll('input[name="state-method"]').forEach(input => {
  input.addEventListener("change", () => {if (input.checked) {stateMethod = input.value; renderState(); safeLink();}});
});
document.querySelectorAll('input[name="source"]').forEach(input => {
  input.addEventListener("change", () => {if (input.checked) selectSource(input.value);});
});
startButton.addEventListener("click", () => {
  wakeSound();
  if (source === "file") $("video-file").click();
  else start();
});
stopButton.addEventListener("click", () => {silenceSound(); finish("Session stopped"); syncCameraShortcut();});
$("use-camera").addEventListener("click", () => {
  wakeSound();
  document.querySelector('input[name="source"][value="camera"]').checked = true;
  selectSource("camera"); start();
});
$("video-file").addEventListener("change", event => {
  const file = event.target.files[0];event.target.value = "";
  wakeSound();
  if (file) start(file);
});
document.querySelectorAll('input[name="method"]').forEach(input => {
  input.addEventListener("change", () => {if (input.checked) selectMethod(input.value);});
});
$("download").addEventListener("click", () => {
  if (!rows.length) return;
  const csv = "t,ear,mar,source\r\n" + rows.map(([t,ear,mar]) =>
    [t.toFixed(4), ear ?? "", mar ?? "", source === "example" ? "synthetic_example" : source].join(",")).join("\r\n") + "\r\n";
  csvDownload("blink-study-" + source + ".csv", csv);
});
// Closure log: one row per closure with the call of the selected method.
$("download-events").addEventListener("click", () => {
  if (!log.length) return;
  const label = source === "example" ? "synthetic_example" : source, m = method();
  const csv = "onset_s,duration_s,score,call,source,method\r\n" + log.map(c => {
    const r = judge(c, m);
    return [c.onset.toFixed(3), c.features.duration_s.toFixed(3), r ? r.score.toFixed(4) : "",
      c.censored ? "cut" : r ? (r.drowsy ? "drowsy-like" : "alert-like") : "", label, m ? m.name : ""].join(",");
  }).join("\r\n") + "\r\n";
  csvDownload("blink-study-events-" + source + ".csv", csv);
});
window.addEventListener("pagehide", () => {silenceSound(); finish();});
new ResizeObserver(() => {draw(); safeLink();}).observe(document.querySelector(".workspace"));
selectSource("example");
$("build").textContent = "Version " + BUILD + ".";
showMethod();
loadClosureCatalog().finally(() => {loadingDefault = false; if (!active) startButton.disabled = false; showMethod(); renderLog(); draw();});
loadStateModels();
