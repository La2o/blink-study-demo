// The host lets browsers keep scripts for ten minutes. Each release changes this number here and in
// index.html, so a phone can never pair a new page with an old script.
import {EventMonitor} from "./monitor.mjs?v=12";
import {faceRatios, exampleRatios, EXAMPLE_SECONDS, OUTLINES, MOUTH_POINTS} from "./signals.mjs?v=12";
import {drawEye, drawTrace, drawClosures} from "./plots.mjs?v=12";
import {ForeheadPulse} from "./forehead.mjs?v=12";
import {StateMonitor, checkStateCatalog, decide, FPS, UPDATE_FRAMES} from "./state.mjs?v=12";
const BUILD = "12";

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
// Detection methods. Order and labels are fixed; the numbers and models come from models.json.
// Each entry: id, label in the selector, short name for the log and CSV.
const METHODS = [["rule", "No model: rule only", "Rule only"], ["lr", "Logistic regression"],
  ["rf", "Random forest"], ["svm", "SVM (RBF)"], ["hgb", "Gradient boosting"]];
const FALLBACK_TICKS = 3;   // checkpoint of the rule when models.json could not be loaded
let source = "example", method = "rule";
let catalog = {ticks:FALLBACK_TICKS, rule:null, models:new Map(), version:0};
let loadingDefault = true;
let monitor = new EventMonitor(null, {rule:FALLBACK_TICKS, label:"Rule only"});
let active = false, generation = 0, animation = null, stream = null, detector = null, objectUrl = null;
let rows = [], now = 0, lastEar = .325, showPreview = true;
let scoredThisEvent = false;
let fileName = "";
let video = $("video"), visionPromise = null;
const previewRows = Array.from({length:81}, (_, i) => [i / 10, ...exampleRatios(i / 10)]);
const startButton = $("start"), stopButton = $("stop"), stage = $("stage");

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

// Per-closure bookkeeping, derived only from successive monitor.step() states.
// A closure starts on the first frame whose phase is "closure" and ends on the first
// frame where the phase is anything else (eyes reopened, tracking lost, or the session
// ended). Duration convention, used everywhere (banner, plots, log, CSV):
// duration = last "closure" frame's elapsed + FRAME_STEP, i.e. the onset frame counts as one
// full 0.1 s frame, so duration equals the time from onset to the first non-closed frame.
const FRAME_STEP = 0.1;
// A closure still in progress this long after its onset raises a warning that does not depend on
// the classifier, so a missing, wrong or out-of-range model can never suppress it.
const LONG_CLOSURE = 0.85;
class SessionLog {
  constructor() {this.reset();}
  reset() {this.done = []; this.current = null; this.lost = 0; this.t = 0;}
  update(t, state) {
    const events = [];
    this.t = t;
    if (state.phase === "tracking lost") this.lost += FRAME_STEP;
    if (state.phase === "closure") {
      if (!this.current) {
        // The monitor keeps one method for the whole closure, so the first frame names it.
        this.current = {onset:t, elapsed:0, score:null, flagged:false, long:false, checkpoint:null,
          decided:false, kind:state.kind, method:state.method, horizon:state.horizon};
        events.push("start");
      }
      const c = this.current;
      c.elapsed = Number.isFinite(state.elapsed) ? state.elapsed : 0;
      if (state.decided && !c.decided) {
        c.decided = true;
        c.score = Number.isFinite(state.score) ? state.score : null;
        c.checkpoint = c.onset + (Number.isFinite(state.horizon) ? state.horizon : c.elapsed);
        events.push("checkpoint");
      }
      if (state.decision === "flagged" && !c.flagged) {c.flagged = true; events.push("flagged");}
      if (!c.long && c.elapsed >= LONG_CLOSURE - 1e-8) {c.long = true; events.push("long");}
    } else if (this.current) {
      this.close(false); events.push("end");
    }
    return events;
  }
  close(cut) {
    const c = this.current; this.current = null;
    if (!c) return null;
    c.duration = c.elapsed + FRAME_STEP; c.end = c.onset + c.duration; c.cut = cut;
    const byMethod = c.flagged ? (c.kind === "rule" ? "Flagged · still closed at " + c.horizon.toFixed(1) + " s" : "Flagged") :
      c.decided ? "Below threshold" : cut ? "Session ended" : c.kind === "timing" ? "No method" : "Reopened early";
    c.decision = c.long ? (c.flagged ? "Flagged · long closure" : "Long closure") : byMethod;
    this.done.push(c);
    return c;
  }
  // Completed closures plus the one in progress (with its provisional end), for plotting.
  list() {
    const c = this.current;
    return c ? [...this.done, {...c, duration:c.elapsed + FRAME_STEP, end:c.onset + c.elapsed + FRAME_STEP}] : this.done;
  }
  count() {return this.done.length + (this.current ? 1 : 0);}
}
let log = new SessionLog();
// The example preview is replayed through the selected method, so switching shows its effect at once.
let previewCache = {key:"", closures:[]};
function previewClosures() {
  const key = method + ":" + catalog.version;
  if (previewCache.key !== key) {
    const spec = methodSpec(method), m = new EventMonitor(spec.model, spec.opts), l = new SessionLog();
    for (const [t, ear, mar] of previewRows) l.update(t, m.step(t, ear, mar));
    previewCache = {key, closures:l.list()};
  }
  return previewCache.closures;
}
// What the monitor needs for a method: a model payload, or the rule's checkpoint.
function methodSpec(key) {
  const entry = catalog.models.get(key), row = METHODS.find(m => m[0] === key);
  const label = row[2] || row[1];
  return entry ? {model:entry.payload, opts:{label}} : {model:null, opts:{rule:catalog.ticks, label:METHODS[0][2]}};
}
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
function updateHud(state, ear) {
  const phase = String(state.phase).toLowerCase(), current = log.current;
  const last = log.done[log.done.length - 1];
  $("hud-ear").textContent = "EAR " + (ear === null ? "—" : ear.toFixed(3));
  $("hud-count").textContent = "Closures " + log.count();
  $("hud-last").textContent = "Last " + (last ? last.duration.toFixed(2) + " s" : "—");
  let kind = "open", text = "EYES OPEN";
  if (phase === "closure" && current) {
    if (current.long) {kind = "flagged"; text = "LONG CLOSURE " + (current.elapsed + FRAME_STEP).toFixed(2) + " s";}
    else if (current.flagged) {kind = "flagged"; text = "FLAGGED CLOSURE";}
    else {kind = "closure"; text = "CLOSURE " + (current.elapsed + FRAME_STEP).toFixed(2) + " s";}
  } else if (phase === "tracking lost") {kind = "lost"; text = "TRACKING LOST";}
  else if (phase === "waiting") {kind = "lost"; text = "WAITING";}
  const banner = $("hud-banner");
  banner.hidden = false; banner.dataset.kind = kind; banner.textContent = text;
  stage.classList.toggle("flagged", kind === "flagged");
}
function resetHud() {
  $("hud-ear").textContent = "EAR —"; $("hud-count").textContent = "Closures 0"; $("hud-last").textContent = "Last —";
  $("hud-banner").hidden = true; stage.classList.remove("flagged");
}
function updateSummary() {
  const list = log.list(), t = log.t;
  const flagged = list.filter(c => c.flagged).length;
  const longest = list.reduce((m, c) => Math.max(m, c.duration), 0);
  $("sum-time").textContent = t.toFixed(1) + " s";
  $("sum-count").textContent = String(list.length);
  $("sum-flagged").textContent = String(flagged);
  $("sum-long").textContent = String(list.filter(c => c.long).length);
  $("sum-closed").textContent = t > 0 ? (100 * Math.min(1, list.reduce((sum, c) => sum + c.duration, 0) / t)).toFixed(1) + " %" : "—";
  $("sum-longest").textContent = list.length ? longest.toFixed(2) + " s" : "—";
  // A rate from a few seconds of data is meaningless, so wait for 5 s.
  $("sum-rate").textContent = t >= 5 ? (list.length / (t / 60)).toFixed(1) : "—";
  $("sum-lost").textContent = log.lost.toFixed(1) + " s";
}
function clearSummary() {
  for (const id of ["sum-time","sum-count","sum-flagged","sum-long","sum-closed","sum-longest","sum-rate","sum-lost"]) $(id).textContent = "—";
  renderLog();
}
function renderLog() {
  const body = $("log-body");
  body.replaceChildren();
  if (!log.done.length) {
    const row = body.insertRow(), cell = row.insertCell();
    cell.colSpan = 5; cell.className = "empty"; cell.textContent = "No closures yet.";
  }
  for (const c of [...log.done].reverse()) {
    const row = body.insertRow();
    row.insertCell().textContent = timestamp(c.onset);
    row.insertCell().textContent = c.duration.toFixed(2) + " s";
    row.insertCell().textContent = c.method;
    row.insertCell().textContent = c.score === null ? "—" : c.score.toFixed(3);
    const decision = row.insertCell();
    decision.textContent = c.decision; if (c.flagged || c.long) decision.className = "flag";
  }
  $("download-events").disabled = !log.done.length;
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

function timestamp(t) {
  const cs = Math.max(0, Math.round(t * 100));
  return String(Math.floor(cs / 6000)).padStart(2, "0") + ":" +
    String(Math.floor(cs / 100) % 60).padStart(2, "0") + "." + String(cs % 100).padStart(2, "0");
}
function notice(message = "") {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}
function draw() {
  if (source === "example") drawEye($("illustration"), lastEar);
  const samples = showPreview ? previewRows : rows.slice(-130), until = showPreview ? 8 : now;
  drawTrace($("trace"), samples, until, {axis:false});
  drawClosures($("states"), samples, showPreview ? previewClosures() : log.list(), until);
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
    "Play the example to follow a short blink and a longer closure, then a drawn minute for the Last minute panel." :
    "The readout updates when a face is visible.";
  for (const id of ["ear", "mar", "score", "elapsed"]) $(id).textContent = "—";
  $("checkpoint-fill").style.width = "0";
  $("pulse-bpm").textContent = "—";
  $("pulse-status").textContent = "Experimental forehead estimate from a 30-second window. The eye classifier uses facial geometry.";
  showMethod();
}
function clearTrace() {
  const spec = methodSpec(method);
  monitor = new EventMonitor(spec.model, spec.opts);
  rows = []; now = 0; lastEar = .325; showPreview = false;
  scoredThisEvent = false;
  log = new SessionLog();
  stateMonitor = new StateMonitor(); minutes = [];
  silenceSound();
  resetHud(); clearSummary();
  $("progress-fill").style.width = "0"; $("progress").setAttribute("aria-valuenow", "0");
  $("timecode").textContent = timestamp(0);
  $("download").disabled = true;
  $("last-decision").hidden = true;
  idleMeasurements();
  renderState(); safeLink();
}
function readout(state, ear, mar) {
  const phase = String(state.phase).toLowerCase();
  const flagged = state.decision === "flagged", rule = state.kind === "rule";
  const long = phase === "closure" && Number.isFinite(state.elapsed) && state.elapsed >= LONG_CLOSURE - 1e-8;
  const labels = {open:"Eyes open", closure:"Closure in progress", "tracking lost":"Tracking lost", waiting:"Waiting"};
  $("phase").textContent = long ? "Long closure" : flagged && phase === "closure" ? "Flagged closure" : (labels[phase] || state.phase);
  $("phase").className = "phase" + (flagged || long ? " flagged" : phase === "open" ? " tracking" : "");
  let detail = "Tracking eye aperture between closures.";
  if (phase === "closure") {
    detail = rule ? "Waiting for the " + state.horizon.toFixed(1) + " s checkpoint." :
      state.kind === "model" ? "Waiting for the model’s observation checkpoint." : "Timing this closure.";
    if (state.decided) detail = rule ? "The eyes are still closed at the checkpoint, so the rule flags this closure." :
      flagged ? "The score reached the model’s validation-selected threshold." : "The score is below the model’s selected threshold.";
    if (long) detail = "Eyes closed for at least " + LONG_CLOSURE.toFixed(2) + " s. This warning does not depend on the model.";
  } else if (phase === "tracking lost" || ear === null) {
    detail = "A valid eye and mouth measurement is required to continue.";
  } else if (phase === "waiting") {
    detail = "Collecting valid frames for the next event.";
  }
  $("phase-detail").textContent = detail;
  const elapsed = Number.isFinite(state.elapsed) ? state.elapsed : 0;
  $("elapsed").textContent = elapsed.toFixed(2) + " s";
  $("checkpoint-fill").style.width = Math.min(100, elapsed / .8 * 100) + "%";
  $("ear").textContent = ear === null ? "—" : ear.toFixed(3);
  $("mar").textContent = mar === null ? "—" : mar.toFixed(3);
  $("score").textContent = Number.isFinite(state.score) ? state.score.toFixed(3) : "—";
  // Name the method; if it was changed during this closure, say which one decides it.
  const chosen = methodSpec(method).opts.label;
  $("method-readout").textContent = "Method: " + (phase === "closure" && state.method && state.method !== chosen ?
    state.method + " for this closure, " + chosen + " from the next" : chosen);
  if (phase !== "closure" || !state.decided) scoredThisEvent = false;
  if (!scoredThisEvent && phase === "closure" && state.decided) {
    scoredThisEvent = true;
    const when = Number.isFinite(state.horizon) ? state.horizon : elapsed;
    $("last-decision").hidden = false;
    $("last-decision").textContent = "Latest decision at " + timestamp(now) + " · " + state.method + " · " + (rule ?
      "flagged · still closed at " + when.toFixed(2) + " s." :
      (flagged ? "flagged" : "below threshold") + " · score " + state.score.toFixed(3) + " at " + when.toFixed(2) + " s.");
  }
}
function observe(t, ear, mar) {
  const state = monitor.step(t, ear, mar);
  rows.push([t, ear, mar]); now = t;
  const events = log.update(t, state);
  // One beep per closure, when it first becomes flagged or long (the events that make its timeline mark red).
  safeSound(() => {
    const c = log.current;
    if (c && (events.includes("flagged") || events.includes("long")) && !c.beeped) {
      c.beeped = true; beepClosure(events.includes("long") ? "Long eye closure." : "Eye closure flagged.");
    }
  });
  if (ear !== null) lastEar = ear;
  $("timecode").textContent = timestamp(t);
  $("download").disabled = false;
  readout(state, ear, mar);
  updateHud(state, ear); updateSummary(); updateProgress();
  if (events.includes("end")) renderLog();
  if (events.includes("flagged")) announce("Flagged closure at " + timestamp(log.current.onset) + ".");
  if (events.includes("long")) announce("Long closure at " + timestamp(log.current.onset) + ".");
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
  if (detector) detector.close();
  detector = null;
}
function finish(message = "") {
  const wasActive = active;
  generation++; active = false;
  releaseScreen(); syncCameraShortcut();
  if (log.current) {
    log.close(true); renderLog();
    updateHud({phase:"open"}, null); updateSummary();
  }
  if (wasActive && rows.length) {
    const flagged = log.done.filter(c => c.flagged).length, long = log.done.filter(c => c.long).length;
    announce("Session finished. " + log.done.length + " closures" + ", " + flagged + " flagged, " + long + " long.");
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
    "Eye aspect ratio and closure state over the last eight seconds";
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
function exampleLoop(id) {
  const start = performance.now();
  let i = 0;
  function tick(clock) {
    if (id !== generation) return;
    const t = Math.min(EXAMPLE_SECONDS, (clock - start) / 1000);
    while (i / 10 <= t) {
      observe(i / 10, ...exampleRatios(i / 10)); i++;
    }
    if (t >= EXAMPLE_SECONDS) finish("Example complete");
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
        try {
          const face = detector.detectForVideo(element, mediaTime * 1000).faceLandmarks[0];
          const w = element.videoWidth, h = element.videoHeight;
          const [ear,mar] = faceRatios(face,w,h);
          pulseFace = ear === null ? null : face;
          faceTime = t;
          drawOverlay(ear === null ? null : face, w, h);
          observe(t,ear,mar);
        } catch (error) {
          finish("Tracking stopped");notice("Face tracking failed. " + error.message);return;
        }
        nextTime = (Math.floor((t + .0005) * 10) + 1) / 10;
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
  clearTrace(); notice(); draw(); active = true; renderState();
  holdScreen(); syncCameraShortcut();
  $("trace-sub").textContent = "Eye aspect ratio and closure state over the last eight seconds";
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
    const tracker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions:{modelAssetPath:MODEL,delegate:"CPU"},
      runningMode:"VIDEO",numFaces:1,outputFaceBlendshapes:false,outputFacialTransformationMatrixes:false
    });
    if (id !== generation) {tracker.close();return;}
    detector = tracker;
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
const pct = x => (100 * x).toFixed(0) + " %";
// Name the selected method and describe it, with every figure taken from models.json.
function showMethod() {
  const label = methodSpec(method).opts.label, entry = catalog.models.get(method);
  const rates = entry ? entry.cv : catalog.rule;
  let line = rates && Number.isFinite(rates.sensitivity) && Number.isFinite(rates.specificity) ?
    "Cross-validation: sensitivity " + pct(rates.sensitivity) + ", specificity " + pct(rates.specificity) + "." :
    "Cross-validation figures are unavailable.";
  if (entry && entry.deep_closure_check === false) line += " May stay silent on very deep closures.";
  $("method-line").textContent = line;
  $("method-readout").textContent = "Method: " + label;
  $("model-name").textContent = label;
  $("model-description").textContent = entry ?
    entry.payload.family + " · " + (entry.payload.horizon_ticks / 10).toFixed(1) + " s checkpoint · threshold " +
      entry.payload.threshold.toFixed(3) + ". Scores apply to ongoing closures." :
    "Flags a closure that is still in progress at the " + (catalog.ticks / 10).toFixed(1) +
      " s checkpoint. No model is scored.";
}
// A change applies from the next closure: the monitor finishes the closure in progress with the
// method it started with, and neither the summary nor the event log is touched.
function selectMethod(key) {
  method = key;
  const spec = methodSpec(key);
  monitor.retarget(spec.model, spec.opts);
  showMethod(); draw();
}
async function loadMethods() {
  const status = $("model-status");
  try {
    // AbortSignal.timeout is missing before iOS 16, so the ten-second limit uses a plain controller.
    const limit = new AbortController(), timer = setTimeout(() => limit.abort(), 10000);
    const response = await fetch("./models.json?v=" + BUILD, {cache:"no-cache", signal:limit.signal}).finally(() => clearTimeout(timer));
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    if (!data || data.schema !== "blink-study-models-1" || !Number.isInteger(data.checkpoint_ticks) ||
        data.checkpoint_ticks < 1 || data.checkpoint_ticks > 8 || !Array.isArray(data.models)) {
      throw new Error("not a compatible models file");
    }
    const models = new Map(), skipped = [];
    for (const m of data.models) {
      if (!m || m.id === "rule" || !METHODS.some(row => row[0] === m.id)) continue;
      try {
        new EventMonitor(m.payload);   // validates the payload
        if (m.payload.horizon_ticks !== data.checkpoint_ticks) throw new Error("checkpoint differs");
        models.set(m.id, m);
      } catch {skipped.push(m.id);}
    }
    catalog = {ticks:data.checkpoint_ticks, rule:data.rule || null, models, version:catalog.version + 1};
    document.querySelectorAll('input[name="method"]').forEach(input => {
      input.disabled = input.value !== "rule" && !models.has(input.value);
    });
    if (skipped.length) {
      status.hidden = false;
      status.textContent = "Some methods could not be loaded and are unavailable: " + skipped.join(", ") + ".";
    }
    const spec = methodSpec(method);
    monitor.retarget(spec.model, spec.opts);
    showMethod(); draw();
  } catch (error) {
    console.info("models.json unavailable", error.message);
    const message = "Detection methods could not be loaded (" + error.message + "). Only the rule-only method is available.";
    status.hidden = false; status.textContent = message;
    notice(message);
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
// From one closure to the minute. Joins the closure log (instant decisions) with the minute readings
// (decide() on each full minute's features) for the method chosen in the Last minute panel.
// Nothing is computed in a new way: counts and decisions come from SessionLog and StateMonitor, and the
// minute values are the existing window features. An error here must not stop closure tracking.
let minutes = [];   // every full-minute window of this session, in time order (same objects as stateMonitor.window)
const minuteResults = new WeakMap();   // window -> {method id: result}, so a long session scores each minute once
function minuteResult(m, w) {
  let byMethod = minuteResults.get(w);
  if (!byMethod) minuteResults.set(w, byMethod = {});
  if (!byMethod[m.id]) byMethod[m.id] = w.enough ? {...w, status:"ok", ...decide(m, w.features)} : {...w, status:"insufficient"};
  return byMethod[m.id];
}
const isFlagged = c => c.flagged || c.long;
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
  const m = stateCatalog && stateCatalog.get(stateMethod);
  const status = $("link-status"), bar = $("link-progress"), drivers = $("link-drivers"), session = $("link-session");
  const closures = log.done, readings = m ? minutes.map(w => minuteResult(m, w)) : [];
  const latest = readings[readings.length - 1];
  const span = Math.max(60, Math.ceil(Math.max(log.t, latest ? latest.end : 0) / 10) * 10);
  drawLink($("link-canvas"), span, closures, readings);
  $("link-canvas").setAttribute("aria-label", "Timeline of " + closures.length + " closures and " + readings.length + " minute readings over " + span + " seconds");
  $("link-caption").textContent = "Closure marks sit at their onset; tall red marks are flagged or long. Each minute segment is one reading: it ends when the reading was made and spans the 10 s since the previous one, while the reading itself judges the minute before." +
    (m ? " Method: " + m.name + "." : "");
  drivers.replaceChildren(); session.replaceChildren();
  if (!m) {
    bar.hidden = true; status.dataset.kind = "none";
    status.textContent = stateError ? "Unavailable" : "Loading…";
    return;
  }
  const flaggedAll = closures.filter(isFlagged).length, drowsy = readings.filter(r => r.status === "ok" && r.drowsy).length;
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
    drivers.append(linkRow("Of these flagged or long", String(inside.filter(isFlagged).length)));
    drivers.append(linkRow("Longest closure", Number.isFinite(f.det_longest_s) ? f.det_longest_s.toFixed(1) + " s" : "—"));
    drivers.append(linkRow("PERCLOS", Number.isFinite(f["abs_share_0.20"]) ? (100 * f["abs_share_0.20"]).toFixed(1) + " %" : "—"));
    if (latest.status !== "ok") drivers.append(linkRow(m.name, "not scored: " + pct(f.valid_share) + " usable, " + pct(stateInfo.min_valid_share) + " needed"));
    else if (m.kind === "model") drivers.append(linkRow(m.name + " " + scoreName(m).toLowerCase(), latest.score.toFixed(3) + " · " + cutText(m)));
    else if (m.feature === "det_longest_s") drivers.append(linkRow("Rule value", latest.value.toFixed(1) + " s · drowsy at " + m.at_least.toFixed(1) + " s or more"));
    else drivers.append(linkRow("Rule value", (100 * latest.value).toFixed(1) + " % · drowsy at " + pct(m.at_least) + " or more"));
  }
  session.append(linkRow("Minute readings drowsy", drowsy + " of " + readings.length + (unscored ? " (" + unscored + " not enough usable frames)" : "")));
  session.append(linkRow("Closures flagged or long", flaggedAll + " of " + closures.length));
  session.append(linkRow("Time analysed", log.t.toFixed(1) + " s"));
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
const SOUND_LINE = "Beeps and says what was read on a flagged or long closure, and when the minute reading turns drowsy.";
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
// Closure log. Duration = last closed-frame elapsed + 0.1 s (see SessionLog).
$("download-events").addEventListener("click", () => {
  if (!log.done.length) return;
  const label = source === "example" ? "synthetic_example" : source;
  const csv = "onset_s,duration_s,checkpoint_s,score,decision,source,method\r\n" + log.done.map(c =>
    [c.onset.toFixed(3), c.duration.toFixed(3), c.checkpoint === null ? "" : c.checkpoint.toFixed(3),
     c.score === null ? "" : c.score.toFixed(4), c.decision, label, c.method].join(",")).join("\r\n") + "\r\n";
  csvDownload("blink-study-events-" + source + ".csv", csv);
});
window.addEventListener("pagehide", () => {silenceSound(); finish();});
new ResizeObserver(() => {draw(); safeLink();}).observe(document.querySelector(".workspace"));
selectSource("example");
$("build").textContent = "Version " + BUILD + ".";
showMethod();
loadMethods().finally(() => {loadingDefault = false; if (!active) startButton.disabled = false;});
loadStateModels();
