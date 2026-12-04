// The host lets browsers keep scripts for ten minutes. Each release changes this number here and in
// index.html, so a phone can never pair a new page with an old script.
import {EventMonitor} from "./monitor.mjs?v=7";
import {faceRatios, exampleRatios, EXAMPLE_SECONDS, OUTLINES, MOUTH_POINTS} from "./signals.mjs?v=7";
import {drawEye, drawTrace, drawClosures} from "./plots.mjs?v=7";
import {ForeheadPulse} from "./forehead.mjs?v=7";
import {StateMonitor, checkStateCatalog} from "./state.mjs?v=7";
const BUILD = "7";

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
  stateMonitor = new StateMonitor();
  resetHud(); clearSummary();
  $("progress-fill").style.width = "0"; $("progress").setAttribute("aria-valuenow", "0");
  $("timecode").textContent = timestamp(0);
  $("download").disabled = true;
  $("last-decision").hidden = true;
  idleMeasurements();
  renderState();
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
    if (stateMonitor.push(t, ear, mar)) announceState();
    renderState();
  } catch (error) {console.warn("Minute readout", error);}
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
  renderState();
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
// Last minute: alert or drowsy. The project's main task, one minute of eye signal (six 10-s clips at 10 frames/s)
// judged by a fixed rule or by one of four models. Methods and cross-validated figures come from state_models.json.
// It has its own method selector and never changes the closure detection above.
let stateCatalog = null, stateInfo = null, stateMethod = "r2", stateError = "";
let stateMonitor = new StateMonitor();
let drawnMinute = null;   // the drawing's first minute, shown as a preview before the example is played
function stateDescription(m) {
  const det = stateInfo.detector;
  if (m.kind === "rule" && m.feature === "det_longest_s")
    return "No ML. Drowsy if any eye closure in the minute lasts " + m.at_least.toFixed(1) + " s or more (closed at EAR ≤ " +
      det.closes_at_or_below.toFixed(2) + " until it is back to " + det.reopens_at_or_above.toFixed(2) + ").";
  if (m.kind === "rule")
    return "No ML. Drowsy if the eyes are closed (EAR ≤ " + det.closes_at_or_below.toFixed(2) + ") in " + pct(m.at_least) +
      " or more of the minute’s usable frames (PERCLOS).";
  return m.name + " on " + m.payload.features.length + " eye measures of the minute. Drowsy when its score is " +
    m.payload.threshold.toFixed(2) + " or more.";
}
function stateValue(m, r) {
  if (m.kind === "model") return "Score " + r.score.toFixed(3) + " · drowsy at " + m.payload.threshold.toFixed(2) + " or more";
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
    "Tested on unseen people: BA " + cv.ba.toFixed(2) + ", sensitivity " + pct(cv.sensitivity) + ", specificity " +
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
      data.trained_on.participants + " volunteers filmed at home on 10 frames/s video. Not a safety device.";
  } catch (error) {
    stateCatalog = null; stateError = error.message;
    console.info("state_models.json unavailable", error.message);
  }
  renderState();
}
document.querySelectorAll('input[name="state-method"]').forEach(input => {
  input.addEventListener("change", () => {if (input.checked) {stateMethod = input.value; renderState();}});
});
document.querySelectorAll('input[name="source"]').forEach(input => {
  input.addEventListener("change", () => {if (input.checked) selectSource(input.value);});
});
startButton.addEventListener("click", () => {
  if (source === "file") $("video-file").click();
  else start();
});
stopButton.addEventListener("click", () => {finish("Session stopped"); syncCameraShortcut();});
$("use-camera").addEventListener("click", () => {
  document.querySelector('input[name="source"][value="camera"]').checked = true;
  selectSource("camera"); start();
});
$("video-file").addEventListener("change", event => {
  const file = event.target.files[0];event.target.value = "";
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
window.addEventListener("pagehide", () => finish());
new ResizeObserver(draw).observe(document.querySelector(".workspace"));
selectSource("example");
$("build").textContent = "Version " + BUILD + ".";
showMethod();
loadMethods().finally(() => {loadingDefault = false; if (!active) startButton.disabled = false;});
loadStateModels();
