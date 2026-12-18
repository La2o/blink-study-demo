// Version C of the blink study: every eye closure is found, measured and classified on its own.
// Per-frame measures, the closure detector, the closure features and the model scoring, ported line by line
// from the study's Python (VersionC/measure_face.py, common.py and make_demo_models.py). No DOM here: the
// page (closure_app.mjs) and the local parity test use this same file.

// ---- 1. Per-frame measures (measure_face.py) --------------------------------------------------------------
const RIGHT_EYE = [33, 160, 158, 133, 153, 144];     // p1..p6, standard lid pairing
const LEFT_EYE = [362, 385, 387, 263, 373, 380];
const MOUTH_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375];
export const OUTLINES = [LEFT_EYE, RIGHT_EYE];
export const MOUTH_POINTS = [40, 291, 37, 270, 61, 267];
// Every measure of one frame; NaN where the tracker gave nothing.
export const MEASURES = ["ear", "mar", "blink", "look", "pitch", "yaw", "roll", "brow", "squint", "jaw",
  "ear_left", "ear_right", "face_px"];
// MediaPipe's tasks-vision returns the 4 x 4 face transformation matrix as packed data; the proto's layout is
// column-major (the Python API transposes it for this reason). Confirmed against Python by the tracker check.
export const MATRIX_LAYOUT = "column";

const distance = (a, b) => {const dx = a[0] - b[0], dy = a[1] - b[1]; return Math.sqrt(dx * dx + dy * dy);};
function eyeRatio(pts, idx) {
  const p = idx.map(i => pts[i]);
  return (distance(p[1], p[5]) + distance(p[2], p[4])) / (2 * distance(p[0], p[3]) + 1e-9);
}
function mouthRatio(pts) {
  const p = MOUTH_OUTER.map(i => pts[i]);
  return (distance(p[2], p[10]) + distance(p[4], p[8])) / (2 * distance(p[0], p[6]) + 1e-9);
}

// Pitch, yaw, roll in degrees from the rotation part of the face transformation matrix (x-y-z order).
export function angles(data, layout = MATRIX_LAYOUT) {
  const r = (i, j) => layout === "row" ? data[i * 4 + j] : data[j * 4 + i];
  const deg = 180 / Math.PI;
  return [Math.atan2(r(2, 1), r(2, 2)) * deg, Math.asin(Math.max(-1, Math.min(1, -r(2, 0)))) * deg,
    Math.atan2(r(1, 0), r(0, 0)) * deg];
}

// One FaceLandmarker result (IMAGE mode, blendshapes and matrices on) -> the study's per-frame measures.
// Landmarks are scaled to pixels without rounding (sub-pixel), as in measure_face.py.
export function measure(result, width, height, layout = MATRIX_LAYOUT) {
  const out = {face: false};
  for (const c of MEASURES) out[c] = NaN;
  const face = result && result.faceLandmarks && result.faceLandmarks[0];
  if (!face || !face.length || !(width > 0 && height > 0)) return out;
  const pts = face.map(p => [p.x * width, p.y * height]);
  out.face = true;
  out.ear_left = eyeRatio(pts, LEFT_EYE);
  out.ear_right = eyeRatio(pts, RIGHT_EYE);
  out.ear = (out.ear_left + out.ear_right) / 2;
  out.mar = mouthRatio(pts);
  out.face_px = distance(pts[33], pts[263]);
  const shapes = result.faceBlendshapes && result.faceBlendshapes[0];
  if (shapes && shapes.categories) {
    const sc = {};
    for (const c of shapes.categories) sc[c.categoryName] = c.score;
    out.blink = (sc.eyeBlinkLeft + sc.eyeBlinkRight) / 2;
    out.look = (sc.eyeLookDownLeft + sc.eyeLookDownRight) / 2;
    out.brow = sc.browInnerUp - (sc.browDownLeft + sc.browDownRight) / 2;
    out.squint = (sc.eyeSquintLeft + sc.eyeSquintRight) / 2;
    out.jaw = sc.jawOpen;
  }
  const matrix = result.facialTransformationMatrixes && result.facialTransformationMatrixes[0];
  if (matrix && matrix.data && matrix.data.length >= 16) [out.pitch, out.yaw, out.roll] = angles(matrix.data, layout);
  return out;
}

// Valid frame: face found, EAR in ear_range and MAR* in mar_range, both ends included (common.is_valid).
export function isValid(m, detector) {
  const [e0, e1] = detector.ear_range, [m0, m1] = detector.mar_range;
  return !!m.face && m.ear >= e0 && m.ear <= e1 && m.mar >= m0 && m.mar <= m1;
}

// ---- 2. Finding closures and describing each one (common.py) ---------------------------------------------

// Start and end index (inclusive) of each run of valid frames with no time gap.
export function stretches(t, valid, fps) {
  const starts = [], ends = [], n = t.length;
  const gap = i => i === 0 || t[i] - t[i - 1] > 1.5 / fps;
  let i = 0;
  while (i < n) {
    if (!valid[i]) {i++; continue;}
    let j = i;
    while (j + 1 < n && valid[j + 1] && !gap(j + 1)) j++;
    starts.push(i); ends.push(j);
    i = j + 1;
  }
  return [starts, ends];
}

// Closures inside one stretch [s, e]: start at rel <= close, end before the first rel >= reopen.
export function findEvents(rel, s, e, close, reopen) {
  const events = [];
  let i = s;
  while (i <= e) {
    if (rel[i] <= close) {
      let j = i;
      while (j + 1 <= e && rel[j + 1] < reopen) j++;
      events.push([i, j]);
      i = j + 1;
    } else i++;
  }
  return events;
}

const finite = x => x.filter(v => Number.isFinite(v));
// Median of the finite values, or NaN if there are fewer than `need`.
export function middle(x, need = 3) {
  const v = finite(x).sort((a, b) => a - b), n = v.length;
  if (n < need || n === 0) return NaN;
  return n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}
export function finiteMax(x) {
  const v = finite(x);
  return v.length ? v.reduce((a, b) => Math.max(a, b)) : NaN;
}
export function finiteMean(x) {
  const v = finite(x);
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN;
}
// np.nanmax / np.nanmean over frames i..j (NaN when every value is missing)
function nanMax(col, i, j) {return finiteMax(col.slice(i, j + 1));}
function nanMean(col, i, j) {return finiteMean(col.slice(i, j + 1));}

// Frames that can fall inside any window of a closure (frames i..j): an index range to scan, so a long session
// does not scan every frame. The windows themselves are tested frame by frame below, exactly as in Python.
function span(t, i, j, margin) {
  let lo = i, hi = j;
  while (lo > 0 && t[lo - 1] >= t[i] - margin) lo--;
  while (hi + 1 < t.length && t[hi + 1] <= t[j] + margin) hi++;
  return [lo, hi];
}

// Features added 6 Dec 2026 (PROTOCOL.md addendum). Each compares the closure with the second before it.
// Frames used: valid frames of the same recording (time windows, not the stretch).
export function beyondEar(seg, i, j, k, fps, prevEnd, d, lo, hi) {
  const t = seg.t, ok = seg.valid;
  const before = m => ok[m] && t[m] >= t[i] - d.before_s - 1e-9 && t[m] < t[i] - 1e-9;
  const after = m => ok[m] && t[m] > t[j] + 1e-9 && t[m] <= t[j] + d.before_s + 1e-9;
  const near = m => ok[m] && t[m] >= t[i] - d.before_s - 1e-9 && t[m] <= t[j] + d.before_s + 1e-9;
  const follow = m => ok[m] && t[m] >= t[i] - 1e-9 && t[m] <= t[j] + d.after_s + 1e-9;   // the closure and 0.5 s after
  const pick = (col, test) => {const out = []; for (let m = lo; m <= hi; m++) if (test(m)) out.push(col[m]); return out;};
  const row = {t_deep: t[k], pre_open: middle(pick(seg.rel, before)), post_open: middle(pick(seg.rel, after)),
    gap_before_s: prevEnd !== null ? t[i] - prevEnd : NaN,
    blink_before: middle(pick(seg.blink, before)) - seg.ref_blink,
    mar_peak: finiteMax(pick(seg.mar, near)) / seg.ref_mar};
  const base = {};
  for (const c of ["pitch", "yaw", "roll", "brow", "squint", "jaw", "face_px"]) base[c] = middle(pick(seg[c], before));
  for (const c of ["pitch", "yaw", "roll"]) row[c + "_change"] = finiteMax(pick(seg[c], follow).map(v => Math.abs(v - base[c])));
  row.nod = seg.pitch[k] - base.pitch;
  row.brow_change = nanMean(seg.brow, i, j) - base.brow;
  row.squint_change = nanMean(seg.squint, i, j) - base.squint;
  row.jaw_peak = finiteMax(pick(seg.jaw, near)) - base.jaw;
  row.squint_before = base.squint - seg.ref_squint;
  const el = seg.ear_left[k], er = seg.ear_right[k];
  row.asymmetry = Number.isFinite(el + er) && el + er > 0 ? Math.abs(el - er) / (el + er) : NaN;
  // setup-only control: absolute levels in the second before (camera and posture, not the closure)
  Object.assign(row, {pitch_level: base.pitch, yaw_level: base.yaw, roll_level: base.roll, face_size: base.face_px,
    brow_level: base.brow, squint_level: base.squint});
  return row;
}

// Features of one closure (frames i..j) whose valid stretch is s..e. `seg` holds one array per measure
// (t, valid, rel, ear, mar, blink, look and the face measures) and the reference values ref_blink, ref_mar,
// ref_squint. `d` is models_c.json's detector block.
export function describe(seg, i, j, s, e, fps, prevEnd, d) {
  const t = seg.t, rel = seg.rel, ear = seg.ear;
  let k = i;
  for (let m = i + 1; m <= j; m++) if (rel[m] < rel[k]) k = m;          // np.argmin: the first minimum
  let sumRel = 0, sumOpen = 0, deep = 0;
  for (let m = i; m <= j; m++) {sumRel += rel[m]; sumOpen += 1 - rel[m]; if (rel[m] < d.deep_level) deep++;}
  const n = j - i + 1;
  const row = {t_start: t[i], t_end: t[j] + 1 / fps, duration_s: n / fps, censored: i === s || j === e,
    rel_min: rel[k], rel_mean: sumRel / n, depth: 1 - rel[k], area: sumOpen / fps, deep_s: deep / fps, ear_min: ear[k]};
  // closing: back from the start to the last frame at or above the open level (within 0.5 s)
  let pre = null;
  for (let m = i - 1; m >= s; m--) {
    if (t[i] - t[m] > d.pre_search_s + 1e-9) break;
    if (rel[m] >= d.open_level) {pre = m; break;}
  }
  let post = null;
  for (let m = j + 1; m <= e; m++) {
    if (t[m] - t[j] > d.post_search_s + 1e-9) break;
    if (rel[m] >= d.open_level) {post = m; break;}
  }
  row.closing_s = pre !== null ? t[k] - t[pre] : NaN;
  row.reopening_s = post !== null ? t[post] - t[k] : NaN;
  row.closing_speed = pre !== null ? (rel[pre] - rel[k]) / row.closing_s : NaN;
  row.reopening_speed = post !== null ? (rel[post] - rel[k]) / row.reopening_s : NaN;
  const a = Math.max(i - 1, s), b = Math.min(j + 1, e);
  const steps = [];
  for (let m = a; m < b; m++) steps.push((rel[m + 1] - rel[m]) * fps);
  row.fastest_fall = steps.length ? Math.max(-Math.min(...steps), 0) : NaN;
  row.fastest_rise = steps.length ? Math.max(Math.max(...steps), 0) : NaN;
  row.blink_max = nanMax(seg.blink, i, j);
  row.blink_mean = nanMean(seg.blink, i, j);
  row.look_mean = nanMean(seg.look, i, j);
  row.mar_rise = nanMax(seg.mar, i, j) - seg.mar[Math.max(i - 1, s)];
  // the notebook's blink speed: EAR range over the closure (with the frames just around it) / duration
  let top = -Infinity;
  for (let m = a; m <= b; m++) top = Math.max(top, ear[m]);
  row.notebook_speed = (top - ear[k]) / row.duration_s;
  const margin = Math.max(d.before_s, d.after_s, d.track_margin_s, d.pre_search_s, d.post_search_s) + 1;
  const [lo, hi] = span(t, i, j, margin);
  let inside = 0, valid = 0;                    // every frame, valid or not, within the tracking margin
  for (let m = lo; m <= hi; m++) {
    if (t[m] >= t[i] - d.track_margin_s && t[m] <= t[j] + d.track_margin_s) {inside++; if (seg.valid[m]) valid++;}
  }
  row.invalid_share = 1 - valid / inside;
  Object.assign(row, beyondEar(seg, i, j, k, fps, prevEnd, d, lo, hi));
  return row;
}

// Every feature describe() gives, in its order. A model that asks for anything else cannot run here.
export const FEATURES = ["duration_s", "rel_min", "rel_mean", "depth", "area", "deep_s", "ear_min", "closing_s",
  "reopening_s", "closing_speed", "reopening_speed", "fastest_fall", "fastest_rise", "blink_max", "blink_mean",
  "look_mean", "mar_rise", "notebook_speed", "invalid_share", "t_deep", "pre_open", "post_open", "gap_before_s",
  "blink_before", "mar_peak", "pitch_change", "yaw_change", "roll_change", "nod", "brow_change", "squint_change",
  "jaw_peak", "squint_before", "asymmetry", "pitch_level", "yaw_level", "roll_level", "face_size", "brow_level",
  "squint_level"];

// ---- 3. Live detection: frames arrive one at a time ------------------------------------------------------

// Sorted list with a median, for the running references (the median of every valid value seen so far).
class RunningMedian {
  constructor() {this.v = [];}
  add(x) {
    if (!Number.isFinite(x)) return;
    let lo = 0, hi = this.v.length;
    while (lo < hi) {const mid = (lo + hi) >> 1; if (this.v[mid] <= x) lo = mid + 1; else hi = mid;}
    this.v.splice(lo, 0, x);
  }
  get value() {
    const v = this.v, n = v.length;
    return !n ? NaN : n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
  }
}
const REFERENCES = {ear: "reference", blink: "ref_blink", mar: "ref_mar", squint: "ref_squint"};

// Runs the R3 detector frame by frame and gives each closure the features of describe(), unchanged.
//   detector    models_c.json's detector block (fps, close, reopen, windows, warm_up_s)
//   references  fixed {reference, ref_blink, ref_mar, ref_squint} (test mode: no warm-up), or null for the
//               live way: running medians of the valid frames seen so far, the current frame included, and
//               no closure counted before warm_up_s seconds of valid frames (check_live_reference.py)
//   longS       a closure in progress at least this long raises a "long" event at once
// push(frame) takes {t, valid, ear, mar, blink, look, pitch, ...} and returns the events of that frame:
//   start, long, end (eyes reopened or tracking lost) and final (features ready, 1 s after the end).
export class ClosureTracker {
  constructor(detector, {references = null, longS = Infinity} = {}) {
    this.d = detector; this.fps = detector.fps; this.fixed = references; this.longS = longS;
    this.warmUp = references ? 0 : detector.warm_up_s;
    // a closure is final once no later frame can enter any of its windows
    this.horizon = Math.max(detector.before_s, detector.after_s, detector.track_margin_s, detector.post_search_s);
    this.seg = {t: [], valid: [], rel: [], reference: []};
    for (const c of MEASURES) this.seg[c] = [];
    this.medians = {ear: new RunningMedian(), blink: new RunningMedian(), mar: new RunningMedian(), squint: new RunningMedian()};
    this.validCount = 0;
    this.stretch = null;      // {s, e}: the valid stretch in progress (e set when it ends)
    this.open = null;         // closure in progress
    this.prevEnd = null;      // end time of the previous closure in this stretch
    this.pending = [];        // ended, waiting for their windows to fill
  }
  ref(name) {return this.fixed ? this.fixed[REFERENCES[name]] : this.medians[name].value;}
  get validSeconds() {return this.validCount / this.fps;}
  get warm() {return this.validSeconds >= this.warmUp;}
  get length() {return this.seg.t.length;}
  push(frame) {
    const S = this.seg, n = S.t.length, events = [], valid = !!frame.valid;
    S.t.push(frame.t); S.valid.push(valid);
    for (const c of MEASURES) S[c].push(Number.isFinite(frame[c]) ? frame[c] : NaN);
    if (valid) {
      this.validCount++;
      if (!this.fixed) for (const c in this.medians) this.medians[c].add(S[c][n]);
    }
    const reference = this.ref("ear");
    S.reference.push(reference);
    S.rel.push(valid ? S.ear[n] / reference : NaN);
    // a stretch ends at an invalid frame or a time gap of more than 1.5 frames
    const gap = n > 0 && frame.t - S.t[n - 1] > 1.5 / this.fps;
    if (this.stretch && (!valid || gap)) this.endStretch(n - 1, events);
    if (valid && !this.stretch) {this.stretch = {s: n, e: null}; this.prevEnd = null;}
    if (valid) this.detect(n, events);
    this.finalize(n, events, false);
    return events;
  }
  detect(n, events) {
    const rel = this.seg.rel, d = this.d;
    if (this.open) {
      if (rel[n] < d.reopen) {
        const c = this.open;
        c.j = n;
        if (!c.long && (c.j - c.i + 1) / this.fps >= this.longS) {c.long = true; if (c.counted) events.push({type: "long", closure: c});}
      } else this.close(n - 1, events);
    }
    if (!this.open && rel[n] <= d.close) {
      const c = {i: n, j: n, onset: this.seg.t[n], stretch: this.stretch, prevEnd: this.prevEnd,
        counted: this.validSeconds >= this.warmUp, long: false, ended: false, final: false};
      this.open = c;
      if (!c.long && 1 / this.fps >= this.longS) c.long = true;
      if (c.counted) {
        events.push({type: "start", closure: c});
        if (c.long) events.push({type: "long", closure: c});
      }
    }
  }
  close(j, events) {
    const c = this.open;
    this.open = null;
    c.j = j; c.ended = true; c.end = this.seg.t[j] + 1 / this.fps; c.duration = (j - c.i + 1) / this.fps;
    this.prevEnd = this.seg.t[j] + 1 / this.fps;
    this.pending.push(c);
    if (c.counted) events.push({type: "end", closure: c});
  }
  endStretch(e, events) {
    if (this.open) this.close(e, events);
    this.stretch.e = e;
    this.stretch = null;
  }
  finalize(n, events, all) {
    const t = this.seg.t;
    for (const c of [...this.pending]) {
      if (!all && !(t[n] > t[c.j] + this.horizon + 1e-6)) continue;
      // a stretch still running reaches at least frame n, past every window of this closure
      const e = c.stretch.e !== null ? c.stretch.e : n;
      const seg = Object.assign({}, this.seg, {ref_blink: this.ref("blink"), ref_mar: this.ref("mar"), ref_squint: this.ref("squint")});
      c.features = describe(seg, c.i, c.j, c.stretch.s, e, this.fps, c.prevEnd, this.d);
      c.censored = c.features.censored;
      c.final = true;
      this.pending.splice(this.pending.indexOf(c), 1);
      if (c.counted) events.push({type: "final", closure: c});
    }
  }
  // End of the session: the closure in progress ends here (cut), and every pending closure is described.
  flush() {
    const events = [], n = this.seg.t.length - 1;
    if (n < 0) return events;
    if (this.stretch) this.endStretch(n, events);
    this.finalize(n, events, true);
    return events;
  }
}

// ---- 4. Scoring (make_demo_models.py, browser_score) ----------------------------------------------------

const FAMILIES = new Set(["LR", "DT", "HGB", "RF", "SVM", "KNN", "LSVM"]);
const SCALED = new Set(["LR", "SVM", "KNN", "LSVM"]);          // standardised before the model, as in the pipeline
const isTree = t => t && Array.isArray(t.left) && [t.right, t.feature, t.cut, t.value].every(a => Array.isArray(a) && a.length === t.left.length);

// Throws if a payload cannot be scored here (wrong shape, or a feature this page does not compute).
export function checkPayload(p) {
  if (!p || !FAMILIES.has(p.family)) throw new Error("unknown model family");
  if (!Array.isArray(p.features) || !Array.isArray(p.keep) || !Array.isArray(p.fill) || !Array.isArray(p.indicator) ||
      p.keep.length !== p.fill.length || !Number.isFinite(p.threshold)) throw new Error("incomplete payload");
  const missing = p.features.filter(f => !FEATURES.includes(f));
  if (missing.length) throw new Error("needs features this page does not compute: " + missing.join(", "));
  const width = p.keep.length + p.indicator.length;
  const scaled = () => Array.isArray(p.mean) && Array.isArray(p.scale) && p.mean.length === width && p.scale.length === width;
  const ok = {
    LR: () => scaled() && Array.isArray(p.coef) && p.coef.length === width && Number.isFinite(p.bias),
    LSVM: () => scaled() && Array.isArray(p.coef) && p.coef.length === width && Number.isFinite(p.bias),
    DT: () => isTree(p.tree),
    RF: () => Array.isArray(p.trees) && p.trees.length > 0 && p.trees.every(isTree),
    HGB: () => Array.isArray(p.trees) && Number.isFinite(p.bias) && p.trees.every(t => isTree(t) && Array.isArray(t.leaf)),
    SVM: () => scaled() && Array.isArray(p.sv) && Array.isArray(p.dual) && p.sv.length === p.dual.length &&
      p.sv.every(r => r.length === width) && Number.isFinite(p.gamma) && Number.isFinite(p.bias),
    KNN: () => scaled() && Array.isArray(p.points) && Array.isArray(p.y) && p.points.length === p.y.length &&
      Number.isInteger(p.k) && p.k >= 1 && p.k <= p.points.length && p.points.every(r => r.length === width)
  }[p.family];
  if (!ok()) throw new Error(p.family + " payload has the wrong shape");
  return p;
}

// The closure's features in the payload's order; NaN for a missing value.
export function featureVector(p, features) {
  return p.features.map(name => typeof features[name] === "number" ? features[name] : NaN);
}

// Tree cuts: sklearn compares float32 inputs with float64 cuts, hence Math.fround on the input only.
function leaf(t, z) {
  let i = 0;
  while (t.left[i] !== -1) i = Math.fround(z[t.feature[i]]) <= t.cut[i] ? t.left[i] : t.right[i];
  return t.value[i];
}
const sigmoid = s => 1 / (1 + Math.exp(-s));

// Score of one closure (x = featureVector): a probability, or the SVM's decision value.
export function scorePayload(p, x) {
  // fill missing values with the training medians, then add a 0/1 column per "was missing" indicator
  let z = p.keep.map((i, n) => Number.isNaN(x[i]) ? p.fill[n] : x[i]);
  for (const i of p.indicator) z.push(Number.isNaN(x[i]) ? 1 : 0);
  if (SCALED.has(p.family)) z = z.map((v, n) => (v - p.mean[n]) / p.scale[n]);
  if (p.family === "LR") {
    let s = 0;
    for (let n = 0; n < z.length; n++) s += p.coef[n] * z[n];
    return sigmoid(p.bias + s);
  }
  if (p.family === "LSVM") {   // linear SVM: the decision value w.z + b (no probability)
    let s = 0;
    for (let n = 0; n < z.length; n++) s += p.coef[n] * z[n];
    return s + p.bias;
  }
  if (p.family === "DT") return leaf(p.tree, z);
  if (p.family === "RF") {
    let total = 0;
    for (const t of p.trees) total += leaf(t, z);
    return total / p.trees.length;
  }
  if (p.family === "SVM") {
    let s = 0;
    for (let r = 0; r < p.sv.length; r++) {
      const v = p.sv[r];
      let d2 = 0;
      for (let q = 0; q < z.length; q++) {const dq = v[q] - z[q]; d2 += dq * dq;}
      s += p.dual[r] * Math.exp(-p.gamma * d2);
    }
    return s + p.bias;
  }
  if (p.family === "KNN" && p.weights === "uniform") {
    // equal votes: the share of drowsy labels among the k nearest by squared distance; a tie keeps the lower index
    const best = [];
    for (let r = 0; r < p.points.length; r++) {
      const v = p.points[r];
      let d2 = 0;
      for (let q = 0; q < z.length; q++) {const dq = v[q] - z[q]; d2 += dq * dq;}
      if (best.length === p.k && !(d2 < best[p.k - 1][0])) continue;
      let at = best.length;
      while (at > 0 && best[at - 1][0] > d2) at--;
      best.splice(at, 0, [d2, r]);
      if (best.length > p.k) best.pop();
    }
    return best.reduce((a, [, r]) => a + (p.y[r] === 1 ? 1 : 0), 0) / best.length;
  }
  if (p.family === "KNN") {
    // the k nearest training closures; a tie keeps the lower index (np.argsort, kind="stable")
    const best = [];
    for (let r = 0; r < p.points.length; r++) {
      const v = p.points[r];
      let d2 = 0;
      for (let q = 0; q < z.length; q++) {const dq = v[q] - z[q]; d2 += dq * dq;}
      const dist = Math.sqrt(d2);
      if (best.length === p.k && !(dist < best[p.k - 1][0])) continue;
      let at = best.length;
      while (at > 0 && best[at - 1][0] > dist) at--;
      best.splice(at, 0, [dist, r]);
      if (best.length > p.k) best.pop();
    }
    const zero = best.some(([dist]) => dist === 0);
    let yes = 0, all = 0;
    for (const [dist, r] of best) {
      const w = zero ? (dist === 0 ? 1 : 0) : 1 / dist;
      all += w;
      if (p.y[r] === 1) yes += w;
    }
    return yes / all;
  }
  // HGB: the fitted trees compare float64 values (no float32 step, as in browser_score)
  let raw = p.bias;
  for (const t of p.trees) {
    let i = 0;
    while (!t.leaf[i]) i = z[t.feature[i]] <= t.cut[i] ? t.left[i] : t.right[i];
    raw += t.value[i];
  }
  return sigmoid(raw);
}

// Drowsy closure when the score reaches the threshold chosen in the study (score >= threshold); a payload with
// "strict": true (the seven models of the demo's top panel) is drowsy only above it, as scikit-learn's predict decides.
export function decide(p, features) {
  const score = scorePayload(p, featureVector(p, features));
  return {score, drowsy: p.strict ? score > p.threshold : score >= p.threshold};
}

// The two rules without a model (common.py): long closure, and the notebook's slow-blink rule.
export const RULES = {
  length: (features, catalog) => ({score: features.duration_s, drowsy: features.duration_s >= catalog.long_closure_s}),
  slow: (features, catalog) => ({score: features.notebook_speed, drowsy: features.notebook_speed < catalog.slow_speed})
};
