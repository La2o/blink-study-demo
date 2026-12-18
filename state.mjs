// Alert or drowsy over the last minute: the 42 eye features of Version E (e_common.window_features, clips joined),
// the two fixed rules and the seven exported models (state_models.json).
// Version E treats the minute as ONE piece of 600 frames: runs of low EAR and closures of the fixed detector are
// followed across the old 10-s clip edges, so a closure is not cut in two.
// The arithmetic follows NumPy step by step (pairwise sums, linear-interpolation percentiles, population SD),
// so the browser gives the same numbers as the Python code that trained the models.
import {scoreModel} from "./monitor.mjs?v=12";

export const FPS = 10, WINDOW_FRAMES = 600, UPDATE_FRAMES = 100, MIN_VALID = .7;
const SCHEMA = "blink-study-state-1";
const ABS_LEVELS = [.14, .16, .18, .20, .22, .24, .26], ABS_RUN_LEVELS = [.16, .20, .24];
const REL_LEVELS = [.6, .7, .8, .9], REL_RUN_LEVELS = [.7, .8];
const CLOSE = .20, REOPEN = .23;
const runNames = p => [p + "_per_min", p + "_mean_s", p + "_longest_s"];
export const EYE_FEATURES = [
  "ear_mean", "ear_sd", ...[5, 10, 25, 50, 75].map(q => "ear_p" + String(q).padStart(2, "0")),
  ...ABS_LEVELS.map(l => "abs_share_" + l.toFixed(2)),
  ...ABS_RUN_LEVELS.flatMap(l => [...runNames("abs_run_" + l.toFixed(2)), "abs_run_" + l.toFixed(2) + "_long_per_min"]),
  "rel_p05", "rel_p10", ...REL_LEVELS.map(l => "rel_share_" + l.toFixed(1)),
  ...REL_RUN_LEVELS.flatMap(l => runNames("rel_run_" + l.toFixed(1))),
  ...runNames("det"), "det_long_per_min"];

// NumPy's pairwise summation (add.reduce on a contiguous float64 array, starting from 0).
function pairwise(a, lo, n) {
  if (n < 8) {
    let r = 0;
    for (let i = lo; i < lo + n; i++) r += a[i];
    return r;
  }
  if (n <= 128) {
    const r = [a[lo], a[lo + 1], a[lo + 2], a[lo + 3], a[lo + 4], a[lo + 5], a[lo + 6], a[lo + 7]];
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[lo + i + j];
    let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[lo + i];
    return res;
  }
  let half = Math.floor(n / 2);
  half -= half % 8;
  return pairwise(a, lo, half) + pairwise(a, lo + half, n - half);
}
const sum = a => 0 + pairwise(a, 0, a.length);
const mean = a => sum(a) / a.length;
// np.percentile(x, q), default "linear" method, on an ascending array.
function percentile(sorted, q) {
  const n = sorted.length, at = (n - 1) * (q / 100);
  if (at >= n - 1) return sorted[n - 1];
  if (at < 0) return sorted[0];
  const lo = Math.floor(at), t = at - lo, a = sorted[lo], b = sorted[lo + 1], d = b - a;
  return t >= .5 ? b - d * (1 - t) : a + d * t;
}
// np.median: the middle value, or the mean of the two middle values.
function median(sorted) {
  const n = sorted.length, h = Math.floor(n / 2);
  return n % 2 ? sorted[h] : (sorted[h - 1] + sorted[h]) / 2;
}
const share = (values, level) => values.reduce((k, v) => k + (v <= level ? 1 : 0), 0) / values.length;
// Lengths (frames) of runs of frames where test(i) holds, inside one piece of frames.
function runs(n, test) {
  const out = [];
  let current = 0;
  for (let i = 0; i < n; i++) {
    if (test(i)) current++;
    else if (current) {out.push(current); current = 0;}
  }
  if (current) out.push(current);
  return out;
}
// The fixed detector in one piece: closes at EAR <= 0.20, reopens at >= 0.23; an invalid frame ends a closure.
function detectorClosures(ear, valid) {
  const out = [];
  let current = 0;
  for (let i = 0; i < ear.length; i++) {
    if (!valid[i]) {
      if (current) out.push(current);
      current = 0;
      continue;
    }
    if (current && ear[i] >= REOPEN) {out.push(current); current = 0;}
    else if (current || ear[i] <= CLOSE) current++;
  }
  if (current) out.push(current);
  return out;
}

// Features of one window. clips: a list of pieces [{ear:[...], valid:[...]}, ...] in time order, one entry per
// frame at 10 frames/s; the EAR of a frame that is not valid is never read (it may be null). Runs and closures
// stay inside one piece. Version E passes ONE piece of 600 frames (clips joined); with six pieces of 100 frames
// the result is the first submission's (clips apart). Same result as e_common.window_features for the eye
// features, plus frames, valid_frames and valid_share.
export function windowFeatures(clips) {
  const frames = clips.reduce((n, c) => n + c.ear.length, 0);
  const ear = [];
  for (const c of clips) for (let i = 0; i < c.ear.length; i++) if (c.valid[i]) ear.push(Number(c.ear[i]));
  const n = ear.length;
  const row = {frames, valid_frames:n, valid_share:frames ? n / frames : 0};
  if (!n) return row;
  const minutes = n / FPS / 60;
  const sorted = Float64Array.from(ear).sort();
  const middle = median(sorted);
  const m = mean(ear);
  row.ear_mean = m;
  row.ear_sd = Math.sqrt(sum(ear.map(v => (v - m) * (v - m))) / n);
  for (const q of [5, 10, 25, 50, 75]) row["ear_p" + String(q).padStart(2, "0")] = percentile(sorted, q);
  for (const level of ABS_LEVELS) row["abs_share_" + level.toFixed(2)] = share(ear, level);
  const rel = ear.map(v => v / middle), relSorted = Float64Array.from(rel).sort();
  row.rel_p05 = percentile(relSorted, 5);
  row.rel_p10 = percentile(relSorted, 10);
  for (const level of REL_LEVELS) row["rel_share_" + level.toFixed(1)] = share(rel, level);
  function runStats(prefix, frameLengths) {
    const seconds = frameLengths.map(k => k / FPS);
    row[prefix + "_per_min"] = seconds.length / minutes;
    row[prefix + "_mean_s"] = seconds.length ? mean(seconds) : 0;
    row[prefix + "_longest_s"] = seconds.length ? Math.max(...seconds) : 0;
    return seconds;
  }
  const perPiece = test => clips.flatMap(c => runs(c.ear.length, i => Boolean(c.valid[i]) && test(Number(c.ear[i]))));
  for (const level of ABS_RUN_LEVELS) {
    const prefix = "abs_run_" + level.toFixed(2);
    const seconds = runStats(prefix, perPiece(e => e <= level));
    row[prefix + "_long_per_min"] = seconds.filter(s => s >= .5).length / minutes;
  }
  for (const level of REL_RUN_LEVELS) runStats("rel_run_" + level.toFixed(1), perPiece(e => e / middle <= level));
  const closures = runStats("det", clips.flatMap(c => detectorClosures(c.ear.map(Number), c.valid)));
  row.det_long_per_min = closures.filter(s => s >= 1).length / minutes;
  return row;
}

// ------------------------------------------------------------------------------------------- methods
const vector = (x, n) => Array.isArray(x) && x.length === n && x.every(Number.isFinite);
function checkPayload(p) {
  const bad = () => {throw new Error("a model in state_models.json is not compatible");};
  if (!p || p.schema !== SCHEMA || !Number.isFinite(p.threshold) ||
      JSON.stringify(p.features) !== JSON.stringify(EYE_FEATURES)) bad();
  const n = p.features.length;
  if (p.family === "LR" || p.family === "RBF SVM") {
    if (!vector(p.mean, n) || !vector(p.scale, n) || p.scale.some(s => s <= 0) || !Number.isFinite(p.bias)) bad();
    if (p.family === "LR" && !vector(p.coef, n)) bad();
    if (p.family === "RBF SVM" && (!Array.isArray(p.sv) || !p.sv.length || p.sv.length > 10000 ||
      !p.sv.every(x => vector(x, n)) || !vector(p.dual, p.sv.length) || !(p.gamma > 0) || !Number.isFinite(p.gamma))) bad();
  } else if (p.family === "RF" || p.family === "HGB") {
    if (!Array.isArray(p.trees) || !p.trees.length || p.trees.length > 1000 ||
        (p.family === "HGB" && !Number.isFinite(p.bias))) bad();
    for (const tree of p.trees) {
      const k = tree?.left?.length;
      if (!k || k > 100000 || !["left", "right", "feature", "cut", "value"].every(key => vector(tree[key], k))) bad();
      for (let i = 0; i < k; i++) if (tree.left[i] !== -1 &&
        (![tree.left[i], tree.right[i]].every(child => Number.isInteger(child) && child > i && child < k) ||
         !Number.isInteger(tree.feature[i]) || tree.feature[i] < 0 || tree.feature[i] >= n)) bad();
    }
  } else if (p.family === "Linear SVM") {
    if (!vector(p.mean, n) || !vector(p.scale, n) || p.scale.some(s => s <= 0) || !vector(p.coef, n) || !Number.isFinite(p.bias)) bad();
  } else if (p.family === "KNN") {
    if (!vector(p.mean, n) || !vector(p.scale, n) || p.scale.some(s => s <= 0) || !Array.isArray(p.rows) || !p.rows.length ||
        p.rows.length > 20000 || !p.rows.every(r => vector(r, n)) || !Array.isArray(p.labels) || p.labels.length !== p.rows.length ||
        !p.labels.every(l => l === 0 || l === 1) || !Number.isInteger(p.k) || p.k < 1 || p.k > p.rows.length) bad();
  } else if (p.family === "Decision tree") {
    const tree = p.tree, k = tree?.left?.length;
    if (!k || k > 100000 || !["left", "right", "feature", "cut", "value"].every(key => vector(tree[key], k))) bad();
    for (let i = 0; i < k; i++) if (tree.left[i] !== -1 &&
      (![tree.left[i], tree.right[i]].every(child => Number.isInteger(child) && child > i && child < k) ||
       !Number.isInteger(tree.feature[i]) || tree.feature[i] < 0 || tree.feature[i] >= n)) bad();
  } else bad();
}
// Checks state_models.json and returns its methods by id.
export function checkStateCatalog(data) {
  if (!data || data.schema !== SCHEMA || !Array.isArray(data.methods) ||
      JSON.stringify(data.features) !== JSON.stringify(EYE_FEATURES)) throw new Error("not a compatible state_models.json");
  const methods = new Map();
  for (const m of data.methods) {
    if (!m || typeof m.id !== "string") throw new Error("a method in state_models.json has no id");
    if (m.kind === "rule") {
      if (!EYE_FEATURES.includes(m.feature) || !Number.isFinite(m.at_least)) throw new Error("rule " + m.id + " is not compatible");
    } else if (m.kind === "model") checkPayload(m.payload);
    else throw new Error("method " + m.id + " is not compatible");
    methods.set(m.id, m);
  }
  return methods;
}
// Decision of one method on one window's features: drowsy, and the score (model) or the rule's value.
export function decide(method, features) {
  if (method.kind === "rule") {
    const value = features[method.feature];
    return {drowsy:value >= method.at_least, value, score:null};
  }
  const p = method.payload, score = scoreState(p, features);
  // "strict" (KNN, decision tree, linear SVM): drowsy only ABOVE the threshold, as scikit-learn's predict decides.
  return {drowsy:p.strict ? score > p.threshold : score >= p.threshold, value:null, score};
}
// The score of one payload. The four first families are scored by monitor.mjs. Linear SVM: the decision value
// w.z + b (no probability). Decision tree: the drowsy share of the leaf (class weights are inside it); features
// are compared as 32-bit numbers, as scikit-learn does. KNN: the share of drowsy among the k nearest training
// minutes (Euclidean, equal weights; equal distances keep the training order).
function scoreState(p, features) {
  if (p.family !== "Linear SVM" && p.family !== "KNN" && p.family !== "Decision tree") return scoreModel(p, features);
  const x = p.features.map(f => features[f]);
  if (p.family === "Decision tree") {
    const t = p.tree;
    let i = 0;
    while (t.left[i] !== -1) i = Math.fround(x[t.feature[i]]) <= t.cut[i] ? t.left[i] : t.right[i];
    return t.value[i];
  }
  const z = x.map((v, i) => (v - p.mean[i]) / p.scale[i]);
  if (p.family === "Linear SVM") return p.coef.reduce((a, c, i) => a + c * z[i], p.bias);
  const near = p.rows.map((row, i) => [row.reduce((a, v, j) => a + (v - z[j]) ** 2, 0), i])
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, p.k);
  return near.reduce((a, [, i]) => a + p.labels[i], 0) / near.length;
}

// ------------------------------------------------------------------------------------------- live stream
// Collects the EAR stream on the demo's 10-per-second grid (the same slot rule as the frame sampler in app.mjs),
// and after one full minute (600 frames), then after every further 10 s (counted from the first frame), computes
// the features of the latest 600 frames as ONE piece (Version E, clips joined). A slot without a frame (a slow
// camera) counts as an invalid frame. Time running backwards, or a gap longer than a minute, starts the
// collection again. A frame is valid when its EAR is 0 to 0.80 and its MAR* 0.05 to 3.0 (no lower EAR limit).
export class StateMonitor {
  constructor() {this.reset();}
  reset() {
    this.origin = null; this.count = 0;   // frames (slots) collected since the origin
    this.ear = []; this.valid = [];    // the latest frames, at most 600 after an update
    this.window = null;                   // latest full minute: {features, start, end, enough}
  }
  // Returns true when a new minute result is available.
  push(t, ear, mar) {
    if (!Number.isFinite(t)) return false;
    const slot = Math.floor((t + .0005) * FPS);
    if (this.origin === null) this.origin = slot;
    const index = slot - this.origin;
    if (index < this.count - 1 || index - this.count >= WINDOW_FRAMES) {
      this.reset();
      return this.push(t, ear, mar);
    }
    if (index === this.count - 1) return false;   // a second frame in the same slot is ignored
    let fresh = false;
    while (this.count < index) fresh = this.add(NaN, false) || fresh;
    const ok = Number.isFinite(ear) && Number.isFinite(mar) && ear >= 0 && ear <= .8 && mar >= .05 && mar <= 3;
    return this.add(ok ? ear : NaN, ok) || fresh;
  }
  add(ear, ok) {
    this.count++;
    this.ear.push(ear); this.valid.push(ok);
    if (this.count < WINDOW_FRAMES || this.count % UPDATE_FRAMES) return false;
    this.ear = this.ear.slice(-WINDOW_FRAMES); this.valid = this.valid.slice(-WINDOW_FRAMES);
    const features = windowFeatures([{ear:this.ear, valid:this.valid}]);
    this.window = {features, enough:features.valid_share >= MIN_VALID,
      start:(this.origin + this.count - WINDOW_FRAMES) / FPS, end:(this.origin + this.count) / FPS};
    return true;
  }
  // Seconds collected towards the first minute (0 to 60).
  get collected() {return Math.min(this.count, WINDOW_FRAMES) / FPS;}
  // The latest minute judged by one method, or null before the first full minute.
  result(method) {
    const w = this.window;
    if (!w) return null;
    return w.enough ? {...w, status:"ok", ...decide(method, w.features)} : {...w, status:"insufficient"};
  }
}
