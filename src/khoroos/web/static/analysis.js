/* Khoroos web UI: the arithmetic the page does on a result, apart from drawing it.
 *
 * Pure functions, no DOM: the page loads this before app.js, and the test suite runs it
 * under Node against the Python package (tests/test_web_analysis.py), so the viewer's time
 * accounting and heat map cannot drift from `khoroos.statistics`.
 */

/** Spot sizes are grouped in steps of this ratio, so each group is blurred once. */
const HEAT_SIGMA_STEP = 1.1;

/**
 * Effective intervals of the clips, as `effective_intervals` in khoroos.statistics.metrics
 * computes them: per track, adjacent windows split their overlap halfway between centres.
 * Returns `{ p, start, end, seconds }` for each clip with time left.
 */
function effectiveIntervals(predictions) {
  const byTrack = new Map();
  for (const p of predictions) {
    if (p.end_s > p.start_s) {
      if (!byTrack.has(p.track_id)) byTrack.set(p.track_id, []);
      byTrack.get(p.track_id).push(p);
    }
  }
  const effective = [];
  for (const clips of byTrack.values()) {
    const centre = (p) => (p.start_s + p.end_s) / 2;
    clips.sort((a, b) => centre(a) - centre(b) || a.start_s - b.start_s);
    clips.forEach((p, i) => {
      let start = p.start_s;
      let end = p.end_s;
      if (i > 0) start = Math.max(start, (centre(clips[i - 1]) + centre(p)) / 2);
      if (i + 1 < clips.length) end = Math.min(end, (centre(p) + centre(clips[i + 1])) / 2);
      if (end > start) effective.push({ p, start, end, seconds: end - start });
    });
  }
  return effective;
}

/** Add `raw` blurred by a Gaussian of `sigma` bins to `bins`: along the rows, then down. */
function blurInto(bins, raw, columns, rows, sigma) {
  const radius = Math.ceil(3 * sigma);
  const kernel = Array.from({ length: 2 * radius + 1 }, (_, k) => Math.exp(-((k - radius) ** 2) / (2 * sigma * sigma)));
  const across = new Float64Array(columns * rows);
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) {
      const value = raw[r * columns + c];
      if (!value) continue;
      for (let k = -radius; k <= radius; k += 1) {
        const cc = c + k;
        if (cc >= 0 && cc < columns) across[r * columns + cc] += value * kernel[k + radius];
      }
    }
  }
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < columns; c += 1) {
      const value = across[r * columns + c];
      if (!value) continue;
      for (let k = -radius; k <= radius; k += 1) {
        const rr = r + k;
        if (rr >= 0 && rr < rows) bins[rr * columns + c] += value * kernel[k + radius];
      }
    }
  }
}

/**
 * Bird-time over a `width` × `height` frame from effective intervals, as
 * `khoroos.statistics.heatmap.activity_density` computes it.
 *
 * Each clip is a spot centred on its box, spread over `spread` of the box's size, so a bird
 * near the camera covers more of the frame than one at the back. A spot's peak is its
 * seconds whatever its size, so a bin reads as time a bird spent there. `behaviour` keeps
 * one behaviour's confident clips; empty keeps all bird-time. Returns the bins (row-major,
 * `bin` source pixels each), their shape and peak, and the spots, for hover lookups.
 */
function activityDensity(effective, width, height, { behaviour = '', spread = 0.3, bin = 8 } = {}) {
  const columns = Math.ceil(width / bin);
  const rows = Math.ceil(height / bin);
  const points = [];
  const groups = new Map();
  for (const { p, seconds } of effective) {
    if (behaviour && (p.uncertain || p.label !== behaviour)) continue;
    const x = (p.box[0] + p.box[2]) / 2;
    const y = (p.box[1] + p.box[3]) / 2;
    const size = Math.sqrt(Math.max(1, (p.box[2] - p.box[0]) * (p.box[3] - p.box[1])));
    points.push({ x, y, seconds, size });
    // Python's round(): halves go to the even neighbour.
    const exact = Math.log(Math.max(1, (spread * size) / bin)) / Math.log(HEAT_SIGMA_STEP);
    const step = roundHalfEven(exact);
    if (!groups.has(step)) groups.set(step, new Float64Array(columns * rows));
    const c = Math.min(columns - 1, Math.max(0, Math.floor(x / bin)));
    const r = Math.min(rows - 1, Math.max(0, Math.floor(y / bin)));
    groups.get(step)[r * columns + c] += seconds;
  }
  const bins = new Float64Array(columns * rows);
  for (const [step, raw] of groups) blurInto(bins, raw, columns, rows, HEAT_SIGMA_STEP ** step);
  let peak = 0;
  for (const value of bins) peak = Math.max(peak, value);
  return { bins, columns, rows, peak, points };
}

/**
 * Tracked bird-time as spots for `activityDensity`, as `presence_spots` in
 * khoroos.statistics.heatmap makes them: each observation of a track (`[t, x1, y1, x2, y2]`
 * rows) holds the time until the next, at most `step` seconds, the detector's spacing.
 */
function presenceSpots(tracks, step) {
  const spots = [];
  for (const track of tracks) {
    const rows = track.boxes || [];
    rows.forEach((row, i) => {
      const gap = i + 1 < rows.length ? rows[i + 1][0] - row[0] : step;
      spots.push({
        p: { box: row.slice(1, 5), label: '', uncertain: false },
        seconds: Math.max(0, Math.min(gap, step)),
      });
    });
  }
  return spots;
}

/**
 * Each track's effective intervals in time order, for `behaviourAt`. Uncertain clips are
 * kept: they hold their own stretch of time, during which no behaviour is shown.
 */
function behaviourIndex(predictions) {
  const index = new Map();
  for (const entry of effectiveIntervals(predictions)) {
    const id = entry.p.track_id;
    if (!index.has(id)) index.set(id, []);
    index.get(id).push(entry);
  }
  for (const list of index.values()) list.sort((a, b) => a.start - b.start);
  return index;
}

/**
 * The clip a track's behaviour comes from at time `t`, uncertain or not, or null. The same
 * rule as the time budget and the annotated video: the clip whose effective interval holds
 * `t`, so every moment is counted, drawn and shown under one clip.
 */
function behaviourAt(index, trackId, t) {
  const list = index.get(trackId);
  if (!list) return null;
  let low = 0;
  let high = list.length - 1;
  let found = null;
  while (low <= high) {
    const mid = (low + high) >> 1;
    if (list[mid].start <= t) { found = list[mid]; low = mid + 1; } else { high = mid - 1; }
  }
  return found && t < found.end ? found.p : null;
}

function roundHalfEven(value) {
  const floor = Math.floor(value);
  const fraction = value - floor;
  if (fraction !== 0.5) return Math.round(value);
  return floor % 2 === 0 ? floor : floor + 1;
}

if (typeof module !== 'undefined') {
  module.exports = {
    HEAT_SIGMA_STEP,
    effectiveIntervals,
    blurInto,
    activityDensity,
    presenceSpots,
    behaviourIndex,
    behaviourAt,
  };
}
