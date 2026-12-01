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
 * computes them: per track, each moment a clip covers goes to the covering clip whose centre
 * is nearest, so clips of one length split their overlap halfway between centres. Returns
 * `{ p, start, end, seconds }` spans in time order per track; a clip with a shorter one
 * inside it gets a span on either side.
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
  for (const clips of byTrack.values()) effective.push(...trackSpans(clips));
  return effective;
}

function trackSpans(clips) {
  const centre = (p) => (p.start_s + p.end_s) / 2;
  const ordered = [...clips].sort((a, b) => centre(a) - centre(b) || a.start_s - b.start_s);
  const centres = ordered.map(centre);
  const points = [...new Set(ordered.flatMap((p) => [p.start_s, p.end_s]))].sort((a, b) => a - b);
  const byStart = ordered.map((_, i) => i).sort((i, j) => ordered[i].start_s - ordered[j].start_s);
  let following = 0;
  let active = [];
  const spans = []; // [index, start, end]
  for (let k = 0; k + 1 < points.length; k += 1) {
    const a = points[k];
    const b = points[k + 1];
    // The clips covering [a, b) are the same throughout it.
    while (following < byStart.length && ordered[byStart[following]].start_s <= a) {
      active.push(byStart[following]);
      following += 1;
    }
    active = active.filter((i) => ordered[i].end_s >= b);
    const covering = [...active].sort((i, j) => i - j);
    if (!covering.length) continue;
    // Which centre is nearest changes only halfway between two of them.
    const cutSet = new Set();
    for (const i of covering) {
      for (const j of covering) {
        const half = 0.5 * (centres[i] + centres[j]);
        if (i < j && a < half && half < b) cutSet.add(half);
      }
    }
    const cuts = [...cutSet].sort((x, y) => x - y);
    const lows = [a, ...cuts];
    const highs = [...cuts, b];
    lows.forEach((lo, n) => {
      const hi = highs[n];
      const middle = 0.5 * (lo + hi);
      // The nearest centre; on a tie the earlier clip, by centre then start.
      let owner = covering[0];
      for (const i of covering) {
        if (Math.abs(centres[i] - middle) < Math.abs(centres[owner] - middle)) owner = i;
      }
      const last = spans[spans.length - 1];
      if (last && last[0] === owner && last[2] === lo) last[2] = hi;
      else spans.push([owner, lo, hi]);
    });
  }
  return spans.map(([i, start, end]) => ({ p: ordered[i], start, end, seconds: end - start }));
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
 * rows) holds the time until the next, at most `step` seconds, the detector's spacing, and
 * none past `end`, the end of the analysed part (when given).
 */
function presenceSpots(tracks, step, end = null) {
  const spots = [];
  for (const track of tracks) {
    const rows = track.boxes || [];
    rows.forEach((row, i) => {
      const gap = i + 1 < rows.length ? rows[i + 1][0] - row[0] : step;
      let seconds = Math.min(gap, step);
      if (end !== null) seconds = Math.min(seconds, end - row[0]);
      spots.push({
        p: { box: row.slice(1, 5), label: '', uncertain: false },
        seconds: Math.max(0, seconds),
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

/** States a job does not leave. */
const JOB_ENDS = new Set(['completed', 'failed', 'cancelled']);

/** Wait before the `attempt`th check after the progress stream drops: 0.5 s doubling to 10 s. */
function reconnectDelay(attempt) {
  return Math.min(10000, 500 * 2 ** attempt);
}

/**
 * Follow a job until it ends: over its progress stream, and through any drop or stall in it.
 *
 * The stream can drop while the job runs (a proxy timeout, a laptop waking, a server
 * restart). Then the job's status is fetched after `reconnectDelay`; a job still running gets
 * a new stream, a job that ended is reported, and a failed fetch is tried again, waiting
 * longer each time. Nothing is assumed from a drop alone.
 *
 * The stream can also stall without dropping: some proxies, such as Cloudflare's quick
 * tunnels, hold a stream's messages back until it ends. The server sends the job's status at
 * least every few seconds, so a stream silent for `firstWait` after opening, or `quietWait`
 * after its last message, is taken as held back: it is closed, and the status is fetched
 * every `pollEvery` until the job ends instead.
 *
 * `deps`, so the browser's pieces can be replaced in tests:
 * - `openStream(onStatus, onDrop)` opens the stream and returns `{ close() }`;
 * - `fetchStatus()` resolves to the job's status, or to null once the job no longer exists;
 * - `schedule(fn, ms)` runs `fn` later, and `now()` gives the time in milliseconds;
 * - `onStatus(status)` gets every status, `onEnd(status)` the last one (null: job gone);
 * - `firstWait`, `quietWait` and `pollEvery` (ms) override the defaults: 4 s, 12 s and 1 s.
 *
 * Returns `{ stop() }`, which ends following without reporting an end.
 */
function followJob(deps) {
  const firstWait = deps.firstWait ?? 4000;
  const quietWait = deps.quietWait ?? 12000;
  const pollEvery = deps.pollEvery ?? 1000;
  let attempt = 0;
  let stream = null;
  let over = false;
  let polling = false;
  let heard = 0; // messages on the current stream
  let lastHeard = 0;
  const close = () => {
    if (stream) stream.close();
    stream = null;
  };
  const finish = (status) => {
    over = true;
    close();
    deps.onEnd(status);
  };
  const report = (status) => {
    deps.onStatus(status);
    if (JOB_ENDS.has(status.state)) finish(status);
  };
  // Fetch the status every `pollEvery` until the job ends; back off while unreachable.
  const poll = (delay) => {
    deps.schedule(() => {
      if (over) return;
      deps.fetchStatus().then(
        (status) => {
          if (over) return;
          if (status === null) { finish(null); return; }
          attempt = 0;
          report(status);
          if (!over) poll(pollEvery);
        },
        () => {
          if (over) return;
          poll(reconnectDelay(attempt));
          attempt += 1;
        },
      );
    }, delay);
  };
  const watch = (current) => {
    const limit = heard ? quietWait : firstWait;
    deps.schedule(() => {
      if (over || polling || stream !== current) return;
      const quiet = deps.now() - lastHeard;
      if (quiet < (heard ? quietWait : firstWait)) { watch(current); return; }
      // Held back somewhere on the way: stop waiting for it.
      close();
      polling = true;
      poll(0);
    }, Math.max(0, lastHeard + limit - deps.now()));
  };
  const connect = () => {
    heard = 0;
    lastHeard = deps.now();
    const current = deps.openStream(
      (status) => {
        if (over || polling || stream !== current) return;
        heard += 1;
        lastHeard = deps.now();
        attempt = 0;
        report(status);
      },
      () => {
        if (over || polling || stream !== current) return;
        close();
        check();
      },
    );
    stream = current;
    watch(current);
  };
  const check = () => {
    const delay = reconnectDelay(attempt);
    attempt += 1;
    deps.schedule(() => {
      if (over || polling) return;
      deps.fetchStatus().then(
        (status) => {
          if (over || polling) return;
          if (status === null) { finish(null); return; }
          report(status);
          if (!over) connect();
        },
        () => { if (!over && !polling) check(); },
      );
    }, delay);
  };
  connect();
  return {
    stop() {
      over = true;
      close();
    },
  };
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
    reconnectDelay,
    followJob,
  };
}
