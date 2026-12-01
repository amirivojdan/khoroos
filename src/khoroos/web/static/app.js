/* Khoroos web UI.
 *
 * Colour policy, applied throughout: the 15 behaviour classes exceed the safe
 * categorical ceiling, so identity colour is carried by the six *behaviour groups*
 * (maintenance, locomotion, inactive, ingestive, foraging, other) and the class name is
 * carried by labels, tooltips and tables. "Uncertain" is a neutral grey — it marks
 * absent information, so it is never given a series colour.
 */
'use strict';

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

const state = {
  config: null,
  selection: null,        // { kind: 'upload', file, name, sizeMb }
  roi: null,              // { x1, y1, x2, y2 } as 0-1 fractions, or null for the whole frame
  preset: 'balanced',
  jobId: null,
  result: null,
  follow: null, // the running job being followed; see followJob
  focusTrack: null,       // track id the user clicked, or null for the whole flock
  setupStage: 'file',     // current step within the opening-screen setup flow
  overlay: null,          // { tracks: Map, predictions: Map } — see buildOverlayIndex
  overlayFrame: null,     // pending requestAnimationFrame handle
  heat: null,             // the heat map's clips and densities — see setupHeatLayer
};

//: The steps of a run, in order: the pipeline's progress stage, its title, and which of
//: the chosen models (if any) does the work.
const RUN_STEPS = [
  ['probe', 'Read the video', null],
  ['detect', 'Detect birds', 'detector'],
  ['track', 'Track each bird', 'tracker'],
  ['clips', 'Cut a clip around each bird', null],
  ['classify', 'Recognize behaviors', 'action'],
  ['metrics', 'Compute statistics', null],
  ['save', 'Save the results', null],
];
//: Progress stages reported outside the pipeline proper, and the step each belongs to.
const STAGE_STEP = {
  queued: 'probe', loading: 'probe', download: 'probe', export: 'save', overlay: 'save',
};

let GROUP_SLOT = Object.create(null);
let GROUP_LABEL = Object.create(null);

function configureGroups(groups) {
  const names = [...Object.keys(groups), 'ungrouped'];
  GROUP_SLOT = Object.fromEntries(names.map((name, i) => [name, (i % 6) + 1]));
  GROUP_LABEL = Object.fromEntries(names.map((name) => [name, prettyLabel(name)]));
}

// Tracking is identity, not behaviour: a bird's route keeps one colour while its action
// box changes colour as classifications change.
const TRACK_COLOURS = [
  '#00c2e8', '#ffd166', '#ef476f', '#06d6a0', '#a78bfa',
  '#f97316', '#84cc16', '#f472b6', '#38bdf8', '#facc15',
];

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function groupOf(label) {
  if (label === 'uncertain') return null;
  const groups = state.result?.metrics?.behaviour_groups ?? state.config?.behaviour_groups ?? {};
  for (const [group, value] of Object.entries(groups)) {
    const members = Array.isArray(value) ? value : value.members;
    if (members.includes(label)) return group;
  }
  return 'ungrouped';
}

function colourFor(label) {
  const group = groupOf(label);
  if (!group) return cssVar('--series-none');
  return cssVar(`--series-${GROUP_SLOT[group]}`);
}

function trackColour(trackId) {
  return TRACK_COLOURS[Math.abs(Number(trackId) || 0) % TRACK_COLOURS.length];
}

/**
 * Ink that stays legible on a filled swatch.
 *
 * The six group colours span a wide lightness range — white reads on the blues but
 * disappears on the amber — so the label picks its ink from the fill's luminance.
 */
function contrastText(colour) {
  const hex = colour.replace('#', '');
  const full = hex.length === 3 ? hex.split('').map((c) => c + c).join('') : hex;
  if (full.length !== 6) return '#ffffff';
  const channel = (offset) => {
    const value = parseInt(full.slice(offset, offset + 2), 16) / 255;
    return value <= 0.03928 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  };
  const luminance = 0.2126 * channel(0) + 0.7152 * channel(2) + 0.0722 * channel(4);
  return luminance > 0.4 ? '#101010' : '#ffffff';
}

function prettyLabel(label) {
  return label.replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase());
}

function fmtPct(x) { return `${(x * 100).toFixed(1)}%`; }
function fmtTime(s) {
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${String(sec).padStart(2, '0')}`;
}
function fmtDuration(s) {
  if (s < 60) return `${s.toFixed(0)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  return `${Math.floor(s / 3600)}h ${Math.round((s % 3600) / 60)}m`;
}

// ---------------------------------------------------------------------------
// API
// ---------------------------------------------------------------------------

async function api(path, options = {}) {
  const response = await fetch(`/api${path}`, options);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch { /* not json */ }
    throw new Error(detail);
  }
  return response.json();
}

// ---------------------------------------------------------------------------
// Screens
// ---------------------------------------------------------------------------

function showScreen(name) {
  document.body.dataset.screen = name;
  for (const screen of ['select', 'running', 'results']) {
    $(`#screen-${screen}`).hidden = screen !== name;
  }
  $('#new-analysis').hidden = name === 'select';
  window.scrollTo({ top: 0, behavior: 'instant' });
}

// ---------------------------------------------------------------------------
// Select screen — presets
// ---------------------------------------------------------------------------

const PRESET_COPY = {
  fast: ['Fast', 'Every 4th frame, 2-second steps. Best for a first look at long footage.'],
  balanced: ['Balanced', 'Every 2nd frame, 1-second steps. The recommended default.'],
  thorough: ['Thorough', 'Every frame, half-second steps. Slowest, most temporal detail.'],
};

function renderBehaviorOptions() {
  const container = $('#opt-action-classes');
  const classes = state.config.classes || [];
  container.replaceChildren();
  $('#action-classes-actions').hidden = !classes.length;
  $('#action-classes-hint').textContent = classes.length
    ? 'Choose the behaviors to include. Select at least one.'
    : 'The model’s behavior list is unavailable. All model behaviors will be included; reload after the model is installed to choose a subset.';
  for (const name of classes) {
    const option = document.createElement('label');
    option.className = 'behavior-option';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.value = name;
    input.checked = true;
    const label = document.createElement('span');
    label.textContent = prettyLabel(name);
    option.append(input, label);
    container.appendChild(option);
  }
}

/** The published detectors, when the server lets the page choose among them. */
function renderDetectorOptions() {
  const models = state.config.detector_models || [];
  const select = $('#opt-detector');
  const choice = Boolean(state.config.detector_choice && models.length);
  select.hidden = !choice;
  $('#detector-fixed').hidden = choice;
  if (!choice) $('#detector-hint').textContent = '';
  select.replaceChildren();
  for (const model of models) {
    const option = new Option(detectorName(model), model.id);
    option.title = model.description;
    select.add(option);
  }
  select.value = state.config.default_detector || models[0]?.id || '';
  describeDetector();
}

function describeDetector() {
  const model = selectedDetector();
  if (!model) return;
  const size = model.description.split(',')[1]?.split(';')[0]?.trim() || '';
  const isDefault = model.id === state.config?.default_detector;
  $('#detector-hint').textContent = `${isDefault ? 'Default. ' : ''}${size}. `
    + `AP ${model.ap.toFixed(3)} on the ChickenDet `
    + `test house; default confidence ${model.default_confidence.toFixed(2)}.`;
  $('#opt-det-conf').placeholder = `default ${model.default_confidence.toFixed(2)}`;
}

function selectedActionModel() {
  const id = $('#opt-action-model').value;
  return (state.config?.action_models || []).find((model) => model.id === id) || null;
}

/** The published behaviour models, when the server lets the page choose among them. */
function renderActionOptions() {
  const models = state.config.action_models || [];
  const select = $('#opt-action-model');
  const choice = Boolean(state.config.action_choice && models.length);
  select.hidden = !choice;
  $('#action-fixed').hidden = choice;
  select.replaceChildren();
  for (const model of models) {
    const option = new Option(model.description.split(',')[0], model.id);
    option.title = model.description;
    select.add(option);
  }
  select.value = state.config.default_action_model || models[0]?.id || '';
  describeActionModel();
}

function describeActionModel() {
  const model = selectedActionModel();
  const isDefault = model?.id === state.config?.default_action_model;
  $('#action-hint').textContent = model
    ? `${isDefault ? 'Default. ' : ''}Macro-F1 ${model.macro_f1.toFixed(3)} on the ChickenAct test set, `
      + `${model.unseen_farm_macro_f1.toFixed(3)} on farms it was not trained on.`
    : '';
}

$('#opt-action-model').addEventListener('change', describeActionModel);

function selectedBehaviorClasses() {
  return Array.from($('#opt-action-classes').querySelectorAll('input:checked'),
    (input) => input.value);
}

for (const [selector, checked] of [['#select-all-behaviors', true], ['#clear-behaviors', false]]) {
  $(selector).addEventListener('click', () => {
    $('#opt-action-classes').querySelectorAll('input').forEach((input) => {
      input.checked = checked;
    });
  });
}

function renderPresets() {
  const container = $('#preset-options');
  container.innerHTML = '';
  for (const name of Object.keys(state.config.presets)) {
    const [title, description] = PRESET_COPY[name] || [name, ''];
    const option = document.createElement('label');
    option.className = 'preset-option' + (name === state.preset ? ' is-active' : '');
    option.innerHTML = `
      <input type="radio" name="preset" value="${name}" ${name === state.preset ? 'checked' : ''}>
      <span>
        <span class="po-name">${title}</span><br>
        <span class="po-desc">${description}</span>
      </span>`;
    option.addEventListener('change', () => {
      state.preset = name;
      renderPresets();
    });
    container.appendChild(option);
  }
  renderBatchDefaults();
}

//: Batch-size inputs, and the parameter each one overrides.
const BATCH_INPUTS = {
  '#opt-det-batch': 'detection_batch_size',
  '#opt-act-batch': 'action_batch_size',
};

/**
 * Show the selected preset's batch sizes as placeholders.
 *
 * Unlike the confidence fields, these differ per preset, so the inputs stay empty and
 * carry the preset's value as a placeholder. Switching detail level then updates what
 * the field says it will do, and an untouched field never sends a stale number.
 */
function renderBatchDefaults() {
  const preset = (state.config.presets || {})[state.preset] || {};
  for (const [selector, field] of Object.entries(BATCH_INPUTS)) {
    const input = $(selector);
    if (input) input.placeholder = preset[field] !== undefined ? preset[field] : 'default';
  }
}

// ---------------------------------------------------------------------------
// Select screen — two-stage setup
// ---------------------------------------------------------------------------

function showSelectLanding() {
  document.body.dataset.selectView = 'landing';
  $('#select-landing').hidden = false;
  $('#select-setup').hidden = true;
}

function showSelectSetup() {
  document.body.dataset.selectView = 'setup';
  $('#select-landing').hidden = true;
  $('#select-setup').hidden = false;
  showSelectStage(state.setupStage);
}

function showSelectStage(stage) {
  state.setupStage = stage;
  const choosingFile = stage === 'file';
  $('#select-stage-file').hidden = !choosingFile;
  $('#select-stage-options').hidden = choosingFile;

  const videoStep = $('#step-video');
  const optionsStep = $('#step-options');
  videoStep.classList.toggle('is-active', choosingFile);
  videoStep.classList.toggle('is-complete', !choosingFile);
  optionsStep.classList.toggle('is-active', !choosingFile);

  if (choosingFile) {
    videoStep.setAttribute('aria-current', 'step');
    optionsStep.removeAttribute('aria-current');
  } else {
    videoStep.removeAttribute('aria-current');
    optionsStep.setAttribute('aria-current', 'step');
  }
}

$('#getting-started').addEventListener('click', showSelectSetup);
$('#setup-back').addEventListener('click', showSelectLanding);

function setSelection(selection) {
  state.selection = selection;
  loadRoiPreview(selection?.file || null);
  renderCliCommand();
  $('#selection').hidden = false;
  $('#selection-name').textContent = selection.name;
  $('#selection-size').textContent = selection.sizeMb ? `${selection.sizeMb} MB` : '';
  $('#start-btn').disabled = false;
  showSelectStage('options');
  requestAnimationFrame(() => $('#select-stage-options').focus({ preventScroll: true }));
}

// Upload
const dropzone = $('#dropzone');
$('#file-input').addEventListener('change', (event) => {
  const file = event.target.files[0];
  if (file) {
    setSelection({
      kind: 'upload', file, name: file.name, sizeMb: (file.size / 1e6).toFixed(1),
    });
  }
});
['dragover', 'dragenter'].forEach((type) => dropzone.addEventListener(type, (e) => {
  e.preventDefault(); dropzone.classList.add('is-over');
}));
['dragleave', 'drop'].forEach((type) => dropzone.addEventListener(type, (e) => {
  e.preventDefault(); dropzone.classList.remove('is-over');
}));
dropzone.addEventListener('drop', (event) => {
  const file = event.dataTransfer.files[0];
  if (file) {
    setSelection({
      kind: 'upload', file, name: file.name, sizeMb: (file.size / 1e6).toFixed(1),
    });
  }
});

$('#change-video').addEventListener('click', () => {
  $('#file-input').value = '';
  loadRoiPreview(null);
  $('#start-error').hidden = true;
  showSelectStage('file');
});

// ---------------------------------------------------------------------------
// Starting a job
// ---------------------------------------------------------------------------

const TRACKLET_KINDS = ['raw', 'classified'];
let directoryTarget = null;
let directoryParent = null;
let directoryRequest = 0;

for (const kind of TRACKLET_KINDS) {
  $(`#opt-save-${kind}-tracklets`).addEventListener('change', (event) => {
    $(`#${kind}-tracklets-options`).hidden = !event.target.checked;
    event.target.setAttribute('aria-expanded', String(event.target.checked));
  });
  $(`[data-directory-picker="${kind}"]`).addEventListener('click', () => {
    directoryTarget = $(`#opt-${kind}-tracklets-dir`);
    $('#directory-picker-title').textContent = `Choose a ${kind} tracklet directory`;
    $('#directory-picker').showModal();
    browseDirectory(directoryTarget.value, state.config?.cache_dir);
  });
}

async function browseDirectory(path, fallback = null) {
  const request = ++directoryRequest;
  $('#directory-picker-select').disabled = true;
  $('#directory-picker-up').disabled = true;
  $('#directory-picker-error').hidden = true;
  $('#directory-picker-list').textContent = 'Loading folders…';
  try {
    let listing;
    try {
      listing = await api(`/browse?path=${encodeURIComponent(path)}`);
    } catch (error) {
      if (!fallback) throw error;
      listing = await api(`/browse?path=${encodeURIComponent(fallback)}`);
    }
    if (request !== directoryRequest) return;
    $('#directory-picker-path').value = listing.path;
    directoryParent = listing.parent;
    $('#directory-picker-up').disabled = !directoryParent;
    const list = $('#directory-picker-list');
    list.replaceChildren();
    for (const directory of listing.directories) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'btn directory-entry';
      button.textContent = directory.name;
      button.addEventListener('click', () => browseDirectory(directory.path));
      list.appendChild(button);
    }
    if (!listing.directories.length) list.textContent = 'No subdirectories.';
    $('#directory-picker-select').disabled = false;
  } catch (error) {
    if (request !== directoryRequest) return;
    $('#directory-picker-list').replaceChildren();
    $('#directory-picker-error').textContent = error.message;
    $('#directory-picker-error').hidden = false;
  }
}

$('#directory-picker-go').addEventListener('click', () => {
  browseDirectory($('#directory-picker-path').value);
});
$('#directory-picker-path').addEventListener('input', () => {
  ++directoryRequest;
  $('#directory-picker-select').disabled = true;
});
$('#directory-picker-path').addEventListener('keydown', (event) => {
  if (event.key === 'Enter') {
    event.preventDefault();
    browseDirectory(event.target.value);
  }
});
$('#directory-picker-up').addEventListener('click', () => browseDirectory(directoryParent));
$('#directory-picker-cancel').addEventListener('click', () => $('#directory-picker').close());
$('#directory-picker').addEventListener('close', () => { ++directoryRequest; });
$('#directory-picker-select').addEventListener('click', () => {
  directoryTarget.value = $('#directory-picker-path').value;
  $('#directory-picker').close();
  renderCliCommand();
});

$('#start-btn').addEventListener('click', async () => {
  if (!state.selection) return;
  const actionClasses = selectedBehaviorClasses();
  if (state.config?.classes?.length && !actionClasses.length) {
    $('#start-error').textContent = 'Select at least one behavior to analyze.';
    $('#start-error').hidden = false;
    $('#opt-action-classes').closest('details').open = true;
    $('#opt-action-classes input').focus();
    return;
  }
  const button = $('#start-btn');
  button.disabled = true;
  button.textContent = 'Starting…';
  $('#start-error').hidden = true;

  // A video already sent for previews is not uploaded again. One still uploading is
  // waited for, so the file never goes up twice.
  let videoId = null;
  if (preview.staging) {
    button.textContent = 'Finishing the upload…';
    try { await preview.staging.promise; } catch { /* upload the file below instead */ }
  }
  if (preview.staged) videoId = preview.staged.video_id;

  const form = new FormData();
  form.append('preset', state.preset);
  form.append('device', $('#opt-device').value);
  if (state.config?.detector_choice) form.append('detector_model', $('#opt-detector').value);
  if (state.config?.action_choice) form.append('action_model', $('#opt-action-model').value);
  if (videoId) form.append('video_id', videoId);
  else form.append('file', state.selection.file);
  const maxSeconds = $('#opt-max-seconds').value;
  if (maxSeconds) form.append('max_seconds', maxSeconds);
  const region = roiParam();
  if (region) form.append('roi', region);
  if (actionClasses.length) form.append('action_classes', actionClasses.join(','));
  form.append('min_confidence', $('#opt-min-conf').value);
  // Empty means the detector's own threshold, which differs between detectors.
  const detectionConfidence = $('#opt-det-conf').value.trim();
  if (detectionConfidence) form.append('detection_confidence', detectionConfidence);
  form.append('tracker', $('#opt-tracker').value || 'sort');
  // Only sent when the user actually set one, so the preset's own value stands otherwise.
  for (const [selector, field] of Object.entries(BATCH_INPUTS)) {
    const value = $(selector).value.trim();
    if (value) form.append(field, value);
  }
  form.append('render_overlay', $('#opt-overlay').checked ? 'true' : 'false');
  for (const kind of TRACKLET_KINDS) {
    if ($(`#opt-save-${kind}-tracklets`).checked) {
      form.append(`save_${kind}_tracklets`, 'true');
      const path = $(`#opt-${kind}-tracklets-dir`).value.trim();
      if (path) form.append(`${kind}_tracklets_dir`, path);
    }
  }

  try {
    let job;
    try {
      job = await api('/jobs', { method: 'POST', body: form });
    } catch (error) {
      if (!videoId || !/not found/i.test(error.message)) throw error;
      // The server's copy expired; send the file itself.
      preview.staged = null;
      form.delete('video_id');
      form.append('file', state.selection.file);
      job = await api('/jobs', { method: 'POST', body: form });
    }
    stopPlayback();
    state.jobId = job.job_id;
    startWatching(job);
  } catch (error) {
    $('#start-error').textContent = error.message;
    $('#start-error').hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = 'Start analysis';
  }
});

// ---------------------------------------------------------------------------
// Region of interest
// ---------------------------------------------------------------------------
//
// Stored as 0-1 fractions of the frame, which is what the pipeline and `--roi` both take,
// so the same region survives a change of recording resolution. The frame it is drawn on
// is decoded from the file the browser already holds — no upload, no server round-trip —
// until a detection or tracking preview replaces it with frames Khoroos decoded itself.

//: A press that moves less than this (a fraction of the frame) is a click, not a drag.
const ROI_DRAG_START = 0.01;
//: Rectangles dragged smaller than this in either direction are dropped.
const ROI_MIN_SIDE = 0.02;

const clamp01 = (value) => Math.min(1, Math.max(0, value));

/** The region's points while it is a closed polygon (three or more), else null. */
function regionPoints() {
  const points = state.roi || [];
  return points.length >= 3 ? points : null;
}

/** The region as the `roi` parameter spells it (`x,y;x,y;...`), or null for the whole frame. */
function roiParam() {
  const points = regionPoints();
  if (!points) return null;
  return points.map(({ x, y }) => `${Number(x.toFixed(4))},${Number(y.toFixed(4))}`).join(';');
}

/** Area of a polygon of `{x, y}` points, in the same units squared (shoelace formula). */
function polygonArea(points) {
  let total = 0;
  points.forEach((a, i) => {
    const b = points[(i + 1) % points.length];
    total += a.x * b.y - b.x * a.y;
  });
  return Math.abs(total) / 2;
}

/** Whether `(x, y)` lies inside the polygon or on its edge (even-odd rule). */
function pointInPolygon(x, y, points) {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i, i += 1) {
    const a = points[i];
    const b = points[j];
    const cross = (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
    const within = x >= Math.min(a.x, b.x) - 1e-9 && x <= Math.max(a.x, b.x) + 1e-9
      && y >= Math.min(a.y, b.y) - 1e-9 && y <= Math.max(a.y, b.y) + 1e-9;
    if (Math.abs(cross) <= 1e-9 && within) return true;
    if ((a.y > y) !== (b.y > y) && x < a.x + ((y - a.y) * (b.x - a.x)) / (b.y - a.y)) {
      inside = !inside;
    }
  }
  return inside;
}

function renderRoi() {
  const points = state.roi || [];
  const closed = points.length >= 3;
  const shape = $('#roi-shape');
  // An SVG element has no `hidden` property; the attribute is what the stylesheet reads.
  shape.toggleAttribute('hidden', points.length === 0);
  const coords = points.map(({ x, y }) => `${(x * 100).toFixed(3)} ${(y * 100).toFixed(3)}`);
  $('#roi-outline').setAttribute('d', points.length
    ? `M${coords.join(' L')}${closed ? ' Z' : ''}`
    : '');
  // Everything outside the polygon is dimmed: the frame, with the polygon cut out of it.
  $('#roi-dim').setAttribute('d', closed ? `M0 0 H100 V100 H0 Z M${coords.join(' L')} Z` : '');

  const handles = $('#roi-handles');
  handles.replaceChildren();
  points.forEach(({ x, y }, index) => {
    const handle = document.createElement('div');
    handle.className = 'roi-handle';
    handle.dataset.index = String(index);
    handle.tabIndex = 0;
    handle.setAttribute('role', 'button');
    handle.setAttribute('aria-label', `Region point ${index + 1} of ${points.length}. `
      + 'Drag or use the arrow keys to move it; Delete removes it.');
    handle.style.left = `${x * 100}%`;
    handle.style.top = `${y * 100}%`;
    handles.appendChild(handle);
  });

  $('#roi-value').textContent = closed
    ? `${points.length} points, ${Math.round(polygonArea(points) * 100)}% of the frame`
    : points.length
      ? `${points.length} point${points.length === 1 ? '' : 's'}: add `
        + `${3 - points.length} more to close the region`
      : 'Whole frame';
  $('#roi-clear').disabled = points.length === 0;
  renderCliCommand();
  drawPreview();
}

function setRoi(points) {
  state.roi = points ? [...points] : [];
  renderRoi();
}

/** A change the user made: redraw, and mark a tracking preview made with the old region. */
function editRoi(points) {
  setRoi(points);
  if (preview.mode === 'tracking') markStale();
}

function roiPointAt(event) {
  const rect = $('#roi-stage').getBoundingClientRect();
  return {
    x: clamp01((event.clientX - rect.left) / rect.width),
    y: clamp01((event.clientY - rect.top) / rect.height),
  };
}

function rectangleCorners(a, b) {
  const x1 = Math.min(a.x, b.x);
  const x2 = Math.max(a.x, b.x);
  const y1 = Math.min(a.y, b.y);
  const y2 = Math.max(a.y, b.y);
  return [{ x: x1, y: y1 }, { x: x2, y: y1 }, { x: x2, y: y2 }, { x: x1, y: y2 }];
}

function distanceToSegment(p, a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const length = dx * dx + dy * dy;
  const t = length ? Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / length)) : 0;
  return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

/** Add a point: in order while the outline is open, then into its nearest edge. */
function addRoiPoint(point) {
  const points = [...(state.roi || [])];
  // A second click on the same spot (a double-click) is not a second point.
  if (points.some((p) => Math.hypot(p.x - point.x, p.y - point.y) < 0.01)) return;
  if (points.length < 3) {
    points.push(point);
  } else {
    let best = 0;
    let bestDistance = Infinity;
    points.forEach((a, i) => {
      const distance = distanceToSegment(point, a, points[(i + 1) % points.length]);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = i;
      }
    });
    points.splice(best + 1, 0, point);
  }
  editRoi(points);
}

function removeRoiPoint(index) {
  const points = [...(state.roi || [])];
  points.splice(index, 1);
  editRoi(points);
}

// One press on the frame: on a point it moves the point, and two quick taps on it remove
// it; elsewhere a click adds a point and, on a frame with no points yet, a drag draws a
// rectangle. Taps are counted here because pointer capture sends the browser's own
// dblclick to the frame rather than to the point.
const ROI_DOUBLE_TAP_MS = 400;
let roiGesture = null;
let roiLastTap = null;
const roiStage = $('#roi-stage');
roiStage.addEventListener('pointerdown', (event) => {
  if (event.button !== 0) return;
  const handle = event.target.closest('.roi-handle');
  roiGesture = handle
    ? { kind: 'point', index: Number(handle.dataset.index), origin: roiPointAt(event), moved: false }
    : { kind: 'press', origin: roiPointAt(event), rectangle: false };
  roiStage.setPointerCapture(event.pointerId);
  event.preventDefault();
});
roiStage.addEventListener('pointermove', (event) => {
  if (!roiGesture) return;
  const at = roiPointAt(event);
  if (roiGesture.kind === 'point') {
    // A tap that wobbles a pixel is still a tap, not a move.
    if (!roiGesture.moved
      && Math.hypot(at.x - roiGesture.origin.x, at.y - roiGesture.origin.y) <= ROI_DRAG_START / 2) {
      return;
    }
    roiGesture.moved = true;
    const points = [...state.roi];
    points[roiGesture.index] = at;
    setRoi(points);
    return;
  }
  const moved = Math.hypot(at.x - roiGesture.origin.x, at.y - roiGesture.origin.y);
  if (!roiGesture.rectangle && moved > ROI_DRAG_START && !(state.roi || []).length) {
    roiGesture.rectangle = true;
  }
  if (roiGesture.rectangle) setRoi(rectangleCorners(roiGesture.origin, at));
});
for (const type of ['pointerup', 'pointercancel']) {
  roiStage.addEventListener(type, (event) => {
    const gesture = roiGesture;
    roiGesture = null;
    if (!gesture) return;
    if (gesture.kind === 'point') {
      if (gesture.moved) {
        roiLastTap = null;
        if (preview.mode === 'tracking') markStale();
        return;
      }
      const now = performance.now();
      if (roiLastTap && roiLastTap.index === gesture.index
        && now - roiLastTap.time < ROI_DOUBLE_TAP_MS) {
        roiLastTap = null;
        removeRoiPoint(gesture.index);
      } else {
        roiLastTap = { index: gesture.index, time: now };
      }
      return;
    }
    if (type === 'pointercancel') return;
    if (gesture.rectangle) {
      const [a, , c] = rectangleCorners(gesture.origin, roiPointAt(event));
      const tooSmall = c.x - a.x < ROI_MIN_SIDE || c.y - a.y < ROI_MIN_SIDE;
      editRoi(tooSmall ? [] : rectangleCorners(gesture.origin, roiPointAt(event)));
    } else {
      addRoiPoint(gesture.origin);
    }
  });
}
roiStage.addEventListener('keydown', (event) => {
  const handle = event.target.closest('.roi-handle');
  if (!handle) return;
  const index = Number(handle.dataset.index);
  if (event.key === 'Delete' || event.key === 'Backspace') {
    event.preventDefault();
    removeRoiPoint(index);
    return;
  }
  const step = event.shiftKey ? 0.05 : 0.005;
  const move = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[event.key];
  if (!move) return;
  event.preventDefault();
  const points = [...state.roi];
  points[index] = { x: clamp01(points[index].x + move[0]), y: clamp01(points[index].y + move[1]) };
  editRoi(points);
  $(`#roi-handles .roi-handle[data-index="${index}"]`)?.focus();
});
$('#roi-clear').addEventListener('click', () => editRoi([]));

// ---------------------------------------------------------------------------
// Previews
// ---------------------------------------------------------------------------
//
// The frame above the region readout doubles as a preview of the detector and tracker on
// this video. Two things can be drawn on it:
//
// * a detection preview: the detector's boxes on one frame, kept down to a low score
//   floor so the confidence slider can show any threshold without asking the server again;
// * a tracking preview: a few seconds detected and tracked as the analysis would, played
//   back with each track's ID.
//
// Both previews need the video on the server. It is uploaded once, on the first preview,
// and the analysis then reuses that copy instead of uploading the file again.

const PREVIEW_SECONDS = 5;
const DETECTION_COLOUR = TRACK_COLOURS[0];

const preview = {
  url: null,          // object URL of the chosen file
  video: null,        // hidden <video> decoding that file, when the browser can
  duration: null,     // seconds
  width: null,        // source frame size in pixels
  height: null,
  base: null,         // what is drawn under the overlays (canvas, image or null)
  mode: 'frame',      // 'frame' | 'detections' | 'tracking'
  detections: null,   // last detection preview, as the server returned it
  tracking: null,     // last tracking preview, with decoded frame images
  position: 0,        // frame shown in the tracking preview
  timer: null,        // playback timer
  stale: false,       // settings changed since the shown preview was made
  staged: null,       // { video_id, ... } once the video is on the server
  staging: null,      // the upload in progress: { promise, xhr }
  request: 0,         // newest preview request; older answers are dropped
  busy: false,        // a preview request is in flight
};

function previewStatus(text, tone = '') {
  const element = $('#preview-status');
  element.textContent = text;
  element.dataset.tone = tone;
}

function selectedDetector() {
  const id = $('#opt-detector').value;
  return (state.config?.detector_models || []).find((model) => model.id === id) || null;
}

function detectorName(model) {
  return model ? model.description.split(',')[0] : 'The detector';
}

/** The confidence an analysis would use now: the typed one or the detector's default. */
function currentConfidence() {
  const typed = parseFloat($('#opt-det-conf').value);
  if (Number.isFinite(typed)) return typed;
  const model = selectedDetector();
  if (model) return model.default_confidence;
  return preview.detections?.detection_confidence ?? 0.5;
}

/** Load the chosen file for the frame preview, forgetting everything about the last one. */
function loadRoiPreview(file) {
  stopPlayback();
  if (preview.staging) preview.staging.xhr.abort();
  if (preview.staged) {
    // The server keeps the copy while an analysis of it exists; otherwise it is deleted.
    fetch(`/api/videos/${preview.staged.video_id}`, { method: 'DELETE' }).catch(() => {});
  }
  if (preview.url) URL.revokeObjectURL(preview.url);
  Object.assign(preview, {
    url: null, video: null, duration: null, width: null, height: null, base: null,
    mode: 'frame', detections: null, tracking: null, position: 0, stale: false,
    staged: null, staging: null, busy: false,
  });
  preview.request += 1;
  setRoi(null);

  const stage = $('#roi-stage');
  const status = $('#roi-status');
  stage.hidden = true;
  status.hidden = false;
  $('#preview-time-row').hidden = true;
  $('#preview-player').hidden = true;
  $('#preview-confidence-row').hidden = true;
  previewStatus('');
  updatePreviewButtons();

  if (!file) {
    status.textContent = 'Choose a video to draw a region.';
    return;
  }
  status.textContent = 'Reading a frame from the video…';

  preview.url = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.preload = 'auto';
  video.src = preview.url;
  preview.video = video;

  video.addEventListener('error', () => {
    if (preview.video !== video) return;
    preview.video = null;
    status.textContent = 'This browser cannot show this video, so a region cannot be drawn '
      + 'until a preview has fetched a frame from Khoroos. The analysis itself is unaffected.';
  });
  video.addEventListener('loadedmetadata', () => {
    if (preview.video !== video) return;
    setVideoGeometry(video.duration, video.videoWidth, video.videoHeight);
  });
  video.addEventListener('loadeddata', () => {
    // A moment in rather than frame zero: opening frames are often a fade or a blank.
    if (preview.video === video) showFrameAt(Math.min(1, (video.duration || 2) / 2));
  });
  video.addEventListener('seeked', () => {
    if (preview.video !== video) return;
    const copy = document.createElement('canvas');
    copy.width = video.videoWidth;
    copy.height = video.videoHeight;
    copy.getContext('2d').drawImage(video, 0, 0);
    if (preview.mode === 'frame') {
      preview.base = copy;
      showStage();
      drawPreview();
    }
  });
}

/** Duration and frame size, from the browser or, failing that, from the server. */
function setVideoGeometry(duration, width, height) {
  if (Number.isFinite(duration) && duration > 0) preview.duration = duration;
  if (width && height) {
    preview.width = width;
    preview.height = height;
  }
  const slider = $('#preview-time');
  if (preview.duration) {
    slider.max = String(Math.max(0, preview.duration - 0.05).toFixed(2));
    $('#preview-time-row').hidden = false;
  }
  updatePreviewButtons();
}

function updateTimeLabel() {
  $('#preview-time-value').textContent = fmtClock(Number($('#preview-time').value));
}

function fmtClock(seconds) {
  const tenths = Math.floor((seconds % 1) * 10);
  return `${fmtTime(seconds)}.${tenths}`;
}

/** Show the browser-decoded frame at ``seconds`` (the analysis decodes its own). */
function showFrameAt(seconds) {
  $('#preview-time').value = String(seconds);
  updateTimeLabel();
  if (preview.video) preview.video.currentTime = seconds;
}

function updatePreviewButtons() {
  const ready = Boolean(state.selection) && !preview.busy;
  $('#preview-detect').disabled = !ready;
  $('#preview-track').disabled = !ready;
}

// -- uploading once -----------------------------------------------------------

/** The video's id on the server, uploading it first if this is the first preview. */
function ensureStaged() {
  if (preview.staged) return Promise.resolve(preview.staged);
  if (preview.staging) return preview.staging.promise;
  const file = state.selection.file;
  const xhr = new XMLHttpRequest();
  const promise = new Promise((resolve, reject) => {
    xhr.open('POST', '/api/videos');
    xhr.responseType = 'json';
    xhr.upload.addEventListener('progress', (event) => {
      if (event.lengthComputable) {
        const share = Math.round((100 * event.loaded) / event.total);
        previewStatus(`Sending the video to Khoroos for previews (${share}%). `
          + 'The analysis will reuse this copy.');
      }
    });
    xhr.addEventListener('load', () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response);
      else reject(new Error(xhr.response?.detail || `Upload failed (${xhr.status})`));
    });
    xhr.addEventListener('error', () => reject(new Error('The upload failed.')));
    xhr.addEventListener('abort', () => reject(new Error('Upload cancelled.')));
    const form = new FormData();
    form.append('file', file);
    xhr.send(form);
  });
  const staging = { promise, xhr };
  preview.staging = staging;
  promise.then((video) => {
    if (preview.staging !== staging) return;
    preview.staged = video;
    preview.staging = null;
    const info = video.video || {};
    if (!preview.duration || !preview.width) {
      setVideoGeometry(info.duration_s, info.width, info.height);
    }
  }, () => {
    if (preview.staging === staging) preview.staging = null;
  });
  return promise;
}

function previewBody(extra) {
  const body = {
    video_id: preview.staged.video_id,
    device: $('#opt-device').value || 'auto',
    preset: state.preset,
    tracker: $('#opt-tracker').value || undefined,
    roi: roiParam() || undefined,
    ...extra,
  };
  if (state.config?.detector_choice) body.detector_model = $('#opt-detector').value;
  // Named so the worker keeps the detector loaded for the analysis that follows.
  if (state.config?.action_choice) body.action_model = $('#opt-action-model').value;
  const typed = $('#opt-det-conf').value.trim();
  if (typed) body.detection_confidence = Number(typed);
  const batch = $('#opt-det-batch').value.trim();
  if (batch) body.detection_batch_size = Number(batch);
  return body;
}

async function postPreview(path, extra) {
  const response = await fetch(`/api/preview/${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(previewBody(extra)),
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const payload = await response.json();
      detail = typeof payload.detail === 'string'
        ? payload.detail
        : (payload.detail || []).map((item) => item.msg).join('; ') || detail;
    } catch { /* not json */ }
    if (response.status === 404) preview.staged = null;  // expired: upload again next time
    throw new Error(detail);
  }
  return response.json();
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('Could not decode a preview frame.'));
    image.src = url;
  });
}

/**
 * Await `promise`, telling `show` every second about any model download the server is
 * waiting on meanwhile (null once there is none), so a long first wait is explained.
 */
async function whileDownloading(promise, show) {
  let shown = false;
  let live = true;
  const check = async () => {
    try {
      const { download } = await api('/downloads');
      if (!live) return;
      if (download || shown) show(download);
      shown = Boolean(download);
    } catch { /* the wait goes on without it */ }
  };
  const timer = setInterval(check, 1000);
  try {
    return await promise;
  } finally {
    live = false;
    clearInterval(timer);
  }
}

/** Run one preview request, keeping only the newest answer and the buttons in step. */
async function runPreview(kind, work) {
  if (!state.selection) return;
  const request = ++preview.request;
  preview.busy = true;
  updatePreviewButtons();
  try {
    await ensureStaged();
    if (request !== preview.request) return;
    const firstRun = !preview.detections && !preview.tracking;
    previewStatus(kind === 'tracking'
      ? `Detecting and tracking ${PREVIEW_SECONDS} s of video…`
      : 'Detecting birds…');
    if (firstRun) {
      $('#preview-status').textContent += ' The first preview also loads the detector, '
        + 'which can take a while if it has to be downloaded.';
    }
    const waiting = $('#preview-status').textContent;
    const result = await whileDownloading(work(request), (download) => {
      if (request === preview.request) previewStatus(download ? `${download.message}…` : waiting);
    });
    if (request !== preview.request || !result) return;
  } catch (error) {
    if (request === preview.request) previewStatus(error.message, 'error');
  } finally {
    if (request === preview.request) {
      preview.busy = false;
      updatePreviewButtons();
    }
  }
}

// -- detection preview --------------------------------------------------------

function runDetection() {
  return runPreview('detections', async (request) => {
    const seconds = Number($('#preview-time').value) || 0;
    const result = await postPreview('detections', { seconds });
    const image = await loadImage(result.image);
    if (request !== preview.request) return null;
    stopPlayback();
    setVideoGeometry(preview.duration, result.width, result.height);
    preview.detections = result;
    preview.base = image;
    preview.mode = 'detections';
    preview.stale = false;
    $('#preview-player').hidden = true;
    showStage();
    syncConfidenceSlider();
    drawPreview();
    return result;
  });
}

function showStage() {
  $('#roi-stage').hidden = false;
  $('#roi-status').hidden = true;
}

/** Counts behind the detection preview's summary, at the confidence now chosen. */
function detectionCounts(result, confidence) {
  const roi = regionPoints();
  let counted = 0;
  let inside = 0;
  let weaker = 0;
  result.boxes.forEach((box, k) => {
    const score = result.scores[k];
    if (score >= confidence) {
      counted += 1;
      if (insideRegion(box, roi, result.width, result.height)) inside += 1;
    } else {
      weaker += 1;
    }
  });
  return { counted, inside, weaker };
}

function insideRegion(box, roi, width, height) {
  if (!roi) return true;
  return pointInPolygon((box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height, roi);
}

function describeDetections() {
  const result = preview.detections;
  const confidence = currentConfidence();
  const { counted, inside, weaker } = detectionCounts(result, confidence);
  const name = detectorName(selectedDetector());
  const floor = result.score_floor.toFixed(2);
  let text = `${name} found ${counted} bird${counted === 1 ? '' : 's'} `
    + `at confidence ${confidence.toFixed(2)} or higher`;
  text += regionPoints() ? `, ${inside} of them inside the region.` : '.';
  if (weaker) {
    text += ` ${weaker} weaker box${weaker === 1 ? '' : 'es'} (scores ${floor} to `
      + `${confidence.toFixed(2)}) ${weaker === 1 ? 'is' : 'are'} dashed: lowering the `
      + `confidence would count ${weaker === 1 ? 'it' : 'them'}.`;
  }
  if (confidence < result.score_floor) {
    text += ` Boxes below ${floor} were not kept; run the preview again to see them.`;
  }
  text += ` Detection took ${result.runtime_s.toFixed(2)} s.`;
  if (preview.stale) text += ' The detector has changed since: run the preview again.';
  previewStatus(text, preview.stale ? 'stale' : '');
}

// -- confidence slider ----------------------------------------------------------

function syncConfidenceSlider() {
  const row = $('#preview-confidence-row');
  row.hidden = preview.mode !== 'detections';
  const value = currentConfidence();
  $('#preview-confidence').value = String(value);
  const typed = $('#opt-det-conf').value.trim();
  $('#preview-confidence-value').textContent = typed
    ? value.toFixed(2)
    : `${value.toFixed(2)} (the detector's default)`;
  $('#preview-confidence-reset').disabled = !typed;
}

$('#preview-confidence').addEventListener('input', (event) => {
  // The slider sets the analysis's own confidence, so what is shown is what will run.
  $('#opt-det-conf').value = Number(event.target.value).toFixed(2);
  syncConfidenceSlider();
  renderCliCommand();
  drawPreview();
});
$('#preview-confidence-reset').addEventListener('click', () => {
  $('#opt-det-conf').value = '';
  syncConfidenceSlider();
  renderCliCommand();
  drawPreview();
});
$('#opt-det-conf').addEventListener('input', () => {
  syncConfidenceSlider();
  if (preview.mode === 'tracking') markStale();
  drawPreview();
});

// -- tracking preview -----------------------------------------------------------

function runTracking() {
  return runPreview('tracking', async (request) => {
    const start = Number($('#preview-time').value) || 0;
    const result = await postPreview('tracking', {
      start_seconds: start, duration_seconds: PREVIEW_SECONDS,
    });
    const images = await Promise.all(result.frames.map(loadImage));
    if (request !== preview.request) return null;
    stopPlayback();
    result.images = images;
    result.byFrame = indexTracks(result);
    preview.tracking = result;
    preview.mode = 'tracking';
    preview.position = 0;
    preview.stale = false;
    preview.base = images[0] || null;
    $('#preview-confidence-row').hidden = true;
    $('#preview-player').hidden = false;
    $('#preview-scrub').max = String(Math.max(0, images.length - 1));
    showStage();
    describeTracking();
    startPlayback();
    return result;
  });
}

/** For each frame of the clip, the tracks on it. */
function indexTracks(result) {
  const byFrame = result.frame_indices.map(() => []);
  for (const track of result.tracks) {
    for (const [position, x1, y1, x2, y2] of track.boxes) {
      byFrame[position].push({ id: track.id, box: [x1, y1, x2, y2] });
    }
  }
  return byFrame;
}

function describeTracking() {
  const result = preview.tracking;
  const summary = result.summary;
  const stride = state.config?.presets?.[state.preset]?.detection_stride;
  const seconds = (result.times.at(-1) ?? 0) - (result.times[0] ?? 0);
  let text = `The ${result.tracker} tracker followed ${summary.tracks} `
    + `bird${summary.tracks === 1 ? '' : 's'} `
    + `over ${seconds.toFixed(1)} s (${summary.frames} frames`
    + `${stride > 1 ? `, every ${ordinal(stride)} frame` : ''}). `
    + `On average ${summary.mean_tracked_per_frame} birds were tracked and `
    + `${summary.mean_detected_per_frame} detected per frame. `;
  const late = summary.tracks_started_late;
  text += late
    ? `${late} track${late === 1 ? '' : 's'} began more than a second in: a bird coming `
      + 'into view, or a track that broke and restarted under a new ID. '
    : 'No track began after the first second, so no track broke and restarted. ';
  text += 'Play the clip to check that each ID stays on one bird. ';
  text += `Took ${result.runtime_s.toFixed(1)} s.`;
  if (preview.stale) text += ' Settings have changed since: run the preview again to see them.';
  previewStatus(text, preview.stale ? 'stale' : '');
}

function ordinal(n) {
  const suffix = n % 10 === 2 && n % 100 !== 12 ? 'nd'
    : n % 10 === 3 && n % 100 !== 13 ? 'rd'
      : n % 10 === 1 && n % 100 !== 11 ? 'st' : 'th';
  return `${n}${suffix}`;
}

function showTrackingFrame(position) {
  const result = preview.tracking;
  if (!result) return;
  preview.position = position;
  preview.base = result.images[position] || null;
  $('#preview-scrub').value = String(position);
  const t = result.times[position] ?? 0;
  $('#preview-clock').textContent = fmtClock(t);
  drawPreview();
}

function startPlayback() {
  stopPlayback();
  const result = preview.tracking;
  if (!result || !result.images.length) return;
  $('#preview-play').textContent = 'Pause';
  const step = () => {
    const next = (preview.position + 1) % result.images.length;
    // Shown for as long as it lasted in the video; the loop restarts after a short pause.
    const delay = next === 0
      ? 800
      : Math.max(15, 1000 * (result.times[next] - result.times[preview.position]));
    preview.timer = setTimeout(() => {
      showTrackingFrame(next);
      step();
    }, delay);
  };
  showTrackingFrame(preview.position);
  step();
}

function stopPlayback() {
  if (preview.timer) clearTimeout(preview.timer);
  preview.timer = null;
  $('#preview-play').textContent = 'Play';
}

$('#preview-play').addEventListener('click', () => {
  if (preview.timer) stopPlayback();
  else startPlayback();
});
$('#preview-scrub').addEventListener('input', (event) => {
  stopPlayback();
  showTrackingFrame(Number(event.target.value));
});
$('#preview-back').addEventListener('click', backToFrame);

function backToFrame() {
  stopPlayback();
  preview.mode = 'frame';
  preview.tracking = null;
  $('#preview-player').hidden = true;
  previewStatus('');
  showFrameAt(Number($('#preview-time').value) || 0);
  if (!preview.video) {
    preview.base = null;
    $('#roi-stage').hidden = true;
    $('#roi-status').hidden = false;
  }
}

// -- drawing ----------------------------------------------------------------------

/** Redraw the frame and whatever is shown on it. */
function drawPreview() {
  const canvas = $('#roi-canvas');
  const base = preview.base;
  if (!base) return;
  const width = base.naturalWidth || base.width;
  const height = base.naturalHeight || base.height;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d');
  ctx.drawImage(base, 0, 0);
  const sourceWidth = preview.width || width;
  const scale = width / sourceWidth;
  // Sized in screen pixels, so lines and labels read the same at any frame size or zoom.
  const shown = canvas.getBoundingClientRect().width || width;
  const line = Math.max(1, width / shown);
  preview.labels = shown >= 480;

  if (preview.mode === 'detections' && preview.detections) {
    drawDetections(ctx, scale, line);
    describeDetections();
  } else if (preview.mode === 'tracking' && preview.tracking) {
    drawTracking(ctx, scale, line);
  }
}

function strokeBox(ctx, box, scale, colour, line, dashed = false) {
  const [x1, y1, x2, y2] = box.map((value) => value * scale);
  ctx.save();
  if (dashed) ctx.setLineDash([4 * line, 3 * line]);
  ctx.lineWidth = line * 3;
  ctx.strokeStyle = 'rgba(0,0,0,.6)';
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  ctx.lineWidth = line * 1.5;
  ctx.strokeStyle = colour;
  ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  ctx.restore();
}

function labelBox(ctx, box, scale, text, fill, line) {
  const size = Math.round(11 * line);
  ctx.save();
  ctx.font = `600 ${size}px ui-monospace, Menlo, monospace`;
  const width = ctx.measureText(text).width + size * 0.6;
  const x = Math.max(0, box[0] * scale);
  const y = Math.max(0, box[1] * scale - size * 1.4);
  ctx.fillStyle = fill;
  ctx.fillRect(x, y, width, size * 1.4);
  ctx.fillStyle = contrastText(fill);
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x + size * 0.3, y + size * 0.72);
  ctx.restore();
}

function drawDetections(ctx, scale, line) {
  if (!$('#layer-detections').checked) return;
  const result = preview.detections;
  const confidence = currentConfidence();
  const labelled = preview.labels && result.boxes.length <= 60;
  result.boxes.forEach((box, k) => {
    const score = result.scores[k];
    const inside = insideRegion(box, regionPoints(), result.width, result.height);
    ctx.globalAlpha = inside ? 1 : 0.45;
    if (score >= confidence) {
      strokeBox(ctx, box, scale, DETECTION_COLOUR, line);
      if (labelled) labelBox(ctx, box, scale, score.toFixed(2), DETECTION_COLOUR, line);
    } else {
      strokeBox(ctx, box, scale, 'rgba(255,255,255,.9)', line, true);
    }
  });
  ctx.globalAlpha = 1;
}

function drawTracking(ctx, scale, line) {
  const result = preview.tracking;
  const position = preview.position;
  if ($('#layer-detections').checked) {
    // What the tracker was given, under the tracks it made of them.
    const { boxes } = result.detections[position] || { boxes: [] };
    for (const box of boxes) strokeBox(ctx, box, scale, 'rgba(255,255,255,.8)', line * 0.7, true);
  }
  for (const { id, box } of result.byFrame[position] || []) {
    const colour = trackColour(id);
    strokeBox(ctx, box, scale, colour, line);
    if (preview.labels) labelBox(ctx, box, scale, `#${id}`, colour, line);
  }
}

window.addEventListener('resize', debounce(drawPreview, 150));

// -- what changes a preview -------------------------------------------------------

function markStale() {
  if (preview.mode === 'frame' || preview.stale) return;
  preview.stale = true;
  if (preview.mode === 'tracking') describeTracking();
  else drawPreview();
}

$('#preview-detect').addEventListener('click', runDetection);
$('#preview-track').addEventListener('click', runTracking);
$('#preview-time').addEventListener('input', (event) => {
  updateTimeLabel();
  if (preview.mode === 'tracking') backToFrame();
  if (preview.video) preview.video.currentTime = Number(event.target.value);
});
$('#preview-time').addEventListener('change', () => {
  // Once a detection preview is showing, moving to another frame detects there too.
  if (preview.mode === 'detections') runDetection();
});
$('#layer-detections').addEventListener('change', drawPreview);
$('#opt-detector').addEventListener('change', () => {
  describeDetector();
  syncConfidenceSlider();
  if (preview.mode === 'detections') runDetection();
  else markStale();
});
for (const id of ['#opt-tracker', '#opt-device', '#opt-det-batch']) {
  $(id).addEventListener('change', markStale);
}
$('#preset-options').addEventListener('change', markStale);

// ---------------------------------------------------------------------------
// Command-line echo
// ---------------------------------------------------------------------------
//
// The same analysis, spelled as `khoroos analyze`. Everything below mirrors what the start
// button posts to /api/jobs, so the printed command and the button do the same run. A
// setting left alone is left out: the preset supplies it identically on both surfaces.

//: Form fields with a dedicated flag. Every one is spelled the same on the command line
//: with dashes for underscores, which `tests/test_web.py` checks against `--help`.
const CLI_FLAGS = [
  'preset', 'device', 'detector_model', 'action_model', 'max_seconds', 'min_confidence',
  'detection_confidence', 'tracker', 'detection_batch_size', 'action_batch_size', 'roi',
];

//: Analysis parameters with no flag of their own, passed through `--set`.
const CLI_SET_PARAMS = ['action_classes', 'raw_tracklets_dir', 'classified_tracklets_dir'];

const cliFlag = (field) => `--${field.replace(/_/g, '-')}`;

/** Quote a value for a POSIX shell, leaving ordinary words untouched. */
function shellQuote(value) {
  const text = String(value);
  return /^[A-Za-z0-9_@%+=:,.\/-]+$/.test(text) ? text : `'${text.replace(/'/g, "'\\''")}'`;
}

/**
 * Build the `khoroos analyze` command for the options currently on screen.
 *
 * Kept on one line rather than split with backslashes: a single line pastes correctly into
 * every shell, including the Windows ones where a trailing backslash means nothing.
 */
function buildCliCommand() {
  const parts = ['khoroos', 'analyze', shellQuote(state.selection?.name || 'video.mp4')];
  const flag = (field, value) => parts.push(cliFlag(field), shellQuote(value));
  const setParam = (field, value) => parts.push('-s', shellQuote(`${field}=${value}`));

  // Always stated, never inherited: the reader's KHOROOS_DEVICE need not match this server's.
  flag('preset', state.preset);
  flag('device', $('#opt-device').value || 'auto');
  // Stated for the same reason: the reader's KHOROOS_DETECTOR_MODEL may differ.
  if (state.config?.detector_choice && $('#opt-detector').value) {
    flag('detector_model', $('#opt-detector').value);
  }
  if (state.config?.action_choice && $('#opt-action-model').value) {
    flag('action_model', $('#opt-action-model').value);
  }

  const maxSeconds = $('#opt-max-seconds').value.trim();
  if (maxSeconds) flag('max_seconds', maxSeconds);

  const region = roiParam();
  if (region) flag('roi', region);

  flag('min_confidence', $('#opt-min-conf').value);
  const detectionConfidence = $('#opt-det-conf').value.trim();
  if (detectionConfidence) flag('detection_confidence', detectionConfidence);
  const tracker = $('#opt-tracker').value;
  if (tracker && tracker !== (state.config?.default_tracker || 'sort')) flag('tracker', tracker);

  // Empty means "whatever the preset says", which is equally true of an absent flag.
  for (const [selector, field] of Object.entries(BATCH_INPUTS)) {
    const value = $(selector).value.trim();
    if (value) flag(field, value);
  }

  // Every behavior selected is what an unset action_classes already means.
  const classes = selectedBehaviorClasses();
  const available = state.config?.classes || [];
  if (classes.length && available.length && classes.length < available.length) {
    setParam('action_classes', classes.join(','));
  }

  for (const kind of TRACKLET_KINDS) {
    if (!$(`#opt-save-${kind}-tracklets`).checked) continue;
    const typed = $(`#opt-${kind}-tracklets-dir`).value.trim();
    const fallback = (state.config?.tracklet_directories || {})[kind] || '';
    const directory = typed || fallback;
    if (directory) setParam(`${kind}_tracklets_dir`, directory);
  }

  if ($('#opt-overlay').checked) parts.push('--overlay');

  return parts.join(' ');
}

function renderCliCommand() {
  const element = $('#cli-command');
  if (element) element.textContent = buildCliCommand();
}

// Every control lives inside the options stage, so one delegated pair of listeners keeps
// the command current without each field having to remember to announce itself.
for (const type of ['input', 'change']) {
  $('#select-stage-options').addEventListener(type, renderCliCommand);
}

/** Copy text, falling back for plain-http origins where the Clipboard API is absent. */
async function copyText(text) {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch { /* denied or unavailable; try the selection-based path below */ }

  const area = document.createElement('textarea');
  area.value = text;
  area.setAttribute('readonly', '');
  area.style.cssText = 'position:fixed;top:0;left:0;opacity:0';
  document.body.appendChild(area);
  area.select();
  let copied = false;
  try { copied = document.execCommand('copy'); } catch { copied = false; }
  area.remove();
  return copied;
}

let cliCopyTimer = null;
$('#copy-cli').addEventListener('click', async () => {
  const status = $('#cli-copy-status');
  const copied = await copyText(buildCliCommand());
  status.textContent = copied ? 'Copied.' : 'Could not copy — select the command and press Ctrl+C.';
  status.style.color = copied ? '' : 'var(--status-warning)';
  clearTimeout(cliCopyTimer);
  cliCopyTimer = setTimeout(() => { status.textContent = ''; }, 4000);
});

$('#new-analysis').addEventListener('click', () => {
  if (state.follow) state.follow.stop();
  state.follow = null;
  stopOverlayLoop();
  $('#player').pause();
  state.jobId = null; state.result = null; state.focusTrack = null; state.overlay = null;
  state.selection = null;
  $('#file-input').value = '';
  loadRoiPreview(null);
  $('#selection').hidden = true;
  $('#start-btn').disabled = true;
  showSelectStage('file');
  showSelectLanding();
  showScreen('select');
  loadRecentJobs();
});

$('#cancel-btn').addEventListener('click', async () => {
  if (!state.jobId) return;
  try { await api(`/jobs/${state.jobId}/cancel`, { method: 'POST' }); } catch { /* already done */ }
});

// ---------------------------------------------------------------------------
// Running screen
// ---------------------------------------------------------------------------

function startWatching(job) {
  showScreen('running');
  $('#device-badge').textContent = job.device || state.config.device;
  $('#running-device').textContent = `Run on: ${job.device || state.config.device}`;
  $('#running-file').textContent = job.filename;
  $('#running-title').textContent = 'Analysing';
  state.run = { job };
  renderRunSteps(null);

  if (state.follow) state.follow.stop();
  state.follow = followJob({
    openStream(onStatus, onDrop) {
      const source = new EventSource(`/api/jobs/${job.job_id}/events`);
      source.onmessage = (event) => onStatus(JSON.parse(event.data));
      source.onerror = onDrop;
      return source;
    },
    async fetchStatus() {
      const response = await fetch(`/api/jobs/${job.job_id}`);
      if (response.status === 404) return null;
      if (!response.ok) throw new Error(response.statusText);
      return response.json();
    },
    schedule: (fn, ms) => setTimeout(fn, ms),
    now: () => Date.now(),
    onStatus: updateProgress,
    onEnd(status) {
      state.follow = null;
      if (status === null) {
        showRunFailure('This analysis no longer exists on the server; it may have expired.');
      } else if (status.state === 'completed') {
        loadResult(job.job_id);
      } else if (status.state === 'cancelled') {
        showScreen('select');
      } else {
        showRunFailure(status.error || status.message);
      }
    },
  });
}

function showRunFailure(text) {
  $('#running-title').textContent = 'Analysis failed';
  const message = $('#running-message');
  message.innerHTML = '';
  const notice = document.createElement('span');
  notice.className = 'notice notice-error';
  notice.textContent = text;
  message.appendChild(notice);
}

function updateProgress(status) {
  const pct = Math.round(status.progress * 100);
  $('#progress-fill').style.width = `${pct}%`;
  $('#progress-pct').textContent = `${pct}%`;
  $('.progress-track').setAttribute('aria-valuenow', pct);
  // The step list shows what is happening; this line is kept for failures.
  $('#running-message').textContent = '';

  const eta = status.detail && status.detail.eta_s;
  $('#progress-eta').textContent = eta
    ? `about ${fmtDuration(eta)} remaining`
    : (status.state === 'running' ? 'estimating…' : '');

  renderRunSteps(status);
}

/** What one progress update says about its step, in a few words, and how far it is. */
function stepDetail(stage, status) {
  const detail = status.detail || {};
  if (stage === 'probe' && detail.video) {
    const video = detail.video;
    return [`${video.width}×${video.height}, ${Math.round(video.fps)} fps, `
      + `${fmtDuration(video.duration_s)}`, null];
  }
  if (stage === 'detect' && detail.frames_total) {
    return [`${detail.frames_done} of ${detail.frames_total} frames`
      + `${detail.fps ? ` · ${detail.fps.toFixed(1)} frames/s` : ''}`,
    detail.frames_done / detail.frames_total];
  }
  if (stage === 'track' && detail.n_tracks !== undefined) {
    return [`${detail.n_tracks} bird${detail.n_tracks === 1 ? '' : 's'} tracked`, null];
  }
  if (stage === 'clips' && detail.n_tracklets !== undefined) {
    return [`${detail.n_tracklets} clip${detail.n_tracklets === 1 ? '' : 's'}`, null];
  }
  if (stage === 'classify' && detail.clips_total) {
    return [`${detail.clips_done} of ${detail.clips_total} clips`
      + `${detail.clips_per_s ? ` · ${detail.clips_per_s.toFixed(1)} clips/s` : ''}`,
    detail.clips_done / detail.clips_total];
  }
  return [status.message || '', null];
}

/** Display name of the model a step uses, for the job being watched. */
function stepModel(kind) {
  const job = state.run?.job || {};
  const config = state.config || {};
  if (kind === 'tracker') return job.tracker || config.default_tracker || 'sort';
  if (kind === 'detector') {
    const id = job.detector_model || config.default_detector;
    const model = (config.detector_models || []).find((item) => item.id === id);
    return model ? detectorName(model) : id || '';
  }
  if (kind === 'action') {
    const id = job.action_model || config.default_action_model;
    const model = (config.action_models || []).find((item) => item.id === id);
    return model ? model.description.split(',')[0] : id || '';
  }
  return '';
}

/** Say which step the run is on, with the model doing it and its progress. */
function renderRunSteps(status) {
  const stage = status ? (STAGE_STEP[status.stage] || status.stage) : 'probe';
  const index = RUN_STEPS.findIndex(([key]) => key === stage);
  const line = $('#run-step');
  line.replaceChildren();
  if (index < 0) return;
  const [, title, kind] = RUN_STEPS[index];

  const count = document.createElement('span');
  count.className = 'run-step-count';
  count.textContent = `Step ${index + 1} of ${RUN_STEPS.length}`;
  const name = document.createElement('strong');
  name.textContent = title;
  line.append(count, ' ', name);
  const model = kind ? stepModel(kind) : '';
  if (model) {
    const chip = document.createElement('span');
    chip.className = 'run-step-model';
    chip.textContent = model;
    line.append(' ', chip);
  }
  const [text] = !status || ['loading', 'queued', 'download'].includes(status.stage)
    ? [status?.message || '']
    : stepDetail(status.stage, status);
  if (text) {
    const detail = document.createElement('span');
    detail.className = 'run-step-detail';
    detail.textContent = text;
    line.append(detail);
  }
}

async function loadResult(jobId) {
  try {
    const result = await api(`/jobs/${jobId}/result`);
    state.result = result;
    state.jobId = jobId;
    // Reveal the section *before* drawing: canvases measure clientWidth, which is 0
    // while the parent is hidden, and would render blank at the wrong size.
    showScreen('results');
    renderResults(result);
  } catch (error) {
    $('#running-title').textContent = 'Could not load results';
    $('#running-message').textContent = error.message;
  }
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

function renderResults(result) {
  configureGroups(result.metrics.behaviour_groups || {});
  const metrics = result.metrics || {};
  renderRunNotes(result);
  renderKpis(result, metrics);
  setupPlayer(result);
  renderLegend();
  drawStackTimeline();
  drawBirdTimeline();
  renderBudget(metrics);
  renderPopulation(metrics);
  setupHeatLayer(result);
  renderBouts(metrics);
  renderExports();
  renderParams(result);
}

/** The run's warnings, and what went wrong after it (exports, the annotated video). */
function renderRunNotes(result) {
  const box = $('#run-notes');
  const show = (problems) => {
    const notes = [...(result.warnings || []), ...problems];
    box.hidden = notes.length === 0;
    if (!notes.length) return;
    const title = document.createElement('strong');
    title.textContent = 'Notes on this run';
    const list = document.createElement('ul');
    for (const note of notes) list.appendChild(document.createElement('li')).textContent = note;
    const body = document.createElement('div');
    body.append(title, list);
    box.replaceChildren(body);
  };
  show([]);
  const jobId = state.jobId;
  api(`/jobs/${jobId}`)
    .then((status) => { if (state.jobId === jobId) show(status.problems || []); })
    .catch(() => { /* the warnings alone are shown */ });
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function renderKpis(result, metrics) {
  const budget = metrics.time_budget || {};
  const population = metrics.population || {};

  const tiles = [
    {
      label: 'Birds tracked',
      value: (result.tracks || []).length,
      note: `${population.mean ?? 0} on average in frame`,
    },
    {
      label: 'Classified windows',
      value: (result.predictions || []).length,
      note: 'model predictions across tracks',
    },
    {
      label: 'Confident observation',
      value: fmtDuration(budget.confident_bird_seconds || 0),
      note: 'bird-time above the confidence cutoff',
    },
    {
      label: 'Observed',
      value: fmtDuration(budget.total_bird_seconds || 0),
      note: `of bird-time · ${fmtPct(budget.uncertain_share || 0)} uncertain`,
    },
  ];

  $('#kpi-row').innerHTML = tiles.map((tile) => {
    return `<div class="kpi">
      <div class="kpi-label">${tile.label}</div>
      <div class="kpi-value">${tile.value}</div>
      <div class="kpi-note">${tile.note}</div>
    </div>`;
  }).join('');
}

// ---------------------------------------------------------------------------
// Player
// ---------------------------------------------------------------------------

function setupPlayer(result) {
  const player = $('#player');
  $('#player-roi-hint').hidden = !result.params?.roi;
  // renderResults() runs again for every result loaded; reloading the source then would
  // restart playback and lose the annotated choice, so the video is only (re)pointed at a job
  // when the job itself changes.
  if (player._jobId !== state.jobId) {
    player._jobId = state.jobId;
    $('#overlay-switch').checked = false;
    player.src = `/api/jobs/${state.jobId}/video`;
  }
  buildOverlayIndex(result);

  api(`/jobs/${state.jobId}`).then((status) => {
    const wrap = $('#overlay-switch-wrap');
    wrap.hidden = !status.has_overlay;
    if (status.has_overlay) {
      $('#overlay-switch').onchange = (event) => {
        const time = player.currentTime;
        const resume = !player.paused && !player.ended;
        stopOverlayLoop();
        player.src = `/api/jobs/${state.jobId}/video?annotated=${event.target.checked}`;
        player.addEventListener('loadedmetadata', () => {
          player.currentTime = Math.min(time, player.duration || time);
          if (resume) player.play().catch(() => { /* browser may require user input */ });
          drawPlayerOverlay();
        }, { once: true });
      };
    }
  }).catch(() => { /* status unavailable */ });

  // renderResults() runs again for every result loaded, so listeners are attached once.
  if (player._wired) {
    drawPlayerOverlay();
    return;
  }
  player._wired = true;

  player.addEventListener('timeupdate', () => {
    drawStackTimeline();
    drawBirdTimeline();
    drawPlayerOverlay();
  });
  // `timeupdate` fires only ~4×/s — too coarse for boxes that must sit on a moving
  // bird, so playback drives its own frame loop and the discrete events cover the
  // states where no loop is running.
  player.addEventListener('play', startOverlayLoop);
  ['pause', 'seeked', 'loadedmetadata', 'loadeddata', 'ended'].forEach((event) => {
    player.addEventListener(event, drawPlayerOverlay);
  });
  $('#tracks-switch').addEventListener('change', drawPlayerOverlay);
  $('#routes-switch').addEventListener('change', drawPlayerOverlay);
  $('#heat-switch').addEventListener('change', () => {
    updateLayerControls();
    drawPlayerOverlay();
  });
  wireLayerPointer();

  // The SVG charts are drawn at a measured pixel width, so unlike the canvases they do
  // not simply re-flow — they have to be rebuilt when the column width changes. Guarded
  // on the width actually changing because mobile browsers fire `resize` every time the
  // URL bar retracts, and rebuilding four charts on a scroll gesture is visible jank.
  let lastWidth = window.innerWidth;
  window.addEventListener('resize', debounce(() => {
    drawStackTimeline();
    drawBirdTimeline();
    drawPlayerOverlay();
    if (window.innerWidth !== lastWidth) {
      lastWidth = window.innerWidth;
      redrawCharts();
    }
  }, 120));
  if ('ResizeObserver' in window) {
    player._overlayObserver = new ResizeObserver(drawPlayerOverlay);
    player._overlayObserver.observe(player);
  }
}

/** Re-measure and rebuild the four SVG charts. Cheap enough to run on a resize. */
function redrawCharts() {
  if (!state.result) return;
  const metrics = state.result.metrics || {};
  // A container swapped out for its table view has no box to measure; leave it alone
  // rather than redrawing it against a fallback width it would then keep.
  if ($('#chart-budget').clientWidth) renderBudget(metrics);
  renderPopulation(metrics);
  renderBouts(metrics);
}

/** Pixel width to draw an SVG chart at.
 *
 * The chart fills its column rather than sitting at a fixed size, so it stays sharp
 * instead of being scaled by `max-width: 100%`. The floor stops the fixed label
 * gutters from swallowing the plot on a very narrow phone — below it the CSS scales
 * the chart down, which is still better than an unreadably short bar.
 */
function chartWidth(container, fallback = 460) {
  return Math.max(container.clientWidth || fallback, 260);
}

function debounce(fn, ms) {
  let handle;
  return (...args) => { clearTimeout(handle); handle = setTimeout(() => fn(...args), ms); };
}

function seekTo(seconds) {
  const player = $('#player');
  if (Number.isFinite(seconds)) player.currentTime = Math.max(0, seconds);
}

function setFocusTrack(trackId) {
  state.focusTrack = trackId;
  const chip = $('#focus-chip');
  if (trackId === null) {
    chip.hidden = true;
  } else {
    chip.hidden = false;
    chip.innerHTML = `Following bird #${trackId} <button type="button" aria-label="Clear">×</button>`;
    chip.querySelector('button').onclick = () => setFocusTrack(null);
  }
  if (state.overlay) state.overlay.hover = null;
  drawBirdTimeline();
  drawPlayerOverlay();
  renderBudget(state.result.metrics);
}

// ---------------------------------------------------------------------------
// Track overlay on the video
//
// The result already carries every track's box history and every classified window,
// so the boxes are drawn live on a canvas over the player rather than requiring the
// pre-rendered annotated file. Nothing is re-encoded and seeking stays instant.
// ---------------------------------------------------------------------------

/** Index tracks and predictions for time lookup during playback. */
function buildOverlayIndex(result) {
  const tracks = new Map();
  for (const track of result.tracks || []) {
    const rows = track.boxes || [];
    if (!rows.length) continue;
    // Each row is [t, x1, y1, x2, y2] at a frame the detector actually ran on.
    tracks.set(track.id, {
      times: Float64Array.from(rows, (row) => row[0]),
      rows,
      start: track.start_s,
      end: track.end_s,
    });
  }

  // Each moment of a track belongs to one clip, by the rule the time budget uses.
  state.overlay = { tracks, predictions: behaviourIndex(result.predictions || []) };
}

/** Index of the last entry at or before `t`, or -1. */
function lastAtOrBefore(times, t) {
  let low = 0;
  let high = times.length - 1;
  let found = -1;
  while (low <= high) {
    const mid = (low + high) >> 1;
    if (times[mid] <= t) { found = mid; low = mid + 1; } else { high = mid - 1; }
  }
  return found;
}

/**
 * Box for one track at time `t`, in source-video pixels, or null when absent.
 *
 * The detector runs on a stride, so observations are sparse; boxes between them are
 * linearly interpolated, and nothing is extrapolated beyond the track's own span. This
 * matches what render_overlay() does server-side, so the two views agree.
 */
function boxAt(entry, t) {
  if (t < entry.start || t > entry.end) return null;
  const index = lastAtOrBefore(entry.times, t);
  if (index < 0) return null;

  const a = entry.rows[index];
  if (index === entry.rows.length - 1) return [a[1], a[2], a[3], a[4]];

  const b = entry.rows[index + 1];
  const span = b[0] - a[0];
  if (span <= 0) return [a[1], a[2], a[3], a[4]];

  const k = (t - a[0]) / span;
  return [
    a[1] + (b[1] - a[1]) * k,
    a[2] + (b[2] - a[2]) * k,
    a[3] + (b[3] - a[3]) * k,
    a[4] + (b[4] - a[4]) * k,
  ];
}

/** The classified window covering `t` for one track, or null between windows. */
/**
 * The confident behaviour to draw on a track at `t`, or null. A moment that belongs to an
 * uncertain clip shows nothing: an uncertain result is the absence of a finding, and
 * painting one on the footage invites it to be read as a behaviour that was observed. It
 * stays in the timelines and the budget, reported as uncertain time.
 */
function predictionAt(trackId, t) {
  const prediction = behaviourAt(state.overlay.predictions, trackId, t);
  return prediction && !prediction.uncertain ? prediction : null;
}

/**
 * Where the video actually sits inside its element.
 *
 * A <video> letterboxes its content, so the element box is not the picture. Boxes are
 * in source pixels and have to be mapped through the same contain-fit.
 */
function videoFit(player, canvas) {
  const sourceWidth = player.videoWidth || (state.result && state.result.video.width);
  const sourceHeight = player.videoHeight || (state.result && state.result.video.height);
  // The video is the only layout authority. Reading dimensions back from a canvas whose
  // backing store we mutate can create a resize feedback loop and stretch the page.
  const boxWidth = player.clientWidth;
  const boxHeight = player.clientHeight;
  if (!sourceWidth || !sourceHeight || !boxWidth || !boxHeight) return null;

  const stageRect = player.parentElement.getBoundingClientRect();
  const playerRect = player.getBoundingClientRect();
  canvas.style.left = `${playerRect.left - stageRect.left}px`;
  canvas.style.top = `${playerRect.top - stageRect.top}px`;
  canvas.style.width = `${boxWidth}px`;
  canvas.style.height = `${boxHeight}px`;

  const scale = Math.min(boxWidth / sourceWidth, boxHeight / sourceHeight);
  return {
    scale,
    offsetX: (boxWidth - sourceWidth * scale) / 2,
    offsetY: (boxHeight - sourceHeight * scale) / 2,
    width: boxWidth,
    height: boxHeight,
  };
}

function startOverlayLoop() {
  if (state.overlayFrame !== null) return;
  const step = () => {
    drawPlayerOverlay();
    const player = $('#player');
    state.overlayFrame = (player && !player.paused && !player.ended)
      ? requestAnimationFrame(step)
      : null;
  };
  state.overlayFrame = requestAnimationFrame(step);
}

function stopOverlayLoop() {
  if (state.overlayFrame !== null) cancelAnimationFrame(state.overlayFrame);
  state.overlayFrame = null;
}

function drawActionBox(ctx, box, trackId, prediction, fit, focused, opacity) {
  const colour = colourFor(prediction.label);
  const x = fit.offsetX + box[0] * fit.scale;
  const y = fit.offsetY + box[1] * fit.scale;
  const width = Math.max(1, (box[2] - box[0]) * fit.scale);
  const height = Math.max(1, (box[3] - box[1]) * fit.scale);

  // Dark under-stroke gives the action outline contrast on both bright and dark footage.
  ctx.globalAlpha = opacity * 0.65;
  ctx.strokeStyle = '#000000';
  ctx.lineWidth = focused ? 6 : 5;
  ctx.strokeRect(x, y, width, height);
  ctx.globalAlpha = opacity;
  ctx.strokeStyle = colour;
  ctx.lineWidth = focused ? 3 : 2;
  ctx.strokeRect(x, y, width, height);

  // Confidence is visible both numerically and as a short bar along the box edge.
  const confidence = Math.max(0, Math.min(1, Number(prediction.confidence) || 0));
  ctx.fillStyle = colour;
  ctx.fillRect(x, y + height - 3, width * confidence, 3);

  const text = `#${trackId}  ${prettyLabel(prediction.label)}  ${Math.round(confidence * 100)}%`;
  const textWidth = ctx.measureText(text).width;
  const labelX = Math.max(0, Math.min(x, fit.width - textWidth - 10));
  const labelY = y > 19 ? y - 5 : Math.min(y + height + 16, fit.height - 3);
  ctx.fillStyle = colour;
  ctx.fillRect(labelX, labelY - 13, textWidth + 10, 17);
  ctx.fillStyle = contrastText(colour);
  ctx.fillText(text, labelX + 5, labelY);
}

/** Draw the saved analysis region in the displayed picture, excluding letterboxing. */
/** A saved region as `{x, y}` points: polygon points, or an older result's rectangle. */
function savedRegion(roi) {
  if (!Array.isArray(roi) || !roi.length) return null;
  if (typeof roi[0] === 'number') {
    const [x1, y1, x2, y2] = roi;
    return [{ x: x1, y: y1 }, { x: x2, y: y1 }, { x: x2, y: y2 }, { x: x1, y: y2 }];
  }
  return roi.map(([x, y]) => ({ x, y }));
}

function drawPlayerRoi(ctx, roi, fit) {
  const points = savedRegion(roi);
  if (!points) return;
  const pictureWidth = fit.width - 2 * fit.offsetX;
  const pictureHeight = fit.height - 2 * fit.offsetY;

  ctx.save();
  ctx.globalAlpha = 1;
  ctx.beginPath();
  points.forEach(({ x, y }, index) => {
    const px = fit.offsetX + x * pictureWidth;
    const py = fit.offsetY + y * pictureHeight;
    if (index) ctx.lineTo(px, py);
    else ctx.moveTo(px, py);
  });
  ctx.closePath();
  // A dark under-stroke keeps the region visible over pale birds and bright litter.
  ctx.strokeStyle = '#000000';
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.strokeStyle = '#67e8f9';
  ctx.lineWidth = 2;
  ctx.setLineDash([8, 5]);
  ctx.stroke();
  ctx.restore();
}

function drawPlayerOverlay() {
  const canvas = $('#player-overlay');
  const player = $('#player');
  if (!canvas || !player || !state.overlay || !state.result) return;

  const fit = videoFit(player, canvas);
  state.overlay.fit = fit;
  if (!fit) return;

  const ratio = window.devicePixelRatio || 1;
  const backingWidth = Math.round(fit.width * ratio);
  const backingHeight = Math.round(fit.height * ratio);
  // Changing width/height clears the canvas and can trigger layout work. Only resize
  // when the displayed video actually changed size or moved between pixel densities.
  if (canvas.width !== backingWidth || canvas.height !== backingHeight) {
    canvas.width = backingWidth;
    canvas.height = backingHeight;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, fit.width, fit.height);

  if (heatShown()) drawHeatLayer(ctx, fit);
  drawPlayerRoi(ctx, state.result.params?.roi, fit);
  if ($('#routes-switch').checked) {
    // Faded while one bird is followed, so its own route stands out.
    ctx.globalAlpha = state.focusTrack !== null ? 0.35 : 1;
    ctx.drawImage(videoRoutes(fit, ratio).canvas, 0, 0, fit.width, fit.height);
    ctx.globalAlpha = 1;
    if (state.overlay.hover) drawRouteHighlight(ctx, state.overlay.hover, fit);
  }
  if (!$('#tracks-switch').checked) return;

  const t = player.currentTime;
  if (!Number.isFinite(t)) return;

  ctx.font = '700 11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textBaseline = 'alphabetic';

  const followed = state.focusTrack !== null ? state.overlay.tracks.get(state.focusTrack) : null;
  if (followed) drawWholeRoute(ctx, state.focusTrack, t, fit);

  // The downloaded annotated video already burns markers and action boxes into its frames,
  // so none are drawn over that version.
  if ($('#overlay-switch').checked) return;
  for (const [trackId, entry] of state.overlay.tracks) {
    const box = boxAt(entry, t);
    if (!box) continue;
    const focused = state.focusTrack === trackId;
    const opacity = state.focusTrack !== null && !focused ? 0.22 : 1;
    const prediction = predictionAt(trackId, t);
    if (prediction) drawActionBox(ctx, box, trackId, prediction, fit, focused, opacity);
    // Every tracked bird gets a marker, classified or not, so each detection shows.
    drawTrackMarker(ctx, box, trackId, fit, opacity);
  }
  ctx.globalAlpha = 1;
}

/** A square at the centre of a tracked bird's box, in its track's colour. */
function drawTrackMarker(ctx, box, trackId, fit, opacity) {
  const size = 8;
  const x = Math.round(fit.offsetX + ((box[0] + box[2]) / 2) * fit.scale);
  const y = Math.round(fit.offsetY + ((box[1] + box[3]) / 2) * fit.scale);
  // The dark under-square keeps pale colours visible over litter and white plumage.
  ctx.globalAlpha = opacity * 0.6;
  ctx.fillStyle = '#000000';
  ctx.fillRect(x - size / 2 - 1, y - size / 2 - 1, size + 2, size + 2);
  ctx.globalAlpha = opacity;
  ctx.fillStyle = trackColour(trackId);
  ctx.fillRect(x - size / 2, y - size / 2, size, size);
  ctx.globalAlpha = 1;
}

// ---------------------------------------------------------------------------
// Timelines (canvas — thousands of segments render poorly as DOM)
// ---------------------------------------------------------------------------

function prepareCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.height / (canvas._ratio || 1);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  canvas.style.height = `${height}px`;
  canvas._ratio = ratio;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

/** Stacked composition of behaviour groups over video time. */
function drawStackTimeline() {
  const canvas = $('#timeline-stack');
  if (!canvas.clientWidth || !state.result) return;
  const timeline = state.result.metrics.timeline;
  const duration = state.result.video.duration_s;
  const { ctx, width, height } = prepareCanvas(canvas);

  const padBottom = 18;
  const plotHeight = height - padBottom;
  ctx.fillStyle = cssVar('--surface-2');
  ctx.fillRect(0, 0, width, plotHeight);

  if (timeline && timeline.bins.length) {
    const binWidth = (timeline.bin_seconds / duration) * width;
    timeline.bins.forEach((bin) => {
      const total = bin.seconds.reduce((a, b) => a + b, 0);
      if (total <= 0) return;
      const x = (bin.t / duration) * width;

      // Aggregate the 15 classes into the six coloured groups.
      const byGroup = new Map();
      timeline.classes.forEach((label, index) => {
        const value = bin.seconds[index];
        if (value <= 0) return;
        const key = label === 'uncertain' ? 'uncertain' : (groupOf(label) || 'ungrouped');
        byGroup.set(key, (byGroup.get(key) || 0) + value);
      });

      let y = plotHeight;
      const order = [...Object.keys(GROUP_SLOT), 'uncertain'];
      order.forEach((group) => {
        const value = byGroup.get(group);
        if (!value) return;
        const segment = (value / total) * plotHeight;
        ctx.fillStyle = group === 'uncertain'
          ? cssVar('--series-none')
          : cssVar(`--series-${GROUP_SLOT[group]}`);
        // 2px surface gap between stacked segments, never a stroke.
        ctx.fillRect(x, y - segment, Math.max(1, binWidth - 1), Math.max(0, segment - 2));
        y -= segment;
      });
    });
  } else {
    ctx.fillStyle = cssVar('--text-muted');
    ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText('No classified behaviour to show', 10, plotHeight / 2);
  }

  drawTimeAxis(ctx, width, plotHeight, height, duration);
  drawPlayhead(ctx, width, plotHeight, duration);
}

/** One row per tracked bird, coloured by behaviour group. */
function drawBirdTimeline() {
  const canvas = $('#timeline-birds');
  if (!canvas.clientWidth || !state.result) return;
  const duration = state.result.video.duration_s;
  // Each clip's share of time, as the budget counts it, so overlapping clips do not paint
  // over each other.
  const byTrack = state.overlay?.predictions || behaviourIndex(state.result.predictions || []);
  const trackIds = Array.from(byTrack.keys()).sort((a, b) => a - b);

  // Each row is a tap target — "click a row to follow that bird" — so a finger gets a
  // taller row than a mouse pointer does.
  const rowHeight = window.matchMedia('(pointer: coarse)').matches ? 24 : 14;
  const padBottom = 18;
  const desired = Math.max(60, trackIds.length * rowHeight) + padBottom;
  canvas.height = desired * (canvas._ratio || 1);
  const { ctx, width, height } = prepareCanvas(canvas);
  const plotHeight = height - padBottom;

  canvas._rows = [];

  if (!trackIds.length) {
    ctx.fillStyle = cssVar('--text-muted');
    ctx.font = '12px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText('No individual birds were classified in this video', 10, 26);
    return;
  }

  trackIds.forEach((trackId, index) => {
    const y = index * rowHeight;
    const dimmed = state.focusTrack !== null && state.focusTrack !== trackId;
    canvas._rows.push({ trackId, y, height: rowHeight });

    ctx.fillStyle = cssVar('--surface-2');
    ctx.fillRect(0, y + 1, width, rowHeight - 3);

    ctx.globalAlpha = dimmed ? 0.25 : 1;
    byTrack.get(trackId).forEach(({ p, start, end }) => {
      const x1 = (start / duration) * width;
      const x2 = (end / duration) * width;
      ctx.fillStyle = colourFor(p.label);
      ctx.fillRect(x1, y + 1, Math.max(1.5, x2 - x1 - 1), rowHeight - 3);
    });
    ctx.globalAlpha = 1;

    if (state.focusTrack === trackId) {
      ctx.strokeStyle = cssVar('--text-primary');
      ctx.lineWidth = 1;
      ctx.strokeRect(0.5, y + 0.5, width - 1, rowHeight - 2);
    }
  });

  drawTimeAxis(ctx, width, plotHeight, height, duration);
  drawPlayhead(ctx, width, plotHeight, duration);
}

function drawTimeAxis(ctx, width, plotHeight, height, duration) {
  const targetTicks = Math.max(2, Math.floor(width / 90));
  const step = niceStep(duration / targetTicks);
  ctx.strokeStyle = cssVar('--border');
  ctx.fillStyle = cssVar('--text-muted');
  ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.lineWidth = 1;
  for (let t = 0; t <= duration; t += step) {
    const x = (t / duration) * width;
    ctx.beginPath();
    ctx.moveTo(Math.round(x) + 0.5, plotHeight);
    ctx.lineTo(Math.round(x) + 0.5, plotHeight + 4);
    ctx.stroke();
    ctx.fillText(fmtTime(t), Math.min(x + 3, width - 30), height - 5);
  }
}

function drawPlayhead(ctx, width, plotHeight, duration) {
  const player = $('#player');
  if (!player || !Number.isFinite(player.currentTime) || !duration) return;
  const x = (player.currentTime / duration) * width;
  ctx.strokeStyle = cssVar('--text-primary');
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x, 0);
  ctx.lineTo(x, plotHeight);
  ctx.stroke();
}

function niceStep(raw) {
  const candidates = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600];
  return candidates.find((c) => c >= raw) || 3600;
}

// Timeline interaction: click to seek, click a bird row to follow it.
['#timeline-stack', '#timeline-birds'].forEach((selector) => {
  const canvas = $(selector);
  canvas.addEventListener('click', (event) => {
    if (!state.result) return;
    const rect = canvas.getBoundingClientRect();
    const fraction = (event.clientX - rect.left) / rect.width;
    seekTo(fraction * state.result.video.duration_s);

    if (selector === '#timeline-birds' && canvas._rows) {
      const y = event.clientY - rect.top;
      const row = canvas._rows.find((r) => y >= r.y && y < r.y + r.height);
      if (row) setFocusTrack(state.focusTrack === row.trackId ? null : row.trackId);
    }
  });

  canvas.addEventListener('mousemove', (event) => {
    if (!state.result) return;
    const rect = canvas.getBoundingClientRect();
    const time = ((event.clientX - rect.left) / rect.width) * state.result.video.duration_s;

    if (selector === '#timeline-birds' && canvas._rows) {
      const y = event.clientY - rect.top;
      const row = canvas._rows.find((r) => y >= r.y && y < r.y + r.height);
      if (row) {
        // The clip the row shows at this moment, by the budget's rule.
        const hit = state.overlay && behaviourAt(state.overlay.predictions, row.trackId, time);
        if (hit) {
          showTooltip(event, `Bird #${hit.track_id}`, [
            ['Behaviour', prettyLabel(hit.label)],
            ['Confidence', hit.confidence.toFixed(2)],
            ['Time', `${fmtTime(hit.start_s)}–${fmtTime(hit.end_s)}`],
          ]);
          return;
        }
      }
    }
    hideTooltip();
  });
  canvas.addEventListener('mouseleave', hideTooltip);
});

function showTooltip(event, title, rows) {
  const tooltip = $('#timeline-tooltip');
  tooltip.innerHTML = `<div class="tt-title">${escapeHtml(title)}</div>` +
    rows.map(([k, v]) => `<div class="tt-row"><span>${k}</span><strong>${escapeHtml(String(v))}</strong></div>`).join('');
  tooltip.hidden = false;
  const offset = 14;
  const rect = tooltip.getBoundingClientRect();
  let left = event.clientX + offset;
  if (left + rect.width > window.innerWidth) left = event.clientX - rect.width - offset;
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${Math.min(event.clientY + offset, window.innerHeight - rect.height - 8)}px`;
}

function hideTooltip() { $('#timeline-tooltip').hidden = true; }

function renderLegend() {
  const items = Object.entries(GROUP_LABEL).map(([group, label]) => ({
    label, colour: cssVar(`--series-${GROUP_SLOT[group]}`),
  }));
  items.push({ label: 'Uncertain', colour: cssVar('--series-none') });
  $('#legend-groups').innerHTML = items.map((item) =>
    `<span class="legend-item">
       <span class="legend-swatch" style="background:${item.colour}"></span>${escapeHtml(item.label)}
     </span>`).join('');
}

// ---------------------------------------------------------------------------
// Charts (hand-rolled SVG — no external libraries, works offline)
// ---------------------------------------------------------------------------

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  return el;
}

function emptyChart(container, message) {
  container.innerHTML = `<p class="hint" style="padding:22px 0">${message}</p>`;
}

/** Horizontal bars: behaviour share. Colour carries the group, length the magnitude. */
function renderBudget(metrics) {
  const container = $('#chart-budget');
  const budget = metrics.time_budget || {};
  let entries = Object.entries(budget.by_class || {});

  // When a bird is focused, show that bird's budget instead of the flock's.
  if (state.focusTrack !== null) {
    const bird = (metrics.per_bird || {})[state.focusTrack];
    if (bird) {
      entries = Object.entries(bird.by_class).map(([k, v]) => [k, { share: v, seconds: 0, n_windows: 0 }]);
    }
  }
  entries = entries.filter(([, v]) => v.share > 0).sort((a, b) => b[1].share - a[1].share);

  if (!entries.length) {
    emptyChart(container, 'No behaviours were classified.');
    $('#table-budget').innerHTML = '';
    return;
  }

  const rowHeight = 26;
  const barHeight = 16;           // thin marks; well under the 24px cap
  const width = chartWidth(container);
  // Narrow columns give the gutters back to the bars: the longest behaviour name
  // ("Litter scratching") still fits the compact gutter at the smaller type size.
  const compact = width < 380;
  const fontSize = compact ? 11 : 12;
  const labelWidth = compact ? 108 : 132;
  const valueWidth = compact ? 46 : 54;
  const plotWidth = width - labelWidth - valueWidth;
  const height = entries.length * rowHeight + 8;
  const max = Math.max(...entries.map(([, v]) => v.share));

  const svg = svgEl('svg', { width, height, viewBox: `0 0 ${width} ${height}`, role: 'img' });
  svg.setAttribute('aria-label', 'Share of observed bird-time per behaviour');

  entries.forEach(([label, values], index) => {
    const y = index * rowHeight + 4;
    const barWidth = Math.max(2, (values.share / max) * plotWidth);
    const colour = colourFor(label);

    const text = svgEl('text', {
      x: labelWidth - 10, y: y + barHeight / 2 + 4, 'text-anchor': 'end',
      fill: cssVar('--text-secondary'), 'font-size': fontSize,
    });
    text.textContent = prettyLabel(label);
    svg.appendChild(text);

    // 4px rounded data-end, square at the baseline.
    const bar = svgEl('path', {
      d: roundedBarPath(labelWidth, y, barWidth, barHeight, 4),
      fill: colour,
    });
    bar.appendChild(svgEl('title')).textContent =
      `${prettyLabel(label)} — ${fmtPct(values.share)}` +
      (values.seconds ? ` (${values.seconds.toFixed(0)} bird-seconds, ${values.n_windows} clips)` : '');
    svg.appendChild(bar);

    const value = svgEl('text', {
      x: labelWidth + barWidth + 8, y: y + barHeight / 2 + 4,
      fill: cssVar('--text-primary'), 'font-size': fontSize,
      'font-family': 'ui-monospace, monospace',
    });
    value.textContent = fmtPct(values.share);
    svg.appendChild(value);
  });

  container.innerHTML = '';
  container.appendChild(svg);
  buildBudgetTable(entries);
}

/** Bar with rounded corners on the data-end only, square against the baseline. */
function roundedBarPath(x, y, width, height, radius) {
  const r = Math.min(radius, width);
  return `M${x},${y} H${x + width - r} Q${x + width},${y} ${x + width},${y + r} ` +
         `V${y + height - r} Q${x + width},${y + height} ${x + width - r},${y + height} H${x} Z`;
}

function buildBudgetTable(entries) {
  const rows = entries.map(([label, values]) => `
    <tr>
      <td><span class="swatch-cell">
        <span class="legend-swatch" style="background:${colourFor(label)}"></span>
        ${escapeHtml(prettyLabel(label))}</span></td>
      <td>${escapeHtml(GROUP_LABEL[groupOf(label)] || '—')}</td>
      <td class="num">${fmtPct(values.share)}</td>
      <td class="num">${values.seconds ? values.seconds.toFixed(0) : '—'}</td>
      <td class="num">${values.n_windows || '—'}</td>
    </tr>`).join('');
  $('#table-budget').innerHTML = `<table>
    <thead><tr><th>Behaviour</th><th>Group</th><th class="num">Share</th>
    <th class="num">Bird-seconds</th><th class="num">Clips</th></tr></thead>
    <tbody>${rows}</tbody></table>`;
}

$('[data-toggle-table="budget"]').addEventListener('click', (event) => {
  const table = $('#table-budget');
  const chart = $('#chart-budget');
  const showTable = table.hidden;
  table.hidden = !showTable;
  chart.hidden = showTable;
  event.target.textContent = showTable ? 'Chart' : 'Table';
  // The chart could not be measured while it was hidden, so any resize that happened in
  // the meantime left it at a stale width. Redraw it now that it has a box again.
  if (!showTable && state.result) renderBudget(state.result.metrics || {});
});

/** Single-series line: birds detected per frame. No legend — the title names it. */
function renderPopulation(metrics) {
  const container = $('#chart-population');
  const series = (metrics.population || {}).series || [];
  if (series.length < 2) {
    emptyChart(container, 'Not enough frames to plot a count.');
    return;
  }

  const width = chartWidth(container);
  const height = 220;
  const pad = { top: 12, right: 14, bottom: 26, left: 38 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxTime = series[series.length - 1][0] || 1;
  const maxCount = Math.max(...series.map((d) => d[1]), 1);
  const yMax = niceCeil(maxCount);

  const x = (t) => pad.left + (t / maxTime) * plotW;
  const y = (v) => pad.top + plotH - (v / yMax) * plotH;

  const svg = svgEl('svg', { width, height, viewBox: `0 0 ${width} ${height}`, role: 'img' });
  svg.setAttribute('aria-label', 'Number of birds detected over time');

  // Hairline, solid, recessive gridlines.
  for (let i = 0; i <= 4; i++) {
    const value = (yMax / 4) * i;
    const gy = y(value);
    svg.appendChild(svgEl('line', {
      x1: pad.left, x2: width - pad.right, y1: gy, y2: gy,
      stroke: cssVar('--border'), 'stroke-width': 1,
    }));
    const label = svgEl('text', {
      x: pad.left - 7, y: gy + 4, 'text-anchor': 'end',
      fill: cssVar('--text-muted'), 'font-size': 11,
    });
    label.textContent = Math.round(value);
    svg.appendChild(label);
  }

  // Fewer time labels on a narrow column, so they never collide or run off the edge.
  const xTicks = width < 340 ? 2 : 4;
  for (let i = 0; i <= xTicks; i++) {
    const t = (maxTime / xTicks) * i;
    // The first and last labels are anchored inward; centring them would hang half the
    // text outside the viewBox, where it is clipped.
    const anchor = i === 0 ? 'start' : (i === xTicks ? 'end' : 'middle');
    const label = svgEl('text', {
      x: x(t), y: height - 8, 'text-anchor': anchor,
      fill: cssVar('--text-muted'), 'font-size': 11,
    });
    label.textContent = fmtTime(t);
    svg.appendChild(label);
  }

  const points = series.map((d) => `${x(d[0]).toFixed(1)},${y(d[1]).toFixed(1)}`).join(' ');
  // Area wash at ~10% opacity beneath the line.
  svg.appendChild(svgEl('polygon', {
    points: `${pad.left},${y(0)} ${points} ${x(maxTime)},${y(0)}`,
    fill: cssVar('--series-1'), opacity: 0.1,
  }));
  svg.appendChild(svgEl('polyline', {
    points, fill: 'none', stroke: cssVar('--series-1'),
    'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round',
  }));

  // Direct-label the mean rather than every point.
  const mean = (metrics.population || {}).mean || 0;
  const meanY = y(mean);
  svg.appendChild(svgEl('line', {
    x1: pad.left, x2: width - pad.right, y1: meanY, y2: meanY,
    stroke: cssVar('--text-muted'), 'stroke-width': 1, opacity: 0.7,
  }));
  // The label sits over the series, so it carries a surface backing to stay readable.
  const meanText = `mean ${mean}`;
  const labelWidth = meanText.length * 6 + 8;
  svg.appendChild(svgEl('rect', {
    x: width - pad.right - labelWidth, y: meanY - 16,
    width: labelWidth, height: 14, rx: 3, fill: cssVar('--surface-1'), opacity: 0.9,
  }));
  const meanLabel = svgEl('text', {
    x: width - pad.right - 4, y: meanY - 5, 'text-anchor': 'end',
    fill: cssVar('--text-secondary'), 'font-size': 11,
  });
  meanLabel.textContent = meanText;
  svg.appendChild(meanLabel);

  container.innerHTML = '';
  container.appendChild(svg);
}

function niceCeil(value) {
  const magnitude = 10 ** Math.floor(Math.log10(Math.max(value, 1)));
  return Math.ceil(value / magnitude) * magnitude;
}

// -- layers on the video: heat map and routes ---------------------------------------
//
// The video's own picture is the map: switches above the player lay a heat map of where
// birds spent their time, every bird's route, or both over the footage, under the live
// boxes. Following a bird draws its whole route, coloured by what it was doing. All of
// it is drawn from `result.tracks` and `result.predictions`, so any saved result has it.
//
// Each classified clip adds its share of bird-time — overlapping clips split as in the time
// budget — to the heat map as a soft spot centred on its box and sized from it, in a
// single-hue sequential ramp with a scale legend. The picker shows one behaviour's time
// instead of all of it, and the slider sets how far spots spread.

//: Source pixels per density bin. Coarse bins, smoothed and scaled up, look the same as
//: fine ones at a fraction of the work.
const HEAT_BIN = 8;
//: A clip's spot spreads (one Gaussian sigma) over this fraction of its bird's size, by
//: default; the Smoothing slider sets it from 0.1 to 1.
const HEAT_SPREAD = 0.3;
let heatSpread = HEAT_SPREAD;
const HEAT_RAMP = ['--seq-200', '--seq-300', '--seq-400', '--seq-500', '--seq-600', '--seq-700'];
//: The heat lies over moving footage, so it stays a little see-through even where hottest.
const HEAT_OPACITY = 0.85;
//: How near the pointer, in CSS pixels, a point of the followed bird's route counts as there.
const ROUTE_PICK_RADIUS = 14;
//: How near the pointer, in CSS pixels, a route has to pass to be picked.
const ROUTES_PICK_RADIUS = 8;
//: The video's own controls sit along the bottom of the player; the layers do not answer there.
const PLAYER_CONTROLS_HEIGHT = 48;

/** Prepare the heat map's clips and picker for a newly loaded result. */
function setupHeatLayer(result) {
  const effective = effectiveIntervals(result.predictions || []);
  const totals = new Map();
  for (const { p, seconds } of effective) {
    if (!p.uncertain) totals.set(p.label, (totals.get(p.label) || 0) + seconds);
  }
  const classes = result.model?.classes || [];
  const labels = [...totals.keys()].sort((a, b) => {
    const ia = classes.indexOf(a);
    const ib = classes.indexOf(b);
    return (ia < 0 ? 1e9 : ia) - (ib < 0 ? 1e9 : ib) || a.localeCompare(b);
  });
  // All bird-time is every tracked bird's, classified or not; a behaviour's comes from the
  // clips that labelled it, so it covers only the birds that had a clip classified.
  const step = (result.params?.detection_stride || 1) / (result.video?.fps || 25);
  const presence = presenceSpots(result.tracks || [], step, result.video?.duration_seconds || null);
  state.heat = { selected: '', effective, presence, cache: new Map() };
  const select = $('#heat-behaviour');
  select.replaceChildren(new Option('All tracked birds', ''));
  for (const label of labels) {
    select.add(new Option(`${prettyLabel(label)} (${fmtDuration(totals.get(label))})`, label));
  }
  select.value = '';
  $('#heat-picker').hidden = !labels.length;
  // Without a tracked bird there is nothing to map; the switch is kept for the next result.
  $('#heat-switch-wrap').hidden = !presence.length;
  updateLayerControls();
}

function heatShown() {
  return $('#heat-switch').checked && Boolean(state.heat?.presence.length);
}

/** Show the heat map's controls and grey the footage while the heat map is on. */
function updateLayerControls() {
  const on = heatShown();
  $('#heat-controls').hidden = !on;
  // The scene in grey, so the blue heat reads over any lighting.
  $('#player').classList.toggle('is-heat', on);
  if (!on) return;
  const behaviour = state.heat.selected;
  $('#heat-less').textContent = `less ${behaviour ? prettyLabel(behaviour).toLowerCase() : 'bird-time'}`;
  $('#heat-ramp').style.background = `linear-gradient(to right, transparent, ${HEAT_RAMP.map(cssVar).join(', ')})`;
}

function showSpread() {
  $('#heat-spread').value = String(heatSpread);
  $('#heat-spread-value').textContent = `${heatSpread.toFixed(2)} × bird`;
}
showSpread();

// Redraw at most once a frame while the slider is dragged; each spread is cached once drawn.
let spreadFrame = 0;
$('#heat-spread').addEventListener('input', (event) => {
  heatSpread = Number(event.target.value);
  showSpread();
  if (spreadFrame) return;
  spreadFrame = requestAnimationFrame(() => {
    spreadFrame = 0;
    drawPlayerOverlay();
  });
});

$('#heat-behaviour').addEventListener('change', (event) => {
  state.heat.selected = event.target.value;
  updateLayerControls();
  drawPlayerOverlay();
});

/**
 * Smoothed bird-time over the frame, for all clips or one behaviour's. Cached per choice.
 *
 * Each clip is a spot centred on its box, spread over `heatSpread` of the box's size, so a bird near
 * the camera covers more of the frame than one at the back. A spot's peak is its seconds
 * whatever its size, so the colour reads as time a bird spent there.
 */
function heatDensity(result, behaviour) {
  const key = `${behaviour}|${heatSpread}`;
  const cached = state.heat.cache.get(key);
  if (cached) return cached;
  const spots = behaviour ? state.heat.effective : state.heat.presence;
  const density = { ...activityDensity(spots, result.video.width, result.video.height, {
    behaviour, spread: heatSpread, bin: HEAT_BIN,
  }), image: null };
  state.heat.cache.set(key, density);
  return density;
}

function hexToRgb(hex) {
  const value = parseInt(hex.replace('#', ''), 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

/** The density as an image: light to dark blue, and transparent where there is little. */
function heatImage(density) {
  const ramp = HEAT_RAMP.map(cssVar);
  const key = ramp.join();
  // Kept with the density, and made again only if the theme changed the ramp.
  if (density.image?.key === key) return density.image.canvas;
  const stops = ramp.map(hexToRgb);
  const image = new ImageData(density.columns, density.rows);
  density.bins.forEach((value, i) => {
    const t = value / density.peak;
    if (t < 0.01) return;
    const position = t * (stops.length - 1);
    const k = Math.min(stops.length - 2, Math.floor(position));
    const f = position - k;
    for (let channel = 0; channel < 3; channel += 1) {
      image.data[4 * i + channel] = stops[k][channel] + f * (stops[k + 1][channel] - stops[k][channel]);
    }
    // Opacity rises from nothing, so the faint edge of the heat fades out instead of ending.
    image.data[4 * i + 3] = Math.round(255 * Math.min(0.88, 0.95 * t ** 0.6));
  });
  const canvas = document.createElement('canvas');
  canvas.width = density.columns;
  canvas.height = density.rows;
  canvas.getContext('2d').putImageData(image, 0, 0);
  density.image = { key, canvas };
  return canvas;
}

function drawHeatLayer(ctx, fit) {
  const density = heatDensity(state.result, state.heat.selected || '');
  if (!density.peak) return;
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.globalAlpha = HEAT_OPACITY;
  ctx.drawImage(heatImage(density), fit.offsetX, fit.offsetY,
    density.columns * HEAT_BIN * fit.scale, density.rows * HEAT_BIN * fit.scale);
  ctx.restore();
}

/**
 * Every track's route in CSS pixels, thinned to points at least a pixel and a half apart:
 * a bird that sits still for minutes would otherwise leave thousands of points on one spot.
 */
function thinnedRoutes(sx, sy) {
  const routes = [];
  for (const [trackId, entry] of state.overlay?.tracks || []) {
    const xy = [];
    let lastX = -Infinity;
    let lastY = -Infinity;
    entry.rows.forEach((row, index) => {
      const x = ((row[1] + row[3]) / 2) * sx;
      const y = ((row[2] + row[4]) / 2) * sy;
      if (Math.hypot(x - lastX, y - lastY) >= 1.5 || index === entry.rows.length - 1) {
        xy.push(x, y);
        lastX = x;
        lastY = y;
      }
    });
    routes.push({ trackId, entry, xy, colour: trackColour(trackId) });
  }
  return routes;
}

function traceRoute(ctx, xy) {
  ctx.beginPath();
  ctx.moveTo(xy[0], xy[1]);
  for (let i = 2; i < xy.length; i += 2) ctx.lineTo(xy[i], xy[i + 1]);
  if (xy.length === 2) ctx.lineTo(xy[0] + 0.01, xy[1]);
}

/** Distance from (px, py) to the segment (ax, ay)-(bx, by). */
function segmentDistance(px, py, ax, ay, bx, by) {
  const dx = bx - ax;
  const dy = by - ay;
  const length = dx * dx + dy * dy;
  const k = length ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / length)) : 0;
  return Math.hypot(px - (ax + k * dx), py - (ay + k * dy));
}

/**
 * Every track's route over the displayed picture, drawn once per player size and kept:
 * the result does not change during playback, so each frame only copies it. The routes are
 * kept too, relative to the picture's corner, for the pointer to pick from.
 */
function videoRoutes(fit, ratio) {
  const key = [fit.width, fit.height, fit.scale, fit.offsetX, fit.offsetY, ratio].join('|');
  const cached = state.overlay.videoRoutes;
  if (cached?.key === key) return cached;
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(fit.width * ratio);
  canvas.height = Math.round(fit.height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.translate(fit.offsetX, fit.offsetY);
  const routes = thinnedRoutes(fit.scale, fit.scale);
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  // All the dark under-strokes first, so no route's backing covers another route.
  ctx.globalAlpha = 0.4;
  ctx.strokeStyle = '#000000';
  ctx.lineWidth = 3;
  for (const route of routes) {
    traceRoute(ctx, route.xy);
    ctx.stroke();
  }
  ctx.globalAlpha = 0.8;
  ctx.lineWidth = 1.5;
  for (const route of routes) {
    traceRoute(ctx, route.xy);
    ctx.strokeStyle = route.colour;
    ctx.stroke();
  }
  state.overlay.videoRoutes = { key, canvas, routes };
  return state.overlay.videoRoutes;
}

/** The route under the pointer, drawn thicker over the others. */
function drawRouteHighlight(ctx, route, fit) {
  ctx.save();
  ctx.translate(fit.offsetX, fit.offsetY);
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  traceRoute(ctx, route.xy);
  ctx.strokeStyle = '#000000';
  ctx.lineWidth = 6;
  ctx.stroke();
  ctx.strokeStyle = route.colour;
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.restore();
}

/** Points of one track's route, each with the behaviour window covering it, or null. Cached. */
function trackRoute(result, trackId) {
  const cache = state.overlay.routes || (state.overlay.routes = new Map());
  if (cache.has(trackId)) return cache.get(trackId);
  const entry = state.overlay.tracks.get(trackId);
  if (!entry?.rows.length) return null;
  // As on the video and in the time budget: the clip whose share of time holds the moment.
  const points = entry.rows.map(([t, x1, y1, x2, y2]) => {
    const window = behaviourAt(state.overlay.predictions, trackId, t);
    const colour = window && !window.uncertain ? colourFor(window.label) : cssVar('--series-none');
    return { t, x: (x1 + x2) / 2, y: (y1 + y2) / 2, window, colour };
  });
  const route = { entry, points };
  cache.set(trackId, route);
  return route;
}

function strokeRouteMarker(ctx, x, y, shape) {
  ctx.beginPath();
  if (shape === 'start') ctx.arc(x, y, 5, 0, 2 * Math.PI);
  else ctx.rect(x - 4.5, y - 4.5, 9, 9);
  ctx.lineWidth = 4;
  ctx.strokeStyle = 'rgba(0,0,0,.75)';
  ctx.stroke();
  ctx.lineWidth = 2;
  ctx.strokeStyle = '#ffffff';
  ctx.stroke();
  if (shape === 'end') {
    ctx.fillStyle = '#ffffff';
    ctx.fill();
  }
}

/**
 * The followed bird's whole route under its box, coloured by what it was doing (grey where
 * uncertain or not classified): faint where it is still to go, solid where it has been, with
 * a ring where the track starts and a square where it ends.
 */
function drawWholeRoute(ctx, trackId, t, fit) {
  const route = trackRoute(state.result, trackId);
  if (!route) return;
  const { entry, points } = route;
  const at = (p) => [fit.offsetX + p.x * fit.scale, fit.offsetY + p.y * fit.scale];
  // The first `count` points, and then `end` if given, under-stroked and then one stroke
  // per run of a colour, each leg taking the colour of the point it leaves.
  const stroke = (count, end, width, alpha) => {
    ctx.beginPath();
    for (let i = 0; i < count; i += 1) {
      const [x, y] = at(points[i]);
      if (i) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    }
    if (end) ctx.lineTo(end[0], end[1]);
    ctx.globalAlpha = alpha * 0.6;
    ctx.strokeStyle = '#000000';
    ctx.lineWidth = width + 2;
    ctx.stroke();
    ctx.globalAlpha = alpha;
    ctx.lineWidth = width;
    for (let i = 0; i < count - 1;) {
      const { colour } = points[i];
      ctx.beginPath();
      ctx.moveTo(...at(points[i]));
      let j = i;
      while (j < count - 1 && points[j].colour === colour) {
        j += 1;
        ctx.lineTo(...at(points[j]));
      }
      ctx.strokeStyle = colour;
      ctx.stroke();
      i = j;
    }
    if (end && count) {
      ctx.beginPath();
      ctx.moveTo(...at(points[count - 1]));
      ctx.lineTo(end[0], end[1]);
      ctx.strokeStyle = points[count - 1].colour;
      ctx.stroke();
    }
  };
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  stroke(points.length, null, 1.5, 0.5);
  const done = lastAtOrBefore(entry.times, t) + 1;
  if (done > 0) {
    const box = boxAt(entry, t);
    stroke(done, box && [fit.offsetX + ((box[0] + box[2]) / 2) * fit.scale,
      fit.offsetY + ((box[1] + box[3]) / 2) * fit.scale], 2.5, 0.95);
  }
  ctx.globalAlpha = 1;
  strokeRouteMarker(ctx, ...at(points[points.length - 1]), 'end');
  strokeRouteMarker(ctx, ...at(points[0]), 'start');
  ctx.restore();
}

// -- pointing at the layers --------------------------------------------------------
//
// The overlay lets the pointer through to the video, so the video's own controls keep
// working; the player's pointer events are read against what the layers draw. Over the
// followed bird's route, the tooltip says when it was there and a click jumps the video to
// that visit; over another route, it names the bird and a click follows it; elsewhere, with
// the heat map on, it gives the time spent near the pointer.

/** What the layers have under the pointer, or null. */
function pickLayer(event) {
  const fit = state.overlay?.fit;
  const player = $('#player');
  if (!fit || !state.result) return null;
  const rect = player.getBoundingClientRect();
  const px = event.clientX - rect.left;
  const py = event.clientY - rect.top;
  if (py > fit.height - PLAYER_CONTROLS_HEIGHT) return null;
  const pictureW = fit.width - 2 * fit.offsetX;
  const pictureH = fit.height - 2 * fit.offsetY;
  const x = px - fit.offsetX;
  const y = py - fit.offsetY;
  if (x < 0 || y < 0 || x > pictureW || y > pictureH) return null;

  // Visits: a bird that stays put leaves many points on one spot, so the pointer picks runs
  // of consecutive points within reach, and a click goes to the start of the nearest one.
  if (state.focusTrack !== null && $('#tracks-switch').checked) {
    const route = trackRoute(state.result, state.focusTrack);
    if (route) {
      const visits = [];
      let nearest = null;
      let nearestDistance = ROUTE_PICK_RADIUS;
      route.points.forEach((p, index) => {
        const distance = Math.hypot(p.x * fit.scale - x, p.y * fit.scale - y);
        if (distance > ROUTE_PICK_RADIUS) return;
        const visit = visits[visits.length - 1];
        if (visit && visit.last === index - 1) {
          visit.last = index;
          visit.to = p.t;
        } else {
          visits.push({ last: index, from: p.t, to: p.t });
        }
        if (distance <= nearestDistance) {
          nearestDistance = distance;
          nearest = { point: p, visit: visits[visits.length - 1] };
        }
      });
      if (nearest) return { kind: 'visit', trackId: state.focusTrack, ...nearest, visits };
    }
  }

  if ($('#routes-switch').checked && state.overlay.videoRoutes) {
    let best = null;
    let nearest = ROUTES_PICK_RADIUS;
    for (const route of state.overlay.videoRoutes.routes) {
      if (route.trackId === state.focusTrack) continue;
      const { xy } = route;
      for (let i = 0; i < xy.length; i += 2) {
        const j = Math.min(i + 2, xy.length - 2);
        const distance = segmentDistance(x, y, xy[i], xy[i + 1], xy[j], xy[j + 1]);
        if (distance < nearest) {
          nearest = distance;
          best = route;
        }
      }
    }
    if (best) return { kind: 'route', route: best };
  }

  if (heatShown()) {
    const behaviour = state.heat.selected || '';
    const density = heatDensity(state.result, behaviour);
    if (!density.peak) return null;
    const sx = x / fit.scale;
    const sy = y / fit.scale;
    let near = 0;
    for (const point of density.points) {
      if (Math.hypot(point.x - sx, point.y - sy) <= point.size) near += point.seconds;
    }
    const c = Math.min(density.columns - 1, Math.floor(sx / HEAT_BIN));
    const r = Math.min(density.rows - 1, Math.floor(sy / HEAT_BIN));
    return { kind: 'heat', behaviour, near, share: density.bins[r * density.columns + c] / density.peak };
  }
  return null;
}

function setRouteHover(route) {
  if (!state.overlay || state.overlay.hover === route) return;
  state.overlay.hover = route;
  drawPlayerOverlay();
}

function wireLayerPointer() {
  const player = $('#player');
  const span = ({ from, to }) => {
    const a = fmtTime(from);
    const b = fmtTime(to);
    return a === b ? a : `${a}–${b}`;
  };
  // What the tooltip last described, so a click does what it said: where a bird rested its
  // visits overlap, and a click's whole-pixel position could otherwise pick another one.
  let shown = null;
  player.addEventListener('pointermove', (event) => {
    const picked = pickLayer(event);
    shown = picked && { picked, x: event.clientX, y: event.clientY };
    setRouteHover(picked?.kind === 'route' ? picked.route : null);
    player.classList.toggle('is-pickable', picked?.kind === 'visit' || picked?.kind === 'route');
    if (!picked) {
      hideTooltip();
      return;
    }
    if (picked.kind === 'visit') {
      const w = picked.point.window;
      const doing = !w ? 'Not classified' : w.uncertain ? 'Uncertain' : prettyLabel(w.label);
      const times = picked.visits.slice(0, 3).map(span).join(', ');
      const more = picked.visits.length > 3 ? ` +${picked.visits.length - 3} more` : '';
      showTooltip(event, `Bird #${picked.trackId}`, [
        [picked.visits.length > 1 ? `Here ${picked.visits.length} times` : 'Here', times + more],
        ['Doing', doing],
        ['Click', `jump to ${fmtTime(picked.visit.from)}`],
      ]);
    } else if (picked.kind === 'route') {
      const { entry, trackId } = picked.route;
      const byClass = state.result.metrics?.per_bird?.[trackId]?.by_class || {};
      const shares = Object.entries(byClass).sort((a, b) => b[1] - a[1]);
      const rows = [['Tracked', `${fmtTime(entry.start)}–${fmtTime(entry.end)}`]];
      if (shares.length) rows.push(['Mostly', `${prettyLabel(shares[0][0])} (${fmtPct(shares[0][1])})`]);
      rows.push(['Click', 'follow this bird']);
      showTooltip(event, `Bird #${trackId}`, rows);
    } else {
      showTooltip(event, picked.behaviour ? prettyLabel(picked.behaviour) : 'All tracked birds', [
        ["Within a bird's width", fmtDuration(picked.near)],
        ['Compared with the busiest spot', `${Math.round(picked.share * 100)}%`],
      ]);
    }
  });
  player.addEventListener('pointerleave', () => {
    shown = null;
    hideTooltip();
    setRouteHover(null);
    player.classList.remove('is-pickable');
  });
  // A click on a route is the layer's, not the video's: it does not also play or pause.
  player.addEventListener('click', (event) => {
    const near = shown && Math.hypot(shown.x - event.clientX, shown.y - event.clientY) <= 3;
    const picked = near ? shown.picked : pickLayer(event);
    shown = null;
    if (picked?.kind !== 'visit' && picked?.kind !== 'route') return;
    event.preventDefault();
    hideTooltip();
    if (picked.kind === 'visit') seekTo(picked.visit.from);
    else setFocusTrack(picked.route.trackId);
  });
}

/** Bout counts per behaviour — magnitude bars, coloured by group for continuity. */
function renderBouts(metrics) {
  const container = $('#chart-bouts');
  const bouts = metrics.bouts || {};
  const entries = Object.entries(bouts)
    .filter(([, v]) => v.n_bouts > 0)
    .sort((a, b) => b[1].n_bouts - a[1].n_bouts)
    .slice(0, 10);

  if (!entries.length) {
    emptyChart(container, 'No behaviour bouts were recorded.');
    return;
  }

  const rowHeight = 26;
  const barHeight = 16;
  const width = chartWidth(container);
  const compact = width < 380;
  const fontSize = compact ? 11 : 12;
  const labelWidth = compact ? 108 : 132;
  const valueWidth = compact ? 74 : 96;
  const plotWidth = width - labelWidth - valueWidth;
  const height = entries.length * rowHeight + 8;
  const max = Math.max(...entries.map(([, v]) => v.n_bouts));

  const svg = svgEl('svg', { width, height, viewBox: `0 0 ${width} ${height}`, role: 'img' });
  svg.setAttribute('aria-label', 'Number of behaviour bouts');

  entries.forEach(([label, values], index) => {
    const y = index * rowHeight + 4;
    const barWidth = Math.max(2, (values.n_bouts / max) * plotWidth);

    const name = svgEl('text', {
      x: labelWidth - 10, y: y + barHeight / 2 + 4, 'text-anchor': 'end',
      fill: cssVar('--text-secondary'), 'font-size': fontSize,
    });
    name.textContent = prettyLabel(label);
    svg.appendChild(name);

    const bar = svgEl('path', {
      d: roundedBarPath(labelWidth, y, barWidth, barHeight, 4),
      fill: colourFor(label),
    });
    // Bouts cut off by a track's start or end have unknown length, so the mean shown is of
    // complete bouts when the result has it (older results do not).
    const complete = values.mean_complete_duration_s;
    // null when every bout was cut off: no complete bout to average.
    const mean = complete !== undefined ? complete : values.mean_duration_s;
    const cut = values.n_censored ?? 0;
    bar.appendChild(svgEl('title')).textContent = `${values.n_bouts} bouts`
      + (cut ? ` (${cut} cut off at a track's start or end)` : '')
      + ` · mean ${mean === null ? '—' : `${mean}s`}`
      + (complete !== undefined ? ' of complete bouts' : '')
      + ` · ${values.total_s}s total`;
    svg.appendChild(bar);

    const value = svgEl('text', {
      x: labelWidth + barWidth + 8, y: y + barHeight / 2 + 4,
      fill: cssVar('--text-primary'), 'font-size': fontSize,
      'font-family': 'ui-monospace, monospace',
    });
    value.textContent = mean === null ? `${values.n_bouts} × —` : `${values.n_bouts} × ${mean}s`;
    svg.appendChild(value);
  });

  container.innerHTML = '';
  container.appendChild(svg);
}

function renderExports() {
  const artifacts = [
    ['predictions', 'Predictions (CSV)'],
    ['time_budget', 'Time budget (CSV)'],
    ['per_bird', 'Per-bird budget (CSV)'],
    ['metrics', 'Metrics (JSON)'],
    ['result', 'Full result (JSON)'],
  ];
  // Heat maps are written only when some bird was tracked.
  if (state.result?.tracks?.length) {
    artifacts.push(['heatmap', 'Heat map (PNG)'], ['heatmaps', 'Heat maps per behaviour (NumPy)']);
  }
  $('#export-links').innerHTML = artifacts.map(([key, label]) =>
    `<a class="btn btn-small" href="/api/jobs/${state.jobId}/export/${key}" download>${label}</a>`,
  ).join('');
  const saved = $('#tracklet-export-paths');
  saved.replaceChildren();
  for (const [kind, path] of Object.entries(state.result?.params?.tracklet_exports || {})) {
    const row = document.createElement('p');
    row.textContent = `${prettyLabel(kind)} tracklets saved to: ${path}`;
    saved.appendChild(row);
  }
}

function renderParams(result) {
  const rows = Object.entries(result.params || {})
    .map(([key, value]) => `<tr><td>${escapeHtml(key.replace(/_/g, ' '))}</td>
      <td class="num">${escapeHtml(value === null ? '—' :
        typeof value === 'object' ? JSON.stringify(value) : String(value))}</td></tr>`).join('');
  $('#params-dump').innerHTML = `<table><tbody>${rows}</tbody></table>`;
}

// ---------------------------------------------------------------------------
// Recent jobs
// ---------------------------------------------------------------------------

async function loadRecentJobs() {
  try {
    const { jobs } = await api('/jobs');
    const completed = jobs.filter((job) => job.state === 'completed');
    $('#recent-jobs').hidden = completed.length === 0;
    $('#recent-list').innerHTML = completed.slice(0, 8).map((job) => `
      <div class="recent-item">
        <span class="name">${escapeHtml(job.filename)}</span>
        <span class="muted">${fmtDuration(job.runtime_s)}</span>
        <button class="btn btn-small" data-open-job="${job.job_id}">Open</button>
      </div>`).join('');
    $$('[data-open-job]').forEach((button) => {
      button.addEventListener('click', () => loadResult(button.dataset.openJob).then(() => {
        showScreen('results');
      }));
    });
  } catch { /* listing is optional */ }
}

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------

async function boot() {
  try {
    state.config = await api('/config');
    configureGroups(state.config.behaviour_groups || {});
  } catch (error) {
    $('#model-warning').hidden = false;
    $('#model-warning').textContent = `Could not reach the Khoroos server: ${error.message}`;
    return;
  }

  state.preset = state.config.default_preset || 'balanced';
  renderPresets();

  const deviceSelect = $('#opt-device');
  deviceSelect.replaceChildren(new Option('Automatic', 'auto'));
  for (const device of state.config.devices || []) {
    deviceSelect.add(new Option(device.label, device.id));
  }
  const defaultDevice = state.config.default_device || 'auto';
  if (![...deviceSelect.options].some(option => option.value === defaultDevice)) {
    const unavailable = new Option(`${defaultDevice} (unavailable)`, defaultDevice);
    unavailable.disabled = true;
    deviceSelect.add(unavailable);
  }
  deviceSelect.value = defaultDevice;

  const trackerSelect = $('#opt-tracker');
  const trackers = state.config.trackers
    || [{ id: 'sort', description: "Khoroos's SORT tracker: Kalman filter and IoU matching" }];
  trackerSelect.replaceChildren();
  for (const choice of trackers) {
    const option = new Option(choice.id, choice.id);
    option.title = choice.description;
    trackerSelect.add(option);
  }
  trackerSelect.value = state.config.default_tracker || 'sort';
  const describeTracker = () => {
    const choice = trackers.find((item) => item.id === trackerSelect.value);
    if (choice) $('#tracker-hint').textContent = choice.description;
  };
  trackerSelect.addEventListener('change', describeTracker);
  describeTracker();

  renderDetectorOptions();
  renderActionOptions();
  renderBehaviorOptions();
  for (const kind of TRACKLET_KINDS) {
    const input = $(`#opt-${kind}-tracklets-dir`);
    input.value = state.config.tracklet_directories?.[kind] || '';
    input.placeholder = input.value;
  }

  $('#device-badge').hidden = false;
  $('#device-badge').textContent = state.config.device;

  renderCliCommand();

  const missing = Object.entries(state.config.models)
    .filter(([, info]) => !info.available)
    .map(([kind]) => kind);
  if (missing.length) {
    $('#model-warning').hidden = false;
    $('#model-warning').innerHTML =
      `⚠ <span>The <strong>${missing.join('</strong> and <strong>')}</strong> model
       ${missing.length > 1 ? 'checkpoints are' : 'checkpoint is'} not present locally and will be
       downloaded on the first analysis. This may take several minutes.</span>`;
  }

  loadRecentJobs();

  // Deep link: /?job=<id> opens an existing analysis directly, so a result can be
  // bookmarked or passed to a colleague on the same machine.
  const requested = new URLSearchParams(window.location.search).get('job');
  if (requested) {
    try {
      const status = await api(`/jobs/${requested}`);
      if (status.state === 'completed') await loadResult(requested);
      else startWatching(status);
    } catch (error) {
      $('#start-error').hidden = false;
      $('#start-error').textContent = `Could not open analysis ${requested}: ${error.message}`;
    }
  }
}

boot();
