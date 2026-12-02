import {configs} from '/web/tools.js';

const $ = id => document.getElementById(id);
const state = {
  catalogs: {}, categories: [], statuses: [], priorities: [], boards: [], board: null,
  photos: [], results: [], marks: [], cuts: [], photo: null, view: null,
  tool: null, settings: {}, demo: {}, selected: null, artifact: null, activeMark: null,
  screen: 'workbench', openGroup: 'Photo geometry', points: [], zoom: 1, editingBoard: false,
};

function elem(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(text, className, action) {
  const node = elem('button', text, className);
  node.type = 'button';
  node.addEventListener('click', action);
  return node;
}

function labeledInput(text, input) {
  const field = elem('div', null, 'field');
  const label = elem('label', text);
  label.htmlFor = input.id;
  field.append(label, input);
  return field;
}

function select(id, choices, selected, empty = null) {
  const node = elem('select');
  node.id = id;
  if (empty !== null) node.append(new Option(empty, ''));
  for (const [key, caption] of choices) node.append(new Option(caption, key));
  node.value = selected ?? '';
  if (!node.value && empty === null && choices.length) node.selectedIndex = 0;
  return node;
}

function alertMessage(text = '', failed = false) {
  const note = $('notice');
  note.hidden = !text;
  note.textContent = text;
  note.classList.toggle('error', failed);
}

async function api(path, settings = {}) {
  const options = {...settings};
  if (options.body && !(options.body instanceof FormData)) {
    options.headers = {'Content-Type': 'application/json'};
    options.body = JSON.stringify(options.body);
  }
  const reply = await fetch(path, options);
  let data;
  try { data = await reply.json(); } catch { data = {}; }
  if (!reply.ok) throw new Error(data.error || `The desk returned HTTP ${reply.status}.`);
  return data;
}

function boardPath(suffix = '') {
  if (!state.board) throw new Error('Open a board first.');
  return `/api/boards/${state.board.id}${suffix}`;
}

function guarded(callback) {
  return async event => {
    event?.preventDefault();
    alertMessage();
    const source = event?.submitter || (event?.currentTarget?.tagName === 'BUTTON' ? event.currentTarget : null);
    if (source) source.disabled = true;
    try { await callback(event); }
    catch (error) { alertMessage(error.message || String(error), true); }
    finally { if (source) source.disabled = false; }
  };
}

function chooseScreen(next) {
  state.screen = next;
  for (const node of document.querySelectorAll('[data-panel]')) node.hidden = node.dataset.panel !== next;
  for (const switcher of document.querySelectorAll('[data-screen]')) {
    const active = switcher.dataset.screen === next;
    switcher.classList.toggle('active', active);
    switcher.setAttribute('aria-pressed', String(active));
  }
  if (next === 'workbench') requestAnimationFrame(updateCanvas);
}

function openBoardDialog(editing = false) {
  state.editingBoard = editing;
  $('dialog-heading').textContent = editing ? 'Edit board' : 'New board';
  $('board-label').value = editing ? state.board.title : '';
  $('board-notes').value = editing ? state.board.notes : '';
  $('board-dialog').showModal();
}

async function refreshBoards() {
  state.boards = (await api('/api/boards')).boards;
  const choices = state.boards.map(item => [item.id, item.title]);
  const node = $('board-select');
  node.replaceChildren(new Option('Choose board', ''));
  for (const [id, title] of choices) node.append(new Option(title, id));
  node.value = state.board?.id || '';
}

function inferDemoAliases() {
  const exact = {'North landing · Reference':'panel', 'North landing · Repeat photo':'repeat', 'Glazed donor slab · M-108':'donor'};
  for (const source of state.photos) {
    if (source.source !== 'synthetic demo') continue;
    if (source.title in exact) state.demo[exact[source.title]] = source.id;
    else if (source.title.startsWith('Raking light · ')) state.demo[`rake-${source.title.match(/\d+/)?.[0]}`] = source.id;
  }
}

async function openBoard(id, newBoard = state.board?.id !== id) {
  if (!id) return;
  const data = await api(`/api/boards/${id}`);
  state.board = data.board;
  state.photos = data.photos;
  state.results = data.results;
  state.marks = data.marks;
  state.cuts = data.cuts;
  if (newBoard) {
    state.photo = state.photos[0] || null;
    state.selected = null;
    state.view = null;
    state.artifact = null;
    state.tool = null;
    state.settings = {};
    state.activeMark = null;
    state.demo = {};
    state.points = [];
    state.zoom = 1;
    $('result-panel').hidden = true;
    $('tool-config').hidden = true;
    $('mark-card').hidden = true;
  }
  inferDemoAliases();
  $('board-title').textContent = state.board.title;
  $('board-note').textContent = state.board.notes;
  $('board-state').textContent = state.demo.panel ? 'Synthetic field board' : 'Conservation board';
  $('archive-link').href = boardPath('/evidence.zip');
  $('archive-link').hidden = false;
  $('rename-board').hidden = false;
  $('board-select').value = id;
  renderPhotos();
  renderResults();
  renderMarks();
  renderCuts();
  if (newBoard) {
    renderGroups();
    applyViewer();
    chooseScreen('workbench');
  }
  localStorage.setItem('tessera-last-board', id);
}

function choosePhoto(item) {
  state.photo = item;
  state.view = null;
  state.artifact = null;
  state.points = [];
  state.zoom = 1;
  applyViewer();
  renderPhotos();
}

function renderPhotos() {
  const container = $('photo-list');
  container.replaceChildren();
  $('photo-count').textContent = `${state.photos.length} ${state.photos.length === 1 ? 'photo' : 'photos'}`;
  if (!state.photos.length) container.append(elem('p', 'Add PNG, JPEG or WebP photographs.', 'empty-list'));
  for (const item of state.photos) {
    const tile = button('', `photo-item${state.photo?.id === item.id && !state.view ? ' active' : ''}`, () => choosePhoto(item));
    tile.dataset.photo = item.id;
    const photo = elem('img');
    photo.src = item.preview_url;
    photo.alt = '';
    const title = elem('span', item.title);
    title.append(elem('small', `${item.width} × ${item.height}`));
    tile.append(photo, title);
    container.append(tile);
  }
}

function applyViewer() {
  const found = state.artifact || state.view || state.photo;
  $('picture').hidden = !found;
  $('canvas-empty').hidden = Boolean(found);
  const image = $('working-photo');
  if (found && image.getAttribute('src') !== found.url) image.src = found.url;
  $('view-name').textContent = found?.title || found?.name || 'Reference image';
  $('view-meta').textContent = found?.width ? `${found.width} × ${found.height} px` : found ? 'Analysis preview' : 'Select a photo or result';
  $('cursor').textContent = state.artifact ? 'Select Source to mark the original photo' : 'Image coordinates';
  $('show-original').hidden = !found || !(state.artifact || state.view);
  $('undo-point').disabled = state.points.length === 0;
  $('clear-points').disabled = state.points.length === 0;
  requestAnimationFrame(updateCanvas);
}

function updateCanvas() {
  const region = $('canvas');
  const image = $('working-photo');
  const overlay = $('ink');
  if (!image.naturalWidth || $('picture').hidden || !region.clientWidth) return;
  const dpr = window.devicePixelRatio || 1;
  const fit = Math.min((region.clientWidth - 34) / image.naturalWidth, (region.clientHeight - 34) / image.naturalHeight);
  image.style.width = `${Math.round(image.naturalWidth * fit * state.zoom)}px`;
  image.style.height = `${Math.round(image.naturalHeight * fit * state.zoom)}px`;
  image.style.maxWidth = 'none';
  image.style.maxHeight = 'none';
  overlay.style.width = `${image.offsetWidth}px`;
  overlay.style.height = `${image.offsetHeight}px`;
  overlay.style.left = `${image.offsetLeft}px`;
  overlay.style.top = `${image.offsetTop}px`;
  overlay.width = Math.max(1, Math.round(image.offsetWidth * dpr));
  overlay.height = Math.max(1, Math.round(image.offsetHeight * dpr));
  const context = overlay.getContext('2d');
  const sx = overlay.width / image.naturalWidth;
  const sy = overlay.height / image.naturalHeight;
  if (state.points.length) {
    context.lineWidth = 2 * dpr;
    context.strokeStyle = '#f2d184';
    context.beginPath();
    state.points.forEach(([x, y], i) => i ? context.lineTo(x * sx, y * sy) : context.moveTo(x * sx, y * sy));
    context.stroke();
    for (const [i, [x, y]] of state.points.entries()) {
      context.beginPath();
      context.fillStyle = '#253831';
      context.arc(x * sx, y * sy, 6 * dpr, 0, Math.PI * 2);
      context.fill();
      context.stroke();
      context.fillStyle = '#fff2c7';
      context.font = `${10 * dpr}px Arial`;
      context.fillText(String(i + 1), x * sx + 9 * dpr, y * sy - 6 * dpr);
    }
  }
}

function cursorLocation(event) {
  const item = $('ink').getBoundingClientRect();
  const photo = $('working-photo');
  if (item.width <= 0 || item.height <= 0) return [0, 0];
  const x = Math.max(0, Math.min(photo.naturalWidth - 1, (event.clientX - item.left) / item.width * photo.naturalWidth));
  const y = Math.max(0, Math.min(photo.naturalHeight - 1, (event.clientY - item.top) / item.height * photo.naturalHeight));
  return [Number(x.toFixed(2)), Number(y.toFixed(2))];
}

function renderGroups() {
  const root = $('tool-groups');
  root.replaceChildren();
  for (const [group, tools] of Object.entries(state.catalogs)) {
    const subsection = elem('details', null, 'tool-group');
    subsection.open = group === state.openGroup;
    subsection.dataset.group = group;
    subsection.append(elem('summary', group));
    subsection.addEventListener('toggle', () => {
      if (!subsection.open || !subsection.isConnected) return;
      state.openGroup = group;
      for (const other of root.children) if (other !== subsection) other.open = false;
    });
    for (const tool of tools) {
      const action = button(tool.label, `tool-option${state.tool?.id === tool.id ? ' active' : ''}`, () => selectTool(tool, group));
      action.dataset.tool = tool.id;
      subsection.append(action);
    }
    root.append(subsection);
  }
}

function resolvePreset(value) {
  if (typeof value === 'string') {
    if (value[0] === '$') return state.demo[value.slice(1)] || '';
    if (value === '@cut') return state.cuts.at(-1)?.id || '';
    if (value[0] === '@') return state.results.find(item => item.kind === value.slice(1))?.id || '';
    return value;
  }
  if (Array.isArray(value)) return value.map(resolvePreset);
  if (value && typeof value === 'object') return Object.fromEntries(Object.entries(value).map(([key, child]) => [key, resolvePreset(child)]));
  return value;
}

function selectTool(tool, group) {
  state.tool = tool;
  state.openGroup = group;
  state.settings = {};
  const settings = configs[tool.id];
  if (state.demo.panel) loadPreset(false);
  $('tool-config').hidden = false;
  $('tool-name').textContent = tool.label;
  $('tool-summary').textContent = settings?.summary || '';
  $('advanced').open = false;
  renderGroups();
  renderFields();
  if ($('tool-config').getBoundingClientRect().top > window.innerHeight * 0.85) {
    $('tool-config').scrollIntoView({block:'nearest'});
  }
}

function loadPreset(fromClick) {
  const specification = configs[state.tool.id];
  if (!specification) return;
  state.settings = resolvePreset(specification.preset);
  if (fromClick && state.demo[specification.preferred]) {
    const item = state.photos.find(photo => photo.id === state.demo[specification.preferred]);
    if (item) choosePhoto(item);
  }
  renderFields();
}

function fieldValue(input, field) {
  if (field.type === 'bool') return input.checked;
  if (field.type === 'number') return input.value === '' ? undefined : Number(input.value);
  if (!input.value.trim()) return undefined;
  if (['json','point','points','box'].includes(field.type)) {
    try { return JSON.parse(input.value); }
    catch { throw new Error(`${field.label} needs valid coordinates or JSON.`); }
  }
  return input.value;
}

function freshSettings() {
  const output = {...state.settings};
  for (const field of configs[state.tool.id]?.fields || []) {
    const fieldNode = $(`field-${field.key}`);
    const value = fieldValue(fieldNode, field);
    if (value === undefined) delete output[field.key];
    else output[field.key] = value;
  }
  return output;
}

function syncJSON() {
  try { $('settings-json').value = JSON.stringify(freshSettings(), null, 2); }
  catch { /* Leave partial coordinate input in its field while the user edits. */ }
}

function coordinatesFromPhoto(field, input) {
  if (!state.points.length) throw new Error('Click the working photo to place points first.');
  let answer = state.points;
  if (field.type === 'point') answer = answer.at(-1);
  if (field.type === 'box') {
    if (answer.length < 2) throw new Error('Mark opposite corners of the region.');
    const [left, right] = answer.slice(-2);
    answer = [Math.floor(Math.min(left[0],right[0])), Math.floor(Math.min(left[1],right[1])),
               Math.ceil(Math.max(left[0],right[0])), Math.ceil(Math.max(left[1],right[1]))];
  }
  input.value = JSON.stringify(answer);
  syncJSON();
}

function renderFields() {
  const root = $('tool-fields');
  root.replaceChildren();
  if (!state.tool) return;
  for (const field of configs[state.tool.id]?.fields || []) {
    const key = `field-${field.key}`;
    const value = state.settings[field.key];
    let input;
    if (field.type === 'photo') {
      input = select(key, state.photos.map(photo => [photo.id,photo.title]), value, 'Select a source photo');
    } else if (field.type === 'result') {
      input = select(key, state.results.filter(result => field.choices.includes(result.kind)).map(result => [result.id,`${result.title} · ${result.created.slice(11,19)}`]), value, 'Select a saved result');
    } else if (field.type === 'cut') {
      input = select(key, state.cuts.map(cut => [cut.id, `${cut.name} · ${cut.id.slice(0,8)}`]), value, 'Select an issued cut');
    } else if (field.type === 'options') {
      input = select(key, field.choices.map(name => [name,name]), value, null);
    } else {
      const area = field.type === 'json' || field.type === 'points';
      input = elem(area ? 'textarea' : 'input');
      input.id = key;
      if (field.type === 'bool') { input.type = 'checkbox'; input.checked = value === true; }
      else if (field.type === 'number') { input.type = 'number'; input.step = 'any'; input.value = value ?? ''; }
      else if (field.type === 'text') { input.type = 'text'; input.value = value ?? ''; }
      else {
        input.spellcheck = false;
        input.value = value === undefined ? '' : JSON.stringify(value);
        if (area) input.rows = field.type === 'points' ? 3 : 2;
      }
    }
    input.addEventListener('input', syncJSON);
    const part = labeledInput(field.label, input);
    if (['point','points','box'].includes(field.type)) {
      const split = elem('div', null, 'split-field');
      const use = button('Use points', 'ghost', guarded(() => coordinatesFromPhoto(field, input)));
      input.replaceWith(split);
      split.append(input, use);
    }
    root.append(part);
  }
  $('load-preset').hidden = !state.demo.panel;
  syncJSON();
}

async function runAnalysis() {
  const selection = state.tool;
  if (!selection) return;
  const settings = freshSettings();
  const response = await api(boardPath('/results'), {method:'POST',body:{type:selection.id,photo:state.photo?.id,view:state.view?.id,settings}});
  state.settings = settings;
  await openBoard(state.board.id, false);
  displayResult(response.result);
  alertMessage(`${response.result.title} saved.`);
}

function compactValue(value) {
  if (value === null || value === undefined) return '—';
  if (typeof value === 'boolean') return value ? 'Yes' : 'No';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function readable(key) {
  return key.replaceAll('_', ' ').replaceAll('-', ' ');
}

function viewArtifact(result, file) {
  state.artifact = {...file, title: readable(file.name.replace(/\.[a-z]+$/i,''))};
  state.points = [];
  state.zoom = 1;
  for (const item of $('artifact-tabs').children) item.classList.toggle('active', item.dataset.file === file.name);
  applyViewer();
}

function link(caption, href, style = 'mini') {
  const anchor = elem('a', caption, style);
  anchor.href = href;
  return anchor;
}

function showTable(result) {
  const section = $('result-table');
  section.replaceChildren();
  if (!result.data_rows.length) return;
  const order = [...new Set(result.data_rows.slice(0, 120).flatMap(item => Object.keys(item)))];
  const table = elem('table');
  const head = elem('thead');
  const header = elem('tr');
  for (const key of order) header.append(elem('th', readable(key)));
  head.append(header);
  table.append(head);
  const body = elem('tbody');
  for (const row of result.data_rows.slice(0, 120)) {
    const node = elem('tr');
    for (const key of order) {
      const text = compactValue(row[key]);
      const value = elem('td', text);
      if (text.length > 45) value.title = text;
      node.append(value);
    }
    body.append(node);
  }
  table.append(body);
  section.append(table);
  if (result.data_rows.length > 120) section.append(elem('p', 'Download the CSV for the complete table.', 'small muted'));
}

function adoptImage(result) {
  state.artifact = null;
  state.view = {id:result.id,url:result.view_url,title:result.title};
  state.points = [];
  state.zoom = 1;
  applyViewer();
  renderPhotos();
  alertMessage(`${result.title} is now the working image.`);
}

async function issueCut(result, option, selector) {
  const receipt = await api(boardPath('/cuts'), {method:'POST',body:{fit:result.id,option:Number(option)}});
  await openBoard(state.board.id, false);
  if (selector) selector.dataset.issued = 'yes';
  alertMessage(receipt.created ? `Cut issued for ${receipt.cut.name}.` : `Cut already issued for ${receipt.cut.name}.`);
}

const layerGelName = code => code === 'R' ? 'red gel' : code === 'B' ? 'blue gel' : code;
const layerCodeName = code => ({R:'red stain',B:'blue stain',G:'gold glaze',V:'empty',T:'transparent (missing evidence)',U:'unknown colour'}[code] || code);

function renderLayerSheet(result) {
  const details = result.details || {};
  const panel = $('layer-panel');
  panel.replaceChildren();
  if (!details.layer_sheet) { panel.hidden = true; return; }
  panel.hidden = false;
  const held = details.layer_status === 'hold';
  const banner = elem('div', null, `layer-banner ${held ? 'hold' : 'adopted'}`);
  banner.append(elem('strong', held ? 'HELD FOR REVIEW — no adopted gel order issued' : 'ADOPTED — shared gel order ready'));
  for (const reason of details.layer_hold_reasons || []) banner.append(elem('span', `• ${reason}`));
  panel.append(banner);

  const profile = elem('div', null, 'layer-block');
  profile.append(elem('h3', 'Read stratigraphy (outside → in)'));
  const stackTable = elem('table');
  stackTable.append(elem('thead'));
  const head = elem('tr');
  head.append(elem('th', 'Area'), elem('th', 'Supported layers before gold glaze'), elem('th', 'Handover'));
  stackTable.querySelector('thead').append(head);
  const body = elem('tbody');
  for (const area of ['A', 'B']) {
    const outcome = details.area_outcomes?.[area];
    const tr = elem('tr');
    tr.append(elem('td', area));
    tr.append(elem('td', (details.profile_layers?.[area] || []).join(' → ') || '—'));
    tr.append(elem('td', outcome?.handover || '—'));
    body.append(tr);
  }
  stackTable.append(body);
  profile.append(stackTable);
  panel.append(profile);

  const plan = elem('div', null, 'layer-block');
  plan.append(elem('h3', 'Adopted whole-piece gel order'));
  const chips = elem('div', null, 'layer-chips');
  const order = details.adopted_gel_order || '';
  if (order) {
    [...order].forEach((code, index) => {
      const chip = elem('span', `Round ${index + 1}: ${layerGelName(code)}`, 'layer-chip');
      chips.append(chip);
    });
  } else chips.append(elem('span', 'No legal order issued (held).', 'muted'));
  plan.append(chips);
  const limits = elem('p', `At most ${details.max_rounds} rounds · ${details.gel_packs?.['red gel'] ?? 2} red packs and ${details.gel_packs?.['blue gel'] ?? 2} blue packs · one pack per round, same gel at both areas.`, 'small muted');
  plan.append(limits);
  for (const area of ['A', 'B']) {
    const outcome = details.area_outcomes?.[area];
    if (!outcome) continue;
    const line = elem('p', null, 'small');
    line.append(elem('strong', `Area ${area}: `));
    line.append(document.createTextNode(
      `${outcome.planned_lifts.map(value => value === 'empty pass' ? 'empty pass' : layerCodeName(value)).join(' → ')} · ` +
      `glaze preserved: ${outcome.original_glaze_preserved ? 'yes' : 'no'} · ` +
      `clean to glaze: ${outcome.delivered_to_glaze ? 'yes' : 'no'}`));
    plan.append(line);
  }
  panel.append(plan);

  const verification = details.return_verification;
  if (verification) {
    const block = elem('div', null, 'layer-block');
    block.append(elem('h3', 'Return contact sheet verification'));
    const status = elem('span', verification.status.toUpperCase(), `layer-banner ${verification.status}`);
    block.append(status);
    const contactTable = elem('table');
    const cHead = elem('thead');
    const hr = elem('tr');
    hr.append(elem('th', 'Round'), elem('th', 'Gel swept'), elem('th', 'Area A lifted'), elem('th', 'Area B lifted'));
    cHead.append(hr);
    contactTable.append(cHead);
    const cBody = elem('tbody');
    const rows = result.data_rows.filter(row => row.section === 'contact-gel' || row.section === 'contact-lift');
    for (const round of Array.from(new Set(rows.map(row => row.round))).sort((a, b) => a - b)) {
      const tr = elem('tr');
      const gel = rows.find(row => row.section === 'contact-gel' && row.round === round);
      const liftA = rows.find(row => row.section === 'contact-lift' && row.round === round && row.area === 'A');
      const liftB = rows.find(row => row.section === 'contact-lift' && row.round === round && row.area === 'B');
      tr.append(elem('td', String(round)), elem('td', gel ? layerGelName(gel.code) : '—'),
        elem('td', liftA ? layerCodeName(liftA.code) : '—'), elem('td', liftB ? layerCodeName(liftB.code) : '—'));
      cBody.append(tr);
    }
    contactTable.append(cBody);
    block.append(contactTable);
    for (const reason of verification.reasons || []) block.append(elem('p', `• ${reason}`, 'small muted'));
    panel.append(block);
  }
}

function displayResult(result) {
  state.selected = result;
  chooseScreen('workbench');
  const summary = $('result-summary');
  const topActions = $('result-actions');
  const tabs = $('artifact-tabs');
  $('result-panel').hidden = false;
  $('result-title').textContent = result.title;
  topActions.replaceChildren();
  if (result.data_rows.length) topActions.append(link('Download CSV',result.csv_url));
  if (result.is_image_view) topActions.append(button('Use as working image','mini', () => adoptImage(result)));
  for (const sourceId of result.source_ids.slice(0, 6)) {
    const source = state.photos.find(photo => photo.id === sourceId);
    if (source) {
      const jump = button('Open source','mini',() => choosePhoto(source));
      jump.title = source.title;
      topActions.append(jump);
    }
  }
  if (result.kind === 'stock-fitting' && result.data_rows.length) {
    const pick = select('cut-option',result.data_rows.map(item => [item.index,`Fit ${item.index} · ${item.angle_deg}°`]),1);
    topActions.append(pick, button('Issue selected cut','primary',guarded(() => issueCut(result,pick.value,pick))));
  }
  tabs.replaceChildren();
  for (const artifact of result.artifacts) {
    const title = readable(artifact.name.replace(/\.[a-z]+$/i,''));
    if (artifact.name.endsWith('.png')) {
      const control = button(title,'artifact',() => viewArtifact(result,artifact));
      control.dataset.file = artifact.name;
      tabs.append(control);
    } else tabs.append(link(`${title} ↓`,`${artifact.url}?download=1`,'artifact'));
  }
  const first = result.artifacts.find(file => file.name.endsWith('.png'));
  if (first) viewArtifact(result, first);
  summary.replaceChildren();
  for (const [key, value] of Object.entries(result.details).filter(([,value]) => value === null || typeof value !== 'object').slice(0,15)) {
    if (key.endsWith('photo') || key === 'working_view' || key === 'primary_photo' || !value && value !== false && value !== 0) continue;
    const chip = elem('span', readable(key));
    chip.append(elem('strong', compactValue(value)));
    summary.append(chip);
  }
  renderLayerSheet(result);
  showTable(result);
}

function renderResults() {
  const root = $('result-list');
  const query = $('result-search').value.toLowerCase().trim();
  root.replaceChildren();
  const visible = state.results.filter(item => !query || `${item.title} ${item.kind}`.toLowerCase().includes(query));
  if (!visible.length) root.append(elem('p','No matching saved analyses.','empty-list'));
  for (const result of visible) {
    const row = button('', 'list-row', guarded(async () => displayResult((await api(boardPath(`/results/${result.id}`))).result)));
    const title = elem('div');
    title.append(elem('strong',result.title),elem('small',`${readable(result.kind)} · ${new Date(result.created).toLocaleString()}`));
    row.append(title,elem('span','Open','badge'));
    row.dataset.result = result.id;
    root.append(row);
  }
}

function renderCuts() {
  const root = $('cut-list');
  root.replaceChildren();
  if (!state.cuts.length) root.append(elem('p','No pieces have been issued from stock.','empty-list'));
  for (const item of state.cuts) {
    const row = button('', 'list-row', guarded(async () => displayResult((await api(boardPath(`/results/${item.fit}`))).result)));
    const title = elem('div');
    title.append(elem('strong',item.name),elem('small',`${new Date(item.issued_at).toLocaleString()} · ticket ${item.id.slice(0,8)}`));
    row.append(title,elem('span','Issued','badge'));
    root.append(row);
  }
}

function renderMarks() {
  const root = $('mark-list');
  root.replaceChildren();
  if (!state.marks.length) root.append(elem('p','No marked conditions yet.','empty-list'));
  for (const item of state.marks) {
    const row = button('', 'list-row', guarded(async () => showMark((await api(boardPath(`/marks/${item.id}`))).mark)));
    const body = elem('div');
    body.append(elem('strong',item.label),elem('small',`${item.category} · ${state.photos.find(photo => photo.id === item.photo)?.title || 'Source photo'}`));
    row.append(body,elem('span',item.status,'badge'));
    root.append(row);
  }
}

function showMark(item = null) {
  if (!item && (!state.photo || !state.points.length || state.view || state.artifact)) {
    chooseScreen('workbench');
    throw new Error('Place points on a source photo, then return to Field marks.');
  }
  state.activeMark = item;
  $('mark-card').hidden = false;
  $('mark-title').textContent = item ? item.label : 'New condition mark';
  $('mark-source').textContent = state.photos.find(photo=>photo.id === (item?.photo || state.photo?.id))?.title || '';
  const row = $('mark-fields');
  row.replaceChildren();
  if (!item) {
    const caption = elem('input'); caption.id = 'mark-label'; caption.required = true; caption.maxLength = 95;
    row.append(labeledInput('Condition label',caption));
    const options = [['pin','Pin'],['line','Line'],['outline','Outline']];
    row.append(labeledInput('Geometry',select('mark-geometry',options,state.points.length > 2 ? 'outline' : state.points.length === 2 ? 'line' : 'pin')));
    row.append(labeledInput('Category',select('mark-category',state.categories.map(value=>[value,value]),'other')));
  } else {
    row.append(labeledInput('Review state',select('mark-status',state.statuses.map(value=>[value,value]),item.status)));
  }
  row.append(labeledInput('Priority',select('mark-priority',state.priorities.map(value=>[value,value]),item?.priority || 'routine')));
  const notes = elem('textarea'); notes.id = 'mark-note'; notes.value = item?.notes || ''; notes.maxLength = 1400;
  row.append(labeledInput('Field notes',notes));
  $('mark-history').textContent = item ? item.events.map(event=>`${event.status} (${event.created.slice(0,10)})`).join(' → ') : `${state.points.length} source point${state.points.length === 1 ? '' : 's'}`;
}

async function saveMark() {
  const patch = {priority:$('mark-priority').value,notes:$('mark-note').value};
  const current = state.activeMark;
  if (current) {
    patch.version = current.version;
    patch.status = $('mark-status').value;
  } else {
    patch.label = $('mark-label').value;
    patch.category = $('mark-category').value;
    patch.geometry_kind = $('mark-geometry').value;
    patch.coordinates = patch.geometry_kind === 'pin' ? state.points.slice(-1) : state.points;
    patch.photo = state.photo.id;
  }
  const response = await api(boardPath(`/marks${current ? `/${current.id}` : ''}`),{method:current?'PATCH':'POST',body:patch});
  await openBoard(state.board.id,false);
  const saved = (await api(boardPath(`/marks/${response.mark.id}`))).mark;
  showMark(saved);
  alertMessage(`${saved.label} saved.`);
}

function assignEvents() {
  document.querySelectorAll('[data-screen]').forEach(node => node.addEventListener('click', () => chooseScreen(node.dataset.screen)));
  $('new-board').addEventListener('click', () => openBoardDialog());
  $('rename-board').addEventListener('click', () => openBoardDialog(true));
  $('close-board').addEventListener('click', () => $('board-dialog').close());
  $('board-form').addEventListener('submit', guarded(async () => {
    const path = state.editingBoard ? boardPath() : '/api/boards';
    const data = await api(path,{method:state.editingBoard?'PATCH':'POST',body:{title:$('board-label').value,notes:$('board-notes').value}});
    $('board-dialog').close();
    await refreshBoards();
    await openBoard(data.board.id,!state.editingBoard);
  }));
  $('demo').addEventListener('click', guarded(async () => {
    const data = await api('/api/demo',{method:'POST'});
    await refreshBoards();
    await openBoard(data.board.id);
    alertMessage('Demo photographs loaded. Choose an analysis tool.');
  }));
  $('board-select').addEventListener('change', guarded(async () => openBoard($('board-select').value)));
  $('upload').addEventListener('click', guarded(() => { if (!state.board) throw new Error('Create or choose a board before uploading.'); $('file-input').click(); }));
  $('file-input').addEventListener('change', guarded(async () => {
    const form = new FormData();
    for (const file of $('file-input').files) form.append('photos',file);
    if (!form.has('photos')) return;
    const data = await api(boardPath('/photos'),{method:'POST',body:form});
    await openBoard(state.board.id,false);
    choosePhoto(data.photos[0]);
    $('file-input').value = '';
    alertMessage(`${data.photos.length} source photo${data.photos.length === 1 ? '' : 's'} added.`);
  }));
  $('working-photo').addEventListener('load', updateCanvas);
  $('working-photo').addEventListener('error', () => alertMessage('This image could not be displayed.',true));
  new ResizeObserver(updateCanvas).observe($('canvas'));
  $('ink').addEventListener('pointermove', event => {
    const [x,y] = cursorLocation(event);
    $('cursor').textContent = `X ${x}   Y ${y}   ·   ${state.points.length} marked`;
  });
  $('ink').addEventListener('click', event => {
    if (state.artifact || state.points.length >= 90) return;
    state.points.push(cursorLocation(event));
    applyViewer();
  });
  $('undo-point').addEventListener('click',()=>{state.points.pop();applyViewer();});
  $('clear-points').addEventListener('click',()=>{state.points=[];applyViewer();});
  $('show-original').addEventListener('click',()=>{state.artifact=null;state.view=null;state.points=[];applyViewer();});
  $('zoom-in').addEventListener('click',()=>{state.zoom=Math.min(4,state.zoom*1.3);updateCanvas();});
  $('zoom-out').addEventListener('click',()=>{state.zoom=Math.max(.5,state.zoom/1.3);updateCanvas();});
  $('tool-form').addEventListener('submit',guarded(runAnalysis));
  $('load-preset').addEventListener('click',guarded(()=>loadPreset(true)));
  $('apply-json').addEventListener('click',guarded(()=>{
    let settings;
    try { settings = JSON.parse($('settings-json').value); } catch { throw new Error('Detailed settings need valid JSON.'); }
    if (!settings || typeof settings !== 'object' || Array.isArray(settings)) throw new Error('Detailed settings need a JSON object.');
    state.settings = settings;
    renderFields();
  }));
  $('result-search').addEventListener('input',renderResults);
  $('mark-current').addEventListener('click',guarded(()=>showMark()));
  $('mark-form').addEventListener('submit',guarded(saveMark));
  $('package-form').addEventListener('submit',guarded(async event=>{
    const data = await api('/api/evidence/verify',{method:'POST',body:new FormData(event.currentTarget)});
    const summary = data.details;
    const message = summary.verified ? `Verified ${summary.compared} evidence files.` : `${summary.changed_files.length} changed, ${summary.missing_files.length} missing, ${summary.unlisted_files.length} unexpected.`;
    $('package-output').replaceChildren(elem('p',message,'muted'));
  }));
}

async function main() {
  const catalog = await api('/api/tools');
  state.catalogs = catalog.groups;
  state.categories = catalog.mark_categories;
  state.statuses = catalog.mark_states;
  state.priorities = catalog.priorities;
  assignEvents();
  renderGroups();
  renderPhotos();
  renderResults();
  renderMarks();
  renderCuts();
  await refreshBoards();
  const selected = new URLSearchParams(location.search).get('board') || localStorage.getItem('tessera-last-board');
  if (selected && state.boards.some(board=>board.id===selected)) await openBoard(selected);
}

main().catch(error => alertMessage(error.message,true));
