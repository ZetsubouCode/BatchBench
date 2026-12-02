(() => {
  const q = id => document.getElementById(id);
  const form = q('epub-form');
  if (!form) return;
  const field = name => form.elements.namedItem(name);
  const source = field('epub_input'), destination = field('output_dir');
  const preview = q('epub-preview'), execute = q('epub-execute');
  const store = 'bb-form-epub_extractor';
  const checks = ['recursive', 'use_reading_order', 'extract_cover', 'extract_svg', 'create_report'];
  const numberFields = [field('start_number'), field('pad')];
  let plan = null, busy = false, picking = false, resultPath = '', reportPath = '';
  let sourceKind = '';
  const text = (id, value) => { q(id).textContent = value; };
  const show = (id, yes) => { q(id).hidden = !yes; };
  const base = value => value.trim().replace(/[\\/]+$/, '').split(/[\\/]/).pop() || '';
  const overwrite = () => field('overwrite').value === 'on';
  const original = () => field('rename_mode').value === 'original';
  const isFile = () => sourceKind === 'file' || (!sourceKind && /\.epub$/i.test(source.value.trim()));
  const customLimit = () => !isFile() && field('epub_limit_ui').value === 'custom';
  const fmt = n => new Intl.NumberFormat().format(n);
  const icon = name => { const el = document.createElement('i'); el.className = 'bi bi-' + name; el.setAttribute('aria-hidden', 'true'); return el; };

  function setStatus(message, severity = '') {
    const el = q('epub-status');
    el.className = 'small mt-3 mb-2 ' + (severity === 'error' ? 'text-danger' : severity === 'warning' ? 'text-warning' : 'text-muted');
    el.textContent = message;
  }
  function treeRow(label, iconName, level = 0) {
    const row = document.createElement('div');
    row.className = 'epub-tree-row';
    row.style.paddingInlineStart = (level * 14) + 'px';
    const i = icon(iconName);
    i.classList.add(level < 2 ? 'text-warning' : 'text-info');
    const span = document.createElement('span');
    span.textContent = label; span.title = label;
    row.append(i, span);
    q('epub-tree').append(row);
  }
  function examples() {
    if (original()) return ['cover.jpg', 'page_01.png', 'page_02.jpg'];
    if (numberFields.some(f => !f.validity.valid || f.value === '')) return [];
    const start = Number(field('start_number').value), pad = Number(field('pad').value);
    return ['.jpg', '.png', '.jpg'].map((ext, i) => String(start + i).padStart(pad, '0') + ext);
  }
  function renderTree() {
    const names = examples(), target = q('epub-filename-examples');
    target.replaceChildren();
    for (const name of names) {
      const cell = document.createElement('div'), code = document.createElement('span');
      code.className = 'font-monospace'; code.textContent = name;
      cell.append(icon('file-earmark-image'), code); target.append(cell);
    }
    if (!names.length) target.textContent = 'Enter valid numbering settings.';
    q('epub-tree').replaceChildren();
    treeRow(destination.value.trim() || 'Output folder', 'folder2-open');
    const first = plan?.books?.[0];
    const rawStem = base(source.value).replace(/\.epub$/i, '');
    const stem = rawStem.replace(/[^A-Za-z0-9._ -]+/g, '_').replace(/^[ ._]+|[ ._]+$/g, '') || 'epub';
    treeRow(first ? first.folder : isFile() ? stem : 'volume_01', 'folder2', 1);
    for (const name of (first ? first.examples : names)) treeRow(name, 'file-earmark-image', 2);
    if (!first || first.found > first.examples.length) treeRow('…', 'three-dots', 2);
    if (first?.report_name) treeRow(first.report_name, 'file-earmark-code', 2);
    else if (!first && field('create_report').checked) treeRow('extract_report.json', 'file-earmark-code', 2);
    if (plan && plan.book_count > 1) treeRow('+' + fmt(plan.book_count - 1) + ' more EPUB folders', 'folders', 1);
    text('epub-tree-caption', first ? 'Previewed filenames from the first EPUB' : 'Illustrative structure · extensions follow the source');
  }
  function sync() {
    show('epub-recursive-row', !isFile());
    field('recursive').disabled = isFile();
    show('epub-limit-row', !isFile());
    show('epub-numbering', !original());
    numberFields.forEach(f => { f.disabled = original(); });
    show('epub-custom-limit-row', customLimit());
    q('epub-custom-limit').disabled = !customLimit();
    field('limit').value = customLimit() ? q('epub-custom-limit').value : '0';
    text('epub-source-kind', !source.value.trim() ? 'Choose a file or batch folder.' : isFile() ? 'Single EPUB file' : 'Folder input · batch extraction');
    const changes = [field('extract_svg').checked, !field('create_report').checked, customLimit(), overwrite()].filter(Boolean).length;
    text('epub-custom', overwrite() ? 'Overwrite enabled' : changes ? changes + ' customized' : '');
    text('epub-conflict-summary', overwrite() ? 'Existing matching files may be replaced' : 'Keep existing files · rename conflicts');
    q('epub-conflict-summary').classList.toggle('text-warning', overwrite());
    text('epub-report-summary', field('create_report').checked ? 'JSON report enabled' : 'JSON report disabled');
    show('epub-risk', overwrite());
    execute.classList.toggle('btn-warning', overwrite());
    execute.classList.toggle('btn-primary', !overwrite());
    execute.innerHTML = '<i class="bi bi-box-arrow-down me-1" aria-hidden="true"></i>' + (overwrite() ? 'Extract & replace' : 'Extract Images');
    const valid = !!source.value.trim() && !!destination.value.trim() && form.checkValidity();
    preview.disabled = !valid || busy || picking;
    execute.disabled = !valid || busy || picking || (overwrite() && (!plan?.token || !plan.found));
    form.setAttribute('aria-busy', String(busy || picking));
    renderTree();
  }
  function save() {
    try {
      const data = {};
      for (const name of checks) data[name] = field(name).checked;
      for (const name of ['epub_input','output_dir','rename_mode','start_number','pad','limit']) data[name] = field(name).value;
      data.limit = field('epub_limit_ui').value === 'custom' ? q('epub-custom-limit').value : '0';
      data.overwrite = false;
      localStorage.setItem(store, JSON.stringify(data));
    } catch (_) {}
  }
  function restore() {
    try {
      const old = JSON.parse(localStorage.getItem(store) || '{}') || {};
      for (const name of checks) if (typeof old[name] === 'boolean') field(name).checked = old[name];
      for (const name of ['epub_input','output_dir','start_number','pad']) if (old[name] != null) field(name).value = String(old[name]);
      if (['original','sequential'].includes(old.rename_mode)) field('rename_mode').value = old.rename_mode;
      if (Number.isInteger(Number(old.limit)) && Number(old.limit) > 0) {
        field('epub_limit_ui').value = 'custom'; q('epub-custom-limit').value = String(old.limit);
      }
    } catch (_) {}
    field('overwrite').value = 'off';
  }
  function invalidate() {
    plan = null; field('epub_plan_token').value = '';
    show('epub-plan', false); show('epub-empty', true);
    sync();
    setStatus(!source.value.trim() || !destination.value.trim() ? 'Choose source and destination.' :
      overwrite() ? 'Preview before replacing existing files.' : 'Ready to preview or extract.');
  }
  function metrics(id, data) {
    const target = q(id); target.replaceChildren();
    for (const [label, value] of data) {
      const box = document.createElement('div'), number = document.createElement('strong'), caption = document.createElement('span');
      number.textContent = fmt(value); caption.textContent = label; caption.className = 'small text-muted';
      box.append(number, caption); target.append(box);
    }
  }
  function books(id, data, dry) {
    const target = q(id); target.replaceChildren();
    for (const book of data.books || []) {
      const row = document.createElement('div'); row.className = 'epub-book-row';
      const name = document.createElement('strong'); name.className = 'small';
      name.append(icon(book.errors ? 'x-circle' : book.warnings ? 'exclamation-circle' : dry ? 'file-earmark' : 'check-circle'), document.createTextNode(' ' + book.name));
      name.classList.add(book.errors ? 'text-danger' : book.warnings ? 'text-warning' : dry ? 'text-info' : 'text-success');
      const detail = document.createElement('div'); detail.className = 'small text-muted mt-1';
      detail.textContent = (dry ? fmt(book.found) + ' planned' : fmt(book.extracted) + ' extracted · ' + fmt(book.skipped) + ' skipped') +
        ' · ' + (book.mode === 'reading_order' ? 'Reading order' : 'Archive order') +
        (book.warnings ? ' · ' + book.warnings + ' warnings' : '') + (book.errors ? ' · ' + book.errors + ' errors' : '');
      row.append(name, detail);
      if (dry && book.examples?.length) {
        const sample = document.createElement('div'); sample.className = 'small font-monospace mt-1';
        sample.textContent = book.examples.join(' · '); row.append(sample);
      }
      if (!dry && book.report) {
        const action = document.createElement('button'); action.type = 'button'; action.className = 'btn btn-sm btn-link p-0 mt-1';
        action.textContent = 'Open report'; action.addEventListener('click', () => openPath(book.report)); row.append(action);
      }
      target.append(row);
    }
    if (data.book_count > (data.books || []).length) {
      const tail = document.createElement('div'); tail.className = 'small text-muted';
      tail.textContent = 'Additional EPUBs are listed in the detailed log.'; target.append(tail);
    }
  }
  function payload(dry) {
    const data = new FormData(form);
    for (const name of checks) data.set(name, field(name).checked && !field(name).disabled ? 'on' : 'off');
    data.set('dry_run', dry ? '1' : '0');
    data.set('start_number', original() ? '1' : field('start_number').value);
    data.set('pad', original() ? '3' : field('pad').value);
    data.delete('epub_limit_ui');
    return data;
  }
  function valid() {
    if (!form.checkValidity()) {
      const invalid = form.querySelector('input:invalid');
      if (invalid?.closest('details')) invalid.closest('details').open = true;
      form.reportValidity(); return false;
    }
    return !!source.value.trim() && !!destination.value.trim();
  }
  function renderPlan(data) {
    const meta = data.result || {}, details = meta.artifacts?.epub, counts = meta.counts || {};
    if (!details) throw Error(data.error || 'Preview failed.');
    plan = details; field('epub_plan_token').value = details.token || '';
    metrics('epub-plan-metrics', [['EPUB files',details.book_count],['Images planned',details.found],['Collision renames',counts.conflicts || 0],['Files to replace',details.replacements || 0]]);
    books('epub-plan-books', details, true);
    const warning = [...(meta.issues || [])].slice(0, 4).join(' · ');
    text('epub-plan-notice', [warning, details.found ? '' : 'No eligible images found.'].filter(Boolean).join(' · '));
    q('epub-plan-notice').className = 'small mt-2 ' + (counts.errors ? 'text-danger' : counts.warnings ? 'text-warning' : 'text-muted');
    text('epub-preview-log', data.log || '');
    show('epub-empty', false); show('epub-plan', true);
    setStatus('Preview completed · no files written' + (counts.errors || counts.warnings ? ' · review issues' : '.'), counts.errors || counts.warnings ? 'warning' : '');
  }
  function renderResult(data) {
    const meta = data.result || {}, details = meta.artifacts?.epub || {}, counts = meta.counts || {};
    const failed = !data.ok || !!counts.errors, warnings = !!counts.warnings;
    const partial = failed && (counts.created || 0) > 0;
    const title = partial ? 'Extraction partially completed' : failed ? 'Extraction failed' : warnings ? 'Extraction completed with warnings' : 'Extraction completed';
    const tone = partial || warnings && !failed ? 'warning' : failed ? 'danger' : 'success';
    text('epub-result-title', title);
    q('epub-result-icon').className = 'bi fs-4 text-' + tone + ' bi-' + (tone === 'success' ? 'check-circle' : tone === 'danger' ? 'x-circle' : 'exclamation-triangle');
    metrics('epub-result-metrics', meta.artifacts?.epub ? [['EPUB files', details.book_count],['Extracted',counts.created || 0],['Skipped',counts.skipped || 0],['Failed images',details.failed_images || 0],['Warnings',counts.warnings || 0],['Errors',counts.errors || 0]] : (counts.errors != null ? [['Errors',counts.errors]] : []));
    resultPath = meta.output_path || '';
    reportPath = (details.books || []).find(b => b.report)?.report || '';
    text('epub-result-message', [data.error || meta.error, resultPath, counts.conflicts ? fmt(counts.conflicts) + ' planned collision renames' : '', ...(meta.issues || []).slice(0,4)].filter(Boolean).join(' · '));
    books('epub-result-books', details, false);
    text('epub-result-log', data.log || '');
    show('epub-open', !!resultPath && ((counts.created || 0) > 0 || !!reportPath));
    show('epub-open-report', !!reportPath && details.book_count === 1);
    text('epub-open-status', '');
    show('epub-result', true); q('epub-result-title').focus();
  }
  async function run(dry) {
    if (busy || picking || !valid()) return;
    if (!dry && overwrite()) {
      if (!plan?.token || !plan.found) return;
      if (!window.confirm('Extract to ' + destination.value.trim() + '?\n' + fmt(plan.replacements) + ' existing image/report files are planned for replacement.\nSource EPUB files remain unchanged.')) return;
    }
    const body = payload(dry);
    busy = true; sync();
    const controls = Array.from(form.querySelectorAll('input,select,button')).filter(el => !el.disabled);
    controls.forEach(el => { el.disabled = true; });
    setStatus(dry ? 'Inspecting EPUB archives…' : 'Extracting images…');
    q('epub-status').classList.add('assembly-busy');
    if (dry) { plan = null; field('epub_plan_token').value = ''; show('epub-plan', false); show('epub-empty', true); }
    else show('epub-result', false);
    try {
      const response = await fetch(form.action, {method:'POST',headers:{'X-Requested-With':'fetch'},body});
      const data = await response.json();
      if (dry) renderPlan(data);
      else { renderResult(data); invalidate(); setStatus(data.ok ? 'Extraction finished. Review the result below.' : 'Review errors before retrying.', data.ok ? '' : 'warning'); }
    } catch (error) {
      plan = null; field('epub_plan_token').value = '';
      show('epub-plan', false); show('epub-empty', true);
      setStatus((dry ? 'Preview failed: ' : 'Request failed; inspect output before retrying: ') + error.message, 'error');
    } finally {
      controls.forEach(el => { el.disabled = false; });
      busy = false; q('epub-status').classList.remove('assembly-busy'); sync();
    }
  }
  async function openPath(path) {
    if (!path) return;
    try {
      const response = await fetch('/api/pipeline/open-path', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path})});
      const data = await response.json();
      if (!response.ok || !data.ok) throw Error(data.error || 'Could not open path.');
      text('epub-open-status', 'Opened in the operating system.');
    } catch (error) { text('epub-open-status', error.message); }
  }
  q('epub-file-picker').addEventListener('click', async () => {
    if (busy || picking) return;
    picking = true; sync(); q('epub-file-picker').disabled = true;
    show('epub-picker-status', true); text('epub-picker-status', 'Choose an EPUB in the operating system dialog…');
    try {
      const response = await fetch('/api/native-folder-picker', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({initial_dir:source.value.trim(),kind:'epub'})});
      const data = await response.json();
      if (!response.ok || !data.ok) throw Error((data.error || 'Native file picker unavailable.') + (data.fallback_allowed ? ' Paste the full EPUB path instead.' : ''));
      if (!data.cancelled && data.path) {
        source.value = data.path;
        source.dispatchEvent(new Event('input', {bubbles:true}));
        source.dispatchEvent(new Event('change', {bubbles:true}));
        sourceKind = 'file'; invalidate(); save();
      }
      show('epub-picker-status', false);
    } catch (error) { text('epub-picker-status', error.message || 'Paste the full EPUB path instead.'); source.focus(); }
    finally { picking = false; q('epub-file-picker').disabled = false; sync(); }
  });
  // The shared folder browser dispatches input/change. Manual paths stay editable.
  function changed(event) {
    if (!event.target.matches('input,select')) return;
    if (event.target === source) { sourceKind = ''; show('epub-picker-status', false); }
    invalidate(); save();
  }
  form.addEventListener('input', changed);
  form.addEventListener('change', changed);
  q('epub-reset').addEventListener('click', () => {
    field('extract_svg').checked = false; field('create_report').checked = true;
    field('epub_limit_ui').value = 'all'; q('epub-custom-limit').value = '1';
    field('overwrite').value = 'off'; invalidate(); save();
  });
  preview.addEventListener('click', () => run(true));
  form.addEventListener('submit', event => { event.preventDefault(); run(false); });
  q('epub-open').addEventListener('click', () => openPath(resultPath));
  q('epub-open-report').addEventListener('click', () => openPath(reportPath));
  restore(); invalidate();
})();
