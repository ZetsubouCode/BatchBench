(() => {
  const form = document.getElementById('wt-form');
  if (!form || form.dataset.bound) return;
  form.dataset.bound = '1';
  const q = id => document.getElementById(id);
  const source = q('wt_folder'), output = q('wt_out_dir'), chapter = q('wt-chapter');
  const presets = {
    standard: [12, 10, 98, 2, 128],
    strict: [20, 5, 99, 0, 128],
    relaxed: [8, 25, 95, 4, 128],
  };
  const tune = ['wt_min_stripe','wt_tolerance','wt_row_ratio','wt_max_gap','wt_min_panel'];
  const defaults = {wt_glob:'*.*',wt_exts:'.png,.jpg,.jpeg,.webp',wt_sort_by:'name',wt_sort_dir:'asc',wt_resize:'match-width',wt_stripe_colors:'#FFFFFF'};
  const storageKey = window.bbProjectHub?.key('bb-form-webtoon') || 'bb-form-webtoon';
  const mode = () => form.querySelector('[name="wt_destination_mode"]:checked').value;
  let chapters = [], inspectedKey = '', inspectVersion = 0, previewVersion = 0, preferredChapter = '';
  let inspectTimer, inspecting = false, previewing = false, splitting = false;
  const setText = (id, text) => { q(id).textContent = text; };
  const status = (id, message, error = false) => {
    setText(id, message);
    q(id).classList.toggle('text-warning', error);
  };
  const stored = () => { try { return JSON.parse(localStorage.getItem(storageKey) || '{}') || {}; } catch (_) { return {}; } };
  function persist() {
    try {
      const data = {};
      for (const id of [...Object.keys(defaults), ...tune, 'wt_folder','wt_out_dir']) data[id] = q(id).value;
      data.wt_destination_mode = mode();
      data.wt_save_strip = q('wt_save_strip').checked;
      localStorage.setItem(storageKey, JSON.stringify(data));
    } catch (_) {}
  }
  function syncMode() {
    const custom = mode() === 'custom';
    q('wt-custom-destination').hidden = !custom;
    output.disabled = !custom;
    output.required = custom;
    q('wt_overwrite').value = q('wt-conflict').value === 'overwrite' ? '1' : '0';
    q('wt-overwrite-note').hidden = q('wt_overwrite').value !== '1';
    setText('wt-custom-path', custom && output.value.trim() ? output.value.trim() + ' / [chapter]' : '');
    if (!custom && !chapters.length) setText('wt-auto-path', source.value.trim() ? 'Each detected chapter / _panels' : 'Each chapter / _panels');
  }
  function syncTune() {
    const vals = tune.map(id => Number(q(id).value));
    tune.forEach((id,i) => {
      const slider = q(id + '_range');
      slider.value = String(Math.max(Number(slider.min), Math.min(Number(slider.max), vals[i])));
    });
    q('wt_white_threshold').value = String(255 - vals[1]);
    const match = Object.keys(presets).find(key => presets[key].every((v,i) => v === vals[i] && q(tune[i]).value !== ''));
    const label = match ? match[0].toUpperCase() + match.slice(1) : 'Custom';
    setText('wt-preset-state', label);
    setText('wt-tune-summary', label + ' · ' + vals[0] + ' px separator · ±' + vals[1] + ' · ' + vals[2] + '% coverage');
    form.querySelectorAll('[data-wt-preset]').forEach(btn => btn.setAttribute('aria-pressed', String(btn.dataset.wtPreset === match)));
  }
  function applyPreset(key) { tune.forEach((id,i) => { q(id).value = presets[key][i]; }); syncTune(); }
  function normalizeHex(value) {
    let v = String(value || '').trim().replace(/^#/, '');
    if (/^[0-9a-f]{3}$/i.test(v)) v = v.split('').map(c => c+c).join('');
    return /^[0-9a-f]{6}$/i.test(v) ? '#' + v.toUpperCase() : '';
  }
  const colors = () => [...new Set(q('wt_stripe_colors').value.split(/[\s,;]+/).map(normalizeHex).filter(Boolean))];
  function changeColors(list) {
    if (!list.length) { status('wt-color-error','Keep at least one separator color selected.',true); return; }
    q('wt_stripe_colors').value = list.join(', ');
    status('wt-color-error',''); renderColors(); changed();
  }
  function renderColors() {
    const list = colors();
    form.querySelectorAll('[data-wt-color]').forEach(btn => btn.setAttribute('aria-pressed', String(list.includes(btn.dataset.wtColor))));
    q('wt_stripe_color_chips').replaceChildren();
    for (const hex of list) {
      const btn = document.createElement('button');
      btn.type = 'button'; btn.className = 'wt-chip';
      btn.setAttribute('aria-label','Remove separator color ' + hex);
      const swatch = document.createElement('span'); swatch.className='wt-swatch'; swatch.style.backgroundColor=hex;
      btn.append(swatch, document.createTextNode(hex + ' ×'));
      btn.disabled = splitting || previewing;
      btn.addEventListener('click', () => changeColors(list.filter(c=>c!==hex)));
      q('wt_stripe_color_chips').append(btn);
    }
  }
  const exts = () => [...new Set(q('wt_exts').value.split(',').map(s=>s.trim().toLowerCase().replace(/^\./,'')).filter(s=>/^[a-z0-9]+$/.test(s)))];
  function renderExts() {
    const selected = exts();
    const all = [...new Set(['png','jpg','jpeg','webp',...selected])];
    q('wt-format-chips').replaceChildren();
    for (const ext of all) {
      const btn = document.createElement('button'); btn.type='button'; btn.className='wt-chip';
      btn.textContent = (selected.includes(ext) ? '✓ ' : '') + ext.toUpperCase();
      btn.setAttribute('aria-pressed', String(selected.includes(ext)));
      btn.disabled = splitting || previewing;
      btn.addEventListener('click',()=>{
        const next = selected.includes(ext) ? selected.filter(e=>e!==ext) : [...selected,ext];
        if (!next.length) { status('wt-ext-error','Select at least one format.',true); return; }
        q('wt_exts').value = next.map(e=>'.'+e).join(',');
        status('wt-ext-error',''); renderExts(); changed(true);
      });
      q('wt-format-chips').append(btn);
    }
    setText('wt-order-summary', selected.map(e=>e.toUpperCase()).join(', ') + ' · ' + (q('wt_sort_by').value==='name'?'Natural':'Date created') + ' ' + (q('wt_sort_dir').value==='asc'?'ascending':'descending'));
  }
  function data() {
    const fields = Object.fromEntries(new FormData(form));
    fields.wt_save_strip = q('wt_save_strip').checked;
    fields.wt_overwrite = q('wt_overwrite').value === '1';
    fields.wt_dry_run = false;
    fields.wt_chapter = chapter.value;
    return fields;
  }
  function discoveryKey() {
    const d = data();
    return JSON.stringify([d.wt_folder, d.wt_out_dir || '', d.wt_glob, d.wt_exts, d.wt_sort_by, d.wt_sort_dir]);
  }
  function updateActions() {
    const ready = chapters.length > 0 && inspectedKey === discoveryKey() && !inspecting;
    q('wt-preview-button').disabled = q('wt-preview-refresh').disabled = !ready || splitting || previewing;
    q('wt-split').disabled = q('wt-refine').disabled = !ready || splitting || previewing;
    chapter.disabled = !ready || splitting || previewing;
    q('wt-inspect').disabled = inspecting || previewing || splitting;
    q('wt-reset').disabled = previewing || splitting;
  }
  function clearPreview(title, note) {
    previewVersion++;
    q('wt-image-wrap').hidden = true;
    q('wt-preview-image').removeAttribute('src');
    q('wt-overlays').replaceChildren();
    q('wt-preview-results').hidden = true;
    q('wt-empty').hidden = false;
    setText('wt-empty-title',title); setText('wt-empty-note',note);
    status('wt-preview-status','Preview is read-only.');
  }
  function renderChapterInfo() {
    const item = chapters.find(c=>c.id === chapter.value);
    setText('wt-chapter-info',item ? item.pages + ' pages · ' + item.first_page + ' → ' + item.last_page : '');
    if (item && mode()==='auto') setText('wt-auto-path', chapters.length===1 ? item.output : chapters.length + ' chapter folders · _panels in each');
    if (item && mode()==='custom') setText('wt-custom-path', chapters.length===1 ? item.output : chapters.length + ' chapter folders under ' + output.value);
  }
  async function call(action, payload) {
    const response = await fetch('/api/webtoon/' + action, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload),cache:'no-store'});
    const result = await response.json();
    if (!response.ok || !result.ok) {
      const error = new Error(result.error || 'Operation failed.');
      error.result = result;
      throw error;
    }
    return result;
  }
  const visible = () => !form.closest('.tab-pane') || form.closest('.tab-pane').classList.contains('active');
  function queueInspect() {
    clearTimeout(inspectTimer);
    inspectVersion++;
    if (chapters.length) preferredChapter = chapter.value;
    inspectedKey = ''; chapters = [];
    chapter.replaceChildren(new Option('Choose source first',''));
    setText('wt-chapter-info','');
    setText('wt-auto-path','Each detected chapter / _panels');
    clearPreview('Preview not ready','Inspect source to continue.');
    updateActions();
    if (!source.value.trim()) { status('wt-source-status','Choose a folder to inspect its pages.'); return; }
    if (mode()==='custom' && !output.value.trim()) { status('wt-source-status','Choose a custom output folder or use Automatic.',true); return; }
    status('wt-source-status','Source settings changed. Inspecting when ready…');
    if (visible()) inspectTimer = setTimeout(inspect,350);
  }
  async function inspect() {
    clearTimeout(inspectTimer);
    if (!visible() || splitting || previewing || !source.value.trim() || (mode()==='custom' && !output.value.trim())) return;
    const key = discoveryKey(), version = ++inspectVersion, previous = preferredChapter || chapter.value;
    inspectedKey = ''; inspecting = true;
    clearPreview('Inspecting source','Finding chapter folders and page files.');
    status('wt-source-status','Inspecting source…'); updateActions();
    try {
      const result = await call('inspect',data());
      if (version !== inspectVersion || key !== discoveryKey()) return;
      chapters = result.chapters; inspectedKey = key;
      chapter.replaceChildren(...chapters.map(c=>new Option(c.name + ' (' + c.pages + ' pages)',c.id)));
      if (chapters.some(c=>c.id===previous)) chapter.value=previous;
      status('wt-source-status',result.pages + ' pages · ' + chapters.length + ' chapter' + (chapters.length===1?'':'s') + ' detected');
      renderChapterInfo();
      clearPreview('Source ready','Choose a chapter and click Preview to see the actual cuts.');
    } catch (error) {
      if (version!==inspectVersion) return;
      chapters=[]; inspectedKey='';
      chapter.replaceChildren(new Option('No available chapters',''));
      status('wt-source-status',error.message,true);
      clearPreview('Source unavailable','Check the folder and file selection settings.');
    } finally {
      // A later inspection owns the busy state. An invalidated request must not
      // leave the interface disabled if the next source is empty or hidden.
      if (version===inspectVersion || !source.value.trim() || (mode()==='custom'&&!output.value.trim()) || !visible()) inspecting=false;
      updateActions();
    }
  }
  function changed(discovery = false) {
    syncMode(); syncTune(); if(discovery)renderExts(); persist();
    if (discovery || inspectedKey !== discoveryKey()) queueInspect();
    else { clearPreview('Preview needs refresh','Settings changed. Preview again to verify cuts.'); updateActions(); }
  }
  function validate() {
    syncTune(); syncMode();
    if (!form.reportValidity()) return false;
    return true;
  }
  form.addEventListener('invalid', event => { const details=event.target.closest('details'); if(details) details.open=true; },true);
  function setBusy(active) {
    // Freeze controls while a request owns the settings; restore the exact
    // previous disabled states (e.g. automatic destination) on completion.
    if (active) {
      q('wt-reset').disabled = true;
      form.setAttribute('aria-busy','true');
      form.querySelectorAll('input:not([type=hidden]),select,button').forEach(el=>{
        el.dataset.wtWasDisabled=el.disabled?'1':'0'; el.disabled=true;
      });
    } else {
      form.removeAttribute('aria-busy');
      form.querySelectorAll('[data-wt-was-disabled]').forEach(el=>{el.disabled=el.dataset.wtWasDisabled==='1';delete el.dataset.wtWasDisabled;});
      syncMode(); renderColors(); renderExts(); updateActions();
    }
  }
  async function preview() {
    if (splitting || previewing || !validate() || inspectedKey!==discoveryKey()) return;
    const payload=data();
    clearPreview('Analyzing chapter…','Detecting separators at original resolution.');
    const version=previewVersion;
    previewing=true; setBusy(true);
    status('wt-preview-status','Analyzing selected chapter. No files will be written.');
    try {
      const result=await call('preview',payload);
      if (version!==previewVersion) return;
      q('wt-preview-image').src='data:image/jpeg;base64,'+result.thumbnail;
      const overlay=q('wt-overlays'); overlay.replaceChildren();
      for (const [ranges,discard] of [[result.stripes,false],[result.discarded,true]]) {
        for (const [top,bottom] of ranges) {
          const node=document.createElement('span'); node.className='wt-band'+(discard?' wt-discard':'');
          node.style.top=(top/result.height*100)+'%';
          node.style.height=((bottom-top+(discard?0:1))/result.height*100)+'%';
          overlay.append(node);
        }
      }
      q('wt-empty').hidden=true; q('wt-image-wrap').hidden=false; q('wt-preview-results').hidden=false;
      setText('wt-stat-pages',result.pages); setText('wt-stat-separators',result.separator_count); setText('wt-stat-panels',result.panel_count);
      status('wt-stat-warnings',result.discarded_count+' short segments discarded · '+result.conflicts+' existing output files'+(!result.panel_count?' · No panels detected':''),Boolean(result.discarded_count||result.conflicts||!result.panel_count));
      setText('wt-preview-examples',result.output_examples.length ? 'Output: '+result.output_examples.join(' · ') : 'No output files planned.');
      status('wt-preview-status','Selected chapter only · '+result.width+' × '+result.height+' px · No files written.');
    } catch(error) {
      if(version===previewVersion) { clearPreview('Preview failed','Check the source images and detection settings.'); status('wt-preview-status',error.message,true); }
    } finally { previewing=false; setBusy(false); if(inspectedKey!==discoveryKey())queueInspect(); }
  }
  function renderResult(response) {
    const result=response.result||{}, ok=response.ok===true;
    q('wt-result').hidden=false;
    setText('wt-result-title',ok?'Split completed':result.state==='partial'?'Split partially completed':'Split failed');
    q('wt-result-title').classList.toggle('text-danger',!ok);
    setText('wt-result-error',response.error||'');
    q('wt-result-counts').replaceChildren();
    for (const [key,value] of Object.entries(result.counts||{})) {
      const div=document.createElement('div'), dt=document.createElement('dt'), dd=document.createElement('dd');
      dt.textContent=key.replaceAll('_',' '); dd.textContent=value; div.append(dt,dd); q('wt-result-counts').append(div);
    }
    q('wt-result-outputs').replaceChildren();
    for (const path of result.artifacts?.output_folders||[]) {
      const row=document.createElement('div'); row.className='d-flex align-items-center flex-wrap gap-2';
      const label=document.createElement('span'); label.className='wt-note flex-grow-1'; label.textContent=path;
      const button=document.createElement('button'); button.type='button'; button.className='btn btn-sm btn-outline-light'; button.textContent='Open folder';
      button.addEventListener('click',async()=>{
        try {
          const r=await fetch('/api/pipeline/open-path',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path})});
          const body=await r.json(); if(!body.ok)throw new Error(body.error||'Could not open folder.');
        }catch(error){status('wt-action-status',error.message,true);}
      });
      row.append(label,button); q('wt-result-outputs').append(row);
    }
    q('wt-result-issues').replaceChildren();
    for(const issue of result.issues||[]){const li=document.createElement('li');li.textContent=issue;q('wt-result-issues').append(li);}
    setText('wt-result-log',response.log||response.error||'');
    q('wt-result').scrollIntoView({block:'nearest'});
  }
  form.addEventListener('submit',async event=>{
    event.preventDefault();
    if(splitting||previewing||!validate()||inspectedKey!==discoveryKey())return;
    const payload=data();
    if(payload.wt_overwrite && !window.confirm('Replace matching output PNGs in all '+chapters.length+' detected chapter folders? Original pages are not edited. Older unmatched outputs remain.'))return;
    splitting=true; setBusy(true);
    status('wt-action-status','Splitting '+chapters.length+' chapter(s)…');
    q('wt-result').hidden=true;
    try { renderResult(await call('split',payload)); status('wt-action-status','Split completed.'); }
    catch(error){renderResult(error.result||{ok:false,error:error.message});status('wt-action-status',error.message,true);}
    finally { splitting=false;setBusy(false);clearPreview('Preview needs refresh','Output files may have changed. Preview again to check conflicts.'); if(inspectedKey!==discoveryKey())queueInspect(); }
  });
  form.querySelectorAll('[data-wt-preset]').forEach(btn=>btn.addEventListener('click',()=>{applyPreset(btn.dataset.wtPreset);changed();}));
  q('wt-reset-detection').addEventListener('click',()=>{applyPreset('standard');changed();});
  q('wt-reset').addEventListener('click',()=>{
    if(splitting || previewing)return;
    for(const [id,value] of Object.entries(defaults))q(id).value=value;
    q('wt_save_strip').checked=false;q('wt-conflict').value='skip';
    applyPreset('standard');renderColors();changed(true);
  });
  tune.forEach(id=>{
    q(id).addEventListener('input',()=>changed());
    q(id+'_range').addEventListener('input',()=>{q(id).value=q(id+'_range').value;changed();});
  });
  form.querySelectorAll('[data-wt-color]').forEach(btn=>btn.addEventListener('click',()=>{
    const list=colors(), hex=btn.dataset.wtColor;
    changeColors(list.includes(hex)?list.filter(v=>v!==hex):[...list,hex]);
  }));
  q('wt-custom-color-toggle').addEventListener('click',()=>{
    const el=q('wt-color-entry');el.hidden=!el.hidden;q('wt-custom-color-toggle').setAttribute('aria-expanded',String(!el.hidden));if(!el.hidden)q('wt-color-hex').focus();
  });
  q('wt_stripe_color_picker').addEventListener('input',()=>{q('wt-color-hex').value=q('wt_stripe_color_picker').value.toUpperCase();});
  q('wt-color-hex').addEventListener('input',()=>{const hex=normalizeHex(q('wt-color-hex').value);if(hex)q('wt_stripe_color_picker').value=hex;});
  q('wt_add_stripe_color').addEventListener('click',()=>{
    const hex=normalizeHex(q('wt-color-hex').value);
    if(!hex){status('wt-color-error','Enter a valid HEX color, e.g. #FFFFFF.',true);return;}
    changeColors([...new Set([...colors(),hex])]);q('wt-color-entry').hidden=true;q('wt-custom-color-toggle').setAttribute('aria-expanded','false');
  });
  q('wt-add-ext').addEventListener('click',()=>{
    const ext=q('wt-custom-ext').value.trim().replace(/^\./,'').toLowerCase();
    if(!/^[a-z0-9]+$/.test(ext)){status('wt-ext-error','Enter one extension, e.g. bmp.',true);return;}
    q('wt_exts').value=[...new Set([...exts(),ext])].map(e=>'.'+e).join(',');q('wt-custom-ext').value='';status('wt-ext-error','');changed(true);
  });
  for(const id of ['wt-color-hex','wt-custom-ext'])q(id).addEventListener('keydown',event=>{if(event.key==='Enter'){event.preventDefault();q(id==='wt-color-hex'?'wt_add_stripe_color':'wt-add-ext').click();}});
  for(const id of ['wt_folder','wt_out_dir','wt_glob']){
    q(id).addEventListener('input',()=>changed(true));q(id).addEventListener('change',()=>changed(true));
  }
  for(const id of ['wt_sort_by','wt_sort_dir'])q(id).addEventListener('change',()=>changed(true));
  for(const id of ['wt_resize','wt_save_strip','wt-conflict'])q(id).addEventListener('change',()=>changed());
  form.querySelectorAll('[name="wt_destination_mode"]').forEach(el=>el.addEventListener('change',()=>changed(true)));
  chapter.addEventListener('change',()=>{preferredChapter=chapter.value;renderChapterInfo();clearPreview('Chapter selected','Click Preview to inspect this chapter.');});
  q('wt-inspect').addEventListener('click',inspect);
  q('wt-refine').addEventListener('click',()=>{if(validate()&&!splitting&&!previewing&&inspectedKey===discoveryKey())window.BBPanelRefine.open(data());});
  q('wt-preview-button').addEventListener('click',preview);q('wt-preview-refresh').addEventListener('click',preview);
  q('wt-copy-log').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(q('wt-result-log').textContent);status('wt-action-status','Log copied.');}catch(_){status('wt-action-status','Could not copy log.',true);}});
  // Migrate existing persisted fields, including old threshold, without
  // persisting destructive overwrite or dry-run flags.
  const previous=stored();
  for(const id of [...Object.keys(defaults),...tune,'wt_folder','wt_out_dir']){
    if(typeof previous[id]==='string'||typeof previous[id]==='number')q(id).value=String(previous[id]);
  }
  if(previous.wt_tolerance==null && previous.wt_white_threshold!=null){
    const threshold=Number(previous.wt_white_threshold);
    if(Number.isFinite(threshold))q('wt_tolerance').value=String(Math.max(0,Math.min(255,255-threshold)));
  }
  if(typeof previous.wt_save_strip==='boolean')q('wt_save_strip').checked=previous.wt_save_strip;
  if(!colors().length)q('wt_stripe_colors').value=defaults.wt_stripe_colors;
  if(!exts().length)q('wt_exts').value=defaults.wt_exts;
  const rememberedMode=previous.wt_destination_mode || (output.value.trim()?'custom':'auto');
  form.querySelectorAll('[name="wt_destination_mode"]').forEach(el=>el.checked=el.value===(rememberedMode==='custom'?'custom':'auto'));
  syncMode();syncTune();renderColors();renderExts();updateActions();
  function activate(){
    if(!window.bbProjectHub?.isHandoff('webtoon') && visible() && !splitting && !previewing && source.value.trim() && inspectedKey!==discoveryKey())queueInspect();
  }
  document.querySelector('[data-bs-target="#tab-webtoon"]')?.addEventListener('shown.bs.tab',activate);
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',activate);else activate();
})();
