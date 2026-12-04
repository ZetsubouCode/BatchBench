(() => {
  'use strict';
  const init = () => {
    const $ = id => document.getElementById(id);
    if (!$('dh-workspace') || $('dh-workspace').dataset.bound) return;
    $('dh-workspace').dataset.bound = '1';
    const api = '/api/dataset-health';
    const fixes = {duplicate_tags:'Remove duplicate tags',noncanonical_tags:'Normalize descriptive tags',malformed_tags:'Clean whitespace',empty_entries:'Remove empty entries',trigger_position:'Move trigger first'};
    const defaults = {profile:'wip',depth:'quick',recursive:true,min_short_edge:512,max_aspect_ratio:3,large_image_mp:16,token_mode:'estimate',token_limit:77,trigger_mode:'auto',trigger:'',trigger_first:false,cache:true};
    const fieldMap = {profile:'dh-profile',depth:'dh-depth',recursive:'dh-recursive',min_short_edge:'dh-short',max_aspect_ratio:'dh-ratio',large_image_mp:'dh-mp',token_mode:'dh-token',token_limit:'dh-token-limit',trigger_mode:'dh-trigger-mode',trigger:'dh-trigger',trigger_first:'dh-trigger-first',cache:'dh-cache'};
    let listPreviews = false;
    let job = null, report = null, root = '', running = false, stale = false, lastJobState = 'idle', timer = null, page = 1, total = 0, rows = [], group = '', severity = '', view = 'issues', selected = new Set(), current = null, caption = null, plan = null, listVersion = 0, detailVersion = 0;
    const element = (tag, cls, text) => {const el=document.createElement(tag); if(cls)el.className=cls; if(text!==undefined)el.textContent=String(text);return el;};
    const button = (text, cls, fn, title) => {const b=element('button',cls,text);b.type='button';if(title)b.title=title;b.addEventListener('click',fn);return b;};
    const icon = (name, cls='') => element('i','bi bi-'+name+' '+cls);
    const text = (id,value) => {$(id).textContent=value;};
    const show = (id,on) => {$(id).hidden=!on;};
    const notice = msg => text('health-status',msg);
    const fail = e => notice(e.message || String(e));
    const req = async (url,body,method) => {const res=await fetch(api+url,body!==undefined||method?{method:method||'POST',headers:{'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)}:undefined);const data=await res.json();if(!res.ok||data.ok===false)throw Error(data.error||'Request failed');return data;};
    const jobPath = action => '/jobs/'+encodeURIComponent(job)+'/'+action;
    const url = (action,rel,version='') => api+'/'+action+'?'+new URLSearchParams({dataset_path:root,relative_path:rel,v:version});
    const snapshot = state => document.dispatchEvent(new CustomEvent('bb:health-snapshot',{detail:{state,path:root,recursive:report?.options?.recursive??$('dh-recursive').checked,summary:report?.summary,errorGroups:report?.errors?.length||0,warningGroups:report?.warnings?.length||0,otherGroups:[...(report?.errors||[]),...(report?.warnings||[])].filter(g=>g.code!=='missing_captions').length,inspectedAt:report?.inspected_at?Date.parse(report.inspected_at):undefined}}));
    const readOptions = () => {const out={};for(const [k,id] of Object.entries(fieldMap)){const e=$(id);out[k]=e.type==='checkbox'?e.checked:e.type==='number'?Number(e.value):e.value;}return out;};
    const setOptions = values => {for(const [k,id] of Object.entries(fieldMap)){const e=$(id),v=values[k];if(v===undefined)continue;if(e.type==='checkbox')e.checked=!!v;else e.value=v;} $('dh-trigger').hidden=$('dh-trigger-mode').value!=='manual';};
    const persist = () => {try{localStorage.setItem((window.bbProjectHub?.key('bb.datasetHealth.rules.v1') || 'bb.datasetHealth.rules.v1'),JSON.stringify(readOptions()));}catch(_){}};
    try{setOptions({...defaults,...JSON.parse(localStorage.getItem((window.bbProjectHub?.key('bb.datasetHealth.rules.v1') || 'bb.datasetHealth.rules.v1'))||'{}')});}catch(_){setOptions(defaults);}
    const scanButton = $('health-scan');
    const scanButtonLabel = scanButton.innerHTML;
    const setRunning = on => {
      running=on;
      for(const id of ['health-dataset','dh-profile','dh-depth','dh-recursive','health-scan','dh-rules-open'])$(id).disabled=on;
      scanButton.innerHTML=on?'<span class="spinner-border spinner-border-sm me-1" aria-hidden="true"></span> Inspecting…':scanButtonLabel;
      scanButton.setAttribute('aria-busy',String(on));
      show('dh-progress',on);
      if(on){
        ++listVersion;++detailVersion;stopListPreviews();
        $('dh-files').replaceChildren();$('dh-detail').replaceChildren();
        $('dh-progress-bar').removeAttribute('value');text('dh-percent','');text('dh-current','Discovering files…');text('dh-count','');
        show('dh-empty',false);show('dh-results',false);
      }
    };
    const invalidate = () => {if(!report||running)return;stale=true;show('dh-clean',false);renderReadiness();snapshot('stale');notice('Inspection settings or dataset changed. Reinspect to continue.');};
    const ready = () => {if(!report||running||stale||lastJobState!=='done')throw Error('Reinspect the dataset before changing captions.');};
    const statusClass = sev => sev==='error'?'dh-error':sev==='warning'?'dh-warning':'dh-info';
    const statusIcon = sev => sev==='error'?'x-circle-fill':sev==='warning'?'exclamation-triangle-fill':'info-circle';
    const groups = () => [...(report?.errors||[]),...(report?.warnings||[]),...(report?.info||[])];
    const renderReadiness = () => {
      const e=$('dh-readiness');e.replaceChildren();let label,cls,symbol;
      if(stale||!report?.complete||lastJobState!=='done'){label='Inspection incomplete';cls='dh-info';symbol='clock';}
      else if(report.errors.length){label='Needs attention';cls='dh-error';symbol='x-circle';}
      else if(report.warnings.length){label='Review recommended';cls='dh-warning';symbol='exclamation-triangle';}
      else{label='Checks passed';cls='dh-ok';symbol='check-circle';}
      e.className='dh-readiness '+cls;e.append(icon(symbol),document.createTextNode(' '+label));
      for(const id of ['dh-fix-selected','dh-fix-all','dh-recover'])$(id).disabled=stale||lastJobState!=='done';show('dh-recover',!!report?.recovery_available);
    };
    const renderMetrics = () => {const s=report.summary, wrap=$('dh-metrics');wrap.replaceChildren();for(const [name,value,cls] of [['Images',s.total_images,''],['Paired',s.valid_pairs,''],['Errors',s.errors,'dh-error'],['Warnings',s.warnings,'dh-warning'],['Information',s.information,'dh-info']]){const box=element('div','dh-metric');box.append(element('span','',name),element('strong',cls,value??0));wrap.append(box);}};
    const renderGroups = () => {
      const wrap=$('dh-groups');wrap.replaceChildren();
      const filtered=groups().filter(g=>!severity||g.severity===severity);
      if(!filtered.length){wrap.append(element('p','small text-muted mt-3','No matching issues.'));return;}
      let cat='';for(const g of [...filtered].sort((a,b)=>a.category.localeCompare(b.category))){if(g.category!==cat){cat=g.category;wrap.append(element('div','dh-category',cat));}const b=button('','dh-group'+(group===g.code?' active':''),()=>{group=g.code;view='issues';for(const tab of $('dh-workspace').querySelectorAll('[data-view]')){tab.classList.toggle('active',tab.dataset.view==='issues');tab.setAttribute('aria-selected',String(tab.dataset.view==='issues'));}text('dh-file-title','Affected files');page=1;selected.clear();current=null;$('dh-grid').classList.remove('dh-show-groups','dh-inspecting');renderGroups();loadFiles();});
        b.append(icon(statusIcon(g.severity),statusClass(g.severity)),element('span','dh-group-name',g.message.replace(/^\d+ · /,'')),element('span','dh-group-count',g.count));wrap.append(b);}
    };
    const selectionUI = () => {text('dh-selection',selected.size+' selected');const eligible=view==='issues'&&!!fixes[group];show('dh-fix-selected',eligible);show('dh-fix-all',eligible);$('dh-fix-selected').disabled=!selected.size||stale||lastJobState!=='done';$('dh-fix-all').disabled=stale||lastJobState!=='done';};
    // Keep the initial result lightweight. Optional previews are requested
    // serially, only for visible rows. Re-rendering a selection never reloads them.
    let previewObserver = null, previewQueue = [], previewActive = false, previewGeneration = 0;
    const stopListPreviews = () => {
      previewGeneration++;
      previewObserver?.disconnect();previewObserver=null;previewQueue=[];
    };
    const pumpPreviews = async () => {
      if(previewActive)return;
      previewActive=true;
      try{
        while(previewQueue.length){
          const {img,generation,src}=previewQueue.shift();
          if(generation!==previewGeneration||!img.isConnected||!listPreviews||running||view==='stats')continue;
          await new Promise(resolve=>{
            let timeout;
            const finish=()=>{clearTimeout(timeout);img.removeEventListener('load',finish);img.removeEventListener('error',finish);resolve();};
            img.addEventListener('load',finish,{once:true});img.addEventListener('error',finish,{once:true});
            timeout=setTimeout(()=>{img.removeAttribute('src');finish();},15000);
            img.src=src;
          });
        }
      }finally{previewActive=false;}
    };
    const updateRowSelection = () => {
      for(const row of $('dh-files').querySelectorAll('.dh-file')){
        row.classList.toggle('active',row.dataset.path===current?.path);
        const check=row.querySelector('input[type="checkbox"]');
        if(check)check.checked=selected.has(row.dataset.path);
      }
      selectionUI();
    };
    const renderRows = () => {
      stopListPreviews();
      const generation=previewGeneration;
      if(listPreviews&&typeof IntersectionObserver==='function'){
        previewObserver=new IntersectionObserver(entries=>{
          for(const entry of entries){
            if(!entry.isIntersecting)continue;
            previewObserver?.unobserve(entry.target);
            if(generation!==previewGeneration)continue;
            previewQueue.push({img:entry.target,generation,src:entry.target.dataset.previewSrc});
          }
          pumpPreviews();
        },{root:$('dh-files'),rootMargin:'0px'});
      }
      const wrap=$('dh-files');wrap.replaceChildren();if(!rows.length)wrap.append(element('p','small text-muted mt-3',view==='issues'?'No affected files.':'No files found.'));
      for(const r of rows){const row=element('div','dh-file'+(current?.path===r.path?' active':''));row.dataset.path=r.path;const check=element('input','form-check-input');check.type='checkbox';check.checked=selected.has(r.path);check.setAttribute('aria-label','Select '+r.path);check.addEventListener('change',()=>{if(check.checked)selected.add(r.path);else selected.delete(r.path);selectionUI();});const b=button('','dh-file-select',()=>inspect(r),r.path);
        if((r.kind==='image'||r.pair)&&previewObserver){
          const im=element('img','dh-list-thumb');im.alt='';im.width=28;im.height=30;im.dataset.previewSrc=url('thumbnail',r.pair&&r.kind==='caption'?r.pair:r.path,r.preview_version||'');im.onerror=()=>im.replaceWith(icon('file-earmark-image'));b.append(im);previewObserver.observe(im);
        }else b.append(icon(r.kind==='image'?'file-earmark-image':'file-earmark-text'));
        b.append(element('span','dh-filename',r.path));const sev=r.issues.find(i=>i.severity==='error')?.severity||r.issues.find(i=>i.severity==='warning')?.severity||r.issues[0]?.severity;if(sev)b.append(icon(statusIcon(sev),statusClass(sev)));else b.append(icon('check-circle','dh-ok'));row.append(check,b);wrap.append(row);
      }
      text('dh-page',total?String((page-1)*50+1)+'–'+Math.min(total,page*50)+' of '+total:'0 files');$('dh-prev-page').disabled=page===1;$('dh-next-page').disabled=page*50>=total;selectionUI();
    };
    const loadFiles = async () => {if(!job||!report)return;const version=++listVersion;try{const query=new URLSearchParams({code:view==='issues'?group:'',severity:view==='issues'?severity:'',q:$('dh-search').value,page:String(page),issues:view==='issues'?'1':'0',sort:$('dh-sort').value});const data=await req(jobPath('files')+'?'+query);if(version!==listVersion||running||view==='stats')return;rows=data.rows;total=data.total;renderRows();if(current&&!rows.some(r=>r.path===current.path)){current=null;$('dh-detail').replaceChildren(element('p','small text-muted','Select a file to review its findings.'));}}catch(e){fail(e);}};
    const inspect = async r => {
      current=r;const version=++detailVersion;updateRowSelection();$('dh-grid').classList.add('dh-inspecting');const d=$('dh-detail');d.replaceChildren();
      if(r.kind==='image'||r.pair){const img=element('img');img.alt='Image preview';img.src=url('thumbnail',r.path,r.preview_version||'');img.onerror=()=>img.replaceWith(element('p','small text-muted','Image preview unavailable or exceeds safety limit.'));d.append(img);d.append(button('Open full image','btn btn-sm btn-outline-light align-self-start mb-2',()=>window.open(url('image',r.path),'_blank','noopener')));}
      d.append(element('h4','',r.path));const meta=[r.width&&r.height?r.width+' × '+r.height:null,r.format,r.bytes?Math.max(1,Math.round(r.bytes/1024))+' KB':null,r.frames>1?r.frames+' frames':null,r.tokens!==undefined?r.tokens+' '+r.token_mode+' tokens':null].filter(Boolean);if(meta.length)d.append(element('p','small text-muted',meta.join(' · ')));
      if(r.issues.length){d.append(element('h4','', 'Detected issues ('+r.issues.length+')'));for(const i of r.issues){const item=element('div','dh-issue '+statusClass(i.severity));item.append(icon(statusIcon(i.severity)),document.createTextNode(' '+i.code.replaceAll('_',' ')+': '+i.detail));d.append(item);}}else d.append(element('p','dh-ok small','No findings for this file.'));
      const actions=element('div','dh-action');d.append(actions);
      actions.append(button('Locate file','btn btn-sm btn-outline-light',async()=>{try{const target=root.replace(/[\\/]+$/,'')+'/'+r.path;const res=await fetch('/api/pipeline/open-path',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:target})});const result=await res.json();if(!res.ok||result.ok===false)throw Error(result.error||'Could not locate file');}catch(e){fail(e);}}));
      if(r.kind==='image'||r.kind==='caption'){
        try{const c=await req('/caption',{dataset_path:root,relative_path:r.path});if(version!==detailVersion)return;d.append(element('h4','','Caption'));d.append(element('div','dh-caption',c.exists?c.content:'No caption file'));const b=button(c.exists?'Review caption':'Create caption','btn btn-sm btn-primary',()=>openCaption(r.path));b.disabled=!c.writable||stale||lastJobState!=='done';actions.prepend(b);if(c.writable&&fixes[group]&&r.kind==='caption'){actions.append(button(fixes[group],'btn btn-sm btn-outline-primary',()=>makePlan([r.path],false)));}
        if(report.project_root){actions.append(button('Open Tag Editor','btn btn-sm btn-outline-light',()=>{window.bbPathContext?.remember('project',report.project_root);document.getElementById('bb-tool-tags')?.click();}));}
        }catch(e){if(version===detailVersion)d.append(element('p','small text-muted',e.message));}
      }
    };
    const stats = () => {const wrap=$('dh-statistics');wrap.replaceChildren();const s=report.summary,st=report.statistics||{};const section=(name)=>{const a=element('section');a.append(element('h3','',name));wrap.append(a);return a;};const summary=section('Dataset summary');for(const [k,v] of [['Images',s.total_images],['Total size',((s.bytes||0)/1048576).toFixed(1)+' MiB'],['Valid pairs',s.valid_pairs],['Non-empty paired captions',s.nonempty_pairs],['Unique tags',s.unique_tags],['Average tags / non-empty caption',s.nonempty_captions?(s.tags/s.nonempty_captions).toFixed(1):'—'],['Average resolution',s.dimension_count?((s.pixels/s.dimension_count)/1e6).toFixed(2)+' MP':'—'],['Dimension samples',s.dimension_count],['Exact / estimated counts',(report.exact_count||0)+' / '+(report.estimated_count||0)]]){const a=element('div','d-flex justify-content-between gap-2 small py-1');a.append(element('span','text-muted',k),element('strong','',v??0));summary.append(a);}const bars=(name,entries,denom)=>{const a=section(name);for(const [k,v] of entries){const line=element('div','d-flex justify-content-between gap-2 small');line.append(element('span','',k),element('span','',v));const bar=element('div','dh-bar'),fill=element('span');fill.style.width=Math.min(100,v/Math.max(1,denom)*100)+'%';bar.append(fill);a.append(line,bar);}};bars('Caption coverage',[['Non-empty pairs',s.nonempty_pairs],['Paired but empty/unreadable',Math.max(0,s.valid_pairs-s.nonempty_pairs)],['Unpaired or ambiguous',Math.max(0,s.total_images-s.valid_pairs)]],s.total_images);bars('Image resolution (short edge)',Object.entries(st.resolutions||{}),s.dimension_count);bars('Image orientation',Object.entries(st.orientations||{}),s.dimension_count);bars('Image formats',Object.entries(st.formats||{}),s.dimension_count);bars('Most frequent tags',(st.tags||[]).slice(0,20),s.nonempty_captions);bars('Aspect ratios',Object.entries(st.aspect_ratios||{}),s.dimension_count);bars('Tags per caption',Object.entries(st.tag_counts||{}),s.nonempty_captions);bars('Token counts',Object.entries(st.token_counts||{}),(report.exact_count||0)+(report.estimated_count||0));};
    const setView = v => {++listVersion;++detailVersion;stopListPreviews();view=v;group=v==='issues'?(groups().find(g=>!severity||g.severity===severity)?.code||''):'';page=1;selected.clear();current=null;$('dh-detail').replaceChildren(element('p','small text-muted','Select a file to review its findings.'));for(const b of $('dh-workspace').querySelectorAll('[data-view]')){b.classList.toggle('active',b.dataset.view===v);b.setAttribute('aria-selected',String(b.dataset.view===v));}show('dh-grid',v!=='stats');show('dh-statistics',v==='stats');text('dh-file-title',v==='files'?'All files':'Affected files');$('dh-grid').classList.toggle('dh-show-groups',v==='issues');$('dh-grid').classList.remove('dh-inspecting');renderGroups();if(v==='stats')stats();else loadFiles();};
    const finished = data => {job=data.id||job;report=data.report;lastJobState=data.state;root=root||data.dataset_path;stale=!!report?.stale;setRunning(false);if(!report){show('dh-empty',true);notice(data.error||'Inspection failed');snapshot('error');return;}show('dh-results',true);show('dh-empty',false);notice((data.state==='cancelled'?'Cancelled · partial result': 'Inspected '+root)+(report.skipped?.length?' · '+report.skipped.join(' '):''));text('dh-run-meta',(report.profile||'').toUpperCase()+' · '+report.depth+' scan'+(report.trigger?' · Trigger: '+report.trigger:'')+' · '+(report.cache_hits||0)+' cache hits');renderReadiness();renderMetrics();show('dh-clean',report.complete&&!report.errors.length&&!report.warnings.length&&!stale);setView('issues');snapshot(stale?'stale':report.complete?'ready':'error');};
    const poll = async () => {clearTimeout(timer);try{const data=await req(jobPath('status'));if(data.state==='running'){const ratio=data.total?Math.floor(data.done/data.total*100):null;const bar=$('dh-progress-bar');if(ratio===null)bar.removeAttribute('value');else bar.value=ratio;text('dh-percent',ratio===null?'':ratio+'%');text('dh-current',data.current||'Discovering files…');text('dh-count',data.total===null?'':data.done+' / '+data.total+' files · '+data.cache_hits+' cached');timer=setTimeout(poll,850);}else if(data.state==='idle'){setRunning(false);show('dh-empty',true);notice('Inspection expired. Inspect again.');snapshot('error');}else finished(data);}catch(e){setRunning(false);show('dh-empty',true);fail(e);snapshot('error');}};
    const startScan = async (force=false) => {if(running)return;try{let candidate=$('health-dataset').value.trim();if(!candidate)throw Error('Choose a dataset folder.');setRunning(true);const target=await req('/target',{dataset_path:candidate});if(target.suggested_dataset){if(!confirm('This is a Tag Editor project. Inspect its dataset folder instead?')){setRunning(false);show('dh-empty',!report);show('dh-results',!!report);if(report&&view!=='stats')loadFiles();return;}candidate=target.suggested_dataset;$('health-dataset').value=candidate;}if(!$('dh-rules-form').checkValidity())throw Error('Invalid scan rules. Open Scan Rules and review the numeric fields.');const options=readOptions();if(options.trigger_mode==='manual'&&!options.trigger&&options.profile!=='raw')throw Error('Enter a manual trigger in Scan Rules.');persist();root=candidate;report=null;stale=false;setRunning(true);notice('Discovering files…');snapshot('loading');const data=await req('/jobs',{dataset_path:root,options:{...options,force}});job=data.job_id;poll();}catch(e){setRunning(false);show('dh-empty',true);fail(e);snapshot('error');}};
    const fresh = async () => {if(!job||!report||running||stale)return;try{const data=await req(jobPath('fresh'),{});if(data.stale)invalidate();}catch(_){invalidate();}};
    const openCaption = async rel => {try{ready();const c=await req('/caption',{dataset_path:root,relative_path:rel});caption={...c,rel,root,job};$('dh-caption-text').value=c.content;$('dh-caption-text').readOnly=!c.writable;$('dh-caption-save').disabled=!c.writable;text('dh-caption-path',c.relative_path);text('dh-caption-note',c.writable?'Changes are written only when saved.':'This path is read-only or ambiguous.');$('dh-caption-dialog').showModal();}catch(e){fail(e);}};
    const followOperation = data => {const wrap=$('dh-operation-results');wrap.replaceChildren();const counts={};for(const r of data.results||[]){counts[r.status]=(counts[r.status]||0)+1;wrap.append(element('div','dh-operation-item',r.status+' · '+r.path+(r.error?' — '+r.error:'')));}wrap.prepend(element('p','small',Object.entries(counts).map(([k,v])=>v+' '+k).join(' · ')));if(data.results?.length)$('dh-operation-dialog').showModal();job=data.job_id;report=null;stale=false;setRunning(true);notice('Revalidating changed captions…');snapshot('loading');poll();};
    const makePlan = async (paths,all) => {try{ready();const data=await req(jobPath('preview'),{code:group,paths,all_affected:all});plan=data;const sel=$('dh-plan-file');sel.replaceChildren();data.paths.forEach((p,i)=>{const o=element('option','',p);o.value=i;sel.append(o);});text('dh-plan-count',fixes[group]+' · '+data.count+' captions · 0 images');$('dh-plan-dialog').showModal();await loadPlan();}catch(e){fail(e);}};
    const loadPlan = async () => {if(!plan)return;try{const d=await req('/plans/'+plan.plan_id+'?index='+$('dh-plan-file').value);text('dh-before',d.before);text('dh-after',d.after);}catch(e){fail(e);}};
    $('dh-form').addEventListener('submit',e=>{e.preventDefault();startScan();});
    $('dh-cancel').addEventListener('click',async()=>{try{await req(jobPath('cancel'),{});notice('Cancelling after current file…');}catch(e){fail(e);}});
    for(const id of ['health-dataset','dh-profile','dh-depth','dh-recursive'])$(id).addEventListener('change',invalidate);$('health-dataset').addEventListener('input',invalidate);
    $('dh-rules-open').onclick=()=>$('dh-rules').showModal();
    $('dh-trigger-mode').onchange=()=>$('dh-trigger').hidden=$('dh-trigger-mode').value!=='manual';
    $('dh-rules-form').onsubmit=e=>{e.preventDefault();persist();invalidate();$('dh-rules').close();};
    $('dh-reset').onclick=()=>setOptions(defaults);
    $('dh-force').onclick=()=>{if(!$('dh-rules-form').reportValidity())return;$('dh-rules').close();startScan(true);};
    $('dh-clear-cache').onclick=async()=>{try{await req('/cache/clear',{dataset_path:$('health-dataset').value.trim()});notice('Inspection cache cleared.');}catch(e){fail(e);}};
    $('dh-workspace').querySelectorAll('[data-close]').forEach(b=>b.onclick=()=>$(b.dataset.close).close());
    $('dh-workspace').querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>setView(b.dataset.view));
    $('dh-workspace').querySelectorAll('[data-severity]').forEach(b=>b.onclick=()=>{severity=b.dataset.severity;for(const a of $('dh-workspace').querySelectorAll('[data-severity]'))a.classList.toggle('active',a===b);setView('issues');});
    let searchTimer;$('dh-search').oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(()=>{page=1;loadFiles();},180);};
    $('dh-show-groups').onclick=()=>$('dh-grid').classList.add('dh-show-groups');$('dh-sort').onchange=()=>{page=1;loadFiles();};$('dh-prev-page').onclick=()=>{if(page>1){page--;loadFiles();}};$('dh-next-page').onclick=()=>{if(page*50<total){page++;loadFiles();}};
    $('dh-list-previews').onclick=()=>{listPreviews=!listPreviews;$('dh-list-previews').setAttribute('aria-pressed',String(listPreviews));$('dh-list-previews').classList.toggle('active',listPreviews);renderRows();};
    $('dh-all-visible').onclick=()=>{const all=rows.every(r=>selected.has(r.path));for(const r of rows){if(all)selected.delete(r.path);else selected.add(r.path);}updateRowSelection();};
    $('dh-close-inspector').onclick=()=>$('dh-grid').classList.remove('dh-inspecting');
    $('dh-fix-selected').onclick=()=>makePlan([...selected],false);$('dh-fix-all').onclick=()=>makePlan([],true);
    $('dh-plan-file').onchange=loadPlan;
    $('dh-apply').onclick=async()=>{if(!plan)return;$('dh-apply').disabled=true;try{const d=await req('/plans/'+plan.plan_id,{});$('dh-plan-dialog').close();followOperation(d);}catch(e){fail(e);$('dh-plan-dialog').close();invalidate();}finally{$('dh-apply').disabled=false;plan=null;}};
    $('dh-recover').onclick=async()=>{try{ready();if(!confirm('Restore last Quick Fix captions if they still match the applied contents?'))return;followOperation(await req(jobPath('recover'),{}));}catch(e){fail(e);}};
    $('dh-caption-form').onsubmit=async e=>{e.preventDefault();$('dh-caption-save').disabled=true;try{ready();if(!caption||caption.root!==root||caption.job!==job)throw Error('Caption selection is stale.');const d=await req('/caption/save',{dataset_path:root,relative_path:caption.rel,content:$('dh-caption-text').value,fingerprint:caption.fingerprint,job_id:job});$('dh-caption-dialog').close();if(d.job_id)followOperation({...d,results:[]});else startScan();}catch(err){text('dh-caption-note',err.message);}finally{$('dh-caption-save').disabled=false;}};
    for(const fmt of ['json','txt'])$('dh-'+fmt).onclick=async()=>{if(!job)return;try{const response=await fetch(api+jobPath(fmt)+(stale?'?stale=1':''));if(!response.ok){const d=await response.json();throw Error(d.error||'Export failed');}const objectUrl=URL.createObjectURL(await response.blob());const a=element('a');a.href=objectUrl;a.download='dataset_health_report.'+fmt;a.click();setTimeout(()=>URL.revokeObjectURL(objectUrl),1000);}catch(e){fail(e);}};
    $('dh-workspace').addEventListener('keydown',e=>{const tag=e.target.tagName;if(e.ctrlKey&&e.key.toLowerCase()==='s'&&$('dh-caption-dialog').open){e.preventDefault();$('dh-caption-form').requestSubmit();return;}if(['INPUT','TEXTAREA','SELECT','BUTTON'].includes(tag))return;if(e.ctrlKey&&e.key.toLowerCase()==='f'){e.preventDefault();$('dh-search').focus();}if(e.ctrlKey&&e.key.toLowerCase()==='a'&&e.target===$('dh-files')){e.preventDefault();$('dh-all-visible').click();}if(['ArrowDown','ArrowUp','Enter',' '].includes(e.key)&&e.target===$('dh-files')&&rows.length){e.preventDefault();const i=rows.findIndex(r=>r.path===current?.path);if(e.key===' '&&current){if(selected.has(current.path))selected.delete(current.path);else selected.add(current.path);updateRowSelection();}else inspect(rows[Math.max(0,Math.min(rows.length-1,i+(e.key==='ArrowUp'?-1:e.key==='Enter'?0:1)))]);}});
    document.addEventListener('shown.bs.tab',e=>{if(e.target.getAttribute('data-bs-target')==='#tab-health')fresh();});document.addEventListener('bb:dataset-mutated',()=>{if(job&&report&&!running)fresh();});
    document.addEventListener('bb:path-context',e=>{if(!running&&e.detail?.role==='dataset'&&e.detail.value&&$('health-dataset').value!==e.detail.value){if(!window.bbProjectHub?.active())$('health-dataset').value=e.detail.value;invalidate();}});
    const params=new URLSearchParams(location.search);const deepFolder=params.get('dataset_path')||params.get('folder')||params.get('dataset');const deepCaption=params.get('relative_path')||params.get('caption');
    if(params.get('tab')==='health'&&deepFolder){$('health-dataset').value=deepFolder;}
    if(!$('health-dataset').value){$('health-dataset').value=window.bbPathContext?.readRole('dataset')||'';}
    req('/jobs').then(async data=>{if(data.state==='running'&&(!window.bbProjectHub?.active()||window.bbProjectHub.same(data.dataset_path,$('health-dataset').value.trim()))){job=data.id;root=data.dataset_path;$('health-dataset').value=root;setOptions(data.options);setRunning(true);snapshot('loading');poll();}else if(params.get('tab')==='health'&&deepCaption&&deepFolder){await startScan();const wait=setInterval(()=>{if(!running){clearInterval(wait);if(report&&lastJobState==='done'&&!stale)openCaption(deepCaption);}},250);}}).catch(()=>{});
  };
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();
