/* Project Hub: registry UI, explicit context and guarded workspace transitions. */
(() => {
'use strict';
const ACTIVE='bb.hub.active.v1',API='/api/project-hub/',names={tags:'Tag Editor',health:'Dataset Health',duplicates:'Duplicate Finder',culling:'Image Culling',crop:'Crop Workspace',webtoon:'Panel Refinement'},icons={tags:'tags',health:'heart-pulse',duplicates:'images',culling:'list-check',crop:'crop',webtoon:'scissors'};
const $=id=>document.getElementById(id),read=(k,d='')=>{try{return localStorage.getItem(k)??d;}catch(_){return d;}},json=(k,d)=>{try{return JSON.parse(read(k))??d;}catch(_){return d;}},write=(k,v)=>localStorage.setItem(k,v),norm=s=>String(s||'').replaceAll('\\','/').replace(/\/+$/,'').toLowerCase(),same=(a,b)=>norm(a)===norm(b),el=(t,c,s)=>{const n=document.createElement(t);if(c)n.className=c;if(s!==undefined)n.textContent=s;return n;},btn=(s,fn,cls='btn btn-sm btn-outline-light')=>{const b=el('button',cls,s);b.type='button';b.addEventListener('click',fn);return b;},text=(id,v)=>{if($(id))$(id).textContent=v;};
let active=json(ACTIVE,null),library=[],summary=null,editing=null,switching=false,epoch=0,pending=0,initialized=false;
if(!active||typeof active.id!=='string'||typeof active.root!=='string'||typeof active.dataset!=='string')active=null;
const adapters=new Map();
const key=k=>active?'bb.hub.'+active.id+'.'+k:k;
const request=async(a,p={})=>{const r=await fetch(API+a,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)});const d=await r.json();if(!r.ok||d.ok===false)throw Error(d.error||'Project request failed');return d.value;};
// Observe existing fetch requests without altering payloads or response parsing.
// Background jobs are separately checked by the server before switching.
const originalFetch=window.fetch.bind(window);
window.fetch=async(input,init)=>{let track=false;try{const u=new URL(typeof input==='string'||input instanceof URL?String(input):input.url,location.href);const method=String(init?.method||input?.method||'GET').toUpperCase();track=u.origin===location.origin&&method!=='GET'&&method!=='HEAD'&&!u.pathname.startsWith(API)&&u.pathname!=='/api/discord-presence/activity';}catch(_){}if(track)pending++;try{return await originalFetch(input,init);}finally{if(track)pending--;}};
function guard(){
 if(pending||$('bb-busy')?.classList.contains('show')||window.BatchBenchTagWorkspace?.operationBusy)return 'Finish the active file operation first.';
 if(document.querySelector('.modal.show,dialog[open]:not(#ph-library):not(#ph-edit)'))return 'Close the active tool dialog and save its draft before switching.';
 for(const a of adapters.values()){const msg=a.guard?.();if(msg)return msg;}
 const e=new Event('beforeunload',{cancelable:true});
 if(!window.dispatchEvent(e))return 'Unsaved work detected. Return to the tool and save before switching.';
 return '';
}
function defaults(role){
 if(!active)return '';
 if(role==='project')return active.type==='structured'?active.root:'';
 if(role==='dataset')return active.dataset;
 return '';
}
function contextChanged(role,value){
 // An independent input must not silently retarget an active workspace.
 if(active&&['project','dataset'].includes(role)&&!same(value,defaults(role)))return false;
 return true;
}
function bindPath(input,role){
 if(!active||!input.id||!['project','dataset','source','working','output'].includes(role))return false;
 const k=key('path.'+input.id),saved=read(k,'');
 const linked=['project','dataset'].includes(role),fallback=defaults(role);
 if(linked)input.value=saved||fallback;
 else if(saved)input.value=saved;
 if(!input.dataset.hubBound){
  input.dataset.hubBound='1';
  let hint=null;
  if(linked){
   hint=el('div','ph-path-hint');
   const parent=input.closest('.input-group')||input;
   parent.after(hint);
  }
  const update=()=>{
   const v=input.value.trim(),isDefault=linked&&same(v,fallback);
   try{if(isDefault||!v)localStorage.removeItem(k);else write(k,v);}catch(_){}
   if(hint){
    hint.replaceChildren(el('span','',isDefault?'Linked to active project':v?'Independent folder':'No folder selected'));
    if(!isDefault&&fallback)hint.append(btn('Use project folder',()=>{input.value=fallback;input.dispatchEvent(new Event('input',{bubbles:true}));input.dispatchEvent(new Event('change',{bubbles:true}));},'btn btn-sm btn-link'));
   }
  };
  input.addEventListener('change',update);
  update();
 }
 return linked||!!saved;
}
function rememberPaths(){
 if(!active)return;
 for(const input of document.querySelectorAll('input[data-path-role][id]')){
  const role=input.dataset.pathRole,v=input.value.trim(),k=key('path.'+input.id);
  try{if(!v||same(v,defaults(role)))localStorage.removeItem(k);else write(k,v);}catch(_){}
 }
}
function commitContext(p){
 // A full reload discards old in-memory tool IDs, timers and previews.
 // The persistent tool sessions remain owned by their original services.
 rememberPaths();
 const values={[ACTIVE]:p?JSON.stringify(p):'', 'bb-path-project':p?.type==='structured'?p.root:'','bb-path-dataset':p?.dataset||'','bb-dataset-derived-from':p?.type==='structured'?p.root:'','bb-path-source':'','bb-path-working':'','bb-path-output':'','bb_pipeline_review_job_id':''};
 const old=Object.fromEntries(Object.keys(values).map(k=>[k,localStorage.getItem(k)]));
 try{for(const [k,v] of Object.entries(values))write(k,v);}
 catch(err){for(const [k,v] of Object.entries(old)){try{if(v===null)localStorage.removeItem(k);else write(k,v);}catch(_){}}throw Error('Could not persist workspace context: '+err.message);}
 location.assign(location.pathname+'?tab=home');
}
function message(s){text('ph-status',s);text('ph-library-status',s);text('ph-edit-status',s);}
async function transition(action,p){
 if(switching)return;
 const blocked=guard();if(blocked){message(blocked);return;}
 switching=true;
 try{
  const result=await request(action,p);
  const again=guard();if(again)throw Error(again);
  commitContext(action==='forget'?null:result);
 }catch(e){message(e.message);switching=false;}
}
function openLibrary(){
 const dialog=$('ph-library');if(!dialog)return;
 if(!dialog.open)dialog.showModal();
 text('ph-library-status','');refreshLibrary();
}
function sorted(){return [...library].sort((a,b)=>Number(b.pinned)-Number(a.pinned)||String(b.last_opened||'').localeCompare(String(a.last_opened||'')));}
async function refreshLibrary(){
 try{library=await request('list');renderLibrary();renderRecent();}catch(e){message(e.message);}
}
function rowProject(p,compact=false){
 const row=el('div','ph-row'),ico=el('i','bi bi-folder2-open text-primary'),body=el('div'),name=el('strong','',p.name);
 body.append(name,el('div','small text-muted',p.type==='structured'?'Structured project':'Standalone dataset'));
 if(!compact)body.append(el('div','small text-muted',p.root));
 else if(p.last_tool)body.append(el('div','small text-muted','Last tool: '+(names[p.last_tool]||p.last_tool)));
 row.append(ico,body,btn(p.id===active?.id?'Active':'Open',()=>transition('activate',{id:p.id}),p.id===active?.id?'btn btn-sm btn-outline-primary':'btn btn-sm btn-outline-light'));
 if(!compact){
  row.append(btn(p.pinned?'Unpin':'Pin',()=>editMeta(p,{pinned:!p.pinned})),btn('Details',()=>editDialog(p)),btn('Forget',async()=>{if(!confirm('Remove this library entry? No dataset or session files will be deleted.'))return;if(p.id===active?.id){await transition('forget',{id:p.id});return;}try{await request('forget',{id:p.id});await refreshLibrary();}catch(e){message(e.message);}}));
 }
 return row;
}
function renderLibrary(){
 const w=$('ph-library-list');if(!w)return;w.replaceChildren();const q=$('ph-search').value.trim().toLowerCase(),filter=$('ph-filter').value;
 let entries=sorted().filter(p=>(p.name+' '+p.root).toLowerCase().includes(q)&&(filter!=='pinned'||p.pinned));
 if(filter==='recent')entries=entries.slice(0,10);
 for(const p of entries)w.append(rowProject(p));
 if(!entries.length)w.append(el('p','text-muted small','No matching projects. Open an existing folder to begin.'));
}
function renderRecent(){
 const w=$('ph-recent');if(!w)return;w.replaceChildren();for(const p of sorted().filter(p=>p.id!==active?.id).slice(0,4))w.append(rowProject(p,true));if(!w.childElementCount)w.append(el('p','small text-muted','No other recent projects.'));
}
async function editMeta(p,changes){
 try{const updated=await request('edit',{id:p.id,changes});if(active?.id===p.id){active=updated;write(ACTIVE,JSON.stringify(active));document.dispatchEvent(new CustomEvent('bb:hub-refresh'));}await refreshLibrary();if(active?.id===p.id)await refresh();}catch(e){message(e.message);}
}
function editDialog(p){
 editing=p;$('ph-name').value=p.name;$('ph-location').value=p.root;$('ph-notes').value=p.notes||'';text('ph-edit-info','Working dataset: '+p.dataset+(summary?.project.id===p.id&&summary.trigger?' · Trigger: '+summary.trigger:''));text('ph-edit-status','');$('ph-edit').showModal();
}
function statusLabel(a){
 if(a.state==='attention')return 'Needs attention';
 if(a.state==='not_required')return 'Not required';
 if(a.state==='not_started')return 'Not started';
 if(a.total!==undefined)return a.completed+' / '+a.total+(a.tool==='webtoon'?' chapters exported':' completed')+(a.state==='completed'?' · Last recorded':' · Last saved');
 if(a.reviewed!==undefined)return a.reviewed+' saved reviewed groups';
 if(a.state==='unknown')return 'Not verified';
 return 'In progress';
}
function openTool(tool,a={},resume=false){
 if(!active)return;
 const target=$('bb-tool-'+tool)||document.querySelector('[data-bs-target="#tab-'+tool+'"]');
 if(!target)return message('Tool unavailable: '+names[tool]);
 const data={...a,dataset:active.dataset,root:active.root,project:active};
 const blocked=guard();if(blocked){message(blocked);return;}
 const go=async()=>{
  try{
   const adapter=adapters.get(tool);
   if(resume&&adapter?.resume)await adapter.resume(data);
   else if(tool==='tags'){
    if(active.type!=='structured')throw Error('Tag Editor requires a structured project.');
    const input=$('folder_tags');if(input&&!same(input.value,active.root)){input.value=active.root;input.dispatchEvent(new Event('change',{bubbles:true}));}
    if(resume&&adapter?.resume)await adapter.resume(data);
    else if(resume)message('Use Resume Tagging after Tag Editor validates this project.');
   }else if(tool==='health'){
    const input=$('health-dataset');if(input){input.value=active.dataset;input.dispatchEvent(new Event('change',{bubbles:true}));}
    if(a.inspect)$('health-scan')?.click();
   }else if(adapter?.open)await adapter.open(data);
   else{
    const input=$({culling:'ic-root',crop:'cw-root',duplicates:'df-root'}[tool]);if(input){input.value=active.dataset;input.dispatchEvent(new Event('change',{bubbles:true}));}
   }
   await request('record',{id:active.id,tool,event:resume?'resumed':'opened'});
  }catch(e){message(e.message);alert(e.message);}
 };
 if(tool==='tags'&&document.querySelector('#tab-tags [data-lazy-tool]')){
  const loaded=e=>{if(e.detail.tool!=='tags')return;document.removeEventListener('bb:tool-loaded',loaded);go();};
  document.addEventListener('bb:tool-loaded',loaded);target.click();
 }else{target.click();go();}
}
function render(){
 const w=$('ph-work');if(!w)return;w.hidden=!active;
 if(!active){$('ph-primary').onclick=openLibrary;return;}
 if(!summary){$('ph-primary').onclick=openLibrary;return;}
 const items=summary.activities,unfinished=items.filter(a=>a.resume&&['in_progress','attention'].includes(a.state)).sort((a,b)=>Number(b.tool===active.last_tool)-Number(a.tool===active.last_tool));
 const cont=$('ph-continue');cont.replaceChildren();
 for(const a of unfinished){
  const card=el('div','ph-card');card.append(el('i','bi bi-'+icons[a.tool]+' text-primary fs-5'),el('strong','',names[a.tool]),el('span','small',statusLabel(a)),el('span','small text-muted',a.detail||'Last saved'));
  if(a.total>0){const bar=el('progress');bar.max=a.total;bar.value=a.completed;card.append(bar);}
  card.append(btn(a.tool==='duplicates'?'Rescan & Resume':'Resume',()=>openTool(a.tool,a,true),'btn btn-sm btn-outline-primary mt-auto'));cont.append(card);
 }
 if(!cont.childElementCount)cont.append(el('p','small text-muted','No unfinished saved activities. Open a preparation tool to begin.'));
 const primary=$('ph-primary');primary.replaceChildren(el('i','bi bi-play-circle me-1'),document.createTextNode(unfinished.length?(unfinished[0].tool==='duplicates'?'Rescan & resume duplicates':'Resume '+names[unfinished[0].tool]):'Inspect dataset'));
 primary.onclick=()=>unfinished.length?openTool(unfinished[0].tool,unfinished[0],true):openTool('health',{inspect:true});
 const stages=$('ph-stages');stages.replaceChildren();
 for(const a of items){
  const row=el('div','ph-row'),body=el('div'),label=el('div','small',statusLabel(a));label.dataset.state=a.state;
  body.append(el('strong','',names[a.tool]),label);row.append(el('i','bi bi-'+icons[a.tool]),body);
  const incompatible=a.tool==='tags'&&active.type!=='structured';
  if(!incompatible)row.append(btn('Open',()=>openTool(a.tool,a,!!a.resume&&a.tool!=='health')));
  if(!a.resume&&!incompatible){const skipped=active.skipped?.includes(a.tool);row.append(btn(skipped?'Enable':'Skip',()=>editMeta(active,{skipped:skipped?active.skipped.filter(t=>t!==a.tool):[...(active.skipped||[]),a.tool]})));}
  stages.append(row);
 }
 const sug=$('ph-suggestions');sug.replaceChildren();
 const c=items.find(a=>a.tool==='culling'),crop=items.find(a=>a.tool==='crop');
 if(c?.marked)sug.append(btn(c.marked+' saved Needs Crop markers',()=>openTool('crop',crop||{},!!crop?.resume)));
 if(active.type==='structured'&&Number(($('bb-home-missing')?.textContent||'').replaceAll(',',''))>0)sug.append(btn('Prepare missing captions',()=>openTool('tags')));
 if($('bb-home-health-state')?.dataset.state==='stale')sug.append(btn('Reinspect dataset',()=>openTool('health',{inspect:true})));
 const history=$('ph-activity');history.replaceChildren();
 for(const e of (active.activity||[]).slice(0,20)){const row=el('div','ph-activity');row.append(el('strong','',names[e.tool]||e.tool),el('div','small text-muted',e.event+' · '+new Date(e.time).toLocaleString()));history.append(row);}
 if(!history.childElementCount)history.append(el('p','small text-muted','No recorded activity yet.'));
}
async function refresh(){
 const id=active?.id,n=++epoch;if(!id){summary=null;render();return;}
 try{const next=await request('summary',{id});if(n!==epoch||active?.id!==id)return;summary=next;active=next.project;write(ACTIVE,JSON.stringify(active));document.dispatchEvent(new CustomEvent('bb:hub-refresh'));render();message('Saved progress only · files are validated when resuming.');}
 catch(e){if(n===epoch){summary=null;message(e.message+' · Open Project Library to locate the folder.');render();}}
}
window.bbProjectHub={active:()=>active,key,same,contextChanged,bindPath,register:(tool,adapter)=>adapters.set(tool,adapter),openLibrary,openTool};
function init(){
 if(initialized||!$('ph-library'))return;initialized=true;
 $('ph-close').onclick=()=>$('ph-library').close();$('ph-open').onclick=()=>transition('open',{root:$('ph-folder').value.trim()});$('ph-folder').addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();$('ph-open').click();}});
 $('ph-search').oninput=$('ph-filter').onchange=renderLibrary;
 $('ph-edit-close').onclick=()=>$('ph-edit').close();
 $('ph-edit-save').onclick=async()=>{if(!editing)return;const changes={name:$('ph-name').value,notes:$('ph-notes').value},loc=$('ph-location').value.trim();if(!same(loc,editing.root)){if(!confirm('Relocate the library entry? Existing path-keyed sessions will not be migrated.'))return;changes.root=loc;if(editing.id===active?.id){await transition('edit',{id:editing.id,changes});return;}}await editMeta(editing,changes);$('ph-edit').close();};
 $('ph-details').onclick=()=>active&&editDialog(active);$('ph-refresh').onclick=refresh;
 $('ph-primary').onclick=openLibrary;
 document.addEventListener('shown.bs.tab',e=>{if(e.target.dataset.bsTarget==='#tab-home'){refresh();refreshLibrary();}});
 document.addEventListener('bb:health-snapshot',()=>{if(active&&summary)render();});
 document.addEventListener('bb:dataset-mutated',()=>{if(active&&document.querySelector('#tab-home.active'))refresh();});
 // Existing workspace context is offered in the library rather than silently registered.
 if(!active)$('ph-folder').value=read('bb-path-project')||read('bb-path-dataset');
 if(document.querySelector('#tab-home.active')){refresh();refreshLibrary();}
}
document.addEventListener('DOMContentLoaded',init);
})();
