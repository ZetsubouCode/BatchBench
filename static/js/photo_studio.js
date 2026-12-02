(() => {
"use strict";
const root = document.getElementById("pa-studio");
if (!root || root.dataset.ready) return;
root.dataset.ready = "1";
const q = id => document.getElementById(id);
const keys = [...root.querySelectorAll("[data-pa-key]")].map(el => el.dataset.paKey);
const neutral = version => Object.fromEntries([["engine_version",version], ...keys.map(k=>[k,0])]);
const clone = x => ({...x});
const same = (a,b) => JSON.stringify(a) === JSON.stringify(b);
let cfg = neutral(2), undo = [], redo = [], gesture = null, presets = {builtins:{},custom:{}};
let folder = "", images = [], index = -1, marked = new Set(), sourceSeq = 0, revision = 0;
let pending = null, rendering = false, frameTimer = null, originalKey = "", originalUrl = "", adjustedUrl = "", detail = false;
let mode = "single", showOriginal = false, zoom = 1, panX = 0, panY = 0, split = 50, page = -1;
let exportToken = null, jobId = null, jobTimer = null, jobRunning = false, proofSeq = 0, proofUrls = [];
const pane = root.closest(".tab-pane");
const active = () => !pane || pane.classList.contains("active");
const current = () => images[index] || "";
const status = msg => {q("pa-status").textContent = msg;};
const presetStatus = msg => {q("pa-preset-status").textContent = msg;};
const setEmpty = (title, note) => {
 const e=q("pa-empty"); e.replaceChildren();
 const icon=document.createElement("i"); icon.className="bi bi-images"; e.append(icon);
 const strong=document.createElement("strong"); strong.textContent=title; e.append(strong);
 const span=document.createElement("span"); span.className="small"; span.textContent=note; e.append(span); e.hidden=false;
};
async function json(path, body) {
 const res=await fetch("/api/photo-studio/"+path, body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 const data=await res.json();
 if (!res.ok || !data.ok) throw Error(data.error || "Request failed");
 return data;
}
function originalPath(rel,size) {
 return "/api/photo-studio/preview?"+new URLSearchParams({folder,rel,size:String(size)});
}
async function blob(path, payload) {
 const res=await fetch(path,payload===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
 if (!res.ok) {let message="Preview failed"; try{message=(await res.json()).error||message;}catch(_){} throw Error(message);}
 return res.blob();
}
function replaceUrl(id,url) {
 const img=q(id), prev=id==="pa-original"?originalUrl:adjustedUrl;
 if(id==="pa-original") originalUrl=url; else adjustedUrl=url;
 img.src=url;
 if(prev) URL.revokeObjectURL(prev);
}
function clearPreview() {
 for(const id of ["pa-original","pa-adjusted"])q(id).removeAttribute("src");
 if(originalUrl)URL.revokeObjectURL(originalUrl);
 if(adjustedUrl)URL.revokeObjectURL(adjustedUrl);
 originalUrl=adjustedUrl=originalKey="";
}
function invalidatePlan() {
 exportToken=null;
 q("pa-confirm-export").disabled=true;
 q("pa-plan").textContent="Review the output before starting.";
}
function changed() { invalidatePlan(); proofSeq++; }
function normalized(k,v) {
 const n=Number(v);
 if (!Number.isFinite(n)) return cfg[k];
 const x=Math.max(k==="vignette"?0:-100,Math.min(100,n));
 return k==="exposure_ev"?x/25:x/100;
}
function display(k) {return String(Math.round(cfg[k]*(k==="exposure_ev"?25:100)*10000)/10000);}
function sync() {
 for(const k of keys){
  const val=display(k), range=q("pa-range-"+k), num=q("pa-num-"+k);
  range.value=val; num.value=val;
  const box=range.closest("[data-pa-key]");
  box.classList.toggle("changed",cfg[k]!==0);
  box.querySelector(".pa-reset-one").disabled=cfg[k]===0;
 }
 const [type,name]=choice(), baseCfg=neutral(type?(presets[type]?.[name]?.engine_version||1):2);
 if(type)for(const k of keys)baseCfg[k]=Number(presets[type]?.[name]?.[k]||0);
 q("pa-engine").textContent=(cfg.engine_version===1?"Engine v1 · legacy":"Engine v2 · improved")+(!same(cfg,baseCfg)?" · modified":"");
 q("pa-upgrade").hidden=cfg.engine_version!==1;
 q("pa-undo").disabled=!undo.length; q("pa-redo").disabled=!redo.length;
}
function record(before) {
 if(!same(before,cfg)){undo.push(before);if(undo.length>80)undo.shift();redo=[];}
 sync();
}
function apply(next) {const before=clone(cfg);cfg=next;record(before);changed();schedule(true);}
function restore(from,to) {
 if(!from.length)return;
 to.push(clone(cfg));cfg=from.pop();sync();changed();schedule(true);
}
function schedule(final=false) {
 if(!active()||!current())return;
 revision++;
 pending={rev:revision,seq:sourceSeq,rel:current(),folder,cfg:clone(cfg),size:final?(detail?0:1280):640,final};
 q("pa-export").disabled=true;
 status(final?"Rendering detail…":"Updating preview…");
 if(final){clearTimeout(frameTimer);frameTimer=null;void pump();}
 else if(!frameTimer){frameTimer=setTimeout(()=>{frameTimer=null;void pump();},50);}
}
async function pump() {
 if(rendering||!pending||!active())return;
 const task=pending;pending=null;rendering=true;
 const valid=()=>task.seq===sourceSeq && task.rel===current() && active();
 try {
  const origSize=task.size===0?0:1280;
  const key=JSON.stringify([task.folder,task.rel,origSize]);
  if(originalKey!==key){
   const b=await blob("/api/photo-studio/preview?"+new URLSearchParams({folder:task.folder,rel:task.rel,size:String(origSize)}));
   if(!valid())return;
   replaceUrl("pa-original",URL.createObjectURL(b));originalKey=key;
  }
  const b=await blob("/api/photo-studio/preview",{folder:task.folder,rel:task.rel,size:task.size,cfg:task.cfg});
  if(!valid())return;
  const url=URL.createObjectURL(b);
  const probe=new Image();probe.src=url;
  try{await probe.decode();}catch(e){URL.revokeObjectURL(url);throw e;}
  if(!valid()){URL.revokeObjectURL(url);return;}
  replaceUrl("pa-adjusted",url);q("pa-empty").hidden=true;
  // Intermediate frames may display while dragging; only the final current revision is ready for export.
  if(task.rev===revision && task.final){
   status("Live preview ready"+(task.size===0?" · original resolution":""));
   q("pa-export").disabled=jobRunning;
  }
 }catch(e){if(valid()){status(e.message);if(!adjustedUrl)setEmpty("Could not render image",e.message);}}
 finally{rendering=false;if(pending){clearTimeout(frameTimer);frameTimer=null;void pump();}}
}
function syncTransform() {
 for(const id of ["pa-original","pa-adjusted"])q(id).style.transform="translate("+panX+"px,"+panY+"px) scale("+zoom+")";
 q("pa-fit").textContent=zoom===1?"Fit":Math.round(zoom*100)+"%";
}
function setZoom(z){zoom=Math.max(1,Math.min(8,z));if(zoom===1)panX=panY=0;syncTransform();}
function setMode(m){mode=m;showOriginal=false;renderMode();}
function renderMode(){
 q("pa-stage").dataset.mode=showOriginal?"original":mode;
 q("pa-original-toggle").setAttribute("aria-pressed",String(showOriginal));
 q("pa-original-toggle").classList.toggle("active",showOriginal);
 root.querySelectorAll("[data-pa-mode]").forEach(b=>{const on=b.dataset.paMode===mode&&!showOriginal;b.classList.toggle("active",on);b.setAttribute("aria-pressed",String(on));});
}
function setSplit(n){split=Math.max(0,Math.min(100,n));q("pa-stage").style.setProperty("--pa-split",split+"%");q("pa-split").setAttribute("aria-valuenow",String(Math.round(split)));}
function updateFilm(force=false){
 const newPage=Math.max(0,Math.floor(index/24));
 if(force||page!==newPage){
  page=newPage;const strip=q("pa-film");strip.replaceChildren();
  for(let i=page*24;i<Math.min(images.length,(page+1)*24);i++){
   const b=document.createElement("button");b.type="button";b.className="pa-thumb";b.dataset.i=String(i);b.title=images[i];b.setAttribute("aria-label",images[i]);
   const im=document.createElement("img");im.alt="";im.loading="lazy";im.src=originalPath(images[i],128);b.append(im);b.onclick=()=>select(i);strip.append(b);
  }
 }
 q("pa-film").querySelectorAll("button").forEach(b=>{const i=Number(b.dataset.i);b.classList.toggle("active",i===index);b.classList.toggle("marked",marked.has(images[i]));b.setAttribute("aria-pressed",String(i===index));if(i===index){const strip=q("pa-film"),left=b.offsetLeft-strip.offsetLeft;if(left<strip.scrollLeft||left+b.offsetWidth>strip.scrollLeft+strip.clientWidth)strip.scrollLeft=Math.max(0,left-strip.clientWidth/2);}});
 q("pa-index").textContent=(index<0?0:index+1)+" / "+images.length;
 q("pa-prev").disabled=index<=0;q("pa-next").disabled=index<0||index>=images.length-1;
 q("pa-mark").disabled=index<0;q("pa-mark").classList.toggle("active",marked.has(current()));
 q("pa-mark").setAttribute("aria-pressed",String(marked.has(current())));
 q("pa-marks").textContent=marked.size?marked.size+" marked":"";
 q("pa-image-name").textContent=current()||"No image";
 q("pa-image-name").title=current();
}
function select(i) {
 if(i<0||i>=images.length)return;
 index=i;revision++;pending=null;clearPreview();setZoom(1);changed();updateFilm();setEmpty("Loading image…","");schedule(true);
}
async function load() {
 if(!active())return;
 const seq=++sourceSeq;revision++;pending=null;clearPreview();images=[];index=-1;marked.clear();page=-1;
 q("pa-export").disabled=true;q("pa-proof").disabled=true;changed();updateFilm(true);
 const raw=q("src_batch").value.trim();
 if(!raw){setEmpty("Choose a source folder","Use the active dataset or browse for another folder.");status("No source selected");q("pa-count").textContent="No source loaded";return;}
 setEmpty("Loading images…","");status("Scanning source folder…");
 try{
  const data=await json("images?"+new URLSearchParams({folder:raw,recursive:q("recursive_batch").checked?"1":"0"}));
  if(seq!==sourceSeq)return;
  folder=data.folder;images=data.images;q("pa-count").textContent=images.length+" images";
  q("pa-proof").disabled=!images.length;
  if(images.length)select(0);else{setEmpty("No supported images found","Choose another folder or include subfolders.");status("No images found");}
 }catch(e){if(seq===sourceSeq){q("pa-count").textContent="Source unavailable";setEmpty("Source unavailable",e.message);status("Choose a valid folder or use active dataset.");}}
}
function useProject() {
 const context=window.bbPathContext;
 const path=context?.readRole("dataset")||context?.readRole("project")||root.dataset.workDir;
 q("src_batch").value=path||"";void load();
}
function choice() {
 const value=q("pa-preset").value;
 const i=value.indexOf(":");return i<0?["",""]:[value.slice(0,i),value.slice(i+1)];
}
function rebuildPresets(selected="neutral"){
 const sel=q("pa-preset");sel.replaceChildren(new Option("Neutral · v2","neutral"));
 for(const [type,label] of [["builtins","Built-in presets · legacy"],["custom","My presets"]]){
  const group=document.createElement("optgroup");group.label=label;
  for(const name of Object.keys(presets[type]||{}).sort())group.append(new Option(name.replace(/^preset_/,"").replace(/\.json$/,"").replaceAll("_"," "),type+":"+name));
  sel.append(group);
 }
 if([...sel.options].some(o=>o.value===selected))sel.value=selected;
}
async function refreshPresets(selected){try{presets=await json("presets");rebuildPresets(selected);}catch(e){presetStatus(e.message);}}
function loadPreset(){
 const [type,name]=choice(), raw=presets[type]?.[name]||{};
 const next=neutral(type?(raw.engine_version||1):2);
 for(const k of keys)if(Number.isFinite(Number(raw[k])))next[k]=Math.max(k==="vignette"?0:k==="exposure_ev"?-4:-1,Math.min(k==="exposure_ev"?4:1,Number(raw[k])));
 q("pa-preset-name").value=type==="custom"?name:"";apply(next);
}
async function editPreset(action) {
 const [type,old]=choice(), name=q("pa-preset-name").value.trim();
 if(action!=="save"&&type!=="custom"){presetStatus("Choose a custom preset first.");return;}
 if(action==="delete"&&!confirm("Delete custom preset "+old+"?"))return;
 try{
  presets=await json("presets",{action,name:action==="save"?name:old,new_name:name,cfg:clone(cfg)});
  rebuildPresets(action==="delete"?"neutral":"custom:"+(action==="rename"||action==="save"?name:old));sync();
  presetStatus("Preset "+(action==="delete"?"deleted":"saved")+".");
 }catch(e){presetStatus(e.message);}
}
function modal(id){return bootstrap.Modal.getOrCreateInstance(q(id));}
function clearProof(){proofSeq++;for(const u of proofUrls)URL.revokeObjectURL(u);proofUrls=[];q("pa-proof-grid").replaceChildren();}
async function proof(useMarked){
 clearProof();const seq=proofSeq, snapshot=clone(cfg), source=folder;
 const rels=useMarked?images.filter(x=>marked.has(x)).slice(0,8):Array.from(new Set(Array.from({length:Math.min(6,images.length)},(_,i)=>images[Math.round(i*(images.length-1)/Math.max(1,Math.min(6,images.length)-1))])));
 if(!rels.length){q("pa-proof-status").textContent="Mark images in the filmstrip first.";return;}
 q("pa-proof-status").textContent="Rendering "+rels.length+" samples…";
 for(const rel of rels){
  if(seq!==proofSeq)return;
  const card=document.createElement("div");card.className="pa-proof-card";const im=document.createElement("img");im.alt="Adjusted sample";const label=document.createElement("div");label.className="small";label.textContent=rel;label.title=rel;card.append(im,label);q("pa-proof-grid").append(card);
  try{const b=await blob("/api/photo-studio/preview",{folder:source,rel,size:512,cfg:snapshot});if(seq!==proofSeq)return;const u=URL.createObjectURL(b);proofUrls.push(u);im.src=u;}
  catch(e){label.textContent=rel+": "+e.message;}
 }
 if(seq===proofSeq)q("pa-proof-status").textContent=rels.length+" samples · current adjustments";
}
function exportPayload(){
 const scope=q("pa-scope").value;
 return {folder,recursive:q("recursive_batch").checked,cfg:clone(cfg),output:q("dst_batch").value.trim(),format:q("pa-format").value,suffix:q("pa-suffix").value,limit:Number(q("pa-limit").value),copy_captions:q("pa-copy-caption").checked,selected:scope==="current"?[current()]:scope==="marked"?[...marked]:null};
}
let reviewSeq=0;
async function review(){
 const seq=++reviewSeq, p=exportPayload();
 invalidatePlan();q("pa-plan").textContent="Checking output paths…";q("pa-review").disabled=true;
 try{
  const data=await json("plan",p);
  if(seq!==reviewSeq||JSON.stringify(p)!==JSON.stringify(exportPayload()))return;
  exportToken=data.token;
  q("pa-plan").textContent=data.total+" images · "+data.captions+" captions · "+data.missing+" missing captions · "+data.renamed+" renamed for conflicts\nOutput: "+data.output+"\nExamples: "+data.examples.join(", ");
  q("pa-plan").style.whiteSpace="pre-wrap";q("pa-confirm-export").disabled=false;
 }catch(e){q("pa-plan").textContent=e.message;}
 finally{q("pa-review").disabled=false;}
}
async function startExport(){
 if(!exportToken||jobRunning)return;
 const token=exportToken;invalidatePlan();q("pa-review").disabled=true;
 try{
  const data=await json("export",{token});jobId=data.job;jobRunning=true;
  try{sessionStorage.setItem("bb-photo-studio-job",jobId);}catch(_){}
  modal("pa-export-modal").hide();q("pa-export").disabled=true;void poll();
 }catch(e){q("pa-plan").textContent=e.message;}
 finally{q("pa-review").disabled=false;}
}
async function poll(){
 clearTimeout(jobTimer);if(!jobId)return;
 q("pa-job").hidden=false;
 try{
  const j=await json("jobs/"+jobId);jobRunning=j.status==="running";
  q("pa-job-status").textContent=j.status+" · "+j.processed+"/"+j.total+" · "+j.succeeded+" saved · "+j.failed+" failed"+(j.status==="cancelled"?" · "+(j.total-j.processed)+" not processed":"");
  q("pa-progress").max=j.total||1;q("pa-progress").value=j.processed;q("pa-job-output").textContent=j.output;
  q("pa-job-errors").hidden=!j.errors.length;q("pa-job-errors").textContent=j.errors.join("\n");
  q("pa-cancel").disabled=!jobRunning;q("pa-cancel").hidden=!jobRunning;
  if(jobRunning){q("pa-export").disabled=true;jobTimer=setTimeout(poll,650);}
  else{try{sessionStorage.removeItem("bb-photo-studio-job");}catch(_){}jobId=null;if(active()&&current())schedule(true);}
 }catch(e){q("pa-job-status").textContent=e.message+" · reconnecting";jobTimer=setTimeout(poll,2000);}
}
for(const k of keys){
 const range=q("pa-range-"+k), num=q("pa-num-"+k);
 range.addEventListener("input",()=>{if(!gesture)gesture=clone(cfg);cfg[k]=normalized(k,range.value);sync();changed();schedule(false);});
 range.addEventListener("change",()=>{if(gesture){record(gesture);gesture=null;}schedule(true);});
 range.addEventListener("blur",()=>{if(gesture){record(gesture);gesture=null;schedule(true);}});
 range.addEventListener("dblclick",()=>apply({...cfg,[k]:0}));
 num.addEventListener("change",()=>apply({...cfg,[k]:normalized(k,num.value)}));
 range.closest("[data-pa-key]").querySelector(".pa-reset-one").onclick=()=>apply({...cfg,[k]:0});
}
q("pa-undo").onclick=()=>restore(undo,redo);q("pa-redo").onclick=()=>restore(redo,undo);
q("pa-reset").onclick=()=>apply(neutral(cfg.engine_version));
q("pa-upgrade").onclick=()=>apply({...cfg,engine_version:2});
q("pa-preset").onchange=loadPreset;
for(const [id,action] of [["pa-save-preset","save"],["pa-update-preset","update"],["pa-rename-preset","rename"],["pa-delete-preset","delete"]])q(id).onclick=()=>editPreset(action);
q("pa-import-preset").onclick=()=>q("pa-import-file").click();
q("pa-import-file").onchange=async e=>{
 try{
  const file=e.target.files[0];if(!file)return;if(file.size>64*1024)throw Error("Preset file too large.");
  const raw=JSON.parse(await file.text()), values=raw.cfg||raw;
  if(!values||typeof values!=="object"||Array.isArray(values)||!keys.some(k=>Object.hasOwn(values,k)))throw Error("Invalid preset JSON.");
  const version=values.engine_version??1;if(![1,2].includes(version))throw Error("Unknown preset engine.");
  const next=neutral(version);
  for(const k of keys)if(Object.hasOwn(values,k)){const n=Number(values[k]);if(!Number.isFinite(n))throw Error("Invalid "+k);next[k]=Math.max(k==="vignette"?0:k==="exposure_ev"?-4:-1,Math.min(k==="exposure_ev"?4:1,n));}
  apply(next);q("pa-preset-name").value=file.name.replace(/\.json$/i,"");presetStatus("Imported into draft. Save as to keep it.");
 }catch(err){presetStatus(err.message);}finally{e.target.value="";}
};
q("pa-download-preset").onclick=()=>{
 const u=URL.createObjectURL(new Blob([JSON.stringify(cfg,null,2)],{type:"application/json"}));const a=document.createElement("a");a.href=u;a.download="photo-adjust-preset.json";a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);
};
q("pa-project").onclick=useProject;q("pa-load").onclick=load;q("src_batch").addEventListener("input",()=>{sourceSeq++;pending=null;q("pa-export").disabled=true;q("pa-proof").disabled=true;invalidatePlan();});q("src_batch").addEventListener("change",load);q("recursive_batch").onchange=load;
q("pa-prev").onclick=()=>select(index-1);q("pa-next").onclick=()=>select(index+1);
q("pa-mark").onclick=()=>{if(!current())return;marked.has(current())?marked.delete(current()):marked.add(current());updateFilm();changed();};
root.querySelectorAll("[data-pa-mode]").forEach(b=>b.onclick=()=>setMode(b.dataset.paMode));
q("pa-original-toggle").onclick=()=>{showOriginal=!showOriginal;renderMode();};
q("pa-zoom-in").onclick=()=>setZoom(zoom*1.25);q("pa-zoom-out").onclick=()=>setZoom(zoom/1.25);q("pa-fit").onclick=()=>setZoom(1);
q("pa-detail").onclick=()=>{detail=!detail;q("pa-detail").classList.toggle("active",detail);q("pa-detail").setAttribute("aria-pressed",String(detail));schedule(true);};
const stage=q("pa-stage"), handle=q("pa-split");let drag=null;
handle.addEventListener("pointerdown",e=>{e.stopPropagation();handle.setPointerCapture(e.pointerId);const r=stage.getBoundingClientRect();setSplit(100*(e.clientX-r.left)/r.width);});
handle.addEventListener("pointermove",e=>{if(handle.hasPointerCapture(e.pointerId)){const r=stage.getBoundingClientRect();setSplit(100*(e.clientX-r.left)/r.width);}});
handle.addEventListener("keydown",e=>{if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();e.stopPropagation();setSplit(split+(e.key==="ArrowRight"?2:-2));}});
stage.addEventListener("pointerdown",e=>{if(zoom<=1||e.target.closest("#pa-split"))return;drag={x:e.clientX,y:e.clientY,px:panX,py:panY};stage.setPointerCapture(e.pointerId);});
stage.addEventListener("pointermove",e=>{if(!drag)return;panX=drag.px+e.clientX-drag.x;panY=drag.py+e.clientY-drag.y;syncTransform();});
for(const name of ["pointerup","pointercancel","lostpointercapture"])stage.addEventListener(name,()=>drag=null);
q("pa-proof").onclick=()=>{modal("pa-proof-modal").show();void proof(false);};
q("pa-proof-auto").onclick=()=>proof(false);q("pa-proof-marked").onclick=()=>proof(true);
q("pa-proof-modal").addEventListener("hidden.bs.modal",clearProof);
q("pa-export").onclick=()=>{invalidatePlan();modal("pa-export-modal").show();};
for(const id of ["dst_batch","pa-scope","pa-format","pa-suffix","pa-limit","pa-copy-caption"])q(id).addEventListener("change",()=>{reviewSeq++;invalidatePlan();});
q("pa-review").onclick=review;q("pa-confirm-export").onclick=startExport;
q("pa-cancel").onclick=async()=>{if(!jobId)return;try{await json("jobs/"+jobId,{});q("pa-cancel").disabled=true;}catch(e){q("pa-job-status").textContent=e.message;}};
document.addEventListener("keydown",e=>{
 if(!active()||document.querySelector(".modal.show")||e.target.closest("input,textarea,select,button,[contenteditable]"))return;
 if(e.key==="ArrowLeft"){e.preventDefault();select(index-1);}
 else if(e.key==="ArrowRight"){e.preventDefault();select(index+1);}
 else if(e.key.toLowerCase()==="o"){showOriginal=!showOriginal;renderMode();}
 else if(e.ctrlKey&&e.key.toLowerCase()==="z"){e.preventDefault();restore(e.shiftKey?redo:undo,e.shiftKey?undo:redo);}
 else if(e.ctrlKey&&e.key.toLowerCase()==="y"){e.preventDefault();restore(redo,undo);}
});
let initialized=false;
function activate(){
 if(!active())return;
 if(!initialized){initialized=true;void refreshPresets();useProject();try{jobId=sessionStorage.getItem("bb-photo-studio-job");if(jobId)void poll();}catch(_){}}
 else if(current())schedule(true);else if(q("src_batch").value.trim())void load();
}
document.addEventListener("shown.bs.tab",()=>{if(active())activate();else{sourceSeq++;pending=null;clearTimeout(frameTimer);frameTimer=null;}});
window.addEventListener("beforeunload",()=>{clearPreview();clearProof();clearTimeout(jobTimer);});
sync();updateFilm(true);if(active())setTimeout(activate,0);
})();
