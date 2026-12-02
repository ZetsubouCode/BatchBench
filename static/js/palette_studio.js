/* Manga Palette Studio workspace. Image data stays in the browser. */
(function initPaletteStudio(){
'use strict';
const root=document.getElementById('palette-studio'), E=window.BBPaletteEngine;
if(!root||!E||root.dataset.initialized)return;
root.dataset.initialized='1';
const q=id=>root.querySelector('#ps-'+id), all=s=>[...root.querySelectorAll(s)], clamp=E.clamp;
const wheel=q('wheel'), wc=wheel.getContext('2d'), stage=q('stage'), cv=q('reference-canvas'), cx=cv.getContext('2d');
const sampleCanvas=document.createElement('canvas'), sc=sampleCanvas.getContext('2d',{willReadFrequently:true});
const scratch=document.createElement('canvas'), sk=scratch.getContext('2d',{willReadFrequently:true});
const labels=['Shadow','Midtone','Highlight','Muted'];
const active=()=>state.roles.find(r=>r.id===state.activeId)||state.roles[0];
const base=()=>state.roles.find(r=>r.id===state.baseId)||state.roles[0];
const role=(id,name,color)=>({id,name,color,reference:null,locked:false,valueLocked:true});
const defaultState=()=>({version:1,scheme:'triadic',view:'color',matching:true,tolerance:5,saturation:90,slice:60,hue:216,activeId:1,baseId:1,nextId:4,sampleSize:11,roles:[role(1,'Hair','#3D87F5'),role(2,'Eyes','#F53D87'),role(3,'Outfit','#87F53D')]});
let state=defaultState(), project='', last='', undo=[],redo=[],image=null,imageName='',imageUrl='',imageToken=0,svgText='',zoom=1,panX=0,panY=0,fitScale=1,refTool='sample',gesture=null,hoverRegion=null,markers=new Map(),wheelCache=null,drawPending=false,storageOK=true;
const storageKey=()=>`bb.paletteStudio.v1:${project||'__scratch__'}`;
const status=(msg,error=false)=>{q('status').textContent=msg||'';q('status').classList.toggle('is-error',error);};
const snap=()=>JSON.stringify(state);
const cleanNumber=(v,f,a,b)=>Number.isFinite(Number(v))?clamp(Number(v),a,b):f;
function validate(raw){
 if(!raw||raw.version!==1||!Array.isArray(raw.roles)||!raw.roles.length||raw.roles.length>24)throw Error('Invalid or unsupported palette file.');
 const ids=new Set(), roles=raw.roles.map(r=>{
  if(!r||!Number.isSafeInteger(r.id)||r.id<1||r.id>1000000||ids.has(r.id)||typeof r.name!=='string'||!r.name.trim()||r.name.length>48||!E.normalizeHex(r.color)||r.reference!=null&&!E.normalizeHex(r.reference))throw Error('Invalid palette role.');
  ids.add(r.id);return {id:r.id,name:r.name.trim(),color:E.normalizeHex(r.color),reference:r.reference==null?null:E.normalizeHex(r.reference),locked:r.locked===true,valueLocked:r.valueLocked!==false};
 });
 const d=defaultState();
 return {...d,roles,scheme:Object.hasOwn(E.schemes,raw.scheme)?raw.scheme:d.scheme,view:['color','gray','match'].includes(raw.view)?raw.view:d.view,matching:raw.matching!==false,tolerance:cleanNumber(raw.tolerance,5,1,30),saturation:cleanNumber(raw.saturation,90,0,100),slice:cleanNumber(raw.slice,60,0,100),hue:E.wrap(cleanNumber(raw.hue,216,-3600,3600)),activeId:ids.has(raw.activeId)?raw.activeId:roles[0].id,baseId:ids.has(raw.baseId)?raw.baseId:roles[0].id,nextId:Math.max(...ids)+1,sampleSize:[1,5,11,21].includes(raw.sampleSize)?raw.sampleSize:11};
}
function save(){try{localStorage.setItem(storageKey(),snap());storageOK=true;}catch(_){if(storageOK){storageOK=false;status('Draft could not be saved locally. Export JSON to keep it.',true);}}}
function commit(){const s=snap();if(s!==last){if(last)undo.push(last);if(undo.length>60)undo.shift();redo=[];last=s;save();}historyUI();}
function historyUI(){q('undo').disabled=!undo.length;q('redo').disabled=!redo.length;}
function changeHistory(from,to){if(!from.length)return;to.push(snap());state=validate(JSON.parse(from.pop()));last=snap();markers.clear();render();drawReference();save();historyUI();}
function loadDraft(){state=defaultState();try{const data=localStorage.getItem(storageKey());if(data)state=validate(JSON.parse(data));}catch(_){status('Saved draft could not be loaded. Started with a fresh palette.',true);}undo=[];redo=[];last=snap();render();historyUI();}
function setProject(value){const next=String(value||'').trim();if(next===project)return;project=next;clearImage(false);loadDraft();status('Palette draft loaded for '+(project?'current project':'scratch workspace')+'.');}
function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;if(text!==undefined)n.textContent=text;return n;}
function button(icon,title,fn,cls='btn ps-icon'){const b=el('button',cls);b.type='button';b.title=title;b.setAttribute('aria-label',title);const i=el('i','bi bi-'+icon);i.setAttribute('aria-hidden','true');b.append(i);b.addEventListener('click',fn);return b;}
function target(r=active()){return r.reference?E.light(r.reference):null;}
function readMatch(r){return r.reference==null?'No reference':E.matches(r.color,target(r),state.tolerance/100)?'Value match':'Outside range';}
function setSwatch(n,hex){n.style.background=hex||'';n.classList.toggle('ps-unset',!hex);}
function paletteText(){return state.roles.map(r=>`${r.name}: ${r.color}`).join('\n');}
async function copy(text){try{await navigator.clipboard.writeText(text);status('Copied to clipboard.');}catch(_){const t=el('textarea');t.value=text;t.style.position='fixed';t.style.opacity='0';root.append(t);t.select();let ok=false;try{ok=document.execCommand('copy');}catch(_){}t.remove();status(ok?'Copied to clipboard.':'Clipboard unavailable. Use Export HEX text.',!ok);}}
function canEdit(r=active()){if(r.locked){status('Unlock '+r.name+' before changing its color.',true);return false;}return true;}
function syncExplorerFromRole(r=active()){const h=E.toHsl(r.color);state.slice=Math.round(h.l*100);state.saturation=Math.round(h.s*100);if(r.id===state.baseId&&h.h!=null)state.hue=h.h;}
function colorFor(r,h,s,raw){if(state.matching&&r.valueLocked&&r.reference)return E.candidate(h,s,target(r));return raw||E.hex(E.hsl(h,s,state.slice/100));}
function applyColor(raw,{manual=false,commitNow=true,keepSlice=false}={}){
 const r=active(), hex=E.normalizeHex(raw);if(!hex||!canEdit(r))return;
 const hsl=E.toHsl(hex), hue=hsl.h??E.toHsl(r.color).h??state.hue;
 r.color=colorFor(r,hue,hsl.s,hex);
 state.saturation=Math.round(hsl.s*100);
 if(!keepSlice)state.slice=Math.round(E.toHsl(r.color).l*100);
 if(r.id===state.baseId){if(hsl.h!=null)state.hue=hue;regenerateOthers();}
 if(manual&&r.color!==hex)status('Adjusted to the locked reference value. Turn off Lock value for an exact HEX override.');
 render();if(commitNow)commit();
}
function regenerateOthers(){
 const anchor=base(), h=E.toHsl(anchor.color);
 state.roles=E.regenerate(state.roles,state.scheme,state.baseId,h.h??state.hue,h.s||state.saturation/100,state.tolerance/100,state.matching,true);
}
function regenerate(){
 const anchor=base(), hue=anchor.locked?(E.toHsl(anchor.color).h??state.hue):Math.random()*360;
 const sat=.45+Math.random()*.5;
 state.hue=hue;
 state.roles=E.regenerate(state.roles,state.scheme,state.baseId,hue,sat,state.tolerance/100,state.matching);
 syncExplorerFromRole();render();commit();status('Regenerated unlocked colors.');
}
function selectRole(id){if(state.activeId===id)return;state.activeId=id;syncExplorerFromRole();render();drawReference();commit();}
function sampleHex(hex,region=null){
 if(!hex)return;const r=active();r.reference=E.normalizeHex(hex);
 state.matching=true;r.valueLocked=true;state.view='match';
 if(region)markers.set(r.id,region);else markers.delete(r.id);
 if(!r.locked){
  const h=E.toHsl(r.color);r.color=E.candidate(h.h??state.hue,h.s||state.saturation/100,target(r));syncExplorerFromRole();
  if(r.id===state.baseId)regenerateOthers();
 }
 render();drawReference();commit();status('Sampled '+r.name+' · '+r.reference+(r.locked?' (color remains locked).':'.'));
}
function renderRoles(){
 const out=q('roles');const scroll=out.scrollTop;const frag=document.createDocumentFragment();
 const anchor=base(); const anchorHue=E.toHsl(anchor.color).h??state.hue;
 const offsets=E.schemes[state.scheme];let slot=0;
 for(const r of state.roles){
  const i=r.id===anchor.id?0:1+(slot++%Math.max(1,offsets.length-1));
  const expected=E.wrap(anchorHue+(offsets[i]??0)), actual=E.toHsl(r.color).h;
  const delta=actual==null?0:Math.min(E.wrap(actual-expected),E.wrap(expected-actual));
  const row=el('article','ps-role'+(r.id===state.activeId?' is-active':''));
  const head=el('div','ps-role-head'), name=el('button','ps-role-name',r.name);name.type='button';name.title='Select '+r.name;name.setAttribute('aria-pressed',String(r.id===state.activeId));name.addEventListener('click',()=>selectRole(r.id));head.append(name);
  const setBase=button(r.id===state.baseId?'star-fill':'star',r.id===state.baseId?'Base harmony color':'Set '+r.name+' as base',()=>{
   state.baseId=r.id;state.activeId=r.id;syncExplorerFromRole();regenerateOthers();render();commit();status(r.name+' is the base harmony color.');
  });setBase.setAttribute('aria-pressed',String(r.id===state.baseId));head.append(setBase);
  const lock=button(r.locked?'lock-fill':'unlock',r.locked?'Unlock '+r.name:'Lock '+r.name,()=>{r.locked=!r.locked;render();commit();});lock.setAttribute('aria-pressed',String(r.locked));head.append(lock);
  head.append(button('pencil','Rename '+r.name,()=>{const value=window.prompt('Role name',r.name);if(value!==null&&value.trim()&&value.trim().length<=48){r.name=value.trim();render();commit();}}));
  const del=button('x-lg','Remove '+r.name,()=>{if(state.roles.length===1)return;state.roles=state.roles.filter(x=>x.id!==r.id);markers.delete(r.id);if(state.activeId===r.id)state.activeId=state.roles[0].id;if(state.baseId===r.id){state.baseId=state.roles[0].id;regenerateOthers();}syncExplorerFromRole();render();drawReference();commit();});del.disabled=state.roles.length===1;head.append(del);row.append(head);
  const ref=el('div','ps-role-ref'), refSwatch=el('span','ps-swatch');setSwatch(refSwatch,r.reference);ref.append(refSwatch,el('span','',r.reference||'No sample'));
  const matched=readMatch(r), hint=el('span','ps-role-status'+(matched==='Value match'?' is-match':matched==='Outside range'?' is-mismatch':''),matched);hint.title=r.reference?`Reference L ${Math.round(target(r)*1000)/10}% · selected L ${Math.round(E.light(r.color)*1000)/10}%`:'';ref.append(hint);row.append(ref);
  const variants=el('div','ps-variants');E.shades(r.color).forEach((hex,k)=>{
   const sw=el('button','ps-variant'+(k===1?' is-mid':''));sw.type='button';sw.style.background=hex;sw.title=`${labels[k]} ${hex} · click to copy`;sw.setAttribute('aria-label',sw.title);if(k===1){const icon=el('i','bi bi-check2');sw.append(icon);}sw.addEventListener('click',()=>copy(hex));variants.append(sw);
  });row.append(variants);
  const bottom=el('div','ps-role-bottom');bottom.append(el('code','',r.color),el('span','',`L ${(E.light(r.color)*100).toFixed(1)}%`));
  if(delta>12&&r.id!==state.baseId){const warning=el('i','bi bi-exclamation-circle');warning.title='This color is outside the active harmony hue relationship; it has been retained.';warning.setAttribute('aria-label',warning.title);bottom.append(warning);}
  bottom.append(button('copy','Copy '+r.name+' HEX',()=>copy(r.color),'btn ps-icon ps-copy'));
  bottom.append(button('eyedropper','Sample reference for '+r.name,()=>{selectRole(r.id);setRefTool('sample');if(!image)q('image-input').click();}));row.append(bottom);frag.append(row);
 }
 out.replaceChildren(frag);out.scrollTop=scroll;
}
function renderPreview(){
 const out=q('preview-rows'), frag=document.createDocumentFragment();
 for(const [name,get] of [['Selected colors',r=>r.color],['Grayscale',r=>E.gray(r.color)],['Reference tones',r=>r.reference?E.gray(r.reference):null]]){
  const line=el('div','ps-preview-line');line.append(el('span','ps-small',name));const strip=el('div','ps-preview-strip');
  state.roles.forEach(r=>{const h=get(r), b=el('button',h?'':'ps-unset');b.type='button';if(h)b.style.background=h;b.title=r.name+' · '+(h||'No reference');b.setAttribute('aria-label',b.title);b.addEventListener('click',()=>selectRole(r.id));strip.append(b);});line.append(strip);frag.append(line);
 }
 const line=el('div','ps-preview-line');line.append(el('span','ps-small','Region'));const names=el('div','ps-preview-names');state.roles.forEach(r=>{const n=el('span','',r.name);n.title=r.name;names.append(n);});line.append(names);frag.append(line);out.replaceChildren(frag);
 const sampled=state.roles.filter(r=>r.reference);q('match-summary').textContent=sampled.length?`${sampled.filter(r=>E.matches(r.color,target(r),state.tolerance/100)).length}/${sampled.length} sampled roles match`:'No reference tones yet';
}
function renderControls(){
 const r=active(), ref=r.reference, hsl=E.toHsl(r.color), t=target(r);
 all('[data-harmony]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.harmony===state.scheme)));
 all('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===state.view)));
 q('picker').value=r.color;q('hex').value=r.color;
 q('saturation').value=state.saturation;q('saturation-out').value=state.saturation+'%';
 q('lightness').value=state.slice;q('lightness-out').value=state.slice+'%';
 q('tolerance').value=state.tolerance;q('tolerance-out').value='±'+state.tolerance;
 q('match').checked=state.matching;q('value-lock').checked=r.valueLocked;
 q('sample-size').value=String(state.sampleSize);q('active-label').textContent=r.name;
 q('picker').disabled=r.locked;q('hex').disabled=r.locked;q('saturation').disabled=r.locked;
 q('clear-tone').disabled=!ref;
 setSwatch(q('reference-swatch'),ref?E.gray(ref):null);q('reference-hex').textContent=ref||'No sampled tone';q('reference-value').textContent=ref?`Perceptual L ${(t*100).toFixed(1)}% · ${r.name}`:`Sample a region for ${r.name}.`;
 q('wheel-note').textContent=state.view==='match'?(t===null?'Sample a reference to filter colors.':'Dimmed colors fall outside the target value on this slice.'):'Hue / saturation · same spectrum in both views';
 const result=q('match-readout'), match=readMatch(r);result.className='ps-match-readout'+(ref?(match==='Value match'?' is-match':' is-mismatch'):'');
 result.textContent=ref?`${match} · selected L ${(E.light(r.color)*100).toFixed(1)}% · target ${(t*100).toFixed(1)}%`:`Selected L ${(E.light(r.color)*100).toFixed(1)}%`;
 q('regenerate').disabled=state.roles.every(r=>r.locked);q('random').disabled=q('regenerate').disabled;
}
function renderCandidates(){
 const r=active(),out=q('candidates'), anchor=base(), baseH=E.toHsl(anchor.color).h??state.hue, offsets=E.schemes[state.scheme], other=state.roles.filter(x=>x.id!==state.baseId), index=other.findIndex(x=>x.id===r.id), hue=r.id===state.baseId?baseH:baseH+(offsets[1+(index%Math.max(1,offsets.length-1))]??0);
 const l=state.matching&&r.reference&&r.valueLocked?target(r):E.light(r.color);
 const picks=r.id===state.baseId?Array.from({length:6},(_,i)=>[hue+i*60,.72]):[[-15,.75],[0,.45],[0,.75],[0,.95],[15,.75],[0,.20]].map(([o,s])=>[hue+o,s]);
 out.replaceChildren();for(const [h,s] of picks){const hex=E.candidate(h,s,l);const b=el('button','ps-candidate');b.type='button';b.style.background=hex;b.title=hex+' · '+(r.reference?readMatch({...r,color:hex}):'Select candidate');b.setAttribute('aria-label','Select '+b.title);b.disabled=r.locked;b.addEventListener('click',()=>applyColor(hex));out.append(b);}
}
function render(){renderControls();renderRoles();renderPreview();renderCandidates();scheduleWheel();}
function scheduleWheel(){if(drawPending)return;drawPending=true;requestAnimationFrame(()=>{drawPending=false;drawWheel();});}
function drawWheel(){
 const r=active(), t=target(r), tol=state.tolerance/100, mode=state.view, w=wheel.width, h=wheel.height, R=w/2-9;
 const key=[state.slice,mode,mode==='match'?t:null,mode==='match'?tol:null].join('|');
 if(!wheelCache||wheelCache.key!==key){
  const data=wc.createImageData(w,h);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
   const dx=x-w/2,dy=y-h/2,dist=Math.hypot(dx,dy),index=(y*w+x)*4;if(dist>R)continue;
   const angle=E.wrap(Math.atan2(dy,dx)*180/Math.PI),sat=dist/R,raw=E.hsl(angle,sat,state.slice/100);
   let rgb=raw;
   if(mode==='gray'){const l=E.light(raw), v=l*l*l, g=v<=.0031308?12.92*v:1.055*v**(1/2.4)-.055;rgb=[g,g,g];}
   if(mode==='match'&&t!=null&&!E.matches(raw,t,tol))rgb=raw.map((v,i)=>v*.22+[.07,.09,.12][i]*.78);
   for(let i=0;i<3;i++)data.data[index+i]=Math.round(rgb[i]*255);data.data[index+3]=255;
  }
  wheelCache={key,data};
 }
 wc.clearRect(0,0,w,h);wc.putImageData(wheelCache.data,0,0);
 const anchor=base(), baseH=E.toHsl(anchor.color), hue=baseH.h??state.hue;
 const activeH=E.toHsl(r.color), markerSat=baseH.s;
 const points=E.schemes[state.scheme].map(offset=>{const a=(hue+offset)*Math.PI/180;return [w/2+Math.cos(a)*R*markerSat,h/2+Math.sin(a)*R*markerSat];});
 wc.save();wc.strokeStyle='#ffffffc0';wc.lineWidth=1.3;wc.setLineDash([4,4]);wc.beginPath();points.forEach(([x,y],i)=>i?wc.lineTo(x,y):wc.moveTo(x,y));if(points.length>2)wc.closePath();wc.stroke();wc.setLineDash([]);
 points.forEach(([x,y],i)=>{wc.beginPath();wc.arc(x,y,5.5,0,Math.PI*2);wc.strokeStyle='#111827';wc.lineWidth=4;wc.stroke();wc.strokeStyle='#fff';wc.lineWidth=1.5;wc.stroke();});
 const a=(activeH.h??state.hue)*Math.PI/180, x=w/2+Math.cos(a)*R*activeH.s,y=h/2+Math.sin(a)*R*activeH.s;
 wc.beginPath();wc.arc(x,y,8,0,Math.PI*2);wc.strokeStyle='#111827';wc.lineWidth=5;wc.stroke();wc.strokeStyle='#79c0ff';wc.lineWidth=2.5;wc.stroke();wc.restore();
}
function wheelPick(ev,done=false){
 const rect=wheel.getBoundingClientRect(), dx=(ev.clientX-rect.left)/rect.width*wheel.width-wheel.width/2,dy=(ev.clientY-rect.top)/rect.height*wheel.height-wheel.height/2,R=wheel.width/2-9;
 if(Math.hypot(dx,dy)>R||!canEdit())return;
 const hue=E.wrap(Math.atan2(dy,dx)*180/Math.PI),sat=clamp(Math.hypot(dx,dy)/R);
 const r=active();r.color=colorFor(r,hue,sat);state.saturation=Math.round(sat*100);
 if(r.id===state.baseId){state.hue=hue;regenerateOthers();}render();if(done)commit();
}
function initHarmonyIcons(){
 const ns='http://www.w3.org/2000/svg';
 all('[data-harmony]').forEach(b=>{
  const svg=b.querySelector('svg'),circle=document.createElementNS(ns,'circle');for(const [k,v] of Object.entries({cx:16,cy:16,r:13,fill:'none',stroke:'currentColor','stroke-opacity':'.55'}))circle.setAttribute(k,v);svg.append(circle);
  const points=E.schemes[b.dataset.harmony].map(a=>[16+11*Math.cos((a-90)*Math.PI/180),16+11*Math.sin((a-90)*Math.PI/180)]);
  const p=document.createElementNS(ns,points.length===2?'polyline':'polygon');p.setAttribute('points',points.map(x=>x.join(',')).join(' '));p.setAttribute('fill','none');p.setAttribute('stroke','currentColor');svg.append(p);
  points.forEach(([x,y])=>{const c=document.createElementNS(ns,'circle');for(const [k,v] of Object.entries({cx:x,cy:y,r:2.5,fill:'currentColor'}))c.setAttribute(k,v);svg.append(c);});
 });
}
function refRect(){if(!image)return null;const s=fitScale*zoom;return {x:(cv.width-image.naturalWidth*s)/2+panX,y:(cv.height-image.naturalHeight*s)/2+panY,s};}
function resizeReference(){const w=Math.round(stage.clientWidth),h=Math.round(stage.clientHeight);if(!w||!h)return;if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h;if(image)fitScale=Math.min(w/image.naturalWidth,h/image.naturalHeight);drawReference();}}
function drawReference(){
 if(!image)return;const r=refRect();cx.clearRect(0,0,cv.width,cv.height);cx.imageSmoothingEnabled=zoom<2;cx.drawImage(image,r.x,r.y,image.naturalWidth*r.s,image.naturalHeight*r.s);
 const mark=hoverRegion||markers.get(active().id);if(mark){cx.save();cx.strokeStyle='#60a5fa';cx.lineWidth=1.5;const x=r.x+mark.x*r.s,y=r.y+mark.y*r.s,w=Math.max(5,mark.w*r.s),h=Math.max(5,mark.h*r.s);cx.strokeRect(x,y,w,h);cx.restore();}
 q('zoom-label').textContent=Math.round(zoom*100)+'%';
}
function fit(){zoom=1;panX=panY=0;resizeReference();drawReference();}
function zoomAt(factor,x=cv.width/2,y=cv.height/2){
 if(!image)return;const old=refRect(), nx=(x-old.x)/old.s,ny=(y-old.y)/old.s;zoom=clamp(zoom*factor,.25,20);const r=refRect();panX+=x-(r.x+nx*r.s);panY+=y-(r.y+ny*r.s);drawReference();
}
function canvasPoint(ev){const b=cv.getBoundingClientRect();return {x:(ev.clientX-b.left)*cv.width/b.width,y:(ev.clientY-b.top)*cv.height/b.height};}
function originalPoint(ev,limit=false){const p=canvasPoint(ev),r=refRect();if(!r)return null;const x=(p.x-r.x)/r.s,y=(p.y-r.y)/r.s;if(!limit&&(x<0||y<0||x>=image.naturalWidth||y>=image.naturalHeight))return null;return {x:clamp(Math.floor(x),0,image.naturalWidth-1),y:clamp(Math.floor(y),0,image.naturalHeight-1)};}
function regionFor(p,size){const half=Math.floor(size/2),x=Math.max(0,p.x-half),y=Math.max(0,p.y-half);return {x,y,w:Math.min(image.naturalWidth,p.x+half+1)-x,h:Math.min(image.naturalHeight,p.y+half+1)-y};}
function customRegion(a,b){return {x:Math.min(a.x,b.x),y:Math.min(a.y,b.y),w:Math.abs(a.x-b.x)+1,h:Math.abs(a.y-b.y)+1};}
function takeSample(r){
 if(!image||!r||!r.w||!r.h)return;
 try{const factor=Math.min(1,256/Math.max(r.w,r.h));sampleCanvas.width=Math.max(1,Math.round(r.w*factor));sampleCanvas.height=Math.max(1,Math.round(r.h*factor));sc.imageSmoothingEnabled=true;sc.drawImage(image,r.x,r.y,r.w,r.h,0,0,sampleCanvas.width,sampleCanvas.height);const color=E.sample(sc.getImageData(0,0,sampleCanvas.width,sampleCanvas.height).data);if(!color){status('No opaque pixels in the selected area.',true);return;}sampleHex(color,r);if(factor<1)status('Sampled '+active().name+' using a downsampled custom region.');}catch(_){status('Could not sample this reference image.',true);}
}
function setRefTool(tool){refTool=tool;hoverRegion=null;all('[data-ref-tool]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.refTool===tool)));cv.classList.toggle('is-pan',tool==='pan');drawReference();}
function imageButtons(){const enabled=!!image;for(const id of ['clear-image','zoom-in','zoom-out','fit','build-svg'])q(id).disabled=!enabled;all('[data-ref-tool]').forEach(b=>b.disabled=!enabled);q('download-svg').disabled=!svgText;}
function clearSvg(){svgText='';q('svg-preview').replaceChildren(el('span','ps-small','Load a reference, then build the SVG.'));q('download-svg').disabled=true;}
function clearImage(show=true){imageToken++;if(imageUrl)URL.revokeObjectURL(imageUrl);imageUrl='';image=null;imageName='';markers.clear();hoverRegion=null;gesture=null;cv.hidden=true;q('drop').hidden=false;q('image-input').value='';q('image-meta').textContent='No image loaded';q('dominants').replaceChildren(el('span','ps-small','Load an image to extract tones.'));clearSvg();imageButtons();if(show)status('Reference removed; palette and sampled tones retained.');}
function loadImage(file){
 if(!file||!(/^image\//.test(file.type)||/\.(png|jpe?g|webp|gif|bmp|svg)$/i.test(file.name||''))){status('Choose a supported image file.',true);return;}
 if(file.size>100*1024*1024){status('Reference exceeds the 100 MB limit.',true);return;}
 const token=++imageToken,url=URL.createObjectURL(file),img=new Image();
 img.onload=()=>{if(token!==imageToken){URL.revokeObjectURL(url);return;}if(!img.naturalWidth||!img.naturalHeight||img.naturalWidth*img.naturalHeight>100000000){URL.revokeObjectURL(url);status('Reference dimensions exceed the 100 megapixel limit.',true);return;}
  if(imageUrl)URL.revokeObjectURL(imageUrl);imageUrl=url;image=img;imageName=(file.name||'reference').replace(/\.[^.]+$/,'');markers.clear();hoverRegion=null;gesture=null;clearSvg();cv.hidden=false;q('drop').hidden=true;q('image-meta').textContent=`${file.name||'Clipboard image'} · ${img.naturalWidth} × ${img.naturalHeight}`;q('image-meta').title=q('image-meta').textContent;imageButtons();fit();extractDominants();status('Reference loaded. Sample an area for '+active().name+'.');
 };
 img.onerror=()=>{URL.revokeObjectURL(url);if(token===imageToken)status('Could not decode this image.',true);};img.src=url;
}
function imageData(maxW,maxCells){
 let w=Math.max(1,Math.min(maxW,image.naturalWidth)),h=Math.max(1,Math.round(image.naturalHeight/image.naturalWidth*w));
 if(w*h>maxCells){const f=Math.sqrt(maxCells/(w*h));w=Math.max(1,Math.floor(w*f));h=Math.max(1,Math.floor(h*f));}
 if(w*h>maxCells){if(w>h)w=Math.floor(maxCells/h);else h=Math.floor(maxCells/w);}
 scratch.width=w;scratch.height=h;sk.drawImage(image,0,0,w,h);return {w,h,data:sk.getImageData(0,0,w,h).data};
}
const quant=(v,levels)=>Math.round(Math.round(v/(255/(levels-1)))*(255/(levels-1)));
function sampledCells(maxW,maxCells,levels,ignoreWhite,visit){
 const {w,h,data}=imageData(maxW,maxCells),counts=new Map();let total=0;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const i=(y*w+x)*4;if(data[i+3]<24)continue;const raw=[data[i],data[i+1],data[i+2]];if(ignoreWhite&&Math.min(...raw)>238&&Math.max(...raw)-Math.min(...raw)<18)continue;const color=E.hex(raw.map(v=>quant(v,levels)/255));counts.set(color,(counts.get(color)||0)+1);total++;if(visit)visit(x,y,color);}
 return {w,h,counts,total};
}
function extractDominants(){
 if(!image)return;try{const {counts,total}=sampledCells(160,18000,16,q('ignore-white').checked),out=q('dominants');out.replaceChildren();const sorted=[...counts].sort((a,b)=>b[1]-a[1]).slice(0,12);if(!sorted.length)out.append(el('span','ps-small','No usable tones found.'));
 for(const [hex,n] of sorted){const b=el('button','ps-dominant');b.type='button';b.style.background=hex;b.title=`${hex} · ${Math.round(n/total*100)}% · sample tone`;b.setAttribute('aria-label',b.title);b.addEventListener('click',()=>sampleHex(hex));out.append(b);}}catch(_){status('Could not extract dominant tones.',true);}
}
function buildSvg(){
 if(!image)return;try{const number=(id,f,a,b)=>Math.round(cleanNumber(q(id).value,f,a,b));const cell=number('svg-cell',7,3,16),gap=number('svg-gap',1,0,Math.min(4,cell-1)),size=cell-gap;let rects=[];
 const {w,h,total}=sampledCells(number('svg-width',96,24,220),30000,number('svg-levels',10,2,32),q('ignore-white').checked,(x,y,hex)=>rects.push(`<rect x="${x*cell}" y="${y*cell}" width="${size}" height="${size}" fill="${hex}" data-hex="${hex}"/>`));
 svgText=`<svg xmlns="http://www.w3.org/2000/svg" width="${w*cell}" height="${h*cell}" viewBox="0 0 ${w*cell} ${h*cell}" shape-rendering="crispEdges">${rects.join('')}</svg>`;
 q('svg-preview').innerHTML=svgText;q('download-svg').disabled=false;status(`Built SVG · ${total.toLocaleString()} sampled cells (${w} × ${h}).`);}catch(_){status('Could not build SVG.',true);}
}
function download(blob,name){const url=URL.createObjectURL(blob),a=el('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function exportFile(format){
 if(format==='json'){download(new Blob([JSON.stringify(state,null,2)],{type:'application/json'}),'character_palette.json');return;}
 if(format==='txt'){download(new Blob([paletteText()+'\n'],{type:'text/plain'}),'character_palette.txt');return;}
 const c=document.createElement('canvas');c.width=720;c.height=80+state.roles.length*70;const ctx=c.getContext('2d');ctx.fillStyle='#171a20';ctx.fillRect(0,0,c.width,c.height);ctx.fillStyle='#fff';ctx.font='bold 24px sans-serif';ctx.fillText('Character palette',24,35);ctx.font='14px sans-serif';ctx.fillStyle='#b9c1cd';ctx.fillText('Region / Reference / Shadow / Midtone / Highlight / Muted',24,60);
 state.roles.forEach((r,i)=>{const y=80+i*70;ctx.fillStyle='#fff';ctx.fillText(r.name.slice(0,22),24,y+17);const values=[r.reference?E.gray(r.reference):null,...E.shades(r.color)];values.forEach((hex,k)=>{const x=205+k*99;ctx.fillStyle=hex||'#383e48';ctx.fillRect(x,y,89,35);ctx.fillStyle='#fff';ctx.fillText(hex||'—',x,y+53);});});
 c.toBlob(b=>{if(b)download(b,'character_palette.png');else status('Could not export PNG.',true);},'image/png');
}
function addRole(){const name=q('role-name').value.trim();if(!name||name.length>48||state.roles.length>=24){status('Enter a role name (up to 48 characters; max 24 roles).',true);return;}const id=state.nextId++;state.roles.push(role(id,name,base().color));state.activeId=id;regenerateOthers();syncExplorerFromRole();q('add-form').hidden=true;q('role-name').value='';render();commit();}
function tabActive(){return root.closest('.tab-pane')?.classList.contains('active')??true;}
all('[data-harmony]').forEach(b=>b.addEventListener('click',()=>{state.scheme=b.dataset.harmony;regenerateOthers();syncExplorerFromRole();render();commit();}));
all('[data-view]').forEach(b=>b.addEventListener('click',()=>{state.view=b.dataset.view;renderControls();scheduleWheel();commit();}));
q('undo').addEventListener('click',()=>changeHistory(undo,redo));q('redo').addEventListener('click',()=>changeHistory(redo,undo));
q('reset').addEventListener('click',()=>{if(!window.confirm('Reset character palette and sampled tones? The reference image stays loaded.'))return;state=defaultState();markers.clear();render();drawReference();commit();status('Palette reset.');});
q('random').addEventListener('click',regenerate);q('regenerate').addEventListener('click',regenerate);
q('picker').addEventListener('input',()=>applyColor(q('picker').value,{manual:true,commitNow:false}));q('picker').addEventListener('change',commit);
q('hex').addEventListener('change',()=>{if(!E.normalizeHex(q('hex').value)){status('Enter a valid HEX color.',true);q('hex').value=active().color;return;}applyColor(q('hex').value,{manual:true});});
q('hex').addEventListener('keydown',ev=>{if(ev.key==='Enter'){ev.preventDefault();q('hex').blur();}});
q('copy-color').addEventListener('click',()=>copy(active().color));q('copy-palette').addEventListener('click',()=>copy(paletteText()));
q('brush').addEventListener('click',()=>{const color=active().color;const input=document.getElementById('cb-color-hex');if(!input){status('Color Brush is not available. Copy the HEX instead.',true);return;}input.value=color;input.dispatchEvent(new Event('change',{bubbles:true}));status('Sent '+color+' to Color Brush.');document.getElementById('bb-tool-color_brush')?.click();});
q('saturation').addEventListener('input',()=>{const r=active();if(!canEdit(r))return;const h=E.toHsl(r.color).h??state.hue;state.saturation=Number(q('saturation').value);r.color=colorFor(r,h,state.saturation/100);if(r.id===state.baseId)regenerateOthers();render();});q('saturation').addEventListener('change',commit);
q('lightness').addEventListener('input',()=>{state.slice=Number(q('lightness').value);const r=active();if(!r.locked&&!(state.matching&&r.valueLocked&&r.reference)){const h=E.toHsl(r.color).h??state.hue;r.color=E.hex(E.hsl(h,state.saturation/100,state.slice/100));if(r.id===state.baseId)regenerateOthers();}render();});q('lightness').addEventListener('change',commit);
q('tolerance').addEventListener('input',()=>{state.tolerance=Number(q('tolerance').value);render();});q('tolerance').addEventListener('change',commit);
q('match').addEventListener('change',()=>{state.matching=q('match').checked;if(state.matching){state.roles=state.roles.map(r=>{if(r.locked||!r.valueLocked||!r.reference)return r;const h=E.toHsl(r.color);return {...r,color:E.candidate(h.h??state.hue,h.s,target(r))};});}render();commit();});
q('value-lock').addEventListener('change',()=>{const r=active();r.valueLocked=q('value-lock').checked;if(r.valueLocked&&state.matching&&r.reference&&!r.locked){const h=E.toHsl(r.color);r.color=E.candidate(h.h??state.hue,h.s,target(r));syncExplorerFromRole();if(r.id===state.baseId)regenerateOthers();}render();commit();});
q('clear-tone').addEventListener('click',()=>{active().reference=null;markers.delete(active().id);render();drawReference();commit();});
q('screen-pick').addEventListener('click',async()=>{if(!window.EyeDropper){status('Screen eyedropper is unavailable in this browser. Use an uploaded reference.',true);return;}try{const scope=project,id=state.activeId,result=await new window.EyeDropper().open();if(scope===project&&id===state.activeId)sampleHex(result.sRGBHex);else status('Sampling discarded because the project or role changed.');}catch(e){if(e.name!=='AbortError')status('Screen sampling failed.',true);}});
q('add-role').addEventListener('click',()=>{if(state.roles.length>=24){status('Maximum 24 roles.',true);return;}q('add-form').hidden=false;q('role-name').focus();});
q('role-create').addEventListener('click',addRole);q('role-name').addEventListener('keydown',ev=>{if(ev.key==='Enter'){ev.preventDefault();addRole();}});q('role-cancel').addEventListener('click',()=>{q('add-form').hidden=true;});
all('[data-export]').forEach(b=>b.addEventListener('click',()=>{exportFile(b.dataset.export);b.closest('details').open=false;}));
q('import').addEventListener('click',()=>q('import-file').click());q('import-file').addEventListener('change',async()=>{const f=q('import-file').files[0];q('import-file').value='';if(!f)return;if(f.size>1024*1024){status('Palette JSON exceeds 1 MB.',true);return;}try{const scope=project,data=validate(JSON.parse(await f.text()));if(scope!==project){status('Import cancelled because the project changed.',true);return;}if(!window.confirm('Replace the current palette with the imported palette?'))return;state=data;markers.clear();render();drawReference();commit();status('Palette imported.');}catch(e){status(e.message||'Invalid palette file.',true);}});
let wheelDrag=false;wheel.addEventListener('pointerdown',ev=>{if(ev.button!==0||!canEdit())return;wheelDrag=true;wheel.setPointerCapture(ev.pointerId);wheelPick(ev);});wheel.addEventListener('pointermove',ev=>{if(wheelDrag)wheelPick(ev);});for(const event of ['pointerup','pointercancel','lostpointercapture'])wheel.addEventListener(event,()=>{if(wheelDrag){wheelDrag=false;commit();}});
q('load').addEventListener('click',()=>q('image-input').click());q('drop').addEventListener('click',()=>q('image-input').click());q('image-input').addEventListener('change',()=>{const f=q('image-input').files[0];q('image-input').value='';if(f)loadImage(f);});q('clear-image').addEventListener('click',()=>clearImage());
stage.addEventListener('dragover',ev=>{ev.preventDefault();stage.classList.add('is-dragging');});stage.addEventListener('dragleave',()=>stage.classList.remove('is-dragging'));stage.addEventListener('drop',ev=>{ev.preventDefault();stage.classList.remove('is-dragging');loadImage(ev.dataTransfer.files[0]);});
document.addEventListener('paste',ev=>{if(!tabActive())return;const f=[...ev.clipboardData?.items||[]].find(i=>i.kind==='file'&&i.type.startsWith('image/'))?.getAsFile();if(f){ev.preventDefault();loadImage(f);}});
all('[data-ref-tool]').forEach(b=>b.addEventListener('click',()=>setRefTool(b.dataset.refTool)));
q('zoom-in').addEventListener('click',()=>zoomAt(1.25));q('zoom-out').addEventListener('click',()=>zoomAt(.8));q('fit').addEventListener('click',fit);
cv.addEventListener('wheel',ev=>{if(!image)return;ev.preventDefault();const p=canvasPoint(ev);zoomAt(ev.deltaY<0?1.15:1/1.15,p.x,p.y);},{passive:false});
cv.addEventListener('pointerdown',ev=>{
 if(!image||ev.button!==0)return;const p=canvasPoint(ev),o=originalPoint(ev);
 if(refTool==='pan'){gesture={type:'pan',p,x:panX,y:panY};cv.classList.add('is-panning');}
 else if(o){gesture={type:refTool,start:o};hoverRegion=regionFor(o,state.sampleSize);}
 else return;cv.setPointerCapture(ev.pointerId);drawReference();
});
cv.addEventListener('pointermove',ev=>{
 if(!image)return;
 if(gesture?.type==='pan'){const p=canvasPoint(ev);panX=gesture.x+p.x-gesture.p.x;panY=gesture.y+p.y-gesture.p.y;}
 else if(gesture?.type==='region')hoverRegion=customRegion(gesture.start,originalPoint(ev,true));
 else if(refTool==='sample'){const p=originalPoint(ev);hoverRegion=p?regionFor(p,state.sampleSize):null;}
 drawReference();
});
cv.addEventListener('pointerup',ev=>{if(!gesture)return;const g=gesture;gesture=null;cv.classList.remove('is-panning');if(g.type==='region'){takeSample(customRegion(g.start,originalPoint(ev,true)));}else if(g.type==='sample'){const p=originalPoint(ev);if(p)takeSample(regionFor(p,state.sampleSize));}hoverRegion=null;drawReference();});
for(const event of ['pointercancel','lostpointercapture'])cv.addEventListener(event,()=>{gesture=null;hoverRegion=null;cv.classList.remove('is-panning');drawReference();});
cv.addEventListener('pointerleave',()=>{if(!gesture){hoverRegion=null;drawReference();}});
q('sample-size').addEventListener('change',()=>{state.sampleSize=Number(q('sample-size').value);commit();});
q('ignore-white').addEventListener('change',()=>{extractDominants();if(svgText)buildSvg();});q('build-svg').addEventListener('click',buildSvg);q('download-svg').addEventListener('click',()=>{if(svgText)download(new Blob([svgText],{type:'image/svg+xml'}),(imageName||'reference')+'_pixel_palette.svg');});
q('svg-preview').addEventListener('click',ev=>{const hex=ev.target.dataset?.hex;if(E.normalizeHex(hex))sampleHex(hex);});
document.addEventListener('keydown',ev=>{if(!tabActive()||ev.target.closest?.('input,textarea,select,[contenteditable]'))return;if((ev.ctrlKey||ev.metaKey)&&ev.key.toLowerCase()==='z'){ev.preventDefault();ev.shiftKey?changeHistory(redo,undo):changeHistory(undo,redo);}else if((ev.ctrlKey||ev.metaKey)&&ev.key.toLowerCase()==='y'){ev.preventDefault();changeHistory(redo,undo);}});
document.addEventListener('bb:path-context',ev=>{if(ev.detail?.role==='project')setProject(ev.detail.value);});
document.addEventListener('shown.bs.tab',ev=>{if(ev.target?.id==='bb-tool-palette_helper'){resizeReference();scheduleWheel();}});
if(window.ResizeObserver)new ResizeObserver(resizeReference).observe(stage);
function start(){project=window.bbPathContext?.readRole('project')||'';loadDraft();imageButtons();initHarmonyIcons();resizeReference();}
if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start);else start();
})();
