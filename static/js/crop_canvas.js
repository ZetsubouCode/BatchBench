/* Native canvas crop geometry. Coordinates are in rotated source pixels. */
(() => {
'use strict';
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
function constrain(box,w,h,ratio=0){
 let [x,y,X,Y]=box.map(Math.round);x=clamp(x,0,w-1);y=clamp(y,0,h-1);X=clamp(X,x+1,w);Y=clamp(Y,y+1,h);
 if(ratio>0&&Number.isFinite(ratio)){let bw=X-x,bh=Y-y;if(bw/bh>ratio)bw=Math.max(1,Math.round(bh*ratio));else bh=Math.max(1,Math.round(bw/ratio));const cx=(x+X)/2,cy=(y+Y)/2;x=clamp(Math.round(cx-bw/2),0,w-bw);y=clamp(Math.round(cy-bh/2),0,h-bh);X=x+bw;Y=y+bh;}
 return [x,y,X,Y];
}
function rotateBox(b,w,h,clockwise){const [x,y,X,Y]=b;return clockwise?[h-Y,x,h-y,X]:[y,w-X,Y,w-x];}
function create(canvas,changed){
 const ctx=canvas.getContext('2d');let enabled=false,img=null,originalW=1,originalH=1,draft=null,index=0,ratio=0,guide='thirds',compare=false,zoom=1,panX=0,panY=0,panTool=false,drag=null,transform=null;
 const size=()=>draft?.rotation%180?[originalH,originalW]:[originalW,originalH];
 const active=()=>draft?.regions[index];
 function render(){
  const rect=canvas.getBoundingClientRect();if(!rect.width||!rect.height)return;
  const dpr=Math.min(window.devicePixelRatio||1,2),cw=rect.width,ch=rect.height;
  if(canvas.width!==Math.round(cw*dpr)||canvas.height!==Math.round(ch*dpr)){canvas.width=Math.round(cw*dpr);canvas.height=Math.round(ch*dpr);}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,cw,ch);if(!img||!draft)return;
  const [w,h]=size(),b=active();if(!b)return;
  const area=compare?b:[0,0,w,h],aw=area[2]-area[0],ah=area[3]-area[1];
  const scale=Math.min((cw-20)/aw,(ch-20)/ah)*zoom;
  const ox=(cw-aw*scale)/2-area[0]*scale+panX,oy=(ch-ah*scale)/2-area[1]*scale+panY;
  transform={scale,ox,oy};
  ctx.save();if(compare){ctx.beginPath();ctx.rect(ox+b[0]*scale,oy+b[1]*scale,aw*scale,ah*scale);ctx.clip();}
  ctx.translate(ox+w*scale/2,oy+h*scale/2);ctx.rotate(draft.rotation*Math.PI/180);ctx.drawImage(img,-originalW*scale/2,-originalH*scale/2,originalW*scale,originalH*scale);ctx.restore();
  if(compare)return;
  const [x,y,X,Y]=b.map((n,i)=>n*scale+(i%2?oy:ox));
  ctx.fillStyle='rgba(0,0,0,.65)';ctx.beginPath();ctx.rect(ox,oy,w*scale,h*scale);ctx.rect(x,y,X-x,Y-y);ctx.fill('evenodd');
  ctx.strokeStyle='#b5d5ff';ctx.lineWidth=1.5;ctx.strokeRect(x,y,X-x,Y-y);
  ctx.lineWidth=.8;ctx.strokeStyle='rgba(255,255,255,.75)';
  const lines=guide==='thirds'?[1/3,2/3]:guide==='grid'?[.2,.4,.6,.8]:guide==='center'?[.5]:[];
  for(const n of lines){ctx.beginPath();ctx.moveTo(x+n*(X-x),y);ctx.lineTo(x+n*(X-x),Y);ctx.moveTo(x,y+n*(Y-y));ctx.lineTo(X,y+n*(Y-y));ctx.stroke();}
  for(const [hx,hy] of handles(b)){ctx.fillStyle='#fff';ctx.fillRect(ox+hx*scale-3,oy+hy*scale-3,6,6);}
  draft.regions.forEach((other,i)=>{if(i!==index){ctx.strokeStyle='#70c6a0';ctx.setLineDash([4,4]);ctx.strokeRect(ox+other[0]*scale,oy+other[1]*scale,(other[2]-other[0])*scale,(other[3]-other[1])*scale);ctx.setLineDash([]);}});
 }
 function handles(b){const [x,y,X,Y]=b,mx=(x+X)/2,my=(y+Y)/2;return [[x,y],[mx,y],[X,y],[x,my],[X,my],[x,Y],[mx,Y],[X,Y]];}
 function point(e){const r=canvas.getBoundingClientRect();return [(e.clientX-r.left-transform.ox)/transform.scale,(e.clientY-r.top-transform.oy)/transform.scale];}
 function setBox(b,notify=true){if(!draft||!enabled)return;draft.regions[index]=constrain(b,...size(),ratio);render();if(notify)changed();}
 canvas.addEventListener('pointerdown',e=>{
  if(!enabled||!img||!draft||!transform||compare||e.button!==0&&e.button!==1)return;
  e.preventDefault();canvas.focus();canvas.setPointerCapture(e.pointerId);
  if(panTool||e.button===1){drag={type:'pan',x:e.clientX,y:e.clientY,px:panX,py:panY};return;}
  const p=point(e),b=active().slice(),t=12/transform.scale;const hi=handles(b).findIndex(([x,y])=>Math.abs(x-p[0])<=t&&Math.abs(y-p[1])<=t);
  const [w,h]=size(),full=b[0]===0&&b[1]===0&&b[2]===w&&b[3]===h;
  drag={type:hi>=0?'resize':!full&&p[0]>=b[0]&&p[0]<=b[2]&&p[1]>=b[1]&&p[1]<=b[3]&&!e.shiftKey?'move':'new',hi,p,b};
 });
 canvas.addEventListener('pointermove',e=>{
  if(!enabled||!drag||!draft)return;
  if(drag.type==='pan'){panX=drag.px+e.clientX-drag.x;panY=drag.py+e.clientY-drag.y;render();return;}
  const [w,h]=size(),p=point(e),[x,y,X,Y]=drag.b,dx=Math.round(p[0]-drag.p[0]),dy=Math.round(p[1]-drag.p[1]);
  if(drag.type==='move'){const nx=clamp(x+dx,0,w-(X-x)),ny=clamp(y+dy,0,h-(Y-y));setBox([nx,ny,nx+X-x,ny+Y-y],false);}
  else if(drag.type==='new')setBox([Math.min(p[0],drag.p[0]),Math.min(p[1],drag.p[1]),Math.max(p[0],drag.p[0]),Math.max(p[1],drag.p[1])],false);
  else {const k=drag.hi;setBox([[0,3,5].includes(k)?Math.min(X-1,x+dx):x,[0,1,2].includes(k)?Math.min(Y-1,y+dy):y,[2,4,7].includes(k)?Math.max(x+1,X+dx):X,[5,6,7].includes(k)?Math.max(y+1,Y+dy):Y],false);}
 });
 function end(){if(!drag)return;const type=drag.type;drag=null;if(type!=='pan')changed();}
 canvas.addEventListener('pointerup',end);canvas.addEventListener('pointercancel',end);canvas.addEventListener('lostpointercapture',end);
 canvas.addEventListener('wheel',e=>{if(!img)return;e.preventDefault();zoom=clamp(zoom*(e.deltaY<0?1.12:1/1.12),.25,8);render();},{passive:false});
 new ResizeObserver(render).observe(canvas);
 return {
  load(image,w,h,value,i=0){img=image;originalW=w;originalH=h;draft=value;index=i;compare=false;zoom=1;panX=panY=0;render();},
  clear(){img=null;draft=null;drag=null;render();},enable(v){enabled=v;if(!v)drag=null;},render,size,
  select(i){index=i;render();},setDraft(value,i=0){draft=value;index=i;render();},
  setRatio(v,apply=true){ratio=v;if(apply&&active())setBox(active());},
  setGuide(v){guide=v;render();},setPan(v){panTool=v;canvas.style.cursor=v?'grab':'crosshair';},
  fit(){zoom=1;panX=panY=0;render();},zoom(f){zoom=clamp(zoom*f,.25,8);render();},
  compare(){compare=!compare;zoom=1;panX=panY=0;render();return compare;},
  box:setBox,rotate(clockwise){if(!draft)return;const [w,h]=size();draft.regions=draft.regions.map(b=>rotateBox(b,w,h,clockwise));draft.rotation=(draft.rotation+(clockwise?90:270))%360;ratio=0;render();changed();},
  nudge(dx,dy){const b=active();if(!b)return;const [w,h]=size(),x=clamp(b[0]+dx,0,w-b[2]+b[0]),y=clamp(b[1]+dy,0,h-b[3]+b[1]);setBox([x,y,x+b[2]-b[0],y+b[3]-b[1]]);}
 };
}
window.BBCropCanvas={create,constrain,rotateBox};
})();
