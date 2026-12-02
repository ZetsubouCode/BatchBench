/* Browser-local color math; no dependencies. */
(function(root){
'use strict';
const engine=(function makePaletteEngine(){
  'use strict';
  const clamp=(v,a=0,b=1)=>Math.max(a,Math.min(b,v));
  const wrap=h=>((h%360)+360)%360;
  const schemes={triadic:[0,120,240],analogous:[0,-30,30],complementary:[0,180],split:[0,150,210]};
  function normalizeHex(value){let v=String(value??'').trim().replace(/^#/,'');if(/^[0-9a-f]{3}$/i.test(v))v=[...v].map(x=>x+x).join('');return /^[0-9a-f]{6}$/i.test(v)?'#'+v.toUpperCase():null;}
  function rgb(hex){const v=normalizeHex(hex);if(!v)throw Error('Invalid HEX color');return [1,3,5].map(i=>parseInt(v.slice(i,i+2),16)/255);}
  function hex(r){return '#'+r.map(v=>Math.round(clamp(v)*255).toString(16).padStart(2,'0')).join('').toUpperCase();}
  const linear=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4;
  const gamma=x=>x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055;
  function toLab(r){
    const [a,b,c]=r.map(linear);
    const l=Math.cbrt(.4122214708*a+.5363325363*b+.0514459929*c),m=Math.cbrt(.2119034982*a+.6806995451*b+.1073969566*c),s=Math.cbrt(.0883024619*a+.2817188376*b+.6299787005*c);
    return [.2104542553*l+.793617785*m-.0040720468*s,1.9779984951*l-2.428592205*m+.4505937099*s,.0259040371*l+.7827717662*m-.808675766*s];
  }
  function toLch(value){const [l,a,b]=toLab(typeof value==='string'?rgb(value):value);const c=Math.hypot(a,b);return {l:clamp(l),c,h:c<1e-6?null:wrap(Math.atan2(b,a)*180/Math.PI)};}
  function fromLch(l,c,h){
    const t=h*Math.PI/180,a=c*Math.cos(t),b=c*Math.sin(t);
    const x=(l+.3963377774*a+.2158037573*b)**3,y=(l-.1055613458*a-.0638541728*b)**3,z=(l-.0894841775*a-1.291485548*b)**3;
    return [4.0767416621*x-3.3077115913*y+.2309699292*z,-1.2684380046*x+2.6097574011*y-.3413193965*z,-.0041960863*x-.7034186147*y+1.707614701*z].map(gamma);
  }
  const inGamut=r=>r.every(v=>v>=-1e-7&&v<=1+1e-7);
  function mapped(l,c,h){l=clamp(l);c=clamp(c,0,.5);h=wrap(h??0);if(l===0||l===1)return {hex:l===0?'#000000':'#FFFFFF',c:0};let lo=0,hi=c;if(inGamut(fromLch(l,c,h)))lo=c;else for(let i=0;i<22;i++){const mid=(lo+hi)/2;if(inGamut(fromLch(l,mid,h)))lo=mid;else hi=mid;}return {hex:hex(fromLch(l,lo,h)),c:lo};}
  function hsl(h,s,l){h=wrap(h);s=clamp(s);l=clamp(l);const a=s*Math.min(l,1-l);return [0,8,4].map(n=>{const k=(n+h/30)%12;return l-a*Math.max(-1,Math.min(k-3,9-k,1));});}
  function toHsl(value){const [r,g,b]=typeof value==='string'?rgb(value):value;const max=Math.max(r,g,b),min=Math.min(r,g,b),d=max-min,l=(max+min)/2;let h=null;if(d>1e-8)h=wrap(60*(max===r?(g-b)/d:max===g?(b-r)/d+2:(r-g)/d+4));return {h,s:d===0?0:d/(1-Math.abs(2*l-1)),l};}
  const light=value=>toLch(value).l;
  const gray=value=>hex([gamma(light(value)**3),gamma(light(value)**3),gamma(light(value)**3)]);
  const matches=(value,target,tol)=>target==null||Math.abs(light(value)-target)<=tol+1e-8;
  // The familiar hue/saturation wheel uses an HSL slice, but all matching and
  // tonal variants use perceptual lightness. Binary search preserves wheel hue.
  function candidate(h,s,target){target=clamp(target);let lo=0,hi=1;for(let i=0;i<24;i++){const m=(lo+hi)/2;if(light(hsl(h,s,m))<target)lo=m;else hi=m;}return hex(hsl(h,s,(lo+hi)/2));}
  function shades(value){const {l,c,h}=toLch(value);return [mapped(l-.14,c,h).hex,normalizeHex(value),mapped(l+.13,c*.85,h).hex,mapped(l,c*.45,h).hex];}
  function sample(data){let sum=[0,0,0],weight=0;for(let i=0;i<data.length;i+=4){const a=data[i+3]/255;if(a<.095)continue;for(let j=0;j<3;j++)sum[j]+=data[i+j]*a;weight+=a;}return weight?hex(sum.map(v=>v/weight/255)):null;}
  function regenerate(roles,scheme,baseId,hue,saturation,tol,matching,preserveBase=false){
    const offsets=schemes[scheme]||schemes.triadic;
    const anchor=roles.find(r=>r.id===baseId);
    const anchorHue=anchor?.locked?toHsl(anchor.color).h??hue:hue;
    let slot=0;
    return roles.map(r=>{
      const index=r.id===baseId?0:(++slot-1)%Math.max(1,offsets.length-1)+1;
      if(r.locked||(preserveBase&&r.id===baseId))return {...r};
      const h=wrap(anchorHue+(offsets[index]??0));
      const target=matching&&r.valueLocked&&r.reference?light(r.reference):null;
      const tone=target??light(r.color);
      const sat=saturation;
      return {...r,color:candidate(h,sat,tone)};
    });
  }
  return {clamp,wrap,schemes,normalizeHex,rgb,hex,toLab,toLch,fromLch,mapped,inGamut,hsl,toHsl,light,gray,matches,candidate,shades,sample,regenerate};
})();
if(typeof module==='object'&&module.exports)module.exports=engine;else root.BBPaletteEngine=engine;
})(typeof globalThis!=='undefined'?globalThis:this);
