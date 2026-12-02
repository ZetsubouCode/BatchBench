const E=require('../static/js/palette_engine.js');
const run=function paletteTests(E){
 const assert=(ok,msg)=>{if(!ok)throw Error(msg);};
 let n=0;
 const check=(ok,msg)=>{assert(ok,msg);n++;};
 check(E.normalizeHex('abc')==='#AABBCC','HEX');
 check(E.normalizeHex('oops')===null,'invalid HEX');
 check(E.light('#FFFF00')>E.light('#0000FF')+.4,'perceptual difference');
 check(E.gray('#000000')==='#000000'&&E.gray('#FFFFFF')==='#FFFFFF','gray endpoints');
 check(E.gray('#D9D9D9')==='#D9D9D9','gray roundtrip');
 for(const h of [0,30,60,120,180,240,300,359])for(const l of [0,.1,.3,.5,.885,.99,1]){
  const c=E.candidate(h,.9,l);check(Math.abs(E.light(c)-l)<.006,`target ${h}/${l}`);
  check(E.inGamut(E.rgb(E.mapped(l,.4,h).hex)),'gamut');
 }
 check(E.matches('#D9D9D9',E.light('#D9D9D9'),.05)&&!E.matches('#332211',E.light('#D9D9D9'),.05),'mask');
 check(E.sample([0,0,0,255,255,255,255,255])==='#808080','area tone');
 check(E.sample([255,0,0,0])===null,'transparent');
 const roles=[{id:1,locked:true,color:'#AABBCC',reference:'#000000',valueLocked:true},{id:2,locked:false,color:'#777777',reference:'#D9D9D9',valueLocked:true}];
 for(const mode of Object.keys(E.schemes)){const r=E.regenerate(roles,mode,1,120,.8,.05,true);check(r[0].color===roles[0].color,'locked');check(E.matches(r[1].color,E.light(roles[1].reference),.01),'independent role');}
 return n;
};
console.log('Palette engine assertions:',run(E));

const roles=[{id:1,locked:false,color:'#FF0000',reference:null,valueLocked:true},{id:2,locked:true,color:'#00FF00',reference:null,valueLocked:true},{id:3,locked:false,color:'#123456',reference:'#DDDDDD',valueLocked:false}];
const r=E.regenerate(roles,'triadic',1,0,.8,.05,true,true);
if(r[0].color!==roles[0].color||r[1].color!==roles[1].color||Math.abs(E.light(r[2].color)-E.light(roles[2].color))>.006||Math.abs(E.toHsl(r[2].color).h-240)>2)throw Error('Base/locked harmony slots or unlocked value not preserved');
console.log('Additional regeneration checks passed');
