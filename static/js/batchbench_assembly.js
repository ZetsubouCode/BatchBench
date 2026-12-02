(() => {
  const fmt=n=>new Intl.NumberFormat().format(n);
  function setup(form){
    const rename=form.dataset.assembly==='rename',kind=form.dataset.assembly;
    const el=s=>form.querySelector(s), field=n=>form.elements.namedItem(n);
    const source=field(rename?'rn_root':'merge_folder'), output=field(rename?'rn_out':'merge_out_dir');
    const token=field('assembly_token'), preview=el('[data-preview]'), execute=el('[data-execute]');
    const defaults=Array.from(form.querySelectorAll('details input[name],details select[name]')).map(f=>[f,f.type==='checkbox'?f.checked:f.value]);
    let plan=null,busy=false,generation=0,resultPath='',timer=0,refreshLayout=false,selectedGroup='';
    const move=()=>rename&&field('rn_mode_ui').value==='move';
    const risk=()=>move()||(!rename&&field('merge_overwrite').checked);
    const text=(s,v)=>{el(s).textContent=v};
    const show=(s,yes)=>{el(s).hidden=!yes};
    function sync(){
      if(rename)field('rn_move_instead').value=move()?'1':'0';
      const root=source.value.trim();
      text('[data-derived]',output.value.trim()?'Custom destination':root?'Automatic output: '+root.replace(/[\\/]+$/,'')+(root.includes('\\')?'\\':'/')+(rename?'_renamed':'combined'):'Output is created automatically if left empty.');
      show('[data-risk]',risk());
      text('[data-safety]',move()?(field('rn_include_txt').checked?'Original locations will change.':'Move images only; existing captions stay behind.'):risk()?'Existing matching outputs may be replaced.':'Original files remain untouched.');
      el('[data-safety]').classList.toggle('text-warning',risk());
      const changed=defaults.filter(([f,v])=>(f.type==='checkbox'?f.checked:f.value)!==v).length;
      text('[data-custom]',changed?changed+' customized':'');
      if(rename){
        const num=(v,min,max)=>Math.max(min,Math.min(max,parseInt(v,10)||min));
        const n=num(field('rn_start').value,1,1e15),pad=num(field('rn_pad').value,1,20),pp=num(field('rn_suffix_pad').value,0,20),sep=field('rn_sep').value||'_';
        const main=x=>String(x).padStart(pad,'0'),part=x=>String(x).padStart(pp,'0');
        text('[data-prefix]',main(n+1));text('[data-separator]',sep);text('[data-part]',part(1));
        text('[data-example]',main(n)+'.png · '+main(n+1)+sep+part(1)+'.png · '+main(n+1)+sep+part(2)+'.png');
      }else{
        const color=field('merge_bg').value;
        if(/^#[0-9a-f]{6}$/i.test(color))el('[data-color]').value=color;
      }
      const valid=!!root&&form.checkValidity();
      preview.disabled=!valid||busy;execute.disabled=!valid||busy||!plan||!plan.count;
      form.setAttribute('aria-busy',String(busy));
      el('[data-status]').classList.toggle('assembly-busy',busy);
      preview.textContent=busy?'Working…':rename?'Preview renaming':'Preview groups';
      execute.textContent=rename?(move()?'Move & rename':'Copy & rename')+(plan?' '+fmt(plan.count)+' images':''):plan?'Stitch '+fmt(plan.count)+' groups':'Stitch groups';
      preview.classList.toggle('btn-primary',!plan);preview.classList.toggle('btn-outline-secondary',!!plan);
      execute.classList.toggle('btn-primary',!!plan);execute.classList.toggle('btn-outline-secondary',!plan);
    }
    function invalidate(event){
      const wasReady=!!plan||refreshLayout;selectedGroup=plan?.selected||selectedGroup;
      generation++;plan=null;token.value='';show('[data-plan]',false);show('[data-empty]',true);
      clearTimeout(timer);
      if(event?.target===el('[data-color]'))field('merge_bg').value=event.target.value;
      sync();text('[data-status]',source.value.trim()?'Preview current settings before processing.':'Choose a source folder.');
      refreshLayout=!rename&&wasReady&&(['merge_orientation','merge_resize','merge_reverse','merge_gap','merge_bg'].includes(event?.target?.name)||event?.target===el('[data-color]'));
      if(refreshLayout&&!busy)timer=setTimeout(()=>{refreshLayout=false;scan(0,selectedGroup)},250);
    }
    function metrics(target,values){
      target.replaceChildren();
      for(const [name,value] of values){
        const div=document.createElement('div'),caption=document.createElement('span'),strong=document.createElement('strong');
        caption.className='small text-muted';caption.textContent=name;strong.textContent=fmt(value);div.append(caption,strong);target.append(div);
      }
    }
    function render(data){
      plan=data;selectedGroup=data.selected||'';token.value=data.token;show('[data-empty]',false);show('[data-plan]',true);
      metrics(el('[data-metrics]'),rename?[['Images scanned',data.scanned],['Subfolders',data.groups],['Output images',data.count],['Name conflicts',data.conflicts],['Captions included',data.captions]]:[['Detected parts',data.parts],['Detected groups',data.detected],['Output images',data.count],['Existing replacements',data.conflicts]]);
      text('[data-destination]','Output: '+data.output_path);
      text('[data-warnings]',(rename?[data.missing?data.missing+' missing captions (images included)':'',data.ambiguous?data.ambiguous+' ambiguous pairs skipped':'']:[data.unmatched?data.unmatched+' unmatched files':'',data.singles?data.singles+' single-image groups skipped':'',data.existing?data.existing+' existing outputs skipped':'',data.blocked?data.blocked+' blocked groups':'',...(data.issues||[])]).filter(Boolean).join(' · '));
      const tbody=el('[data-rows]');tbody.replaceChildren();
      for(const row of data.rows){
        const tr=document.createElement('tr'),left=document.createElement('td'),right=document.createElement('td');
        if(rename){left.textContent=row.source;right.textContent=row.output+(row.caption?' + .txt':'');}
        else{const b=document.createElement('button');b.type='button';b.className='btn btn-sm btn-link p-0';b.textContent=row.output;b.setAttribute('aria-current',String(row.source===data.selected));b.addEventListener('click',()=>scan(data.page,row.source));left.append(b);right.textContent=row.parts+' parts · '+row.width+' × '+row.height+(row.replace?' · replace':'');}
        tr.append(left,right);tbody.append(tr);
      }
      if(!rename){
        const img=el('[data-image]');img.hidden=!data.image;if(data.image)img.src=data.image;else img.removeAttribute('src');
        show('[data-image-empty]',!data.image);text('[data-dimensions]',data.thumbnail_error?'Preview unavailable: '+data.thumbnail_error:data.dimensions);
      }
      text('[data-page]',(data.page+1)+' / '+data.pages);el('[data-prev]').disabled=data.page===0;el('[data-next]').disabled=data.page+1>=data.pages;
      text('[data-status]',data.count?fmt(data.count)+(rename?' images ready to rename.':' groups ready to stitch.'):'No eligible files. Check the preview warnings.');
    }
    async function scan(page=0,group=''){
      if(busy||!source.value.trim())return;
      const invalid=form.querySelector(':invalid:not(form)');if(invalid){const details=invalid.closest('details');if(details)details.open=true;if(!form.reportValidity())return;}
      clearTimeout(timer);refreshLayout=false;const gen=++generation;busy=true;plan=null;token.value='';sync();
      text('[data-status]',rename?'Scanning filenames…':'Scanning groups…');
      try{
        const payload=Object.fromEntries(new FormData(form));payload.assembly_page=page;payload.assembly_group=group;
        const r=await fetch('/api/assembly/'+kind+'/preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
        const data=await r.json();if(!r.ok||!data.ok)throw Error(data.error||'Preview failed.');
        if(gen===generation)render(data);
      }catch(error){if(gen===generation){show('[data-plan]',false);show('[data-empty]',true);text('[data-status]',error.message);}}
      finally{busy=false;sync();}
    }
    preview.addEventListener('click',()=>scan());
    el('[data-prev]').addEventListener('click',()=>plan&&scan(plan.page-1));
    el('[data-next]').addEventListener('click',()=>plan&&scan(plan.page+1));
    el('[data-reset]').addEventListener('click',()=>{for(const [f,v] of defaults){if(f.type==='checkbox')f.checked=v;else f.value=v;}invalidate();save();});
    form.addEventListener('input',e=>{if(e.target.matches('input,select'))invalidate(e)});
    form.addEventListener('change',e=>{if(e.target.matches('input,select')){invalidate(e);save();}});
    form.addEventListener('submit',async e=>{
      e.preventDefault();if(busy||!plan||!plan.count)return;
      if(risk()&&!window.confirm((move()?'Move originals':'Replace existing outputs')+'?\nDestination: '+plan.output_path+'\nReviewed targets: '+plan.count))return;
      const payload=new FormData(form);busy=true;sync();
      const controls=Array.from(form.querySelectorAll('input,select,button')).filter(f=>!f.disabled);
      controls.forEach(f=>f.disabled=true);
      text('[data-status]',rename?'Transferring files…':'Stitching images…');show('[data-result]',false);
      try{
        const r=await fetch('/',{method:'POST',headers:{'X-Requested-With':'fetch'},body:payload});
        const data=await r.json(),meta=data.result||{};resultPath=meta.output_path||'';
        text('[data-result-title]',(rename?'Renaming':'Stitching')+' '+(meta.state||(data.ok?'completed':'failed')));
        metrics(el('[data-result-counts]'),Object.entries(meta.counts||{}).map(([k,v])=>[k.replaceAll('_',' '),v]));
        text('[data-result-message]',[data.error||meta.error,resultPath,meta.next_action,...(meta.issues||[]).slice(0,5)].filter(Boolean).join(' · '));
        text('[data-log]',data.log||'');show('[data-open]',!!resultPath);
        if(rename)show('[data-handoff]',!!meta.artifacts?.stitch_compatible&&!!resultPath);
        show('[data-result]',true);text('[data-status]',data.ok?'Operation finished.':'Review the operation result.');
      }catch(error){text('[data-status]','Request failed; inspect output before retrying: '+error.message);}
      finally{controls.forEach(f=>f.disabled=false);busy=false;plan=null;token.value='';generation++;show('[data-plan]',false);show('[data-empty]',true);sync();}
    });
    el('[data-open]').addEventListener('click',async()=>{
      try{const r=await fetch('/api/pipeline/open-path',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path:resultPath})});const data=await r.json();if(!r.ok||!data.ok)throw Error(data.error||'Could not open output.');}
      catch(error){text('[data-status]',error.message);}
    });
    if(rename)el('[data-handoff]').addEventListener('click',()=>{
      const target=document.getElementById('merge_folder');if(!target)return;
      document.getElementById('bb-tool-merge')?.click();target.value=resultPath;target.dispatchEvent(new Event('input',{bubbles:true}));target.dispatchEvent(new Event('change',{bubbles:true}));
    });
    const storage='bb-form-'+(rename?'rename':'merge_groups');
    function save(){try{const saved=Object.fromEntries(new FormData(form));for(const f of form.querySelectorAll('input[type=checkbox]'))saved[f.name]=f.checked;if(rename)saved.rn_move_instead=move();delete saved.assembly_token;localStorage.setItem(storage,JSON.stringify(saved));}catch(_){}}
    try{const old=JSON.parse(localStorage.getItem(storage)||'{}');
      for(const f of form.querySelectorAll('input[name],select[name]')){if(f.type==='hidden'||f.type==='radio'||!(f.name in old))continue;if(f.type==='checkbox')f.checked=!!old[f.name];else f.value=old[f.name];}
      // Risky modes are intentionally never restored across page loads.
      if(rename)field('rn_mode_ui').value='copy';else field('merge_overwrite').checked=false;
      if(!rename&&['h','v'].includes(old.merge_orientation))field('merge_orientation').value=old.merge_orientation;
    }catch(_){}
    sync();
  }
  const init=()=>document.querySelectorAll('form[data-assembly]').forEach(setup);
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',init);else init();
})();
