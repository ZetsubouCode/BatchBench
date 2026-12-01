/* Task 004 regressions: disposable data, mocked models, no external requests. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const os=require('node:os');
const path=require('node:path');
const {execFileSync}=require('node:child_process');

(async()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'batchbench-polish-'));
  const artifacts=path.resolve('_work/tag-editor-polishing');fs.mkdirSync(artifacts,{recursive:true});
  execFileSync(process.env.PYTHON||path.resolve('.venv/Scripts/python.exe'),['-c',`
from pathlib import Path
from PIL import Image
import sys
p=Path(sys.argv[1]);(p/'database').mkdir();(p/'dataset/_temp').mkdir(parents=True)
(p/'prompt.txt').write_text('trigger\\n\\nfixture:\\nlong hair, blue eyes\\n')
for name in ['a','b','nested/c','long_filename_'*10]:
 f=p/'dataset'/name;f.parent.mkdir(parents=True,exist_ok=True)
 Image.new('RGB',(300,450),(44,65,84)).save(f.with_suffix('.png'))
 f.with_suffix('.txt').write_text('trigger, long hair, blue eyes')
`,root]);
  const extension=path.join(root,'_zoom-extension');fs.mkdirSync(extension);
  fs.writeFileSync(path.join(extension,'manifest.json'),JSON.stringify({manifest_version:3,name:'Local zoom check',version:'1.0',permissions:['tabs'],background:{service_worker:'worker.js'}}));
  fs.writeFileSync(path.join(extension,'worker.js'),'chrome.runtime.onInstalled.addListener(() => {});');
  const browser=await chromium.launchPersistentContext(path.join(root,'_profile'),{headless:true,channel:'chromium',...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{}),viewport:{width:1440,height:900},args:[`--disable-extensions-except=${extension}`,`--load-extension=${extension}`]});
  const errors=[],geometry=[];
  try {
    const page=await browser.newPage();page.setDefaultTimeout(12000);page.setDefaultNavigationTimeout(30000);page.on('pageerror',e=>errors.push(e.message));page.on('dialog',d=>d.accept());
    const base=process.env.BATCHBENCH_URL||'http://127.0.0.1:5091';
    let installed=false,modelUnavailable=false,job={status:'running',phase:'loading_model',total:4,processed:0},starts=0,downloads=0,scans=0,failScan=false,failZip=false;
    let holdInspection=null,failStart=false;
    const localRoute=async route=>{
      const url=new URL(route.request().url());
      if(!['127.0.0.1','localhost'].includes(url.hostname))return route.abort();
      if(url.pathname==='/api/tagger-models')return modelUnavailable?route.fulfill({status:500,json:{ok:false,error:'Fixture model catalog unavailable'}}):route.fulfill({json:{ok:true,models:[{key:'caformer_s36_dbv4',display_name:'CAFormer S36 dbv4',recommended:true,ready:true},{key:'wd',display_name:'A very long WD model name for dropdown testing',ready:installed}]}});
      if(url.pathname==='/api/tagger-models/download'){downloads++;return route.fulfill({json:{ok:true,job:{job_id:'model'}}});}
      if(url.pathname==='/api/tagger-models/download/model'){installed=true;return route.fulfill({json:{ok:true,job:{status:'completed',completed_files:3,total_files:3}}});}
      if(url.pathname==='/api/tagging-quiz/suggestions/inspect'){
        starts++;if(holdInspection)await holdInspection;
        return route.fulfill({status:failStart?500:200,json:failStart?{ok:false,error:'Fixture start failure'}:{ok:true,job:{job_id:'inspection'}}});
      }
      if(url.pathname==='/api/tagging-quiz/suggestions/status')return route.fulfill({json:{ok:true,job:{...job,profile:'fixture'}}});
      if(url.pathname==='/api/tagging-quiz/suggestions/cancel'){job={...job,status:'cancelled',phase:'cancelled'};return route.fulfill({json:{ok:true}});}
      if(url.pathname.startsWith('/api/tagging-quiz/suggestions/'))return route.fulfill({json:{ok:true,entry:null}});
      if(url.pathname.startsWith('/api/danbooru/'))return route.fulfill({json:{ok:true,summaries:{},suggestions:[]}});
      if(url.pathname==='/api/tags/scan'){scans++;if(failScan)return route.fulfill({status:500,json:{ok:false,error:'Caption folder locked'}});}
      if(url.pathname==='/api/tags/dataset-zip' && failZip)return route.fulfill({status:500,json:{ok:false,error:'ZIP destination locked'}});
      return route.continue();
    };
    await page.route('**/*',localRoute);
    const waitText=(id,value)=>page.waitForFunction(({id,value})=>document.getElementById(id)?.textContent.includes(value),{id,value});
    const chooseProject=async value=>{
      if(await page.locator('#folder_tags').evaluate(el=>!!el.closest('[inert]')))await page.locator('#left-drawer-project-toggle').click();
      await page.locator('#folder_tags').fill(value);assert.equal(await page.locator('#folder_tags').inputValue(),value);
      await page.locator('#folder_tags').dispatchEvent('change');
    };
    await page.goto(base+'/?tab=tags',{waitUntil:'domcontentloaded'});await page.locator('#te-project-state').waitFor();
    assert.equal(await page.locator('#te-session-progress').isVisible(),false);
    assert.equal(await page.locator('#btn-run').isEnabled(),false);
    await page.locator('#folder_tags').fill(root);await page.locator('#folder_tags').dispatchEvent('change');
    await waitText('te-project-state','Editor Ready');await waitText('te-batch-count','0 staged captions');
    await page.waitForFunction(()=>document.querySelectorAll('#gallery-grid .gallery-card').length===4);
    assert.match(await page.locator('#te-project-path').innerText(),/Working: dataset\/ · 4 images · 0 staged/);
    assert.match(await page.locator('#tagviz-cloud').innerText(),/No staged images/);
    assert.equal(await page.locator('.te-maintenance details').count(),0);
    assert.equal(await page.locator('.gallery-selection-toolbar #te-workspace-toggle').count(),0);
    assert.equal(await page.locator('.te-browser-find #gallery-sort').count(),1);
    assert.equal(await page.locator('.te-browser-display #gallery-grid-cols').count(),1);
    assert.equal(await page.locator('#gallery-clear-filters').isEnabled(),false);
    await page.locator('.mode-btn[data-mode="dedup"]').click();assert.equal(await page.locator('#btn-run').isEnabled(),false);
    // Model readiness, duplicate submission protection, truthful phase/count progress and cancellation.
    await page.locator('.te-assist summary').click();await waitText('te-model-state','Installed');
    assert.equal(await page.locator('#tagging-context-sensitivity').inputValue(),'normal');
    assert.equal(await page.locator('#tagging-context-download').isVisible(),false);
    await page.locator('#tagging-context-model').selectOption('wd');await waitText('te-model-state','Not installed');
    assert.equal(await page.locator('#tagging-context-inspect').isEnabled(),false);
    await page.locator('#tagging-context-download').click();await waitText('te-model-state','Installed');assert.equal(downloads,1);
    await page.locator('#tagging-context-model').selectOption('caformer_s36_dbv4');
    let release;holdInspection=new Promise(resolve=>release=resolve);
    await page.locator('#tagging-context-inspect').click();await waitText('te-assist-state','Processing');
    await page.locator('#tagging-context-inspect').dispatchEvent('click');assert.equal(await page.locator('#tagging-context-inspect').isEnabled(),false);
    await page.waitForFunction(()=>document.querySelector('#tagging-context-inspect').getAttribute('aria-busy')==='true');
    release();holdInspection=null;await waitText('te-model-state','Loading');assert.equal(starts,1);
    assert.equal(await page.locator('#te-inspect-progress').isVisible(),false,'model loading has no invented percentage');
    job={status:'running',phase:'inspecting',processed:2,total:4};await waitText('tagging-context-status','Inspecting 2 / 4');
    assert.equal(await page.locator('#te-inspect-progress').getAttribute('value'),'2');
    await page.locator('#tagging-context-cancel').click();await waitText('te-assist-state','Cancelled');
    assert.equal(await page.locator('#tagging-context-inspect').isEnabled(),true);
    job={status:'failed',phase:'failed',processed:2,total:4,error:'Fixture inference error'};
    await page.locator('#tagging-context-inspect').click();await waitText('te-assist-state','Failed');await waitText('tagging-context-status','Fixture inference error');
    assert.equal(await page.locator('#te-inspect-progress').isVisible(),true);assert.equal(await page.locator('#te-inspect-progress').getAttribute('value'),'2');
    failStart=true;await page.locator('#tagging-context-inspect').click();await waitText('tagging-context-status','Fixture start failure');failStart=false;
    job={status:'completed',phase:'completed',processed:4,total:4,eligible:0};await page.locator('#tagging-context-inspect').click();await waitText('te-assist-state','Suggestions ready');await waitText('tagging-context-status','No suggestions found');
    assert.equal(await page.locator('#te-inspect-progress').getAttribute('value'),'4');
    // Selection survives local filters, and those filters never rescan the filesystem.
    const beforeScans=scans;
    await page.locator('.gallery-card[data-rel="a.png"] input').check();
    const thumb=page.locator('.gallery-card[data-rel="a.png"] img');await thumb.evaluate(el=>el.dataset.identity='retained');
    await page.locator('.gallery-card[data-rel="a.png"] input').uncheck();assert.equal(await thumb.getAttribute('data-identity'),'retained');
    await page.locator('.gallery-card[data-rel="a.png"] input').check();
    await page.locator('#gallery-filename-search').fill('b.png');await page.locator('#gallery-select-toggle').click();
    assert.match(await page.locator('#gallery-selection-count').innerText(),/2 selected · 1 outside view/);
    assert.equal(await page.locator('#gallery-send-selected-mobile').innerText(),'Stage 2 images');
    assert.equal(scans,beforeScans);
    // Simulate one locked pair while moving the other pair in this disposable project.
    await page.route('**/api/tags/move-files',async route=>{
      for(const ext of ['.png','.txt'])fs.renameSync(path.join(root,`dataset/a${ext}`),path.join(root,`dataset/_temp/a${ext}`));
      return route.fulfill({json:{ok:false,moved:[{src:'a.png',rel:'_temp/a.png',moved:true}],errors:[{src:'b.png',error:'Fixture file locked'}]}});
    },{times:1});
    await page.locator('#gallery-send-selected-mobile').click();await waitText('te-file-result','failed: 1');
    await page.waitForFunction(()=>document.querySelector('#tag-editor-layout').getAttribute('aria-busy')!=='true');
    assert.equal(await page.locator('#te-staged-count').innerText(),'1');
    assert.match(await page.locator('#gallery-selection-count').innerText(),/1 selected/);
    assert.match(await page.locator('#te-file-result').innerText(),/Fixture file locked/);
    await page.locator('#gallery-send-selected-mobile').click();await waitText('workdir-temp-count','2 staged');
    await page.waitForFunction(()=>document.querySelector('#tag-editor-layout').getAttribute('aria-busy')!=='true');
    assert.equal(await page.locator('#te-workspace-toggle').getAttribute('aria-expanded'),'false');
    await page.locator('#te-workspace-toggle').click();
    assert.equal(await page.locator('#tag-editor-sidebar').isVisible(),true);
    assert.equal(await page.locator('#te-staged-count').innerText(),'2');
    assert.equal(await page.locator('#btn-run').isEnabled(),true,'Clean Duplicates becomes ready immediately after staging');
    assert.match(await page.locator('#te-export-warning').innerText(),/2 staged images excluded/);
    const transfer=await page.evaluateHandle(()=>{const data=new DataTransfer();data.setData('text/plain','file:_temp/a.png');return data;});
    await page.locator('.gallery-section').dispatchEvent('dragover',{dataTransfer:transfer});assert.equal(await page.locator('.gallery-section').evaluate(el=>el.classList.contains('te-drop-invalid')),true);
    await page.locator('.gallery-section').dispatchEvent('dragleave',{relatedTarget:null});
    await page.locator('#gallery-clear-filters').click();
    // Card selection changes only selection, retaining thumbnail nodes and focus.
    await page.locator('.te-temp-card input').first().check();
    const stagedThumb=page.locator('.te-temp-card img').first();await stagedThumb.evaluate(el=>el.dataset.identity='retained');
    await page.locator('.te-temp-card input').first().uncheck();assert.equal(await stagedThumb.getAttribute('data-identity'),'retained');
    // Accurate paired-caption targets when staged images have empty/missing sidecars.
    fs.writeFileSync(path.join(root,'dataset/_temp/a.txt'),'');fs.unlinkSync(path.join(root,'dataset/_temp/b.txt'));
    await page.locator('#tagviz-scan').click();await waitText('te-batch-count','1 staged captions');
    assert.match(await page.locator('#tagviz-cloud').innerText(),/No caption tags found/);
    await page.locator('.mode-btn[data-mode="dedup"]').click();assert.equal(await page.locator('#btn-run').isEnabled(),true);
    assert.equal(await page.locator('#btn-run').innerText(),'Apply to 1 captions');
    await page.locator('.mode-btn[data-mode="replace"]').click();await page.locator('#tags').fill('old->');assert.equal(await page.locator('#btn-run').isEnabled(),false);
    await page.locator('#tags').fill('old->new');assert.equal(await page.locator('#btn-run').isEnabled(),true);
    failScan=true;await page.locator('#tagviz-scan').click();await waitText('tagviz-cloud','Scan failed');assert.equal(await page.locator('#btn-run').isEnabled(),false);
    failScan=false;await page.locator('#tagviz-scan').click();await waitText('te-batch-count','1 staged captions');
    fs.unlinkSync(path.join(root,'dataset/_temp/a.txt'));await page.locator('#tagviz-scan').click();await waitText('te-batch-count','0 staged captions');
    assert.equal(await page.locator('#btn-run').isEnabled(),false);
    await page.locator('.mode-btn[data-mode="insert"]').click();await page.locator('#tags').fill('new caption tag');assert.equal(await page.locator('#btn-run').innerText(),'Create 2 captions');
    await page.locator('#te-preview-batch').click();await waitText('tags-status','Preview only');assert.ok(!fs.existsSync(path.join(root,'dataset/_temp/a.txt')));
    assert.ok(!fs.existsSync(path.join(root,'dataset/_temp/b.txt')));
    // Restore populated content for visual, keyboard and resize checks.
    fs.writeFileSync(path.join(root,'dataset/_temp/a.txt'),Array.from({length:120},(_,i)=>`tag ${i}`).join(', '));
    await page.locator('#tagviz-scan').click();await waitText('te-batch-count','1 staged captions');
    assert.equal(await page.locator('#tagviz-cloud .tag-chip').count(),40);await page.locator('.te-tags-more').click();assert.equal(await page.locator('#tagviz-cloud .tag-chip').count(),80);
    await page.route('**/?tab=tags',route=>route.request().method()==='POST'?route.fulfill({status:400,json:{ok:false,error:'Fixture caption locked',result:{counts:{scanned:2,changed:0,unchanged:0,skipped:1,errors:1},artifacts:{}},log:'[ERROR] a.txt: Fixture caption locked'}}):route.continue(),{times:1});
    await page.locator('#btn-run').click();await waitText('tags-status','failed 1');assert.match(await page.locator('#tags-log-pre').textContent(),/Fixture caption locked/);
    await page.locator('#tagviz-filter').fill('no such tag');assert.match(await page.locator('#tagviz-cloud').innerText(),/No tags match your filters/);await page.locator('#tagviz-filter').fill('');
    await page.locator('.te-view-settings > summary').click();
    await page.locator('#gallery-recursive').uncheck();await waitText('gallery-status','Loaded 1');
    assert.match(await page.locator('#te-export-summary').innerText(),/2 matching images included/,'export includes nested files even when browser does not');
    await page.locator('#gallery-recursive').check();await waitText('gallery-status','Loaded 2');
    await page.locator('.te-view-settings > summary').click();
    await page.locator('#te-resize').focus();await page.keyboard.press('Home');await page.keyboard.press('ArrowRight');assert.equal(await page.locator('#te-resize').getAttribute('aria-valuenow'),'65');await page.keyboard.press('Home');
    await page.locator('.te-maintenance summary').click();await page.locator('#workdir-new-name').fill('reviewed');await page.locator('#workdir-create').click();await waitText('workdir-status','Folder created: dataset/reviewed');
    assert.equal(await page.locator('.workdir-row.is-selected .workdir-name').innerText(),'reviewed');
    await page.locator('#bb-rail-toggle').click();
    for(const width of [1920,1440,1366,1024,768,390,375]){
      await page.setViewportSize({width,height:900});await page.evaluate(()=>scrollTo(0,0));
      await page.screenshot({path:path.join(artifacts,`polished-${width}.png`),fullPage:true,animations:'disabled'});
      const sizes=await page.evaluate(()=>({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,clipped:[...document.querySelectorAll('.te-assist select,.te-browser-find > *,.te-browser-display > *')].filter(el=>el.checkVisibility() && el.getBoundingClientRect().right>innerWidth+1).map(el=>el.id)}));
      assert.ok(sizes.scrollWidth<=width+1,JSON.stringify(sizes));assert.deepEqual(sizes.clipped,[]);geometry.push(sizes);
    }
    await page.setViewportSize({width:1366,height:900});
    const worker=browser.serviceWorkers()[0] || await browser.waitForEvent('serviceworker');
    for(const zoom of [1.25,1.5]){
      assert.equal(await worker.evaluate(async({base,zoom})=>{const tab=(await chrome.tabs.query({})).find(tab=>tab.url.startsWith(base));await chrome.tabs.setZoom(tab.id,zoom);return chrome.tabs.getZoom(tab.id);},{base,zoom}),zoom);
      await page.waitForFunction(zoom=>Math.abs(innerWidth-1366/zoom)<2,zoom);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth),false);
      await page.screenshot({path:path.join(artifacts,`native-zoom-${zoom*100}.png`),fullPage:true,animations:'disabled'});
    }
    await worker.evaluate(async base=>{const tab=(await chrome.tabs.query({})).find(tab=>tab.url.startsWith(base));await chrome.tabs.setZoom(tab.id,1);},base);
    await page.emulateMedia({reducedMotion:'reduce'});
    assert.equal(await page.locator('#tag-editor-sidebar').evaluate(el=>getComputedStyle(el).animationName),'none');
    await page.locator('#te-staging-collapse').click();
    await page.locator('#te-workspace-toggle').focus();await page.keyboard.press('Tab');await page.keyboard.press('Shift+Tab');
    assert.equal(await page.locator('#te-workspace-toggle').evaluate(el=>el===document.activeElement),true);
    assert.notEqual(await page.locator('#te-workspace-toggle').evaluate(el=>getComputedStyle(el).outlineStyle),'none');
    await page.locator('#te-workspace-toggle').click();
    await page.locator('#te-staging-collapse').click();assert.equal(await page.locator('#te-workspace-toggle').getAttribute('aria-expanded'),'false');
    await page.locator('#te-batch-operations > summary').click();await page.waitForFunction(()=>localStorage.getItem('bb.tags.batch.open')==='false');
    await page.reload({waitUntil:'domcontentloaded'});await page.locator('#te-workspace-toggle').waitFor();assert.equal(await page.locator('#te-workspace-toggle').getAttribute('aria-expanded'),'false');assert.equal(await page.locator('#te-batch-operations').getAttribute('open'),null);
    failZip=true;await page.locator('#btn-dataset-zip').click();await waitText('te-export-status','ZIP destination locked');
    failZip=false;await page.locator('#btn-dataset-zip').click();await waitText('te-export-status','ZIP ready');
    assert.equal(await page.locator('#dataset-zip-download').isVisible(),true,await page.locator('#dataset-zip-download').evaluate(el=>({html:el.outerHTML,parent:el.parentElement.outerHTML,section:el.closest('section,details')?.outerHTML.slice(0,250)})));
    // A project switch queues a new scan rather than accepting the previous project's response.
    const other=path.join(root,'_other');for(const rel of ['database','dataset/_temp'])fs.mkdirSync(path.join(other,rel),{recursive:true});fs.writeFileSync(path.join(other,'prompt.txt'),'trigger');
    let releaseScan,scanStarted;const started=new Promise(resolve=>scanStarted=resolve);const held=new Promise(resolve=>releaseScan=resolve);
    await page.locator('#te-batch-operations > summary').click();await page.locator('#tagviz-scan').waitFor({state:'visible'});
    await page.route('**/api/tags/scan',async route=>{scanStarted();await held;return route.continue();},{times:1});
    await page.locator('#tagviz-scan').click();await started;
    await chooseProject(other);
    await page.waitForFunction(other=>document.querySelector('#folder_tags').value===other && document.querySelector('#te-project-state').textContent==='Editor Ready',other);
    releaseScan();await waitText('te-batch-count','0 staged captions');
    assert.match(await page.locator('#tagviz-cloud').innerText(),/No staged images/);
    assert.equal(await page.locator('#te-staged-count').innerText(),'0');
    await chooseProject(path.join(root,'does-not-exist'));await waitText('te-project-state','Setup needed');
    await chooseProject(root);await waitText('te-project-state','Editor Ready');await waitText('te-batch-count','1 staged captions');
    modelUnavailable=true;const offlinePage=await browser.newPage();offlinePage.setDefaultTimeout(12000);offlinePage.setDefaultNavigationTimeout(30000);offlinePage.on('pageerror',e=>errors.push(e.message));await offlinePage.route('**/*',localRoute);
    await offlinePage.goto(base+'/?tab=tags',{waitUntil:'domcontentloaded'});
    await offlinePage.waitForFunction(()=>document.querySelector('#te-assist-state')?.textContent==='Model unavailable' && document.querySelector('#te-project-state')?.textContent==='Editor Ready');
    assert.equal(await offlinePage.locator('#tagging-quiz-start').isEnabled(),true);
    await offlinePage.locator('#tagging-quiz-start').click();
    try {await offlinePage.locator('#tagging-quiz-setup-modal.show').waitFor();}
    catch(error){console.error({errors,status:await offlinePage.locator('#tagging-quiz-status').textContent()});throw error;}
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(artifacts,'geometry.json'),JSON.stringify(geometry,null,2));
    console.log('PASS: model readiness/download, inspection phases/cancel/fail/retry, duplicate guards, local filters/hidden selections, staging, caption target counts, read-only preview, empty/failed/filtered scans, 40-tag batches, export counts/fail/retry, maintenance, persistence, keyboard, reduced motion, seven widths and native 125%/150% zoom.');
  } finally {await browser.close();fs.rmSync(root,{recursive:true,force:true});}
})().catch(error=>{console.error(error);process.exitCode=1;});
