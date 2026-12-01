/* Local-only Guided Tagging checks; all writes use disposable projects. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const os=require('node:os');
const path=require('node:path');
const {execFileSync}=require('node:child_process');

(async()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'batchbench-guided-'));
  const finalName='b_'+ 'long_filename_'.repeat(8);
  const artifacts=path.resolve('_work/guided-tagging'); fs.mkdirSync(artifacts,{recursive:true});
  execFileSync(process.env.PYTHON||path.resolve('.venv/Scripts/python.exe'),['-c',`
from pathlib import Path
from PIL import Image
import sys
p=Path(sys.argv[1]);(p/'database').mkdir();(p/'dataset/_temp').mkdir(parents=True)
(p/'prompt.txt').write_text('trigger\\n\\nfixture a:\\nlong hair, blue eyes\\n')
(p/'database/untouched.bin').write_bytes(b'original')
for name in ['a',sys.argv[2]]:
 Image.new('RGB',(400,600),(44,65,84)).save(p/'dataset'/f'{name}.png')
 (p/'dataset'/f'{name}.txt').write_text('trigger')
`,root,finalName]);
  const browser=await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
  const errors=[],geometry=[];
  try{
    const page=await browser.newPage({viewport:{width:1440,height:900}});page.setDefaultTimeout(12000);
    page.on('pageerror',e=>errors.push(e.message));page.on('dialog',d=>d.accept());
    const base=process.env.BATCHBENCH_URL||'http://127.0.0.1:5091';
    let glossary={categories:{Appearance:Array.from({length:510},(_,i)=>`fixture tag ${String(i).padStart(3,'0')}`),Other:['fixture tag 509','long '.repeat(45)+'tag']},tag_meta:{},updated_at:1};
    let failDraft=false,failCaption=false,captionRequests=0,draftRequests=0,holdDraft=null;
    await page.route('**/*',async route=>{
      const url=new URL(route.request().url());
      if(!['127.0.0.1','localhost'].includes(url.hostname))return route.abort();
      if(url.pathname==='/api/tags/glossary')return route.fulfill({json:{ok:true,glossary}});
      if(url.pathname.startsWith('/api/danbooru/'))return route.fulfill({json:{ok:true,summaries:{},suggestions:[]}});
      if(url.pathname.startsWith('/api/tagging-quiz/suggestions/'))return route.fulfill({json:{ok:true,entry:null}});
      if(url.pathname==='/api/tagging-quiz/session/save'){
        draftRequests++;
        const blocker=holdDraft;if(blocker){blocker.started();await blocker.release;}
        if(failDraft)return route.fulfill({status:500,json:{ok:false,error:'Fixture draft failure'}});
      }
      if(url.pathname==='/api/tagging-quiz/image/save'){
        captionRequests++;
        if(failCaption)return route.fulfill({status:500,json:{ok:false,error:'Fixture caption failure'}});
      }
      return route.continue();
    });
    const post=async(url,data)=>{const result=await(await page.request.post(base+url,{data})).json();assert.ok(result.ok,JSON.stringify(result));return result;};
    const ids=['fixture_a','fixture_b','fixture_c'];
    const start=await post('/api/tagging-quiz/session/start',{project_root:root,image_exts:['.png'],mapping_rows:ids.map(id=>({left_sections:[id],right_segment:id})),recommendations:Object.fromEntries(ids.map(id=>[id,['recommended one','recommended two',...Array.from({length:40},(_,i)=>`candidate ${i}`)]])),session_defaults:{}});
    const settings=(await(await page.request.get(base+'/api/tagging-quiz/settings')).json()).settings;
    assert.equal(start.session.quiz_segments.length,ids.length+settings.segments.length);
    // Existing resolved base steps let this fixture concentrate on the three custom steps.
    for(const entry of Object.values(start.session.images))for(const segment of settings.segments){
      entry.segments[segment.id]={selected:[segment.tags[0]],manual:[],removed_defaults:[],skipped:false};
    }
    await post('/api/tagging-quiz/session/save',{project_root:root,session:start.session});
    await page.goto(base+'/?tab=tags',{waitUntil:'domcontentloaded'});
    await page.locator('#te-project-state').waitFor();
    await page.locator('#folder_tags').fill(root);await page.locator('#folder_tags').dispatchEvent('change');
    await page.waitForFunction(()=>document.querySelector('#tagging-quiz-start').textContent==='Resume Tagging');
    await page.locator('#tagging-quiz-start').click();await page.locator('#tagging-quiz-modal.show').waitFor();
    const smallCatalog=await page.evaluate(()=>{
      const rows=Array.from({length:112},(_,i)=>({tag:`sample ${i}`,category:'sample'}));
      rows.push({tag:'SAMPLE_111',category:'sample'});
      const browser=window.BatchBenchTagWorkspace;
      return {initial:browser.glossaryResults(rows,'','__all__',12),tail:browser.glossaryResults(rows,'sample_111','sample',24)};
    });
    assert.equal(smallCatalog.initial.total,112);assert.equal(smallCatalog.initial.rows.length,12);assert.equal(smallCatalog.tail.rows.length,1);
    const chips=page.locator('#tagging-quiz-glossary-list button');
    const search=page.locator('#tagging-quiz-glossary-search');
    const more=page.locator('#tagging-quiz-glossary-more');
    const save=page.locator('#tagging-quiz-save-image');
    assert.equal(await chips.count(),12);assert.equal(await save.isEnabled(),false);
    assert.equal(await page.locator('#tagging-quiz-recommended .quiz-chip:visible').count(),24);
    await page.locator('#tagging-quiz-recommended .quiz-list-toggle').click();assert.equal(await page.locator('#tagging-quiz-recommended .quiz-chip:visible').count(),42);
    await page.locator('#tagging-quiz-recommended .quiz-list-toggle').click();assert.equal(await page.locator('#tagging-quiz-recommended .quiz-chip:visible').count(),24);
    assert.equal(await page.locator('#tagging-quiz-next-segment').isEnabled(),false);
    await more.click();assert.equal(await chips.count(),24);
    await more.click();assert.equal(await chips.count(),48);
    await search.fill('FIXTURE_tag_509');assert.equal(await chips.count(),1);
    await chips.first().click();assert.equal(await chips.first().getAttribute('aria-pressed'),'true');
    assert.match(await page.locator('#tagging-quiz-selected-count').innerText(),/1 tag/);
    assert.match(await page.locator('#tagging-quiz-complete-caption').innerText(),/fixture tag 509/);
    assert.equal(await page.locator('#tagging-quiz-next-segment').isEnabled(),true);
    const recommendations=page.locator('#tagging-quiz-recommended .quiz-chip');
    await page.locator('#tagging-quiz-search').fill('recommended two');assert.equal(await recommendations.count(),1);
    await recommendations.first().click();assert.equal(await recommendations.first().getAttribute('aria-pressed'),'true');
    await recommendations.first().click();assert.equal(await recommendations.first().getAttribute('aria-pressed'),'false');
    await page.locator('#tagging-quiz-search').fill('recommended ');
    assert.equal(captionRequests,0);assert.equal(fs.readFileSync(path.join(root,'dataset/a.txt'),'utf8'),'trigger');
    await chips.first().click();assert.equal(await page.locator('#tagging-quiz-next-segment').isEnabled(),false);
    await page.locator('#tagging-quiz-glossary-filter').selectOption('Other');assert.equal(await chips.count(),0); // Catalog deduplication retains the first category.
    await search.fill('long');assert.equal(await chips.count(),1);
    await search.fill('fixture tag 001');assert.equal(await chips.count(),0);
    await page.locator('#tagging-quiz-glossary-clear').click();assert.equal(await chips.count(),12);
    await search.fill('no match');assert.equal(await chips.count(),0);assert.match(await page.locator('#tagging-quiz-glossary-count').innerText(),/0 of 0/);
    await page.locator('#tagging-quiz-glossary-clear').click();await more.click();await more.click();
    await page.locator('.quiz-tag-pane').evaluate(el=>{el.scrollTop=el.scrollHeight;});
    const before=await page.locator('.quiz-tag-pane').evaluate(el=>el.scrollTop);
    await chips.last().click();
    const after=await page.locator('.quiz-tag-pane').evaluate(el=>el.scrollTop);
    assert.ok(Math.abs(after-before)<80,`selection scroll jump ${before} -> ${after}`);
    assert.equal(await more.isVisible(),true);
    // Live manual drafts, comma paste, Enter confirmation, clear scope and duplicate detection.
    const manual=page.locator('#tagging-quiz-manual');
    await manual.fill('manual one, manual_two');
    assert.match(await page.locator('#tagging-quiz-selected-count').innerText(),/3 tags/);
    assert.match(await page.locator('#tagging-quiz-complete-caption').innerText(),/manual two/);
    await manual.press('Enter');assert.equal(await manual.inputValue(),'');
    await manual.fill('temporary draft');await page.locator('#tagging-quiz-manual-clear').click();
    assert.match(await page.locator('#tagging-quiz-complete-caption').innerText(),/manual one/);
    assert.ok(!(await page.locator('#tagging-quiz-complete-caption').innerText()).includes('temporary draft'));
    await page.locator('#tagging-quiz-next-segment').click();
    await search.fill('fixture tag 047');await chips.first().click();
    assert.match(await page.locator('#tagging-quiz-glossary-feedback').innerText(),/another step/);
    // Bulk confirmation, actual affected counts, undo and draft failure feedback.
    const bulk=page.locator('#tagging-quiz-manual-apply-all');
    await manual.fill('bulk value');await bulk.click();
    assert.equal(await page.locator('#tagging-quiz-manual-confirm-count').innerText(),'2');
    assert.equal(captionRequests,0);await page.locator('#tagging-quiz-manual-confirm-apply').click();
    await page.waitForFunction(()=>document.querySelector('#tagging-quiz-manual-status').textContent.includes('2 session drafts'));
    await manual.fill('bulk value');await bulk.click();
    assert.equal(await page.locator('#tagging-quiz-manual-confirm-count').innerText(),'0');await page.locator('#tagging-quiz-manual-confirm-cancel').click();
    await page.locator('#tagging-quiz-manual-undo').click();
    await page.waitForFunction(()=>document.querySelector('#tagging-quiz-manual-status').textContent.includes('Undid apply-all'));
    failDraft=true;
    await manual.fill('failed bulk');await bulk.click();await page.locator('#tagging-quiz-manual-confirm-apply').click();
    await page.waitForFunction(()=>document.querySelector('#tagging-quiz-manual-status').textContent.includes('Could not save'));
    assert.match(await page.locator('#tagging-caption-status').innerText(),/Draft save failed/);
    failDraft=false;await page.locator('#tagging-quiz-manual-undo').click();
    await page.waitForFunction(()=>document.querySelector('#tagging-quiz-manual-status').textContent.includes('Undid apply-all'));
    await manual.fill('later step');await manual.press('Enter');await page.locator('#tagging-quiz-next-segment').click();
    await manual.fill('final step');await manual.press('Enter');assert.equal(await save.isEnabled(),true);
    const percent=await page.locator('.quiz-progress-percent').innerText();
    await page.locator('#tagging-desktop-segments button').first().click();assert.equal(await page.locator('.quiz-progress-percent').innerText(),percent);
    // Removing an earlier decision gates progression without erasing later data.
    for(const tag of ['fixture tag 047','manual one','manual two'])await page.getByRole('button',{name:`Remove ${tag} from`,exact:false}).first().click();
    assert.equal(await save.isEnabled(),false);assert.equal(await page.locator('#tagging-quiz-next-segment').isEnabled(),false);
    assert.match(await page.locator('#tagging-quiz-complete-caption').innerText(),/later step/);
    await manual.fill('restored first');await manual.press('Enter');assert.equal(await save.isEnabled(),true);
    // Screenshots and geometry at every requested width; image stays fixed during tag scrolling.
    await page.locator('#tagging-quiz-glossary-clear').click();
    for(const [width,height] of [[1920,1080],[1440,900],[1024,768],[768,900],[375,812],[1440,640],[960,600]]){
      await page.setViewportSize({width,height});
      await page.locator('.quiz-tag-pane').evaluate(el=>{el.scrollTop=0;});
      await page.screenshot({path:path.join(artifacts,`guided-${width}x${height}.png`)});
      const bounds=await page.evaluate(()=>{
        const modal=document.querySelector('#tagging-quiz-modal');const image=modal.querySelector('.quiz-image-stage');
        const pane=modal.querySelector('.quiz-tag-pane');const rect=image.getBoundingClientRect();
        const result={width:innerWidth,height:innerHeight,overflow:document.documentElement.scrollWidth>innerWidth,modalOverflow:modal.scrollWidth>innerWidth,imageHeight:rect.height,imageTop:rect.top};
        pane.scrollTop=pane.scrollHeight;result.imageTopAfter=image.getBoundingClientRect().top;
        result.paneOverflow=pane.scrollWidth>pane.clientWidth;return result;
      });
      geometry.push(bounds);assert.equal(bounds.overflow,false);assert.equal(bounds.modalOverflow,false);assert.equal(bounds.paneOverflow,false);
      assert.ok(bounds.imageHeight>100);if(width>=768)assert.equal(bounds.imageTop,bounds.imageTopAfter);
      const activeSave=page.locator(width<768?'#tagging-mobile-save-image':'#tagging-quiz-save-image');assert.equal(await activeSave.isEnabled(),true);
      if(width===375){
        await activeSave.scrollIntoViewIfNeeded();
        await page.screenshot({path:path.join(artifacts,'guided-375-footer.png')});
      }
    }
    await page.setViewportSize({width:1440,height:900});
    // Effective CSS viewport sizes at 125% / 150% browser zoom on a 1440x900 display.
    for(const zoom of [1.25,1.5]){
      await page.setViewportSize({width:Math.round(1440/zoom),height:Math.round(900/zoom)});
      await page.screenshot({path:path.join(artifacts,`guided-zoom-equivalent-${zoom}.png`)});
      const rect=await save.boundingBox();assert.ok(rect.y+rect.height<=Math.round(900/zoom),`footer below viewport at zoom ${zoom}`);
    }
    await page.setViewportSize({width:1440,height:900});
    await page.locator('#tagging-desktop-fullscreen').click();await page.waitForFunction(()=>!!document.fullscreenElement);
    await page.keyboard.press('Escape');await page.waitForFunction(()=>!document.fullscreenElement);
    assert.equal(await page.evaluate(()=>document.activeElement.id),'tagging-desktop-fullscreen');
    assert.equal(await page.locator('.quiz-desktop-more summary').isVisible(),false);
    await page.setViewportSize({width:1000,height:720});
    await page.locator('.quiz-desktop-more summary').click();await page.keyboard.press('Escape');
    assert.equal(await page.locator('.quiz-desktop-more').getAttribute('open'),null);
    await page.setViewportSize({width:1440,height:900});
    await page.locator('#tagging-quiz-glossary-open').click();await page.locator('#danbooruOffcanvas.show').waitFor();
    await page.locator('#danbooruOffcanvas .btn-close').click();await page.locator('#danbooruOffcanvas.show').waitFor({state:'hidden'});
    assert.equal(await page.evaluate(()=>document.activeElement.id),'tagging-quiz-glossary-open');
    failCaption=true;const image=await page.locator('#tagging-quiz-image-name').innerText();await save.click();
    await page.waitForFunction(()=>document.querySelector('#tagging-caption-status').textContent.includes('Caption save failed'));
    assert.equal(await page.locator('#tagging-quiz-image-name').innerText(),image);assert.equal(await save.isEnabled(),true);
    assert.equal(await page.locator('#te-session-progress').getAttribute('value'),'0','draft persistence and failed caption writes do not count');
    failCaption=false;await save.click();
    await page.waitForFunction(first=>document.querySelector('#tagging-quiz-image-name').textContent!==first,image);
    assert.match(await page.locator('#tagging-quiz-notification').innerText(),/Caption saved: (dataset\/)?a.txt/);
    assert.doesNotMatch(await page.locator('#tagging-caption-status').innerText(),/a\.txt/);
    assert.equal(await page.locator('#te-session-progress').getAttribute('value'),'1');
    assert.equal(await save.innerText(),'Save & Finish');
    assert.ok((await page.locator('#tagging-quiz-image-name').getAttribute('data-quiz-tip')).includes(finalName));
    assert.equal(await page.locator('#tagging-quiz-image-name').evaluate(el=>getComputedStyle(el).textOverflow),'ellipsis');
    assert.match(fs.readFileSync(path.join(root,'dataset/a.txt'),'utf8'),/restored first/);
    assert.equal(fs.readFileSync(path.join(root,'database/untouched.bin'),'utf8'),'original');
    assert.equal(await save.isEnabled(),false);
    // Empty glossary resync remains usable; no caption write from glossary or autosave.
    glossary={categories:{},tag_meta:{},updated_at:2};await page.locator('#tagging-quiz-glossary-resync').click();
    await page.waitForFunction(()=>document.querySelector('#tagging-quiz-manual-status').textContent.includes('synced'));
    // Resync intentionally merges the catalog; pure empty-state coverage uses a fresh page below.
    await page.locator('#tagging-quiz-modal .quiz-close-btn').click();await page.locator('#tagging-quiz-modal.show').waitFor({state:'hidden'});
    await page.evaluate(()=>localStorage.removeItem('batchbench_glossary_v1'));await page.reload({waitUntil:'domcontentloaded'});
    await page.locator('#tagging-quiz-start').click();await page.locator('#tagging-quiz-modal.show').waitFor();
    assert.equal(await chips.count(),0);assert.match(await page.locator('#tagging-quiz-glossary-count').innerText(),/0 of 0/);
    let releaseDraft,startedDraft;
    const draftStarted=new Promise(resolve=>{startedDraft=resolve;});
    holdDraft={started:startedDraft,release:new Promise(resolve=>{releaseDraft=resolve;})};
    await manual.fill('pending close draft');await draftStarted;
    await page.locator('#tagging-quiz-modal .quiz-close-btn').click();assert.equal(await page.locator('#tagging-quiz-modal').isVisible(),true);
    holdDraft=null;releaseDraft();await page.locator('#tagging-quiz-modal.show').waitFor({state:'hidden'});
    await page.locator('#tagging-quiz-start').click();await page.locator('#tagging-quiz-modal.show').waitFor();
    assert.equal(await manual.inputValue(),'pending close draft');
    await manual.fill(Array.from({length:40},(_,i)=>`many tag ${i}`).join(', '));
    assert.match(await page.locator('#tagging-quiz-selected-count').innerText(),/40 tags/);
    assert.equal(await page.locator('#tagging-quiz-selected .quiz-chip:visible').count(),12);
    await page.locator('#tagging-quiz-selected .quiz-list-toggle').click();
    assert.equal(await page.locator('#tagging-quiz-selected .quiz-chip:visible').count(),40);
    await page.locator('#tagging-quiz-selected .quiz-list-toggle').click();
    assert.equal(await page.locator('#tagging-quiz-selected .quiz-chip:visible').count(),12);
    await page.locator('#tagging-quiz-caption-toggle').click();assert.equal(await page.locator('#tagging-quiz-caption-toggle').getAttribute('aria-expanded'),'true');
    assert.match(await page.locator('#tagging-quiz-complete-caption').innerText(),/many tag 39/);
    await page.locator('#tagging-quiz-caption-toggle').click();
    const index=await page.evaluate(()=>window.BatchBenchDatasetTagEditor.getState().segmentIndex);
    await manual.press('Control+ArrowRight');await manual.press('Shift+D');
    assert.equal(await page.evaluate(()=>window.BatchBenchDatasetTagEditor.getState().segmentIndex),index);
    await page.locator('#tagging-quiz-manual-clear').click();
    // Draft failure prevents closing; a successful retry then permits closing.
    failDraft=true;await manual.fill('keep this draft');
    await page.waitForFunction(()=>document.querySelector('#tagging-caption-status').textContent.includes('Draft save failed'));
    await page.locator('#tagging-quiz-modal .quiz-close-btn').click();
    await page.waitForFunction(()=>document.querySelector('#tagging-caption-status').textContent.includes('Draft save failed'));
    assert.equal(await page.locator('#tagging-quiz-modal').isVisible(),true);
    failDraft=false;await page.locator('#tagging-quiz-retry-draft').click();
    await page.waitForFunction(()=>document.querySelector('#tagging-caption-status').textContent.includes('Draft saved'));
    await page.locator('#tagging-quiz-modal .quiz-close-btn').click();await page.locator('#tagging-quiz-modal.show').waitFor({state:'hidden'});
    await page.locator('#tagging-quiz-start').click();await page.locator('#tagging-quiz-modal.show').waitFor();
    await page.locator('#tagging-quiz-next-segment').click();await manual.fill('second image detail');await manual.press('Enter');
    await page.locator('#tagging-quiz-next-segment').click();await manual.fill('last image detail');await manual.press('Enter');
    assert.equal(await save.innerText(),'Save & Finish');await save.click();
    await page.locator('#tagging-quiz-overview-modal.show').waitFor();
    assert.equal(await page.evaluate(()=>window.BatchBenchDatasetTagEditor.getState().status),'completed');
    assert.equal(await page.locator('#te-session-progress').getAttribute('value'),'2');
    assert.match(fs.readFileSync(path.join(root,`dataset/${finalName}.txt`),'utf8'),/last image detail/);
    await page.locator('#tagging-quiz-overview-modal .btn-close').click();await page.locator('#tagging-quiz-overview-modal.show').waitFor({state:'hidden'});
    await page.locator('#tagging-quiz-prev-image').click();
    assert.equal(await page.evaluate(()=>window.BatchBenchDatasetTagEditor.getState().freeMode),true);
    await page.getByRole('button',{name:'Remove restored first from',exact:false}).first().click();
    assert.equal(await save.isEnabled(),true); // Free tagging can save an unresolved formerly guided step.
    assert.equal(errors.length,0,errors.join('\n'));assert.ok(draftRequests>0);
    fs.writeFileSync(path.join(artifacts,'geometry.json'),JSON.stringify(geometry,null,2));
    console.log('Passed: 500+ glossary, incremental rendering, search/category/dedup, direct selection, draft-only writes, manual input, bulk/undo/failures, gating/revisit, responsive layouts, zoom, fullscreen/focus, caption failure/success, resume, empty glossary.');
  } finally {await browser.close();fs.rmSync(root,{recursive:true,force:true});}
})().catch(error=>{console.error(error);process.exitCode=1;});
