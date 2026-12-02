/* Local browser regression for workspace boot and hidden-tool preview loading.
   Run with an existing Playwright installation and a local BatchBench server. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const os=require('node:os');
const path=require('node:path');

(async()=>{
  const root=fs.mkdtempSync(path.join(os.tmpdir(),'bb-init-regression-'));
  fs.mkdirSync(path.join(root,'database'));
  fs.mkdirSync(path.join(root,'dataset','_temp'),{recursive:true});
  fs.writeFileSync(path.join(root,'prompt.txt'),'fixture trigger\n');
  const browser=await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
  try{
    const page=await browser.newPage({viewport:{width:1440,height:900}});
    const errors=[],requests=[];
    page.on('pageerror',error=>errors.push(error.message));
    await page.route('**/*',route=>{
      const url=new URL(route.request().url());
      if(!['localhost','127.0.0.1'].includes(url.hostname))return route.abort();
      if(url.pathname==='/api/batch-adjust/list-images'){
        const folder=url.searchParams.get('folder');
        requests.push(folder);
        return folder===root
          ? route.fulfill({json:{ok:true,folder,total:0,returned:0,images:[]}})
          : route.fulfill({status:400,json:{ok:false,error:'Folder not found: '+folder}});
      }
      return route.continue();
    });
    const base=process.env.BATCHBENCH_URL||'http://127.0.0.1:5091';
    await page.goto(base+'/?tab=tags',{waitUntil:'domcontentloaded'});
    await page.waitForFunction(()=>window.BatchBenchTagWorkspace?.installed===true);
    assert.equal(await page.locator('.te-pane-count#gallery-count').count(),1);
    assert.equal(await page.locator('#te-batch-scope').count(),1);
    assert.equal(await page.locator('#te-batch-reason').count(),1);
    assert.equal(await page.locator('#te-preview-batch').count(),1);
    // Events from restored paths must not load inactive tools.
    const missing=path.join(root,'missing');
    await page.evaluate(folder=>{
      const input=document.getElementById('src_batch');
      input.value=folder;
      input.dispatchEvent(new Event('change',{bubbles:true}));
      input.dispatchEvent(new Event('change',{bubbles:true}));
    },missing);
    await page.locator('#folder_tags').fill(root);
    await page.locator('#folder_tags').dispatchEvent('change');
    await page.waitForFunction(()=>document.querySelector('#te-project-state')?.textContent==='Editor Ready');
    await page.waitForFunction(()=>document.querySelector('#te-staged-count')?.textContent==='0');
    assert.equal(await page.locator('#btn-run').isEnabled(),false);
    await page.waitForTimeout(500);
    assert.deepEqual(requests,[]);
    assert.deepEqual(errors,[]);
    // Real tab activation: a genuine invalid path must still be reported.
    await page.evaluate(()=>bootstrap.Tab.getOrCreateInstance(document.getElementById('bb-tool-batch')).show());
    await page.waitForFunction(()=>document.querySelector('#batch-preview-status')?.textContent.includes('Folder not found'));
    assert.deepEqual(requests,[missing]);
    assert.match(await page.locator('#batch-preview-meta').textContent(),/Choose an existing source folder/);
    // Multiple change notifications coalesce into one scan of the current source.
    await page.evaluate(folder=>{
      const input=document.getElementById('src_batch');
      input.value=folder;
      for(let i=0;i<3;i++)input.dispatchEvent(new Event('change',{bubbles:true}));
    },root);
    await page.waitForFunction(()=>document.querySelector('#batch-preview-status')?.textContent.includes('No image found'));
    assert.deepEqual(requests,[missing,root]);
    await page.evaluate(()=>bootstrap.Tab.getOrCreateInstance(document.getElementById('bb-tool-tags')).show());
    await page.waitForFunction(()=>document.getElementById('tab-tags').classList.contains('active'));
    await page.waitForTimeout(500);
    assert.deepEqual(requests,[missing,root]);
    assert.deepEqual(errors,[]);
    console.log('Passed: complete workspace installation, batch composer readiness, inactive preview gating, real invalid-path feedback, duplicate scan prevention.');
  }finally{
    await browser.close();
    fs.rmSync(root,{recursive:true,force:true});
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
