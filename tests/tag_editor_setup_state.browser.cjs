/* Run against a local BatchBench server; uses only temporary projects. */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

(async()=>{
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'bb-setup-'));
  const incomplete = path.join(root,'incomplete');
  const ready = path.join(root,'ready');
  const conflict = path.join(root,'conflict');
  fs.mkdirSync(incomplete);
  fs.mkdirSync(path.join(ready,'database'),{recursive:true});
  fs.mkdirSync(path.join(ready,'dataset','_temp'),{recursive:true});
  fs.writeFileSync(path.join(ready,'prompt.txt'),'trigger\n');
  fs.mkdirSync(conflict);
  fs.writeFileSync(path.join(conflict,'database'),'do not touch');
  const browser = await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:900}});
    const errors = [], scans = [];
    page.on('pageerror', e=>errors.push(e.message));
    page.on('request', req=>{
      const url = new URL(req.url());
      if (/^\/api\/tags\/(images|scan|tag-scan|workdir|list-dirs|dirs)/.test(url.pathname) || url.pathname === '/api/tagging-quiz/session/load') scans.push(url.pathname);
    });
    await page.route('**/*', route=>['127.0.0.1','localhost'].includes(new URL(route.request().url()).hostname)?route.continue():route.abort());
    await page.goto((process.env.BATCHBENCH_URL||'http://127.0.0.1:5091')+'/?tab=tags',{waitUntil:'domcontentloaded'});
    await page.locator('#te-project-state').waitFor();
    const choose = async folder=>{
      const input = page.locator('#folder_tags');
      if (!await input.isVisible()) await page.locator('#left-drawer-project-toggle').click();
      await input.fill(folder);
      await input.dispatchEvent('change');
    };
    const status = async label=>page.waitForFunction(label=>document.querySelector('#te-project-state')?.textContent===label,label);
    const locked = async()=>{
      for (const selector of ['.tag-editor-content','.advanced-tool-panel','.dataset-export-panel','.tagging-quiz-panel']) {
        assert.equal(await page.locator(selector).first().isVisible(),false,selector);
      }
      assert.equal(await page.locator('#workspace-lock-banner').isVisible(),true);
    };
    // Mock only the OS dialog; keep the real project validation and path events.
    let nativeCalls = 0;
    let nativeResult = {ok:true,cancelled:true,path:''};
    await page.route('**/api/native-folder-picker', route=>{
      nativeCalls++;
      return route.fulfill({json:nativeResult});
    });
    await choose(path.join(root,'missing'));
    await status('Needs attention');
    const browse = page.locator('.btn-browse[data-target="folder_tags"]');
    await browse.click();
    await page.waitForFunction(()=>!document.querySelector('.btn-browse[data-target="folder_tags"]').hasAttribute('aria-busy'));
    assert.equal(nativeCalls,1);
    assert.equal(await page.locator('#folder_tags').inputValue(),path.join(root,'missing'));
    assert.equal(await page.locator('#folderPicker').isVisible(),false);
    nativeResult = {ok:true,cancelled:false,path:incomplete};
    await browse.click();
    await status('Setup required');
    assert.equal(nativeCalls,2);
    assert.equal(await page.locator('#folder_tags').inputValue(),incomplete);
    assert.equal(await page.locator('#folderPicker').isVisible(),false);
    nativeResult = {ok:false,fallback_allowed:true,error:'Native picker unavailable'};
    await browse.click();
    await page.locator('#folderPicker').waitFor({state:'visible'});
    assert.equal(nativeCalls,3);
    await page.locator('#folderPicker .btn-close').click();
    await page.locator('#folderPicker').waitFor({state:'hidden'});
    await choose(path.join(root,'missing'));
    await status('Needs attention');
    await locked();
    assert.equal(await page.locator('#project-init-preview').isVisible(),false);
    assert.match(await page.locator('#te-setup-error').innerText(),/root not found/i);
    assert.equal(scans.length,0);

    await choose(conflict);
    await status('Needs attention');
    await page.waitForFunction(()=>document.querySelector('#te-setup-error')?.textContent.includes('conflict'));
    await locked();
    assert.equal(await page.locator('#project-init-preview').isVisible(),false);
    assert.equal(fs.readFileSync(path.join(conflict,'database'),'utf8'),'do not touch');
    assert.equal(scans.length,0);

    await choose(incomplete);
    await status('Setup required');
    await locked();
    assert.equal(await page.locator('.te-folder-status.is-create').count(),4);
    assert.equal(await page.locator('#project-init-preview').isVisible(),true);
    assert.equal(await page.locator('.te-setup-advanced').isVisible(),false);
    assert.equal(await page.locator('#trigger-safety-trigger').isVisible(),false);
    await page.locator('.te-setup-safety > summary').click();
    assert.equal(await page.locator('#trigger-safety-trigger').isVisible(),true);
    await page.locator('.te-setup-safety > summary').click();
    for (const width of [1440,1024,768,375]) {
      await page.setViewportSize({width,height:900});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1), 'setup overflow at '+width);
    }
    await page.setViewportSize({width:1440,height:900});
    assert.equal(scans.length,0);
    await page.locator('#project-init-preview').click();
    await page.locator('#tagsConfirmModal').waitFor();
    await page.locator('#tags-confirm-cancel').click();
    await status('Setup required');
    assert.deepEqual(fs.readdirSync(incomplete), []);
    // Supply an existing prompt to remain independent of local prompt-init settings.
    fs.writeFileSync(path.join(incomplete,'prompt.txt'),'keep this trigger\n');
    await page.locator('#project-refresh').click();
    await status('Setup required');
    await page.locator('#project-init-preview').click();
    await page.locator('#tagsConfirmModal').waitFor();
    await page.locator('#tags-confirm-ok').click();
    await status('Editor Ready');
    await page.locator('.tag-editor-content').waitFor();
    assert.equal(fs.readFileSync(path.join(incomplete,'prompt.txt'),'utf8'),'keep this trigger\n');
    assert.equal(fs.statSync(path.join(incomplete,'database')).isDirectory(),true);
    assert.equal(fs.statSync(path.join(incomplete,'dataset','_temp')).isDirectory(),true);
    await choose(ready);
    await status('Editor Ready');
    await page.locator('.tag-editor-content').waitFor();
    assert.equal(await page.locator('#workspace-lock-banner').isVisible(),false);
    assert.equal(await page.locator('#project-setup-inline-host').isVisible(),false);
    assert.deepEqual(errors,[]);
    console.log('Setup-state browser checks passed');
  } finally {
    await browser.close();
    fs.rmSync(root,{recursive:true,force:true});
  }
})().catch(error=>{console.error(error);process.exitCode=1;});
