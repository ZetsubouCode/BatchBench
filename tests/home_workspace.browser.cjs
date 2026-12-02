/* Run against local BatchBench; audit and folder opening are mocked. */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
(async () => {
  const browser = await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH ? {executablePath:process.env.CHROMIUM_PATH} : {})});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:900}});
    const errors = []; let scans = 0;
    page.on('pageerror', error => errors.push(error.message));
    const base = process.env.BATCHBENCH_URL || 'http://127.0.0.1:5091';
    await page.route('**/*', route => ['localhost','127.0.0.1'].includes(new URL(route.request().url()).hostname) ? route.continue() : route.abort());
    let scanPath='';
    await page.route('**/api/dataset-health/target', route => route.fulfill({json:{ok:true}}));
    await page.route('**/api/dataset-health/jobs', route => {
      if(route.request().method()==='GET')return route.fulfill({json:{ok:true,state:'idle'}});
      scans++;scanPath=route.request().postDataJSON().dataset_path;
      return route.fulfill({json:{ok:true,job_id:'fixture-health'}});
    });
    await page.route('**/api/dataset-health/jobs/fixture-health/status', route => route.fulfill({json:{ok:true,id:'fixture-health',state:'done',dataset_path:scanPath,report:{profile:'wip',depth:'quick',complete:true,summary:{total_images:12,total_txt:11,valid_pairs:9,missing_txt:3,errors:3,warnings:1,information:0},errors:[{code:'missing_captions',category:'Pair integrity',severity:'error',count:3,message:'3 · Missing captions'}],warnings:[{code:'orphan_txt',category:'Pair integrity',severity:'warning',count:1,message:'1 · Orphan captions'}],info:[]}}}));
    await page.route('**/api/dataset-health/jobs/fixture-health/files?*', route => route.fulfill({json:{ok:true,total:0,rows:[]}}));
    await page.route('**/api/dataset-health/jobs/fixture-health/fresh', route => route.fulfill({json:{ok:true,stale:false}}));
    await page.route('**/api/pipeline/open-path', route => route.fulfill({json:{ok:true}}));
    await page.goto(base+'/',{waitUntil:'domcontentloaded'});
    await page.locator('#bb-home-empty').waitFor();
    assert.equal(scans,0);
    await page.evaluate(() => {
      window.bbPathContext.remember('project','C:\\fixture\\Akari Miyano');
      window.bbPathContext.remember('dataset','C:\\fixture\\Akari Miyano\\dataset');
    });
    await page.locator('#bb-home-active').waitFor();
    assert.equal(await page.locator('#bb-home-project-name').textContent(),'Akari Miyano');
    assert.equal(await page.locator('#bb-home-images').textContent(),'—');
    await page.locator('#bb-home-open-folder').click();
    await page.waitForFunction(() => document.getElementById('bb-home-folder-status').textContent === 'Project folder opened.');
    await page.locator('#bb-home-inspect').click();
    await page.waitForFunction(() => document.getElementById('health-status').textContent.startsWith('Inspected'));
    await page.locator('#bb-tool-home').click();
    await page.locator('#bb-home-active').waitFor();
    assert.equal(scans,1);
    assert.equal(await page.locator('#bb-home-images').textContent(),'12');
    assert.equal(await page.locator('#bb-home-captions').textContent(),'9');
    assert.equal(await page.locator('#bb-home-issues').textContent(),'1');
    assert.equal(await page.locator('#bb-home-coverage-value').textContent(),'75%');
    await page.locator('#bb-home-inspect').click();
    await page.locator('#tab-health').waitFor();
    assert.equal(scans,1,'Viewing a current inspection must not scan again');
    await page.locator('#bb-tool-home').click();
    await page.locator('#bb-home-active').waitFor();
    await page.locator('#bb-tool-webp').click();
    await page.locator('#tab-webp').waitFor();
    await page.locator('#bb-tool-home').click();
    await page.waitForFunction(() => document.getElementById('bb-home-health-state').textContent === 'Needs reinspection');
    assert.equal(scans,1);
    assert.equal(await page.locator('#bb-recent-tools button[data-bb-target="#tab-webp"]').count(),1);
    await page.evaluate(() => window.bbPathContext.remember('dataset','C:\\fixture\\other'));
    assert.equal(await page.locator('#bb-home-images').textContent(),'—');
    assert.equal(scans,1);
    for (const width of [1440,1024,768,375]) {
      await page.setViewportSize({width,height:900});
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth+1),'overflow at '+width);
    }
    assert.deepEqual(errors,[]);
    console.log('Home workspace browser checks passed');
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
