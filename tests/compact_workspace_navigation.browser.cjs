/* Run against local BatchBench; mock no filesystem mutations. */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');

(async () => {
  const browser = await chromium.launch({ headless:true, ...(process.env.CHROMIUM_PATH ? { executablePath:process.env.CHROMIUM_PATH } : {}) });
  const base = process.env.BATCHBENCH_URL || 'http://127.0.0.1:5091';
  const errors = [];
  try {
    const page = await browser.newPage({ viewport:{width:1440,height:900} });
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => ['localhost','127.0.0.1'].includes(new URL(route.request().url()).hostname) ? route.continue() : route.abort());
    await page.goto(base+'/', {waitUntil:'domcontentloaded'});
    const rail = page.locator('#bb-navbar-tools');
    const toggle = page.locator('#bb-rail-toggle');
    const assembly = rail.locator('[data-bb-nav-group="assembly"]');
    const group = assembly.locator('[data-bb-group-toggle]');
    const search = page.locator('#bb-tool-search');
    assert.equal(await rail.locator('[role="tab"]').count(),20);
    const mobileToggle = page.locator('#bb-rail-mobile-toggle');
    const before = await rail.boundingBox();
    assert.equal(before.y,0);
    assert.equal(await rail.locator('.bb-rail-brand-header .bb-app-brand').isVisible(),true);
    assert.equal(await page.locator('.bb-mobile-header').isVisible(),false);
    assert.equal(await toggle.getAttribute('aria-label'),'Collapse sidebar');
    assert.equal(await toggle.evaluate(el=>!!el.closest('#bb-navbar-tools')),true);
    await group.click();
    assert.equal(await group.getAttribute('aria-expanded'),'false');
    assert.equal(await assembly.locator('[role="tab"]').first().isVisible(),false);
    await search.fill('webtoon');
    assert.equal(await assembly.getByRole('tab',{name:'Webtoon Splitter'}).isVisible(),true);
    assert.equal(await rail.getByRole('tab',{name:'Home',exact:true}).isVisible(),false);
    await search.fill('no match fixture');
    assert.equal(await page.locator('#bb-tool-search-empty').isVisible(),true);
    await search.fill('');
    assert.equal(await group.getAttribute('aria-expanded'),'false');
    await toggle.click();
    assert.equal(await rail.isVisible(),true);
    await page.waitForFunction(width => document.getElementById('bb-navbar-tools').getBoundingClientRect().width < width/2, before.width);
    assert.equal(await rail.locator('.bb-rail-brand-header .bb-app-brand').isVisible(),false);
    assert.equal(await toggle.getAttribute('aria-label'),'Expand sidebar');
    assert.equal(await search.isVisible(),false);
    assert.equal(await assembly.getByRole('tab',{name:'Webtoon Splitter'}).isVisible(),true);
    await page.reload({waitUntil:'domcontentloaded'});
    assert.equal(await toggle.getAttribute('aria-expanded'),'false');
    await rail.locator('.bb-rail-compact-search').click();
    assert.equal(await search.evaluate(el=>el===document.activeElement),true);
    assert.equal(await group.getAttribute('aria-expanded'),'false');
    await search.fill('dataset workflow');
    await search.press('Enter');
    await page.locator('#workflow-source').waitFor();
    assert.equal(await rail.getByRole('tab',{name:'Dataset Workflow'}).getAttribute('aria-selected'),'true');
    await search.fill('');
    await page.evaluate(() => {
      const root = 'C:\\fixture\\Akari Miyano';
      // Use existing context storage and the live-state publishing contract.
      localStorage.setItem('bb-path-project',root);
      window.bbPathContext.setProjectSnapshot({root,ready:true,total:50,staged:3,state:'ready',label:'Editor Ready'});
    });
    assert.equal(await page.locator('#bb-rail-project').textContent(),'Akari Miyano');
    assert.equal(await page.locator('#bb-rail-project-count').textContent(),'50 images · 3 staged');
    await page.evaluate(() => window.bbPathContext.setProjectSnapshot({root:'unrelated',ready:true,total:99,state:'ready',label:'Editor Ready'}));
    assert.equal(await page.locator('#bb-rail-project-count').isVisible(),false);
    assert.equal(await page.locator('#bb-rail-project-status').textContent(),'Status not checked');
    for (const width of [1440,1024,768,375]) {
      await page.setViewportSize({width,height:900});
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth+1),'overflow at '+width);
    }
    assert.equal(await toggle.isVisible(),false);
    assert.equal(await mobileToggle.isVisible(),true);
    await mobileToggle.click();
    assert.equal(await rail.isVisible(),true);
    assert.equal(await rail.getAttribute('aria-modal'),'true');
    assert.equal(await search.evaluate(el=>el===document.activeElement),true);
    await page.keyboard.press('Escape');
    assert.equal(await mobileToggle.getAttribute('aria-expanded'),'false');
    assert.equal(await mobileToggle.evaluate(el=>el===document.activeElement),true);
    await page.setViewportSize({width:1440,height:900});
    assert.equal(await rail.isVisible(),true);
    assert.equal(await toggle.getAttribute('aria-expanded'),'true');
    assert.deepEqual(errors,[]);
    console.log('Compact workspace navigation browser checks passed');
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
