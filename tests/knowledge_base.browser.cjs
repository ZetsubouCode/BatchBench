/* Run against local BatchBench. No dataset writes. */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');

(async () => {
  const browser = await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH ? {executablePath:process.env.CHROMIUM_PATH} : {})});
  const base = process.env.BATCHBENCH_URL || 'http://127.0.0.1:5091';
  const page = await browser.newPage({viewport:{width:1600,height:900}});
  const errors = [];
  try {
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*',route => ['localhost','127.0.0.1'].includes(new URL(route.request().url()).hostname) ? route.continue() : route.abort());
    await page.goto(base+'/?tab=guide',{waitUntil:'domcontentloaded'});
    await page.locator('#kb-home-search').fill('stitch groups');
    await page.locator('#kb-result-list [data-kb-open="merge"]').click();
    const article = page.locator('[data-kb-id="merge"]');
    await article.waitFor({state:'visible'});
    assert.equal(await article.locator('h1').textContent().then(x=>x.trim()),'Image Stitcher');
    await article.locator('.kb-section-nav [data-kb-section="parameters"]').click();
    assert.equal(await article.locator('[data-kb-section-panel="parameters"]').isVisible(),true);
    await article.locator('[data-kb-bookmark]').click();
    assert.equal(await article.locator('[data-kb-bookmark]').getAttribute('aria-pressed'),'true');
    await page.reload({waitUntil:'domcontentloaded'});
    await article.waitFor({state:'visible'});
    assert.equal(await article.locator('[data-kb-section-panel="parameters"]').isVisible(),true);
    assert.equal(await article.locator('[data-kb-bookmark]').getAttribute('aria-pressed'),'true');
    await article.locator('[data-kb-tool="merge"]').click();
    await page.locator('#tab-merge').waitFor({state:'visible'});
    await page.locator('#kb-context-button').click();
    await page.locator('#kb-context-help').waitFor({state:'visible'});
    assert.equal(await page.locator('#kb-help-title').textContent(),'Image Stitcher');
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#kb-context-help').isVisible(),false);
    await page.locator('#kb-context-button').click();
    await page.locator('#kb-help-full').click();
    await article.waitFor({state:'visible'});
    for (const width of [1600,1024,768,375]) {
      await page.setViewportSize({width,height:900});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'overflow at '+width);
    }
    assert.deepEqual(errors,[]);
    console.log('Knowledge Base browser checks passed');
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
