/* Local browser regression checks; every operation endpoint is mocked.
 * Start BatchBench, then run with Playwright installed:
 * BATCHBENCH_URL=http://127.0.0.1:5091 node tests/caption_tools.browser.cjs
 */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
(async () => {
  const browser = await chromium.launch({ headless:true, ...(process.env.CHROMIUM_PATH ? { executablePath:process.env.CHROMIUM_PATH } : {}) });
  const base = process.env.BATCHBENCH_URL || 'http://127.0.0.1:5091';
  const page = await browser.newPage({ viewport:{width:1440,height:900} });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    await page.route('**/api/clip-tokens/scan', route => route.fulfill({json:{
      ok:true, folder:'C:/fixture/dataset', limit:77, mode_requested:'estimate',
      mode_used:'estimate', scanned_captions:3, total_images:4, missing_captions:1,
      read_errors:0, max_tokens:100, over_limit:1, offenders:[
        {file:'a.png',token_count:100,count_mode:'estimate',preview:'long'},
        {file:'b.png',token_count:75,count_mode:'estimate',preview:'near'},
        {file:'c.png',token_count:20,count_mode:'estimate',preview:'short'}
      ]
    }}));
    // Ensure no caption mutations can be made by the test.
    for(const endpoint of ['**/api/normalize/apply','**/api/offline-tagger/apply-proposals']){
      await page.route(endpoint, route=>route.abort());
    }
    await page.goto(base+'/?tab=clip_tokens',{waitUntil:'domcontentloaded'});
    await page.locator('#folder_clip_tokens').fill('C:/fixture/dataset');
    await page.locator('#clip-token-scan').click();
    await page.locator('#clip-token-results').waitFor({state:'visible'});
    assert.match(await page.locator('#clip-metrics').innerText(), /Missing captions/);
    assert.equal(await page.locator('#clip-rows tr').count(),1);
    await page.locator('#clip-filter').selectOption('all');
    assert.equal(await page.locator('#clip-rows tr').count(),3);
    await page.locator('#clip-filter').selectOption('near');
    assert.match(await page.locator('#clip-rows').innerText(),/b\.png/);
    await page.locator('#clip-limit').fill('100');
    assert.equal(await page.locator('#clip-token-results').isVisible(),false);
    await page.evaluate(()=>window.bbPathContext.remember('dataset','C:/fixture/other'));
    assert.equal(await page.locator('#folder_clip_tokens').inputValue(),'C:/fixture/dataset');
    await page.locator('.ct-clip .ct-use-project').click();
    assert.equal(await page.locator('#folder_clip_tokens').inputValue(),'C:/fixture/other');
    await page.goto(base+'/?tab=normalize',{waitUntil:'domcontentloaded'});
    assert.equal(await page.locator('#norm-advanced').getAttribute('open'),null);
    assert.equal(await page.locator('#btn-norm-apply').isVisible(),false);
    await page.goto(base+'/?tab=offline_tagger',{waitUntil:'domcontentloaded'});
    assert.equal(await page.locator('.ct-auto h2').textContent(),'Auto Tag Assist');
    await page.locator('input[type=radio][name=replace_existing_captions][value="0"]').check();
    await page.reload({waitUntil:'domcontentloaded'});
    assert.equal(await page.locator('input[type=radio][name=replace_existing_captions][value="0"]').isChecked(),true);
    assert.equal(await page.locator('input[type=radio][name=replace_existing_captions][value="1"]').isChecked(),false);
    assert.deepEqual(errors,[]);
    console.log('Caption tools browser checks passed.');
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
