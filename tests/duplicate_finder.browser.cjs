/* Mocked local browser regression for BB-02. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
 try{
 const page=await browser.newPage({viewport:{width:1440,height:900}});
 const errors=[];let scans=0,previews=0;
 page.on('pageerror',e=>errors.push(e.message));
 await page.route('**/*',r=>['localhost','127.0.0.1'].includes(new URL(r.request().url()).hostname)?r.continue():r.abort());
 const group={id:'g1',kind:'exact',members:['0:a.png','0:b.png'],keeper:'0:a.png',caption_conflict:false};
 await page.route('**/api/duplicate-finder/jobs',r=>{if(r.request().method()==='POST'){scans++;return r.fulfill({json:{ok:true,job_id:'fixture'}});}return r.fulfill({json:{ok:true,state:'idle'}});});
 await page.route('**/api/duplicate-finder/jobs/fixture/status',r=>r.fulfill({json:{ok:true,state:'done',count:2,groups:1,matched:2,reviewed:0,pending:0,hits:0,skipped:0}}));
 await page.route('**/api/duplicate-finder/jobs/fixture/groups?*',r=>r.fulfill({json:{ok:true,total:1,groups:[group]}}));
 await page.route('**/api/duplicate-finder/jobs/fixture/group?*',r=>r.fulfill({json:{ok:true,group,records:group.members.map((id,i)=>({id,path:i?'b.png':'a.png',source:0,writable:true,stamp:[1024],caption_state:'missing',decision:''}))}}));
 await page.route('**/api/duplicate-finder/jobs/fixture/image?*',r=>{previews++;return r.fulfill({status:404});});
 await page.goto((process.env.BATCHBENCH_URL||'http://127.0.0.1:5091')+'/?tab=duplicates',{waitUntil:'domcontentloaded'});
 await page.locator('#df-root').fill('C:\\fixture\\dataset');
 await page.locator('#df-rules-open').click();
 await page.locator('#df-rules-form button[type=submit]').click();
 assert.equal(await page.locator('#bb-busy').isVisible(),false);
 await page.locator('#df-scan').click();
 await page.locator('#df-compare-body').waitFor();
 assert.equal(scans,1);
 assert.equal(await page.locator('#bb-busy').isVisible(),false);
 assert.equal(await page.locator('#df-scan').isEnabled(),true);
 assert.ok(previews<=2,'Only the selected comparison loads images');
 await page.locator('#df-view').selectOption('overlay');
 assert.ok(await page.locator('#df-overlay').isVisible());
 assert.deepEqual(errors,[]);
 console.log('Duplicate Finder browser regression passed');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
