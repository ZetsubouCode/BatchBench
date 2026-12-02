/* BB-03 mocked browser regression; run with the local Flask server. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
 try{
 const page=await browser.newPage({viewport:{width:1440,height:900}});
 const errors=[];let decisions=0,previewCount=0;
 page.on('pageerror',e=>errors.push(e.message));
 const records=['a.png','b.png','c.png'].map(path=>({path,state:'unreviewed',stamp:[1000,0,0,0],crop:false,reason:'',caption_state:'missing',info:{},flags:[],analyzed:false}));
 const summary=()=>({ok:true,id:'fixture',root:'C:\\fixture\\dataset',options:{mode:'quick',recursive:true,target:null},cursor:records.find(r=>r.state==='unreviewed')?.path||'c.png',total:3,counts:Object.fromEntries(['unreviewed','keep','maybe','reject'].map(s=>[s,records.filter(r=>r.state===s).length])),analysis:'off',analyzed:0,revision:0,can_undo:decisions>0,warnings:[]});
 await page.route('**/api/image-culling/session',r=>r.fulfill({json:r.request().method()==='POST'?{...summary(),records}:{ok:true,empty:true}}));
 await page.route('**/api/image-culling/saved',r=>r.fulfill({json:{ok:true,exists:false}}));
 await page.route('**/api/image-culling/session/fixture/details?*',r=>r.fulfill({json:{ok:true,info:{width:96,height:128,format:'PNG'},flags:[],caption_state:'missing',caption:''}}));
 await page.route('**/api/image-culling/session/fixture/image?*',r=>{previewCount++;return r.fulfill({status:404});});
 await page.route('**/api/image-culling/session/fixture/decision',r=>{const p=r.request().postDataJSON();const changed=records.filter(x=>p.paths.includes(x.path));changed.forEach(x=>Object.assign(x,p.changes));decisions++;return r.fulfill({json:{...summary(),cursor:p.cursor,changed}});});
 await page.route('**/api/image-culling/session/fixture/undo',r=>{records[0].state='unreviewed';return r.fulfill({json:{...summary(),cursor:'a.png',changed:[records[0]]}});});
 await page.goto((process.env.BATCHBENCH_URL||'http://127.0.0.1:5091')+'/?tab=culling',{waitUntil:'domcontentloaded'});
 await page.locator('#ic-root').fill('C:\\fixture\\dataset');
 await page.locator('#ic-start').click();
 await page.locator('#ic-focus').waitFor();
 assert.equal(await page.locator('#bb-busy').isVisible(),false);
 assert.equal(await page.locator('#ic-filename').textContent(),'a.png');
 await page.locator('#ic-canvas').focus();
 await page.keyboard.press('1');
 await page.waitForFunction(()=>document.getElementById('ic-filename').textContent==='b.png');
 assert.equal(decisions,1);
 assert.ok(previewCount<=4,'Only current and next preview should load in focus mode');
 await page.keyboard.press('Control+z');
 await page.waitForFunction(()=>document.getElementById('ic-filename').textContent==='a.png');
 await page.locator('#ic-grid-mode').click();
 await page.locator('#ic-contact .ic-tile').first().waitFor();
 assert.equal(await page.locator('#ic-contact .ic-tile').count(),3);
 await page.locator('#ic-select-page').click();
 assert.equal(await page.locator('#ic-selection').textContent(),'3 selected');
 await page.locator('#ic-grid-maybe').click();
 await page.waitForFunction(()=>document.getElementById('ic-status').textContent==='Decision saved.');
 assert.equal(await page.locator('#bb-busy').isVisible(),false);
 assert.deepEqual(errors,[]);
 console.log('Image Culling browser regression passed');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
