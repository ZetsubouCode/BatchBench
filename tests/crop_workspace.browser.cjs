/* Mocked integration regression; run with local Flask server. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
 try{
 const page=await browser.newPage({viewport:{width:1440,height:900}});const errors=[];let saves=0;
 page.on('pageerror',e=>errors.push(e.message));
 const root='C:\\fixture\\dataset',options={mode:'separate',scope:'all',format:'same',recursive:true,output:'C:\\fixture\\cropped'};
 const records=['a.png','b.png'].map(path=>({path,state:'pending',stamp:[1],draft:null,outputs:[],caption_review:[],operation:null,error:''}));
 const summary=()=>({ok:true,id:'fixture',root,options,cursor:'a.png',total:2,completed:saves,counts:{cropped:saves,pending:2-saves},warnings:[]});
 await page.route('**/api/crop-workspace/session',r=>r.fulfill({json:r.request().method()==='POST'?{...summary(),records}:{ok:true,empty:true}}));
 await page.route('**/api/crop-workspace/saved',r=>r.fulfill({json:{ok:true,exists:false,candidates:0}}));
 await page.route('**/api/crop-workspace/session/fixture/meta?*',r=>r.fulfill({json:{ok:true,width:100,height:100,format:'PNG',editable:true,caption_state:'missing'}}));
 await page.route('**/api/crop-workspace/session/fixture/image?*',r=>r.fulfill({contentType:'image/svg+xml',body:'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"><rect width="100" height="100" fill="blue"/></svg>'}));
 await page.route('**/api/crop-workspace/session/fixture/draft',r=>r.fulfill({json:{ok:true,state:'draft'}}));
 await page.route('**/api/crop-workspace/session/fixture/navigate',r=>r.fulfill({json:{ok:true}}));
 await page.route('**/api/crop-workspace/session/fixture/save',r=>{const p=r.request().postDataJSON();saves++;return r.fulfill({json:{...summary(),record:{...records[0],state:'cropped',outputs:[options.output+'\\a.png'],caption_review:[]}}});});
 await page.goto((process.env.BATCHBENCH_URL||'http://127.0.0.1:5091')+'/?tab=crop',{waitUntil:'domcontentloaded'});
 await page.locator('#cw-root').fill(root);await page.locator('#cw-start').click();
 await page.waitForFunction(()=>!document.getElementById('cw-save').disabled);
 assert.equal(await page.locator('#bb-busy').isVisible(),false);
 await page.locator('#cw-canvas').focus();await page.keyboard.press('Enter');
 await page.waitForFunction(()=>document.getElementById('cw-filename').textContent==='b.png');
 assert.equal(saves,1);assert.equal(await page.locator('#bb-busy').isVisible(),false);assert.deepEqual(errors,[]);
 console.log('Crop Workspace browser regression passed');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
