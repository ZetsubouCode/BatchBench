/* Mocked browser fixture; run against the local Flask server. */
const { chromium }=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:900}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  const root='C:\\fixture\\chapter',panels=[{id:'a',box:[0,0,100,90],include:true,reviewed:false,short:false},{id:'b',box:[0,110,100,200],include:true,reviewed:false,short:false}];
  const chapter={id:'.',name:'chapter',pages:2,state:'analyzed',width:100,height:200,map:[{y:0},{y:100}],stripes:[[90,109]],panels,selected:'a',settings:{wt_min_panel:30},exports:[]};
  const session={id:'fixture',root,cursor:'.',chapters:{'.':chapter}};
  await page.route('**/api/webtoon/inspect',r=>r.fulfill({json:{ok:true,source:root,pages:2,chapters:[{id:'.',name:'chapter',pages:2,first_page:'1.png',last_page:'2.png',output:root+'\\_panels'}]}}));
  await page.route('**/api/webtoon-refine/saved',r=>r.fulfill({json:{ok:true,value:{exists:false}}}));
  await page.route('**/api/webtoon-refine/open',r=>r.fulfill({json:{ok:true,value:session}}));
  await page.route('**/api/webtoon-refine/image?*',r=>r.fulfill({contentType:'image/svg+xml',body:'<svg xmlns="http://www.w3.org/2000/svg" width="100" height="200"><rect width="100" height="200" fill="blue"/></svg>'}));
  await page.route('**/api/webtoon-refine/save',r=>{const d=r.request().postDataJSON();chapter.panels=d.panels;chapter.selected=d.selected;chapter.state=d.approve?'approved':'draft';return r.fulfill({json:{ok:true,value:session}});});
  await page.route('**/api/webtoon-refine/select',r=>r.fulfill({json:{ok:true,value:true}}));
  await page.goto((process.env.BATCHBENCH_URL||'http://127.0.0.1:5091')+'/?tab=webtoon',{waitUntil:'domcontentloaded'});
  await page.locator('#wt_folder').fill(root);
  await page.waitForFunction(()=>!document.getElementById('wt-refine').disabled);
  await page.locator('#wt-refine').click();
  await page.locator('#wr-layout').waitFor();
  await page.locator('#wr-merge').click();
  assert.equal(await page.locator('#wr-list .wr-item').count(),1);
  await page.locator('#wr-undo').click();
  assert.equal(await page.locator('#wr-list .wr-item').count(),2);
  await page.locator('#wr-exclude').click();
  await page.waitForTimeout(600);
  assert.equal(chapter.panels[0].include,false);
  assert.equal(await page.locator('#bb-busy').isVisible(),false);
  assert.deepEqual(errors,[]);
  console.log('Panel refinement browser fixture passed');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
