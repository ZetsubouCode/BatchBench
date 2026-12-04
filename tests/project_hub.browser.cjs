/* Local Flask + mocked library/session endpoints, no actual dataset writes. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{})});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:900}}),errors=[];page.on('pageerror',e=>errors.push(e.message));
  const a={id:'a',name:'Character A',root:'C:\\fixture\\A',dataset:'C:\\fixture\\A\\dataset',type:'structured',notes:'',pinned:true,activity:[],skipped:[]},b={id:'b',name:'Character B',root:'C:\\fixture\\B',dataset:'C:\\fixture\\B',type:'standalone',notes:'',pinned:false,activity:[],skipped:[]};
  let blocked=false,scans=0;
  await page.route('**/api/dataset-health/jobs',r=>{if(r.request().method()==='POST')scans++;return r.fulfill({json:{ok:true,state:'idle'}});});
  await page.route('**/api/list-dir?*',r=>r.fulfill({json:{ok:true,dirs:[],files:[]}}));
  await page.route('**/api/project-hub/*',r=>{const action=r.request().url().split('/').pop(),p=r.request().postDataJSON(),project=p.id==='b'?b:a;
   if(action==='list')return r.fulfill({json:{ok:true,value:[a,b]}});
   if(action==='summary')return r.fulfill({json:{ok:true,value:{project,activities:[{tool:'crop',state:'in_progress',resume:true,total:10,completed:4}],trigger:''}}});
   if(action==='activate'&&blocked)return r.fulfill({status:409,json:{ok:false,error:'Finish active operation: Workflow'}});
   return r.fulfill({json:{ok:true,value:project}});
  });
  await page.goto((process.env.BATCHBENCH_URL||'http://127.0.0.1:5091')+'/?tab=home',{waitUntil:'domcontentloaded'});
  await page.locator('#tab-home [data-context-change=project]').first().click();
  await page.locator('#ph-library-list .ph-row').first().waitFor();
  await page.locator('#ph-library-list .ph-row').filter({hasText:'Character A'}).getByRole('button',{name:'Open',exact:true}).click();
  await page.waitForFunction(()=>window.bbProjectHub?.active()?.id==='a');
  await page.locator('#ph-continue .ph-card').waitFor();
  assert.equal(scans,0);
  await page.locator('#tab-home [data-context-change=project]').first().click();
  await page.locator('#ph-library-list .ph-row').filter({hasText:'Character B'}).waitFor();
  blocked=true;
  await page.locator('#ph-library-list .ph-row').filter({hasText:'Character B'}).getByRole('button',{name:'Open',exact:true}).click();
  await page.waitForFunction(()=>document.getElementById('ph-library-status').textContent.includes('Workflow'));
  assert.equal(await page.evaluate(()=>window.bbProjectHub.active().id),'a');
  blocked=false;
  await page.locator('#ph-library-list .ph-row').filter({hasText:'Character B'}).getByRole('button',{name:'Open',exact:true}).click();
  await page.waitForFunction(()=>window.bbProjectHub?.active()?.id==='b');
  assert.equal(await page.locator('#health-dataset').inputValue(),b.dataset);
  assert.equal(await page.evaluate(()=>window.bbPathContext.readRole('project')),'');
  assert.equal(scans,0);
  assert.deepEqual(errors,[]);
  console.log('Project Hub browser checks passed');
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
