/* Pure source-pixel geometry tests, no browser needed. */
const fs=require('node:fs');
const assert=require('node:assert/strict');
const vm=require('node:vm');
const path=require('node:path');
const context={window:{}};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../static/js/crop_canvas.js'),'utf8'),context);
const g=context.window.BBCropCanvas;
const normal=b=>Array.from(b);
assert.deepEqual(normal(g.constrain([-5,-10,100,80],80,60)),[0,0,80,60]);
assert.deepEqual(normal(g.rotateBox([10,20,30,40],80,60,true)),[20,10,40,30]);
assert.deepEqual(normal(g.rotateBox([20,10,40,30],60,80,false)),[10,20,30,40]);
assert.deepEqual(normal(g.constrain([0,0,80,60],80,60,1)),[10,0,70,60]);
for(const [w,h] of [[1,1],[80,60],[1024,1536],[1920,1080]]){
 for(const ratio of [0,1,2/3,3/4,4/5,9/16,16/9,10000,1/10000]){
  for(const b of [[-1,-1,w+1,h+1],[0,0,1,1],[w-1,h-1,w,h],[0,0,w,h]]){
   const [x,y,X,Y]=g.constrain(b,w,h,ratio);
   assert.ok(x>=0&&y>=0&&X<=w&&Y<=h&&X>x&&Y>y&&[x,y,X,Y].every(Number.isInteger));
  }
 }
}
console.log('Crop geometry checks passed');
