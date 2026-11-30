const test=require('node:test');
const assert=require('node:assert/strict');
const {modelOptions,resolveSelection}=require('./build/catalogue.js');
const {RuntimeClient}=require('./build/runtime.js');
const http=require('node:http');
test('automatic is distinct from every real ID including auto and id:prefix',()=>{
  assert.deepEqual(modelOptions(['auto','org/model:Q4','id:x']),[
    {value:'auto',displayName:'Automatic (one configured model only)'},
    {value:'id:auto',displayName:'auto'},{value:'id:org/model:Q4',displayName:'org/model:Q4'},{value:'id:id:x',displayName:'id:x'}]);
  assert.equal(resolveSelection('id:auto',''),'auto');
  assert.equal(resolveSelection('id:id:x',''),'id:x');
  assert.equal(resolveSelection('auto',''),'');
});
test('existing manual ID overrides selection without silent fallback',()=>{
  assert.equal(resolveSelection('id:new','old'),'old');
  assert.equal(resolveSelection('auto',' org/model:Q4 '),'org/model:Q4');
  assert.equal(resolveSelection('id:new','  '),'new');
  for(const choice of ['','id:','new','id: a','id:a ']) assert.throws(()=>resolveSelection(choice,''),/Invalid Colibri model selection/);
});
test('removed snapshot ID and stale manual override never generate against another model',async t=>{
  let requests=0;
  const s=http.createServer((req,res)=>{
    if(req.url==='/v1/models'){res.end(JSON.stringify({data:[{id:'current'}]}));return;}
    requests++;res.statusCode=500;res.end();
  });
  await new Promise(r=>s.listen(0,'127.0.0.1',r));t.after(()=>{s.closeAllConnections();return new Promise(r=>s.close(r));});
  const c=new RuntimeClient('http://127.0.0.1:'+s.address().port), output={text(){},reasoning(){},tool(){}};
  for(const model of [resolveSelection('id:removed',''),resolveSelection('id:current','removed')]){
    await assert.rejects(c.generate({model,temperature:0,top_p:1,max_tokens:16},[],[],output,AbortSignal.timeout(2000)),/Available: current/);
  }
  assert.equal(requests,0);
});
