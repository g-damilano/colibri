const assert=require('node:assert/strict');
const {RuntimeClient}=require('./build/runtime.js');
const prepared=process.argv[3]?require(process.argv[3]):null;
const {modelOptions,resolveSelection}=prepared?require('./build/catalogue.js'):{};
if(prepared) assert.equal(prepared.gatewayDefault,process.argv[2]);
const client=new RuntimeClient(prepared?prepared.gatewayDefault:process.argv[2]);
const sig=()=>AbortSignal.timeout(6000);
const delay=ms=>new Promise(r=>setTimeout(r,ms));
const options={model:'a',temperature:.7,top_p:.95,max_tokens:32};
async function waitState(state){for(let i=0;i<100;i++){if((await client.status(sig())).state===state)return;await delay(25);}throw Error('Expected '+state);}
async function main(){
  const liveIds=await client.models(sig());
  assert.deepEqual(liveIds,['a','b']);
  if(prepared){
    assert.deepEqual(prepared.catalogueIds,liveIds);
    assert.deepEqual(modelOptions(prepared.catalogueIds).map(o=>o.value),['auto','id:a','id:b']);
  }
  assert.equal((await client.status(sig())).state,'unloaded');
  let text='';const output={text:x=>text+=x,reasoning:()=>{},tool:()=>{throw Error('Unexpected tool');}};
  const go=(model,prompt,signal=sig())=>client.generate({...options,model:prepared?resolveSelection('id:'+model,''):model},[{role:'user',content:prompt}],[],output,signal);
  if(prepared){await assert.rejects(go('obsolete','hello'),/Available: a, b/);assert.equal((await client.status(sig())).state,'unloaded');}
  await go('a','hello');assert.equal(text,'hello');assert.equal((await client.status(sig())).model,'a');
  await go('a','hello');assert.equal(text,'hellohello');
  await go('b','hello');assert.equal((await client.status(sig())).model,'b');
  await waitState('unloaded');
  await client.load('a',sig());assert.equal((await client.status(sig())).model,'a');
  const abort=new AbortController();const pending=go('a','hang',abort.signal); const outcome=pending.then(()=>false,e=>e.name==='AbortError');
  await waitState('generating'); await delay(100);abort.abort();assert.equal(await outcome,true);await waitState('unloaded');
  await client.load('b',sig());await client.unload(sig());assert.equal((await client.status(sig())).state,'unloaded');
  if(prepared)console.log('PASS: generated catalogue compiled and matched live models; selection drives JIT/switching, obsolete ID cannot load');
  console.log('PASS: Node adapter -> Python gateway -> actual disposable inference subprocess; JIT, warm reuse, switch, TTL, cancellation, reload, manual unload');
}
main().catch(e=>{console.error(e);process.exitCode=1;});
