const test=require('node:test');
const assert=require('node:assert/strict');
const http=require('node:http');
const {RuntimeClient}=require('./build/runtime.js');
const opts={model:'',temperature:.7,top_p:.95,max_tokens:32};
const tools=['one','two'].map(name=>({type:'function',function:{name,parameters:{type:'object'}}}));
const msg=[{role:'user',content:'hello'}];
const event=(delta,finish_reason=null)=>`data: ${JSON.stringify({choices:[{index:0,delta,finish_reason}]})}\r\n\r\n`;
const end='data: [DONE]\r\n\r\n';
const ok=event({content:'héllo'})+event({},'stop')+end;
const delay=(ms)=>new Promise(r=>setTimeout(r,ms));
async function eventually(fn){for(let i=0;i<100;i++){if(fn())return;await delay(10);}assert.ok(fn(),'condition not reached');}
async function fixture(t,{ids=['a'],respond,discovery}={}) {
  const calls=[]; let disconnected=0;
  const server=http.createServer(async(req,res)=>{
    const url=req.url; res.on('close',()=>{if(!res.writableFinished)disconnected++});
    if(url==='/v1/models') {if(discovery)return discovery(req,res);res.setHeader('Content-Type','application/json');return res.end(JSON.stringify({data:ids.map(id=>({id}))}));}
    let raw='';for await(const chunk of req)raw+=chunk;
    const body=raw?JSON.parse(raw):null;calls.push({url,body});
    if(url==='/v1/chat/completions') {if(respond)return respond(req,res);res.setHeader('Content-Type','text/event-stream');return res.end(ok);}
    res.setHeader('Content-Type','application/json');res.end(JSON.stringify({state:url.endsWith('unload')?'unloaded':'idle',model:body?.model??'a'}));
  });
  await new Promise(r=>server.listen(0,'127.0.0.1',r));
  t.after(()=>{server.closeAllConnections();return new Promise(r=>server.close(r));});
  return {client:new RuntimeClient(`http://127.0.0.1:${server.address().port}`),calls,disconnected:()=>disconnected};
}
function sink(){const result={texts:[],thoughts:[],calls:[]};return {result,output:{text:x=>result.texts.push(x),reasoning:x=>result.thoughts.push(x),tool:x=>result.calls.push(x)}};}
async function generate(client,s,over={},signal=new AbortController().signal){return client.generate({...opts,...over},msg,tools,s.output,signal);}
test('single discovered model and configured parameters; no explicit pre-load or retry',async t=>{const f=await fixture(t),s=sink();await generate(f.client,s);assert.deepEqual(s.result.texts,['héllo']);assert.equal(f.calls.length,1);assert.deepEqual(f.calls[0].body,{model:'a',temperature:.7,top_p:.95,max_tokens:32,messages:msg,tools,stream:true});});
test('multiple models require exact selection; unknown ID never generates',async t=>{const f=await fixture(t,{ids:['a','b']}),s=sink();await assert.rejects(generate(f.client,s),/Available: a, b/);await assert.rejects(generate(f.client,s,{model:'c'}),/Available: a, b/);assert.equal(f.calls.length,0);await generate(f.client,s,{model:'b'});assert.equal(f.calls[0].body.model,'b');});
test('local URL only, no credentials or paths',()=>{for(const x of ['https://127.0.0.1','http://evil.example','http://127.0.0.1/v1','http://x@127.0.0.1','http://127.0.0.1/?x=1'])assert.throws(()=>new RuntimeClient(x));});
test('manual lifecycle/status client uses existing gateway routes',async t=>{const f=await fixture(t),sig=new AbortController().signal;assert.equal((await f.client.status(sig)).state,'idle');assert.equal((await f.client.load('a',sig)).model,'a');assert.equal((await f.client.unload(sig)).state,'unloaded');assert.deepEqual(f.calls.map(x=>x.url),['/health','/runtime/load','/runtime/unload']);});
test('abort before discovery completes',async t=>{let entered=false;const f=await fixture(t,{discovery:()=>{entered=true}}),s=sink(),ac=new AbortController();const p=generate(f.client,s,{},ac.signal);await eventually(()=>entered);ac.abort();await assert.rejects(p,{name:'AbortError'});await eventually(()=>f.disconnected()>0);assert.equal(f.calls.length,0);});
test('abort before response headers during silent prefill; no retry',async t=>{const f=await fixture(t,{respond:()=>{}}),s=sink(),ac=new AbortController();const p=generate(f.client,s,{},ac.signal);await eventually(()=>f.calls.length===1);ac.abort();await assert.rejects(p,{name:'AbortError'});await eventually(()=>f.disconnected()>0);assert.equal(f.calls.length,1);});
test('abort after text; no final tool callback',async t=>{const f=await fixture(t,{respond:(_q,r)=>{r.setHeader('Content-Type','text/event-stream');r.write(event({content:'partial'}));}}),s=sink(),ac=new AbortController();const p=generate(f.client,s,{},ac.signal);await eventually(()=>s.result.texts.length===1);ac.abort();await assert.rejects(p,{name:'AbortError'});await eventually(()=>f.disconnected()>0);assert.equal(s.result.calls.length,0);});
test('UTF-8 byte fragmentation, reasoning and CRLF SSE',async t=>{const f=await fixture(t,{respond:async(_q,r)=>{r.setHeader('Content-Type','text/event-stream');const raw=Buffer.from(event({reasoning_content:'思考'})+ok);for(let i=0;i<raw.length;i++){r.write(raw.subarray(i,i+1));}r.end();}}),s=sink();await generate(f.client,s);assert.deepEqual(s.result.thoughts,['思考']);assert.deepEqual(s.result.texts,['héllo']);});
test('interleaved tool fragments preserve both calls and exact JSON',async t=>{const wire=event({tool_calls:[{index:0,id:'a',function:{name:'one',arguments:'{"x":'}},{index:1,id:'b',function:{name:'two',arguments:'{"y":'}}]})+event({tool_calls:[{index:1,function:{arguments:'2}'}},{index:0,function:{arguments:'1}'}}]})+event({},'tool_calls')+end;const f=await fixture(t,{respond:(_q,r)=>{r.setHeader('Content-Type','text/event-stream');r.end(wire)}}),s=sink();await generate(f.client,s);assert.deepEqual(s.result.calls,[{id:'a',name:'one',arguments:{x:1}},{id:'b',name:'two',arguments:{y:2}}]);});
test('missing DONE never emits tool actions',async t=>{const f=await fixture(t,{respond:(_q,r)=>{r.setHeader('Content-Type','text/event-stream');r.end(event({tool_calls:[{index:0,id:'a',function:{name:'one',arguments:'{}'}}]},'tool_calls'));}}),s=sink();await assert.rejects(generate(f.client,s),/Incomplete SSE/);assert.equal(s.result.calls.length,0);});
test('malformed second call prevents dispatch of first',async t=>{const f=await fixture(t,{respond:(_q,r)=>{r.setHeader('Content-Type','text/event-stream');r.end(event({tool_calls:[{index:0,id:'a',function:{name:'one',arguments:'{}'}},{index:1,id:'b',function:{name:'two',arguments:'{'}}]},'tool_calls')+end);}}),s=sink();await assert.rejects(generate(f.client,s));assert.equal(s.result.calls.length,0);});
test('busy is surfaced, never retried',async t=>{const f=await fixture(t,{respond:(_q,r)=>{r.statusCode=409;r.end('busy');}}),s=sink();await assert.rejects(generate(f.client,s),/409/);assert.equal(f.calls.length,1);});
test('reject unexpected media type and SSE error event',async t=>{const f=await fixture(t,{respond:(_q,r)=>{r.setHeader('Content-Type','application/json');r.end('{}');}}),s=sink();await assert.rejects(generate(f.client,s),/Expected SSE/);const g=await fixture(t,{respond:(_q,r)=>{r.setHeader('Content-Type','text/event-stream');r.end('data: {"error":{"message":"engine error"}}\n\n'+end);}});await assert.rejects(generate(g.client,s),/error event/);});
test('invalid sampling parameters cannot generate',async t=>{const f=await fixture(t),s=sink();await assert.rejects(generate(f.client,s,{top_p:0}),/Invalid generation parameters/);assert.equal(f.calls.length,0);});
