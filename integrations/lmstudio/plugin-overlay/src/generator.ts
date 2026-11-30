import type { Chat, GeneratorController } from '@lmstudio/sdk';
import { configSchematics, globalConfigSchematics } from './config';
import { RuntimeClient, type Json } from './runtime';
import { resolveSelection } from './catalogue';

// Text and function-tool history only. Attachments/vision are not supported by this adapter.
export async function generate(ctl: GeneratorController, history: Chat) {
  const signal=ctl.abortSignal;
  signal.throwIfAborted();
  const cfg=ctl.getPluginConfig(configSchematics);
  const client=new RuntimeClient(ctl.getGlobalPluginConfig(globalConfigSchematics).get('gateway'));
  const messages:Json[]=[];
  for(const m of history) {
    const role=m.getRole();
    if(role==='system'||role==='user') messages.push({role,content:m.getText()});
    else if(role==='assistant') {
      const calls=m.getToolCallRequests().map(c=>({id:c.id,type:'function',function:{name:c.name,arguments:JSON.stringify(c.arguments??{})}}));
      if(calls.some(c=>!c.id)) throw new Error('Tool history has a missing call ID');
      messages.push({role,content:m.getText(),...(calls.length?{tool_calls:calls}:{})});
    } else if(role==='tool') {
      for(const result of m.getToolCallResults()) {
        if(!result.toolCallId) throw new Error('Tool history has a missing result ID');
        messages.push({role,tool_call_id:result.toolCallId,content:result.content});
      }
    } else throw new Error('Unsupported message role');
  }
  const tools=ctl.getToolDefinitions().map(t=>({type:'function',function:{name:t.function.name,description:t.function.description,parameters:t.function.parameters??{}}}));
  let reasoning=false;
  function closeReasoning(){if(reasoning){ctl.fragmentGenerated('',{reasoningType:'reasoningEndTag'});reasoning=false;}}
  try {
    await client.generate({model:resolveSelection(cfg.get('modelChoice'),cfg.get('model')),temperature:cfg.get('temperature'),top_p:cfg.get('topP'),max_tokens:cfg.get('maxTokens')},messages,tools,{
      text: value=>{closeReasoning();ctl.fragmentGenerated(value);},
      reasoning: value=>{if(!reasoning){ctl.fragmentGenerated('',{reasoningType:'reasoningStartTag'});reasoning=true;}ctl.fragmentGenerated(value,{reasoningType:'reasoning'});},
      tool: value=>{closeReasoning();ctl.toolCallGenerationStarted();ctl.toolCallGenerationEnded({type:'function',id:value.id,name:value.name,arguments:value.arguments});},
    },signal);
  } catch(e) { if(!signal.aborted) throw e; }
  finally { closeReasoning(); }
}
