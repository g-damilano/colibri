import { createConfigSchematics } from '@lmstudio/sdk';
import { catalogueIds, gatewayDefault } from './catalogue.generated';
import { modelOptions } from './catalogue';
export const configSchematics = createConfigSchematics()
  .field('modelChoice','select',{displayName:'Colibri model',subtitle:catalogueIds.length ? 'Select a configured model. Refresh the local plugin catalogue after changing the gateway profile.' : 'No prepared catalogue. Run prepare_plugin.py, or use the exact ID override below.',options:modelOptions(catalogueIds)},'auto')
  .field('model','string',{displayName:'Manual model ID override',subtitle:'Optional. Overrides the dropdown; existing saved model IDs are preserved. Clear it to use the selection above.'},'')
  .field('temperature','numeric',{displayName:'Temperature',min:0,max:2},0.7)
  .field('topP','numeric',{displayName:'Top P',min:0.001,max:1},0.95)
  .field('maxTokens','numeric',{displayName:'Maximum output tokens',int:true,min:1,max:1048576},4096)
  .build();
export const globalConfigSchematics = createConfigSchematics()
  .field('gateway','string',{displayName:'Colibri gateway',subtitle:'Loopback only. Start the v0.3+ lifecycle gateway first; model loading is automatic.'},gatewayDefault)
  .build();
