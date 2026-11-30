"""Make a new gateway profile from a completed local Colibri setup v1.

No process launch, installation, import, download, or native config mutation.
The mapping is deliberately narrow: unknown options are rejected, not dropped.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from profile_env import validate_defaults

VALUE_FLAGS=frozenset({'--model','--host','--port','--gpu','--ctx'})
BOOL_FLAGS=frozenset({'--auto-tier','--no-browser','--no-ui'})
MODEL_ID=re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z')

def native_setup_path():
    if os.environ.get('COLI_SETUP_HOME'):
        return Path(os.environ['COLI_SETUP_HOME']).expanduser().absolute()/'setup.json'
    if sys.platform=='win32':
        base=Path(os.environ.get('LOCALAPPDATA') or Path.home()/'AppData'/'Local')
    elif sys.platform=='darwin':
        base=Path.home()/'Library'/'Application Support'
    else:
        base=Path(os.environ.get('XDG_DATA_HOME') or Path.home()/'.local'/'share')
    return base/'colibri'/'setup.json'

def checked_path(value, label, is_dir=False):
    if not isinstance(value,str) or not value or '\x00' in value:
        raise ValueError(f'missing or invalid {label}')
    path=Path(value)
    if not path.is_absolute() or not (path.is_dir() if is_dir else path.is_file()):
        raise ValueError(f'{label} must be an existing absolute path')
    return path.resolve()

def port_number(value):
    if type(value) is not int or not 1<=value<=65535:
        raise ValueError('invalid port')
    return value

def parse_args(args):
    if not isinstance(args,list) or not args or args[0] not in ('web','serve'):
        raise ValueError('unsupported saved launcher command')
    values={}; switches=set(); i=1
    while i<len(args):
        flag=args[i]
        if not isinstance(flag,str) or flag in values or flag in switches:
            raise ValueError('invalid or duplicate saved launcher option')
        if flag in VALUE_FLAGS:
            if i+1>=len(args) or not isinstance(args[i+1],str) or not args[i+1] or args[i+1].startswith('--') or '\x00' in args[i+1]:
                raise ValueError('invalid saved launcher option value')
            values[flag]=args[i+1]; i+=2
        elif flag in BOOL_FLAGS:
            switches.add(flag); i+=1
        else:
            raise ValueError('unsupported saved launcher option; review rather than silently omit it')
    if not {'--model','--host','--port'}<=values.keys():
        raise ValueError('saved launcher options are incomplete')
    return values,switches

def profile_to_config(profile, *, model_id=None, gateway_port=8001, engine_port=None,
                      idle_ttl=180, startup_timeout=180, request_timeout=900):
    if not isinstance(profile,dict) or type(profile.get('version')) is not int or profile['version']!=1 or profile.get('status')!='ready':
        raise ValueError('expected a completed Colibri setup version 1')
    launcher=checked_path(profile.get('launcher'),'Colibri launcher')
    if launcher.name!='coli': raise ValueError('expected the Colibri Python launcher named coli')
    checked_path(profile.get('engine'),'saved engine executable')
    model=checked_path(profile.get('model_dir'),'model directory',True)
    if not (model/'config.json').is_file(): raise ValueError('model config.json is absent')
    values,switches=parse_args(profile.get('args'))
    if checked_path(values['--model'],'launcher model directory',True)!=model:
        raise ValueError('saved model paths disagree')
    native_port=port_number(profile.get('port'))
    if values['--port']!=str(native_port) or values['--host']!=profile.get('host'):
        raise ValueError('saved host or port fields disagree')
    gp=port_number(gateway_port); ep=port_number(native_port if engine_port is None else engine_port)
    if gp==ep: raise ValueError('gateway and engine ports must differ')
    backend=profile.get('backend')
    if backend not in ('cpu','cuda','vulkan','metal'):
        raise ValueError('unknown saved backend')
    env=validate_defaults(profile.get('env',{}))
    if backend=='vulkan' and env.get('COLI_VULKAN')!='1':
        raise ValueError('Vulkan profile lacks its documented runtime default')
    if backend=='cuda' and ('--gpu' not in values or '--auto-tier' not in switches):
        raise ValueError('CUDA profile lacks current setup options; review or refresh native setup')
    if '--gpu' in values and not re.fullmatch(r'auto|none|[0-9]+(?:,[0-9]+)?',values['--gpu']):
        raise ValueError('unsupported saved GPU selection')
    if '--ctx' in values and (not re.fullmatch(r'[1-9][0-9]*',values['--ctx']) or int(values['--ctx'])>1048576):
        raise ValueError('invalid saved context length')
    if 'ctx' in profile:
        ctx=profile['ctx']; parsed=int(values.get('--ctx','0'))
        if type(ctx) is not int or ctx!=parsed: raise ValueError('saved context fields disagree')
    if model_id is None:
        descriptor=profile.get('model')
        base=descriptor.get('id') if isinstance(descriptor,dict) else None
        base=base or profile.get('family')
        if not isinstance(base,str): raise ValueError('provide an explicit model ID')
        model_id='colibri-'+base
    if not isinstance(model_id,str) or not MODEL_ID.fullmatch(model_id):
        raise ValueError('model ID must use letters, numbers, dot, underscore or hyphen')
    for name,value,minimum,maximum in [('idle TTL',idle_ttl,0,86400),('startup timeout',startup_timeout,1,3600),('request timeout',request_timeout,1,3600)]:
        if type(value) is not int or not minimum<=value<=maximum: raise ValueError('invalid '+name)
    argv=[sys.executable,str(launcher),'serve','--model',str(model),'--host','127.0.0.1','--port',str(ep),'--model-id',model_id]
    if '--gpu' in values: argv+=['--gpu',values['--gpu']]
    if '--auto-tier' in switches: argv+=['--auto-tier']
    if '--ctx' in values: argv+=['--ctx',values['--ctx']]
    return {'gateway_port':gp,'engine_port':ep,'idle_ttl':idle_ttl,'startup_timeout':startup_timeout,'request_timeout':request_timeout,
            'models':{model_id:{'cwd':str(launcher.parent),'argv':argv,'env':env}}}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--setup',type=Path,default=native_setup_path(),help='existing Colibri setup.json')
    p.add_argument('--output',type=Path,default=Path('config.json'))
    p.add_argument('--model-id'); p.add_argument('--gateway-port',type=int,default=8001);p.add_argument('--engine-port',type=int)
    p.add_argument('--idle-ttl',type=int,default=180);p.add_argument('--startup-timeout',type=int,default=180);p.add_argument('--request-timeout',type=int,default=900)
    p.add_argument('--preview',action='store_true',help='check local paths and mapping; write nothing')
    a=p.parse_args(argv)
    try:
        if a.output.resolve()==a.setup.resolve(): raise ValueError('output must not be the source setup file')
        cfg=profile_to_config(json.loads(a.setup.read_text(encoding='utf-8-sig')),model_id=a.model_id,gateway_port=a.gateway_port,engine_port=a.engine_port,idle_ttl=a.idle_ttl,startup_timeout=a.startup_timeout,request_timeout=a.request_timeout)
        if not a.preview:
            # Exclusive create; never overwrite an existing gateway profile or native file.
            payload=json.dumps(cfg,indent=2,ensure_ascii=False)+'\n'
            with a.output.open('x',encoding='utf-8') as f:
                f.write(payload)
        print('Preview only; no file written.' if a.preview else 'Created new gateway configuration.')
        print('Model ID:',next(iter(cfg['models'])))
        print('Gateway: http://127.0.0.1:'+str(cfg['gateway_port']))
        print('No model was started. Run host_acceptance.py preflight before live use.')
        return 0
    except FileExistsError:
        print('STOP: output already exists; select a new filename.',file=sys.stderr);return 2
    except (OSError,ValueError) as e:
        # Never echo raw JSON or source environment values/paths.
        message=str(e) if type(e) is ValueError else 'cannot read or write the selected file'
        print('STOP: '+message,file=sys.stderr);return 2

if __name__=='__main__': raise SystemExit(main())
