"""Opt-in, bounded host acceptance runner. No installs, downloads or native model eviction.

Read-only preflight by default. The live arm uses the production ProcessEngine,
Controller and Gateway on the configured loopback ports; it does not exercise the
LM Studio GUI. Receipts contain measurements, not prompts, tokens, argv or secrets.
"""
from __future__ import annotations
import argparse
import datetime as dt
import http.client
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
from gateway import Gateway, ProcessEngine
from lifecycle import Controller
from tool_paths import find_node

ROOT = Path(__file__).resolve().parent
PROMPT = 'Reply with a short greeting.'


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def command(argv, timeout=8):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, errors='replace', timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def process_table():
    """Process identity includes creation time; never collect command lines."""
    if os.name == 'nt':
        out = command(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
            'Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,CreationDate | ConvertTo-Json -Compress'], 15)
        try:
            rows = json.loads(out or '')
            if isinstance(rows, dict): rows = [rows]
            return {int(r['ProcessId']): (int(r['ParentProcessId']), str(r['CreationDate']))
                    for r in rows if r.get('CreationDate') is not None}
        except (ValueError, TypeError, KeyError): return None
    out = command(['ps', '-eo', 'pid=,ppid=,lstart='])
    if out is None: return None
    try:
        return {int(p): (int(pp), start) for p, pp, start in (line.strip().split(None,2) for line in out.splitlines() if line.strip())}
    except ValueError: return None


def descendants(table, root):
    if table is None or root not in table: return None
    ids = {root}
    while True:
        new = {pid for pid, (parent, _) in table.items() if parent in ids} - ids
        if not new: return {pid: table[pid][1] for pid in ids}
        ids.update(new)


def surviving_identities(owned, after):
    if owned is None or after is None: return None
    return sorted(pid for pid, created in owned.items() if pid in after and after[pid][1] == created)


def gpu_snapshot():
    """Global samples are contextual; WDDM process memory may be unavailable."""
    gpu = command(['nvidia-smi','--query-gpu=index,memory.used,memory.total','--format=csv,noheader,nounits'])
    apps = command(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'])
    def parse(raw, width):
        if raw is None: return None
        result = []
        for line in raw.splitlines():
            if not line.strip(): continue
            values = [v.strip() for v in line.split(',')]
            if len(values) != width: return None
            try: result.append([int(v) if v.isdecimal() else None for v in values])
            except ValueError: return None
        return result
    return {'gpu_index_used_total_mib':parse(gpu,3),'compute_pid_used_mib':parse(apps,2)}


def free_port(port):
    with socket.socket() as s:
        s.settimeout(.25)
        return s.connect_ex(('127.0.0.1',port)) != 0


def validate_config(cfg, model):
    from profile_env import validate_defaults
    for k in ('gateway_port','engine_port'):
        if type(cfg.get(k)) is not int or not 1 <= cfg[k] <= 65535: raise ValueError('invalid '+k)
    if cfg['gateway_port'] == cfg['engine_port']: raise ValueError('ports must differ')
    models = cfg.get('models')
    if not isinstance(models,dict) or not models or model not in models: raise ValueError('select an exact configured model ID')
    for name, spec in models.items():
        if not isinstance(spec,dict): raise ValueError('invalid model specification')
        validate_defaults(spec.get('env',{}))
        argv=spec.get('argv'); cwd=spec.get('cwd') or os.getcwd()
        if not isinstance(argv,list) or not argv or not all(isinstance(v,str) and v for v in argv): raise ValueError('invalid model argv')
        if not Path(cwd).is_dir(): raise ValueError('configured working directory is absent')
        if not (shutil.which(argv[0]) or (Path(cwd)/argv[0]).is_file()): raise ValueError('configured executable is absent')
    for k,default in [('startup_timeout',180),('request_timeout',900)]:
        v=cfg.get(k,default)
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not 0<v<=3600: raise ValueError('invalid '+k)


def sdk_check(run, node=None):
    project=ROOT/'plugin-overlay'; manifest=project/'node_modules/@lmstudio/sdk/package.json'
    expected=json.loads((project/'package.json').read_text())['dependencies']['@lmstudio/sdk']
    actual=None
    try: actual=json.loads(manifest.read_text())['version']
    except (OSError, ValueError, KeyError): pass
    resolved_node=find_node(node)
    compiler=project/'node_modules/typescript/bin/tsc'
    result={'lms_found':bool(shutil.which('lms')), 'npm_found':bool(shutil.which('npm')), 'node_found':bool(resolved_node), 'sdk_expected':expected,'sdk_installed':actual,'typecheck':'NOT_RUN'}
    if run:
        if actual!=expected or not resolved_node or not compiler.is_file():
            result['typecheck']='BLOCKED'
        else:
            # Use the actual installed SDK and compiler, not declarations invented for a test.
            args=[resolved_node,str(compiler),'--noEmit']
            try:
                r=subprocess.run(args,cwd=project,timeout=90)
                result['typecheck']='PASS' if r.returncode==0 else 'FAIL'
            except (OSError,subprocess.TimeoutExpired): result['typecheck']='BLOCKED'
    return result


def request_json(port,path,body=None,timeout=10):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)
    try:
        c.request('GET' if body is None else 'POST',path,None if body is None else json.dumps(body),{'Content-Type':'application/json'})
        r=c.getresponse(); status=r.status; raw=r.read()
        return status,json.loads(raw)
    finally: c.close()


def body_for(model):
    return {'model':model,'messages':[{'role':'user','content':PROMPT}],'stream':True,'max_tokens':32,'temperature':0.0,'top_p':1.0}


def stream(port, model, timeout, headers=None):
    """Read complete SSE; do not persist generated text. Timing is end-to-end."""
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout); t=time.monotonic()
    first=None; finish=False; done=False; chunks=0; content_chunks=0
    try:
        c.request('POST','/v1/chat/completions',json.dumps(body_for(model)),{'Content-Type':'application/json',**(headers or {})})
        r=c.getresponse()
        if r.status!=200 or 'text/event-stream' not in r.getheader('Content-Type','').lower(): raise RuntimeError('expected successful SSE')
        for raw in r:
            if time.monotonic()-t>timeout: raise TimeoutError('stream observation deadline')
            line=raw.strip()
            if not line.startswith(b'data:'): continue
            data=line[5:].strip()
            if data==b'[DONE]': done=True; continue
            event=json.loads(data); chunks+=1
            if event.get('error'): raise RuntimeError('upstream SSE error')
            for choice in event.get('choices',[]):
                delta=choice.get('delta') or {}
                if delta.get('content') or delta.get('reasoning_content'):
                    if first is None: first=time.monotonic()-t
                    content_chunks+=1
                if choice.get('finish_reason') is not None: finish=True
        if not done or not finish or first is None: raise RuntimeError('missing terminal or output evidence')
        return {'first_output_s':round(first,6),'total_s':round(time.monotonic()-t,6),'sse_chunks':chunks,'output_chunks':content_chunks,'done':done,'finish':finish}
    finally: c.close()


class ObservedEngine(ProcessEngine):
    def __init__(self,cfg): super().__init__(cfg); self.starts=[]; self.stops=[]; self.unresolved_ownership=False
    def start_cancellable(self,model,cancelled):
        t=time.monotonic(); super().start_cancellable(model,cancelled)
        self.starts.append({'model':model,'pid':self.process.pid,'ready_s':round(time.monotonic()-t,6),'at':now()})
    def stop(self):
        if self.process is None: return super().stop()
        p=self.process; owned=descendants(process_table(),p.pid); before=gpu_snapshot(); t=time.monotonic()
        try: super().stop()
        finally:
            after=process_table(); survivors=surviving_identities(owned,after); gpu_after=gpu_snapshot()
            self.stops.append({'pid':p.pid,'owned_pid_creation':owned,'root_exited':p.poll() is not None,
                'observed_survivors':survivors,'gpu_before':before,'gpu_after':gpu_after,
                'stop_s':round(time.monotonic()-t,6),'at':now()})
            if survivors:
                self.unresolved_ownership=True
                raise RuntimeError('observed owned descendant still exists after stop')


def wait_unloaded(controller, timeout):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        s=controller.status()
        if s['state']=='unloaded': return
        if s['state']=='fault': raise RuntimeError('controller fault during unload')
        time.sleep(.05)
    raise TimeoutError('unload observation deadline')


def require(condition, message):
    if not condition: raise RuntimeError(message)


def run_live(cfg,model,ttl,receipt,second_model=None):
    """No native LM Studio API commands. Stop at first failed lifecycle gate."""
    e=ObservedEngine(cfg); c=Controller(cfg['models'],e,ttl=0); g=None; t=None; x=None; stop=threading.Event(); phase='H01'
    receipt['engine_starts']=e.starts; receipt['engine_stops']=e.stops
    cases=receipt['cases']; timeout=cfg.get('startup_timeout',180)+cfg.get('request_timeout',900)+10
    def add(id,**details): cases.append({'id':id,'result':'PASS','at':now(),**details})
    try:
        if not all(free_port(cfg[k]) for k in ('engine_port','gateway_port')): raise RuntimeError('configured port occupied; no adoption')
        receipt['gpu_baseline']=gpu_snapshot(); add('H01',scope='ports and telemetry only; native model ownership not established')
        phase='H02'
        with c.lease(model):
            direct_first=stream(e.port,model,cfg.get('request_timeout',900),e.headers())
            direct_warm=stream(e.port,model,cfg.get('request_timeout',900),e.headers())
        c.unload(); add('H02',direct_first=direct_first,direct_warm=direct_warm)
        phase='H03'; c.ttl=ttl; g=Gateway(('127.0.0.1',cfg['gateway_port']),c,e)
        t=threading.Thread(target=g.serve_forever,kwargs={'poll_interval':.05},daemon=True); t.start()
        def expiry():
            while not stop.wait(.1):
                try: c.expire()
                except Exception: return # controller status records stop fault
        x=threading.Thread(target=expiry,daemon=True); x.start()
        status,models=request_json(g.server_port,'/v1/models'); require(status==200 and model in [r['id'] for r in models['data']], 'catalogue mismatch')
        require(c.status()['state']=='unloaded', 'catalogue loaded an engine'); add('H03',scope='gateway catalogue only; GUI not tested')
        phase='H04'; cold=stream(g.server_port,model,timeout); require(e.process is not None, 'cold request did not load a model')
        pid=e.process.pid; starts=len(e.starts); add('H04',cold=cold,pid=pid)
        phase='H05'; warm=stream(g.server_port,model,timeout); require(e.process is not None and e.process.pid==pid and len(e.starts)==starts, 'warm request did not reuse model')
        add('H05',warm=warm,pid=pid,first_output_delta_s=round(warm['first_output_s']-direct_warm['first_output_s'],6))
        phase='H06'; wait_unloaded(c,ttl+max(30,cfg.get('startup_timeout',180))); require(e.process is None and free_port(e.port), 'unload not confirmed')
        add('H06',scope='controller, listener and owned-process evidence; physical VRAM gate separate')
        phase='H10'; status,_=request_json(g.server_port,'/runtime/load',{'model':model},timeout); require(status==200 and e.process is not None, 'manual load failed')
        other=second_model
        if other is not None:
            status,_=request_json(g.server_port,'/runtime/load',{'model':other},timeout); require(status==200 and c.status()['model']==other, 'model switch failed')
        status,_=request_json(g.server_port,'/runtime/unload',{},timeout); require(status==200 and e.process is None, 'manual unload failed')
        add('H10',scope='gateway management only; GUI controls not tested',second_model_tested=other is not None)
    except BaseException as exc:
        cases.append({'id':phase,'result':'FAIL','at':now(),'error_class':type(exc).__name__})
        # No exception messages in the receipt: they may contain local paths/argv.
    finally:
        stop.set()
        if x is not None: x.join(timeout=2)
        if g is not None: g.shutdown(); g.server_close()
        if t is not None: t.join(timeout=2)
        try:
            # The client has closed its HTTP connection; allow its owner to complete cleanup.
            deadline=time.monotonic()+45
            while c.status()['state'] in ('loading','generating','unloading') and time.monotonic()<deadline: time.sleep(.1)
            if e.unresolved_ownership: raise RuntimeError('unresolved ownership; manual inspection required')
            c.unload()
            add('H12',scope='normal idle/failed-case cleanup only',final_state=c.status()['state'])
        except BaseException as exc:
            cases.append({'id':'H12','result':'FAIL','error_class':type(exc).__name__,'at':now()})
        receipt['final_state']=c.status()['state']; receipt['cleanup_confirmed_by_controller']=e.process is None and not e.unresolved_ownership
        receipt['gpu_final']=gpu_snapshot()
        for id in ('H07','H08','H09','H11'):
            cases.append({'id':id,'result':'BLOCKED','reason':'requires targeted observed phase or actual LM Studio interaction'})
        receipt['physical_vram_gate']='UNVERIFIED: inspect samples and ownership; no automatic global-memory pass'
        receipt['lmstudio_gui_gate']='UNVERIFIED'


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',type=Path,required=True); p.add_argument('--model',required=True); p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--run',action='store_true',help='explicitly launch configured disposable Colibri model; ensure no competing GPU workloads')
    p.add_argument('--check-sdk',action='store_true',help='typecheck using already installed dependencies; never install packages')
    p.add_argument('--node',type=Path,help='explicit installed Node executable; no PATH changes')
    p.add_argument('--second-model',help='explicitly opt in to switching to a second configured model')
    p.add_argument('--ttl',type=float,default=15,help='temporary live acceptance TTL in seconds; config is not edited')
    a=p.parse_args(argv); receipt={'schema':1,'created_at':now(),'mode':'LIVE' if a.run else 'PREFLIGHT','platform':platform.platform(),'python':platform.python_version(),'model':a.model,'cases':[]}
    # Never overwrite prior evidence.
    with a.receipt.open('x',encoding='utf-8') as out:
        try:
            cfg=json.loads(a.config.read_text(encoding='utf-8')); validate_config(cfg,a.model)
            if a.second_model is not None and (a.second_model == a.model or a.second_model not in cfg['models']): raise ValueError('invalid second model')
            if not 0<a.ttl<=180: raise ValueError('TTL must be positive and no more than 180 seconds')
            receipt['preflight']={'gateway_port':cfg['gateway_port'],'engine_port':cfg['engine_port'],'ports_free':all(free_port(cfg[k]) for k in ('engine_port','gateway_port')),'gpu':gpu_snapshot(),'sdk':sdk_check(a.check_sdk,a.node)}
            if a.run: run_live(cfg,a.model,a.ttl,receipt,a.second_model)
        except BaseException as exc:
            receipt['preflight_error_class']=type(exc).__name__
        finally:
            receipt['finished_at']=now(); json.dump(receipt,out,indent=2); out.write('\n')
    print('Receipt:',a.receipt)
    failed=bool(receipt.get('preflight_error_class')) or not receipt.get('preflight',{}).get('ports_free',False) or any(c['result']=='FAIL' for c in receipt['cases'])
    if a.check_sdk and receipt.get('preflight',{}).get('sdk',{}).get('typecheck')!='PASS': failed=True
    return 1 if failed else 0


if __name__=='__main__': sys.exit(main())
