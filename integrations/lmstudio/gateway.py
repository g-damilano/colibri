"""Experimental loopback-only OpenAI gateway. Python 3.11+; no dependencies."""
import argparse
import http.client
import json
import os
import signal
import select
import socket
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Event, Thread, Lock
from pathlib import Path
from lifecycle import Controller, Busy, UnknownModel, RuntimeFault, RequestCancelled
from profile_env import engine_environment

class ProcessEngine:
    def __init__(self, cfg):
        self.cfg=cfg; self.port=cfg['engine_port']; self.process=None
    def connection(self, timeout=None):
        return http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout or self.cfg.get('request_timeout', 900))
    def ready(self, model):
        if self.process is None or self.process.poll() is not None: return False
        c=self.connection(2)
        try:
            c.request('GET','/v1/models',headers=self.headers()); r=c.getresponse()
            return r.status==200 and any(x.get('id')==model for x in json.loads(r.read()).get('data',[]))
        except (OSError, ValueError, http.client.HTTPException): return False
        finally: c.close()
    def headers(self):
        key=os.environ.get('COLI_API_KEY'); return {'Authorization':f'Bearer {key}'} if key else {}
    def start(self, model):
        self.start_cancellable(model,Event())
    def start_cancellable(self, model, cancelled):
        if cancelled.is_set(): raise RequestCancelled()
        with socket.socket() as s:
            # POSIX TIME_WAIT from a stopped owned listener must not prevent a switch.
            # Do not use SO_REUSEADDR on Windows: its bind semantics differ.
            if os.name!='nt': s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try: s.bind(('127.0.0.1',self.port))
            except OSError as exc: raise RuntimeError('engine port in use; will not adopt or stop another server') from exc
        spec=self.cfg['models'][model]
        # Explicit argv allowlist from local operator-owned config. No shell or request-supplied command.
        argv=spec['argv']; cwd=spec.get('cwd')
        if not isinstance(argv,list) or not argv or not all(isinstance(x,str) for x in argv): raise ValueError('argv must be a string list')
        if cancelled.is_set(): raise RequestCancelled()
        self.process=subprocess.Popen(argv,cwd=cwd,env=engine_environment(spec.get('env',{})),stdin=subprocess.DEVNULL,start_new_session=(os.name!='nt'),creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0)
        deadline=time.monotonic()+self.cfg.get('startup_timeout',180)
        while time.monotonic()<deadline:
            if cancelled.is_set(): raise RequestCancelled()
            if self.ready(model): return
            if self.process.poll() is not None: raise RuntimeError('engine process exited during startup')
            if cancelled.wait(.25): raise RequestCancelled()
        raise TimeoutError('engine readiness deadline exceeded')
    def stop(self):
        if self.process is None: return
        p=self.process
        if os.name=='nt':
            # Windows process-tree termination requires real-host validation.
            if p.poll() is not None: raise RuntimeError('launcher exited; cannot verify descendant ownership on Windows')
            result=subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True,timeout=15)
            if result.returncode!=0: raise RuntimeError('taskkill did not confirm termination')
        else:
            try: os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: p.wait(timeout=5)
            except subprocess.TimeoutExpired: pass
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
        p.wait(timeout=15)
        # Refuse replacement if the listener persists. This is not proof of VRAM reclamation.
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            with socket.socket() as s:
                if s.connect_ex(('127.0.0.1',self.port))!=0:
                    self.process=None; return
            time.sleep(.2)
        raise RuntimeError('engine listener persists after stop')

class CompletionEvidence:
    """Check bounded transport-level evidence; never rewrite the upstream stream."""
    def __init__(self, sse):
        self.sse=sse; self.done=False; self.line=b''; self.overflow=False
    def feed(self, chunk):
        if not self.sse: return
        for i, part in enumerate(chunk.split(b'\n')):
            if i:
                if not self.overflow and self.line.rstrip(b'\r').strip()==b'data: [DONE]': self.done=True
                self.line=b''; self.overflow=False
            if len(self.line)+len(part)>256:
                self.overflow=True; self.line=b''
            elif not self.overflow: self.line+=part
    def confirmed(self, response):
        return (not self.sse or self.done) and (response.length is None or response.length==0)

class CancellableReadSocket(socket.socket):
    """Poll blocking HTTP reads without leaking polling timeouts into makefile.

    Windows shutdown from another thread need not release a pending recv.
    Keep the handler as the sole lease/cleanup owner and check cancellation
    within each recv_into call, including before HTTP response headers arrive.
    """
    @classmethod
    def adopt(cls, sock, cancelled):
        timeout=sock.gettimeout()
        wrapped=cls(sock.family,sock.type,sock.proto,fileno=sock.detach())
        wrapped.cancelled=cancelled
        wrapped.settimeout(timeout)
        return wrapped

    def recv_into(self, buffer, nbytes=0, flags=0):
        timeout=self.gettimeout()
        deadline=None if timeout is None else time.monotonic()+timeout
        try:
            while True:
                if self.cancelled.is_set(): raise RequestCancelled()
                remaining=None if deadline is None else deadline-time.monotonic()
                if remaining is not None and remaining<=0: raise TimeoutError('upstream read deadline')
                self.settimeout(.1 if remaining is None else min(.1,remaining))
                try: return super().recv_into(buffer,nbytes,flags)
                except TimeoutError:
                    # A polling interval is not the HTTP response deadline.
                    # SocketIO must not see it and mark its buffered file unusable.
                    continue
        finally:
            self.settimeout(timeout)

class DisconnectWatch:
    """Detect a closed local downstream socket, including during silent upstream I/O.

    The gateway handles one HTTP request per connection. Half-close is treated
    as cancellation. Only the handler owns the lifecycle lease and engine stop.
    """
    def __init__(self, downstream, upstream=None):
        self.downstream=downstream; self.upstream=upstream
        self.finished=Event(); self.cancelled=Event(); self.lock=Lock()
        self.thread=Thread(target=self.watch,daemon=True)
    def _interrupt(self):
        if self.upstream is not None:
            try: self.upstream.shutdown(socket.SHUT_RDWR)
            except OSError: pass
    def bind(self, upstream):
        with self.lock:
            self.upstream=upstream
            if self.cancelled.is_set(): self._interrupt()
    def watch(self):
        while not self.finished.is_set():
            try:
                readable,_,_=select.select([self.downstream],[],[],.1)
                if not readable: continue
                if self.downstream.recv(1,socket.MSG_PEEK):
                    if self.finished.wait(.1): return
                    continue
            except (OSError,ValueError): pass
            with self.lock:
                if self.finished.is_set(): return
                self.cancelled.set(); self._interrupt()
            return
    def __enter__(self): self.thread.start(); return self
    def __exit__(self,*args): self.finished.set(); self.thread.join(timeout=1)

class Gateway(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self, address, controller, engine):
        self.controller=controller; self.engine=engine
        self._requests=Condition(); self._connections=set(); self._closing=False
        super().__init__(address,Handler)
    def process_request(self, request, client_address):
        # Register before the worker starts: shutdown must see every admitted socket.
        with self._requests:
            if self._closing:
                self.shutdown_request(request); return
            self._connections.add(request)
        try: super().process_request(request,client_address)
        except BaseException:
            self._forget(request); raise
    def _forget(self, request):
        with self._requests:
            self._connections.discard(request); self._requests.notify_all()
    def process_request_thread(self, request, client_address):
        try: super().process_request_thread(request,client_address)
        finally: self._forget(request)
    def begin_shutdown(self):
        # Close admission before signalling downstream cancellation. Do not stop
        # the engine here: the worker retains the exclusive lifecycle lease.
        with self._requests:
            self._closing=True; connections=tuple(self._connections)
        for connection in connections:
            try: connection.shutdown(socket.SHUT_RDWR)
            except OSError: pass
    def drain_requests(self, timeout):
        with self._requests:
            return self._requests.wait_for(lambda: not self._connections,timeout)

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.0'
    def log_message(self, fmt, *args): pass # no prompt or credential logs
    def reply(self, status, data):
        payload=json.dumps(data).encode(); self.send_response(status); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(payload))); self.end_headers(); self.wfile.write(payload)
    def error(self,status,message): self.reply(status,{'error':{'message':message,'type':'runtime_gateway_error'}})
    def do_GET(self):
        if self.path=='/v1/models': self.reply(200,{'object':'list','data':[{'id':m,'object':'model','owned_by':'colibri'} for m in self.server.controller.models]})
        elif self.path=='/health': self.reply(200,self.server.controller.status())
        else: self.error(404,'unknown route')
    def do_POST(self):
        c=self.server.controller
        started=False
        try:
            if self.headers.get('Origin') or self.headers.get_content_type()!='application/json':
                self.error(403,'local JSON clients only'); return
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=16*1024*1024: self.error(400,'invalid content length'); return
            raw=self.rfile.read(length); body=json.loads(raw)
            if not isinstance(body,dict): self.error(400,'expected JSON object'); return
            if self.path=='/runtime/load':
                with DisconnectWatch(self.connection) as watch: c.load(body.get('model'),watch.cancelled)
                self.reply(200,c.status()); return
            if self.path=='/runtime/unload': c.unload(); self.reply(200,c.status()); return
            if self.path!='/v1/chat/completions': self.error(404,'unknown route'); return
            with DisconnectWatch(self.connection) as watch:
                with c.lease(body.get('model'),watch.cancelled):
                    upstream=None; complete=False
                    try:
                        if watch.cancelled.is_set(): raise RequestCancelled()
                        upstream=self.server.engine.connection()
                        upstream.connect()
                        upstream.sock=CancellableReadSocket.adopt(upstream.sock,watch.cancelled)
                        watch.bind(upstream.sock)
                        if watch.cancelled.is_set(): raise RequestCancelled()
                        headers={'Content-Type':'application/json',**self.server.engine.headers()}
                        upstream.request('POST',self.path,raw,headers); resp=upstream.getresponse()
                        content_type=resp.getheader('Content-Type','application/json')
                        sse=resp.status==200 and ('text/event-stream' in content_type.lower() or body.get('stream') is True)
                        evidence=CompletionEvidence(sse)
                        started=True; self.send_response(resp.status); self.send_header('Content-Type',content_type); self.end_headers()
                        try:
                            while True:
                                chunk=resp.read1(8192)
                                if not chunk: break
                                evidence.feed(chunk)
                                self.wfile.write(chunk); self.wfile.flush()
                            complete=(not watch.cancelled.is_set() and resp.status<500 and evidence.confirmed(resp))
                        finally: resp.close()
                    finally:
                        if upstream is not None: upstream.close()
                        # Retain ownership through cleanup. Never replay the request.
                        if not complete: c.abort_active()
        except (BrokenPipeError, ConnectionResetError, RequestCancelled): pass
        except UnknownModel: self.error(404,'unknown model')
        except Busy: self.error(409,'engine busy; retry after the active operation ends')
        except (ValueError,TypeError): self.error(400,'invalid request')
        except (RuntimeFault,OSError,http.client.HTTPException) as exc:
            if not started:
                try: self.error(503,str(exc))
                except OSError: pass
            else: self.close_connection=True

def main():
    p=argparse.ArgumentParser(); p.add_argument('config',type=Path); a=p.parse_args(); cfg=json.loads(a.config.read_text())
    if cfg['gateway_port']==cfg['engine_port']: raise ValueError('ports must differ')
    engine=ProcessEngine(cfg); controller=Controller(cfg['models'],engine,cfg.get('idle_ttl',180)); server=Gateway(('127.0.0.1',cfg['gateway_port']),controller,engine)
    stop=Event(); listener_done=Event(); requested=False; listener_error=[]
    def expiry():
        while not stop.wait(.5):
            try: controller.expire()
            except RuntimeFault as exc: print(f'Expiry fault: {exc}',flush=True)
    def serve():
        try: server.serve_forever(poll_interval=.1)
        except BaseException as exc: listener_error.append(type(exc).__name__)
        finally: listener_done.set()
    def request_stop(signum, frame):
        # Only change a flag in the main-thread signal handler. Worker threads
        # keep ownership of their request and finish cleanup in normal code.
        nonlocal requested
        requested=True
    signals=[signal.SIGINT,signal.SIGTERM]
    if hasattr(signal,'SIGBREAK'): signals.append(signal.SIGBREAK)
    previous={sig:signal.signal(sig,request_stop) for sig in signals}
    t=Thread(target=expiry,daemon=True); listener=Thread(target=serve,daemon=True)
    t.start(); listener.start()
    print(f'Gateway: http://127.0.0.1:{cfg["gateway_port"]}/v1',flush=True)
    code=0
    try:
        while not requested and not listener_done.wait(.1): pass
        if listener_error:
            print('Listener failed: '+listener_error[0],flush=True); code=1
    finally:
        # Stop new operations, cancel downstream sockets (even in cold load),
        # and wait for worker-owned cleanup before attempting idle unload.
        stop.set(); server.begin_shutdown(); server.shutdown(); server.server_close()
        deadline=time.monotonic()+45
        drained=server.drain_requests(max(0,deadline-time.monotonic()))
        t.join(timeout=max(0,deadline-time.monotonic())); listener.join(timeout=1)
        if not drained or t.is_alive():
            print('Cleanup not confirmed: runtime operation did not drain; inspect owned process before restart',flush=True); code=1
        else:
            try:
                controller.unload()
                if engine.process is not None or controller.status()['state']!='unloaded':
                    raise RuntimeFault('owned process or model remains')
                print('Gateway stopped; owned engine cleanup confirmed by controller',flush=True)
            except (Busy,RuntimeFault) as exc: print(f'Cleanup not confirmed: {exc}',flush=True); code=1
        for sig,handler in previous.items(): signal.signal(sig,handler)
    return code

if __name__=='__main__': raise SystemExit(main())
