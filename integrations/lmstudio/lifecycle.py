"""Single-engine lifecycle. Reserve transitions before doing blocking engine I/O."""
from contextlib import contextmanager
from threading import RLock
from time import monotonic

class Busy(RuntimeError): pass
class UnknownModel(ValueError): pass
class RuntimeFault(RuntimeError): pass
class RequestCancelled(RuntimeError): pass

class Controller:
    def __init__(self, models, engine, ttl=180, clock=monotonic):
        if ttl < 0: raise ValueError('ttl must be nonnegative; zero disables expiry')
        self.models=tuple(models); self.engine=engine; self.ttl=ttl; self.clock=clock
        self.lock=RLock(); self.model=None; self.active=0; self.last=None; self.fault=None
        self.transition=None; self.target=None

    @staticmethod
    def _check_cancel(cancelled):
        if cancelled is not None and cancelled.is_set(): raise RequestCancelled('request cancelled')

    def _reserve(self, transition, target=None):
        # Caller holds lock. No wait queue: reject competitors while I/O runs.
        if self.active or self.transition: raise Busy('runtime operation in progress')
        self.transition=transition; self.target=target

    def _release(self):
        # Caller holds lock.
        self.transition=None; self.target=None

    def _stop_owned(self):
        # Caller owns the reserved transition or active lease. No lock across I/O.
        try: self.engine.stop()
        except Exception as exc:
            with self.lock: self.fault=f'stop failed: {exc}'
            raise RuntimeFault(self.fault) from exc
        with self.lock: self.model=None; self.last=None; self.fault=None

    def _load_owned(self, model, cancelled):
        self._check_cancel(cancelled)
        if self.model == model and self.engine.ready(model):
            self._check_cancel(cancelled)
            with self.lock: self.last=self.clock()
            return
        if self.model is not None: self._stop_owned()
        self._check_cancel(cancelled)
        with self.lock: self.model=model  # retain identity if cleanup fails
        try:
            self._check_cancel(cancelled)
            if cancelled is not None and hasattr(self.engine,'start_cancellable'):
                self.engine.start_cancellable(model,cancelled)
            else: self.engine.start(model)
            self._check_cancel(cancelled)
            if not self.engine.ready(model): raise RuntimeError('model did not become ready')
            self._check_cancel(cancelled)
        except BaseException as exc:
            self._stop_owned()
            if isinstance(exc,RequestCancelled) or not isinstance(exc,Exception): raise
            raise RuntimeFault(f'load failed: {exc}') from exc
        with self.lock: self.last=self.clock()

    def _acquire(self, model, cancelled, lease):
        with self.lock:
            if model not in self.models: raise UnknownModel(model)
            if self.fault: raise RuntimeFault('explicit unload required after failed cleanup')
            self._check_cancel(cancelled)
            self._reserve('loading',model)
        try:
            self._load_owned(model,cancelled)
            with self.lock:
                # Transition-to-lease is atomic: no competitor can evict the model.
                if lease: self.active=1
        finally:
            with self.lock: self._release()

    def load(self, model, cancelled=None): self._acquire(model,cancelled,False)

    def unload(self):
        with self.lock:
            if self.active or self.transition: raise Busy('runtime operation in progress')
            if self.model is None and not self.fault: return
            self._reserve('unloading')
        try: self._stop_owned()
        finally:
            with self.lock: self._release()

    @contextmanager
    def lease(self, model, cancelled=None):
        self._acquire(model,cancelled,True)
        try: yield
        finally:
            with self.lock:
                self.active=0
                if self.model is not None: self.last=self.clock()

    def abort_active(self):
        """Invalidate the leased engine before releasing an uncertain request."""
        with self.lock:
            if not self.active or self.transition: raise RuntimeFault('no exclusive active request to abort')
            self.transition='unloading'
        try: self._stop_owned()
        finally:
            with self.lock: self._release()

    def expire(self):
        with self.lock:
            if not (self.ttl and self.model is not None and not self.active and not self.transition and not self.fault
                    and self.last is not None and self.clock()-self.last>=self.ttl): return False
            self._reserve('unloading')
        try: self._stop_owned(); return True
        finally:
            with self.lock: self._release()

    def status(self):
        with self.lock:
            state='fault' if self.fault else self.transition or ('generating' if self.active else 'idle' if self.model else 'unloaded')
            return {'state':state,'model':self.model,'target_model':self.target,'active':self.active,'ttl_seconds':self.ttl,'fault':self.fault}
