"""Opt-in actual 180-second Colibri expiry screening. No GUI or clock shortcut.

Reuses the production gateway/controller/process engine and existing host
instrumentation. Keep the config and original receipt private. Output contains
test-owned identities and memory metrics, never commands or generated content.
"""
import argparse
import json
from pathlib import Path
import threading
import time
from gateway import Gateway
from lifecycle import Controller
from host_acceptance import (ObservedEngine, descendants, free_port, gpu_snapshot,
                             now, process_table, request_json, stream,
                             surviving_identities, validate_config)
from windows_memory import owned_memory


def global_memory():
    return gpu_snapshot()['gpu_index_used_total_mib']


def wait_idle(controller, timeout=5):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        status = controller.status()
        if status['state'] == 'idle' and status['active'] == 0:
            with controller.lock:
                return controller.last
        if status['state'] == 'fault':
            raise RuntimeError('controller fault')
        threading.Event().wait(.05)
    raise TimeoutError('request did not return to idle')


def expiry_boundary_observed(entries):
    return bool(entries and entries[0].get('requested_by_expiry') is True
                and entries[0].get('idle_seconds_at_stop_entry') is not None
                and entries[0]['idle_seconds_at_stop_entry'] >= 180)


def run(cfg, model, receipt):
    # This gate is deliberately not a configurable short-TTL fixture.
    if type(cfg.get('idle_ttl')) is not int or cfg['idle_ttl'] != 180:
        raise ValueError('this experiment requires an actual 180-second profile')
    validate_config(cfg, model)
    if not all(free_port(cfg[k]) for k in ('gateway_port', 'engine_port')):
        raise RuntimeError('test port occupied; no adoption or eviction')
    stop = threading.Event()
    controller = None
    engine = None
    gateway = listener = expiry = None
    owned = None
    stop_started = threading.Event()
    receipt['samples'] = []

    class ExpiryObservedEngine(ObservedEngine):
        def stop(self):
            if self.process is not None:
                # Capture entry BEFORE potentially slow telemetry delays cleanup.
                entered = time.monotonic()
                with controller.lock:
                    last = controller.last
                receipt.setdefault('stop_entries', []).append({
                    'at': now(), 'idle_seconds_at_stop_entry':
                    round(entered-last, 6) if last is not None else None,
                    'requested_by_expiry': not stop.is_set()})
                stop_started.set()
                if owned is not None:
                    receipt['samples'].append({'phase': 'stop_entry',
                        'idle_s': round(entered-last, 6),
                        'owned_memory': owned_memory(owned), 'global_gpu_mib': global_memory()})
            return super().stop()

    def sample(label, completion):
        receipt['samples'].append({'phase': label, 'at': now(),
            'idle_s': round(time.monotonic()-completion, 6),
            'global_gpu_mib': global_memory(), 'owned_memory': owned_memory(owned)})

    try:
        receipt['gpu_before'] = global_memory()
        engine = ExpiryObservedEngine(cfg)
        controller = Controller(cfg['models'], engine, ttl=180)
        receipt['engine_starts'] = engine.starts
        receipt['engine_stops'] = engine.stops
        gateway = Gateway(('127.0.0.1', cfg['gateway_port']), controller, engine)
        listener = threading.Thread(target=gateway.serve_forever,
                    kwargs={'poll_interval': .1}, daemon=True)
        listener.start()

        def expire():
            while not stop.wait(.5):
                try:
                    controller.expire()
                except Exception as exc:
                    receipt['expiry_error_class'] = type(exc).__name__
                    return

        expiry = threading.Thread(target=expire, daemon=True)
        expiry.start()
        receipt['initial_state'] = request_json(gateway.server_port, '/health')[1]
        probe_timeout = min(cfg.get('request_timeout', 900), 120)
        receipt['probe_response_timeout_s'] = probe_timeout
        receipt['cold'] = stream(gateway.server_port, model,
            cfg.get('startup_timeout', 180)+probe_timeout+10)
        wait_idle(controller)
        first_pid = engine.process.pid
        receipt['warm'] = stream(gateway.server_port, model, probe_timeout)
        completion = wait_idle(controller)
        if engine.process is None or engine.process.pid != first_pid or len(engine.starts) != 1:
            raise RuntimeError('warm process reuse not established')
        owned = descendants(process_table(), first_pid)
        if not owned:
            raise RuntimeError('owned process creation identities unavailable')
        receipt['owned_identities'] = owned
        receipt['final_completion_monotonic'] = completion
        receipt['clock'] = 'time.monotonic; no replacement or acceleration'
        sample('loaded_after_warm', completion)
        transitions = receipt['state_transitions'] = []
        previous = None
        near_boundary = False
        deadline = completion+240
        while time.monotonic() < deadline:
            elapsed = time.monotonic()-completion
            state = controller.status()['state']
            if state != previous:
                transitions.append({'state': state, 'idle_s': round(elapsed, 6), 'at': now()})
                previous = state
            if state == 'fault':
                raise RuntimeError('expiry cleanup entered fault')
            if state == 'unloaded':
                receipt['observed_unloaded_idle_s'] = round(elapsed, 6)
                break
            if stop_started.is_set() and receipt['stop_entries'][0]['idle_seconds_at_stop_entry'] < 180:
                raise RuntimeError('early expiry observed')
            if not near_boundary and elapsed >= 170:
                if state != 'idle' or not engine.ready(model):
                    raise RuntimeError('resident model not retained before TTL boundary')
                sample('retained_after_170_seconds', completion)
                near_boundary = True
            stop.wait(.2)
        else:
            raise TimeoutError('180-second expiry did not complete within 240 seconds')
        if not near_boundary or not expiry_boundary_observed(receipt.get('stop_entries')):
            raise RuntimeError('boundary observation missing')
        survivors = surviving_identities(owned, process_table())
        receipt['surviving_owned_identities'] = survivors
        if survivors is None or survivors:
            raise RuntimeError('owned process release unconfirmed')
        if engine.process is not None or not free_port(cfg['engine_port']):
            raise RuntimeError('engine handle/listener release unconfirmed')
        sample('after_expiry', completion)
        receipt['expiry_result'] = 'PASS_SCOPED'
    except Exception as exc:
        receipt['failure_class'] = type(exc).__name__
    finally:
        stop.set()
        if gateway is not None:
            gateway.begin_shutdown()
            gateway.shutdown()
            gateway.server_close()
            drained = gateway.drain_requests(45)
            receipt['requests_drained'] = drained
        if listener is not None:
            listener.join(2)
        if expiry is not None:
            expiry.join(45)
        if controller is not None:
            try:
                if expiry is not None and expiry.is_alive():
                    raise RuntimeError('expiry worker still owns cleanup; no concurrent stop')
                controller.unload()
                receipt['final_state'] = controller.status()
                receipt['cleanup_confirmed_by_controller'] = (
                    engine.process is None and not engine.unresolved_ownership)
            except Exception as exc:
                receipt['cleanup_error_class'] = type(exc).__name__
        receipt['test_ports_free_after'] = {
            key: free_port(cfg[key]) for key in ('gateway_port', 'engine_port')}
        receipt['gpu_after'] = global_memory()
        receipt['physical_memory_scope'] = (
            'GPU-wide nvidia-smi samples and owned WDDM dedicated-allocation counters; '
            'working sets may share pages. Do not equate allocations with exclusive physical residency.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    receipt = {'scope': 'actual API idle expiry; not GUI or native parity',
               'mode': 'LIVE' if args.run else 'PREFLIGHT', 'created_at': now()}
    with args.receipt.open('x', encoding='utf-8') as output:
        try:
            cfg = json.loads(args.config.read_text(encoding='utf-8'))
            validate_config(cfg, args.model)
            if type(cfg.get('idle_ttl')) is not int or cfg['idle_ttl'] != 180:
                raise ValueError('actual 180-second profile required')
            receipt['ports_free_before'] = {
                key: free_port(cfg[key]) for key in ('gateway_port', 'engine_port')}
            if not all(receipt['ports_free_before'].values()):
                raise RuntimeError('occupied test port')
            if args.run:
                run(cfg, args.model, receipt)
        except Exception as exc:
            receipt['failure_class'] = type(exc).__name__
        finally:
            receipt['finished_at'] = now()
            json.dump(receipt, output, indent=2)
            output.write('\n')
    ok = not any(key.endswith('error_class') or key == 'failure_class' for key in receipt)
    if args.run:
        ok &= (receipt.get('expiry_result') == 'PASS_SCOPED'
               and receipt.get('cleanup_confirmed_by_controller') is True
               and receipt.get('final_state', {}).get('state') == 'unloaded'
               and receipt.get('requests_drained') is True
               and all(receipt.get('test_ports_free_after', {}).values()))
    print(json.dumps({'result': 'PASS_SCOPED' if ok else 'HOLD_OR_FAIL',
        'stop_entries': receipt.get('stop_entries'),
        'observed_unloaded_idle_s': receipt.get('observed_unloaded_idle_s'),
        'surviving_owned_identities': receipt.get('surviving_owned_identities'),
        'cleanup_confirmed_by_controller': receipt.get('cleanup_confirmed_by_controller')}))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
