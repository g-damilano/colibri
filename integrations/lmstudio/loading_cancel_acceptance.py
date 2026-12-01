"""Opt-in single real Colibri loading-cancellation probe. No GUI or fake delay.

Disconnect only after observing loading, real owned descendants and memory.
Keep unavailable/late phase observations as HOLD, not successful loading aborts.
"""
import argparse
import json
from pathlib import Path
import select
import socket
import threading
import time
from gateway import Gateway
from lifecycle import Controller
from host_acceptance import (ObservedEngine, body_for, descendants, free_port,
                             now, process_table, surviving_identities,
                             validate_config)
from idle_acceptance import global_memory
from windows_memory import owned_memory


def loading_window(status, ready_seen, response_available):
    return (status.get('state') == 'loading' and not ready_seen
            and not response_available)


def has_owned_gpu_allocation(sample):
    return any(row.get('owned_identity_present') is True
               and (row.get('dedicated_counter_bytes') or 0) > 0
               for row in sample.get('processes', []))


def qualified_stop(entries):
    return bool(entries and entries[0].get('cancel_event_observed') is True
                and entries[0].get('ready_seen') is False
                and entries[0].get('controller_state') == 'loading'
                and entries[0].get('seconds_after_disconnect') is not None
                and entries[0]['seconds_after_disconnect'] >= 0)


def run(cfg, model, receipt):
    validate_config(cfg, model)
    if not all(free_port(cfg[key]) for key in ('gateway_port', 'engine_port')):
        raise RuntimeError('test port occupied; no adoption')
    engine = controller = gateway = listener = client = None
    owned = {}
    abort_at = None
    ready_seen = threading.Event()
    cancel_signal = None
    receipt['memory_samples'] = []
    receipt['stop_entries'] = []

    class LoadingObservedEngine(ObservedEngine):
        def ready(self, name):
            result = super().ready(name)
            if result:
                ready_seen.set()
            return result

        def start_cancellable(self, name, cancelled):
            nonlocal cancel_signal
            cancel_signal = cancelled
            return super().start_cancellable(name, cancelled)

        def stop(self):
            if self.process is not None:
                entered = time.monotonic()
                cancelled_at_entry = bool(cancel_signal and cancel_signal.is_set())
                ready_at_entry = ready_seen.is_set()
                state_at_entry = controller.status()['state']
                current = descendants(process_table(), self.process.pid)
                if current:
                    owned.update(current)
                receipt['stop_entries'].append({
                    'at': now(), 'controller_state': state_at_entry,
                    'cancel_event_observed': cancelled_at_entry,
                    'ready_seen': ready_at_entry,
                    'seconds_after_disconnect': round(entered-abort_at, 6)
                    if abort_at is not None else None})
                if owned:
                    receipt['memory_samples'].append({
                        'phase': 'before_owned_stop', 'at': now(),
                        'owned_memory': owned_memory(owned), 'global_gpu_mib': global_memory()})
            return super().stop()

    def response_available():
        readable, _, _ = select.select([client], [], [], 0)
        return bool(readable and client.recv(1, socket.MSG_PEEK))

    try:
        receipt['gpu_before'] = global_memory()
        engine = LoadingObservedEngine(cfg)
        controller = Controller(cfg['models'], engine, cfg.get('idle_ttl', 180))
        receipt['engine_starts_completed'] = engine.starts
        receipt['engine_stops'] = engine.stops
        gateway = Gateway(('127.0.0.1', cfg['gateway_port']), controller, engine)
        listener = threading.Thread(target=gateway.serve_forever,
                                    kwargs={'poll_interval': .1}, daemon=True)
        listener.start()
        client = socket.create_connection(('127.0.0.1', gateway.server_port), timeout=2)
        body = json.dumps(body_for(model)).encode()
        sent_at = time.monotonic()
        client.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n'
                       b'Content-Type: application/json\r\nContent-Length: '+
                       str(len(body)).encode()+b'\r\n\r\n'+body)
        deadline = sent_at+min(cfg.get('startup_timeout', 180), 30)
        qualified = False
        while time.monotonic() < deadline:
            status = controller.status()
            if status['state'] in ('fault', 'generating') or ready_seen.is_set():
                break
            if engine.process is not None and status['state'] == 'loading':
                current = descendants(process_table(), engine.process.pid)
                if current:
                    owned.update(current)
                if len(owned) >= 2:
                    memory = owned_memory(owned)
                    receipt['memory_samples'].append({
                        'phase': 'loading_candidate', 'at': now(),
                        'seconds_since_request': round(time.monotonic()-sent_at, 6),
                        'owned_memory': memory, 'global_gpu_mib': global_memory()})
                    status = controller.status()
                    available = response_available()
                    window = loading_window(status, ready_seen.is_set(), available)
                    if window and has_owned_gpu_allocation(memory):
                        receipt['phase_at_disconnect'] = {
                            'at': now(), 'controller': status,
                            'ready_seen': ready_seen.is_set(),
                            'response_bytes_available': available,
                            'seconds_since_request': round(time.monotonic()-sent_at, 6),
                            'real_owned_identity_count': len(owned)}
                        qualified = True
                        break
                    if not window:
                        break
            threading.Event().wait(.05)
        # Close this one test-owned connection even on an unqualified phase;
        # never relabel a later cancellation as a loading-cancellation PASS.
        abort_at = time.monotonic()
        client.shutdown(socket.SHUT_RDWR)
        client.close()
        client = None
        receipt['qualified_loading_disconnect'] = qualified
        if not qualified:
            receipt['phase_result'] = 'HOLD: no loading window with owned GPU allocation established'
        deadline = abort_at+60
        transitions = receipt['post_disconnect_states'] = []
        previous = None
        while time.monotonic() < deadline:
            state = controller.status()['state']
            if state != previous:
                transitions.append({'state': state, 'at': now(),
                    'seconds_after_disconnect': round(time.monotonic()-abort_at, 6)})
                previous = state
            if state == 'fault':
                raise RuntimeError('cleanup fault; do not restart')
            if state == 'unloaded' and engine.process is None:
                receipt['unloaded_after_disconnect_s'] = round(time.monotonic()-abort_at, 6)
                break
            threading.Event().wait(.05)
        else:
            raise TimeoutError('owned cancellation cleanup unconfirmed after 60 seconds')
        if not owned:
            raise RuntimeError('owned identities unavailable')
        survivors = surviving_identities(owned, process_table())
        receipt['owned_identities'] = owned
        receipt['surviving_owned_identities'] = survivors
        if survivors is None or survivors:
            raise RuntimeError('owned identity release unconfirmed')
        receipt['memory_samples'].append({'phase': 'after_cleanup', 'at': now(),
            'owned_memory': owned_memory(owned), 'global_gpu_mib': global_memory()})
        receipt['cancel_event_observed'] = bool(cancel_signal and cancel_signal.is_set())
        receipt['ready_seen_at_end'] = ready_seen.is_set()
        if (qualified and receipt['cancel_event_observed'] and not ready_seen.is_set()
                and qualified_stop(receipt['stop_entries'])
                and all(row['observed_survivors'] == [] for row in engine.stops)
                and engine.stops and free_port(cfg['engine_port'])):
            receipt['loading_cancel_result'] = 'PASS_SCOPED'
    except Exception as exc:
        receipt['failure_class'] = type(exc).__name__
    finally:
        if client is not None:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            client.close()
        if gateway is not None:
            gateway.begin_shutdown()
            gateway.shutdown()
            gateway.server_close()
            receipt['requests_drained'] = gateway.drain_requests(45)
        if listener is not None:
            listener.join(2)
        if owned:
            receipt['owned_identities'] = dict(owned)
        if controller is not None:
            status = controller.status()
            if status['state'] == 'fault' or engine.unresolved_ownership:
                receipt['cleanup_hold'] = 'Do not restart or retry cleanup without ownership inspection'
            else:
                try:
                    controller.unload()
                except Exception as exc:
                    receipt['cleanup_error_class'] = type(exc).__name__
            receipt['final_state'] = controller.status()
            receipt['cleanup_confirmed_by_controller'] = (
                engine.process is None and not engine.unresolved_ownership
                and controller.status()['state'] == 'unloaded')
        receipt['test_ports_free_after'] = {
            key: free_port(cfg[key]) for key in ('gateway_port', 'engine_port')}
        receipt['gpu_after'] = global_memory()
        receipt['memory_scope'] = 'Owned WDDM allocations and working sets plus global GPU usage; not exclusive private physical-byte accounting.'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    receipt = {'scope': 'one actual API loading cancellation; not GUI/prefill/decode/shutdown',
               'mode': 'LIVE' if args.run else 'PREFLIGHT', 'created_at': now()}
    with args.receipt.open('x', encoding='utf-8') as output:
        try:
            cfg = json.loads(args.config.read_text(encoding='utf-8'))
            validate_config(cfg, args.model)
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
        ok &= (receipt.get('loading_cancel_result') == 'PASS_SCOPED'
               and receipt.get('cleanup_confirmed_by_controller') is True
               and receipt.get('requests_drained') is True
               and all(receipt.get('test_ports_free_after', {}).values()))
    print(json.dumps({key: receipt.get(key) for key in (
        'loading_cancel_result', 'phase_result', 'phase_at_disconnect',
        'unloaded_after_disconnect_s', 'surviving_owned_identities',
        'cleanup_confirmed_by_controller', 'failure_class', 'cleanup_hold')}))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
