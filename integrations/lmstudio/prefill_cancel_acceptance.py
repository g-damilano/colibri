"""One opt-in native-reading or native-writing API cancellation experiment.

Default: the original silent-prefill gate. --phase decode requires native writing
and positive output evidence. Preload the real model and use a bounded public prompt.
No inference delay injection, model/setting mutation or GUI automation.
"""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
from pathlib import Path
import select
import socket
import threading
import time
from gateway import Gateway
from lifecycle import Controller
from host_acceptance import (ObservedEngine, descendants, free_port, now,
                             process_table, request_json, surviving_identities,
                             validate_config)
from idle_acceptance import global_memory
from loading_cancel_acceptance import has_owned_gpu_allocation
from windows_memory import owned_memory


def controlled_prompt():
    rows = [f'Row {i:06d}: amber birch cedar delta elm flint granite hazel.'
            for i in range(2048)]
    return ('Read the following nonprivate test records. After the last record, '
            'reply only with a short greeting.\n'+'\n'.join(rows)+'\nEnd of records.')


def decode_prompt():
    return ('Write a numbered list of 200 distinct simple household objects, '
            'one item per line. Continue the list without commentary.')


class StreamEvidence:
    """Bounded HTTP/SSE parser retaining counters, never generated content."""
    def __init__(self):
        self.lock = threading.Lock()
        self.buffer = b''
        self.headers = False
        self.values = {'http_status': None, 'sse': False, 'role_events': 0,
                       'output_fragments': 0, 'terminal': False, 'error': False}

    def snapshot(self):
        with self.lock:
            return dict(self.values)

    def feed(self, chunk):
        with self.lock:
            self.buffer += chunk
            if len(self.buffer) > 65536:
                self.values['error'] = True
                self.buffer = b''
                return
            if not self.headers:
                if b'\r\n\r\n' not in self.buffer:
                    return
                head, self.buffer = self.buffer.split(b'\r\n\r\n', 1)
                self.headers = True
                try:
                    self.values['http_status'] = int(head.split(b'\r\n', 1)[0].split()[1])
                    self.values['sse'] = b'text/event-stream' in head.lower()
                except (ValueError, IndexError):
                    self.values['error'] = True
            while b'\n' in self.buffer:
                line, self.buffer = self.buffer.split(b'\n', 1)
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    self.values['terminal'] = True
                    continue
                try:
                    event = json.loads(data)
                    if event.get('error'):
                        self.values['error'] = True
                    for choice in event.get('choices', []):
                        delta = choice.get('delta') or {}
                        if delta.get('role') == 'assistant':
                            self.values['role_events'] += 1
                        if (delta.get('content') or delta.get('reasoning_content')
                                or delta.get('tool_calls')):
                            self.values['output_fragments'] += 1
                        if choice.get('finish_reason') is not None:
                            self.values['terminal'] = True
                except (ValueError, AttributeError, TypeError):
                    self.values['error'] = True


def prefill_window(controller, native, stream):
    live = native.get('live', [])
    if len(live) != 1:
        return False
    row = live[0]
    return (controller.get('state') == 'generating' and controller.get('active') == 1
            and native.get('http_status') == 200 and native.get('status') == 'ok'
            and row.get('state') == 'reading'
            and type(row.get('prompt_tokens')) is int and row['prompt_tokens'] >= 4096
            and row.get('tokens') == 0 and (row.get('read_s') or 0) >= .05
            and stream.get('http_status') == 200 and stream.get('sse') is True
            and stream.get('role_events', 0) > 0
            and stream.get('output_fragments') == 0 and stream.get('terminal') is False
            and stream.get('error') is False)


def qualified_prefill_stop(entries, stream):
    if not entries:
        return False
    entry = entries[0]
    writing = any(row.get('state') == 'writing' or (row.get('tokens') or 0) > 0
                  for item in entries for row in item.get('native_at_stop', {}).get('live', []))
    return (entry.get('cancel_event_observed') is True
            and entry.get('controller', {}).get('active') == 1
            and entry.get('controller', {}).get('state') == 'unloading'
            and entry.get('seconds_after_disconnect') is not None
            and entry['seconds_after_disconnect'] >= 0 and not writing
            and stream.get('output_fragments') == 0 and stream.get('terminal') is False
            and stream.get('error') is False)


def decode_window(controller, native, stream):
    live = native.get('live', [])
    if len(live) != 1:
        return False
    row = live[0]
    return (controller.get('state') == 'generating' and controller.get('active') == 1
            and native.get('http_status') == 200 and native.get('status') == 'ok'
            and row.get('state') == 'writing'
            and type(row.get('tokens')) is int and row['tokens'] >= 4
            and type(row.get('prompt_tokens')) is int and row['prompt_tokens'] > 0
            and stream.get('http_status') == 200 and stream.get('sse') is True
            and stream.get('output_fragments', 0) > 0
            and stream.get('terminal') is False and stream.get('error') is False)


def qualified_decode_stop(entries, stream):
    if not entries:
        return False
    entry = entries[0]
    # A cleared native live list can mean a fast acknowledgement. A surviving
    # live record must not contradict the observed writing phase.
    native_live = entry.get('native_at_stop', {}).get('live', [])
    contradiction = any(row.get('state') != 'writing' or (row.get('tokens') or 0) < 4
                        for row in native_live)
    return (entry.get('cancel_event_observed') is True
            and entry.get('controller', {}).get('state') == 'unloading'
            and entry.get('controller', {}).get('active') == 1
            and entry.get('seconds_after_disconnect') is not None
            and entry['seconds_after_disconnect'] >= 0 and not contradiction
            and stream.get('output_fragments', 0) > 0
            and stream.get('terminal') is False and stream.get('error') is False)


def native_reading_snapshot(engine):
    connection = engine.connection(.75)
    try:
        connection.request('GET', '/health', headers=engine.headers())
        response = connection.getresponse()
        raw = json.loads(response.read())
        return {'http_status': response.status, 'status': raw.get('status'),
                'live': [{key: row.get(key) for key in
                          ('state', 'elapsed_s', 'read_s', 'prompt_tokens', 'tokens', 'forwards')}
                         for row in raw.get('live', [])]}
    except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException) as exc:
        return {'unavailable_class': type(exc).__name__}
    finally:
        connection.close()


def run(cfg, model, receipt, phase='prefill'):
    if phase not in ('prefill', 'decode'):
        raise ValueError('unsupported cancellation phase')
    validate_config(cfg, model)
    if not all(free_port(cfg[key]) for key in ('gateway_port', 'engine_port')):
        raise RuntimeError('test port occupied; no adoption')
    engine = controller = gateway = listener = client = reader = None
    reader_stop = threading.Event()
    evidence = StreamEvidence()
    owned = {}
    abort_at = None
    generation_cancelled = None
    receipt['stop_entries'] = []
    receipt['memory_samples'] = []

    class ObservedController(Controller):
        @contextmanager
        def lease(self, name, cancelled=None):
            nonlocal generation_cancelled
            generation_cancelled = cancelled
            with super().lease(name, cancelled):
                yield

    class PrefillObservedEngine(ObservedEngine):
        def stop(self):
            if self.process is not None:
                entered = time.monotonic()
                entry = {'at': now(), 'controller': controller.status(),
                         'cancel_event_observed': bool(
                             generation_cancelled and generation_cancelled.is_set()),
                         'seconds_after_disconnect': round(entered-abort_at, 6)
                         if abort_at is not None else None,
                         'client_stream': evidence.snapshot()}
                entry['native_at_stop'] = native_reading_snapshot(self)
                receipt['stop_entries'].append(entry)
                current = descendants(process_table(), self.process.pid)
                if current:
                    owned.update(current)
                if owned:
                    receipt['memory_samples'].append({'phase': 'before_owned_stop',
                        'at': now(), 'owned_memory': owned_memory(owned),
                        'global_gpu_mib': global_memory()})
            return super().stop()

    def receive():
        try:
            while not reader_stop.is_set():
                readable, _, _ = select.select([client], [], [], .05)
                if readable:
                    chunk = client.recv(8192)
                    if not chunk:
                        return
                    evidence.feed(chunk)
        except (OSError, ValueError, TypeError) as exc:
            if not reader_stop.is_set():
                receipt['reader_error_class'] = type(exc).__name__

    try:
        receipt['gpu_before'] = global_memory()
        engine = PrefillObservedEngine(cfg)
        controller = ObservedController(cfg['models'], engine, cfg.get('idle_ttl', 180))
        receipt['engine_starts'] = engine.starts
        receipt['engine_stops'] = engine.stops
        gateway = Gateway(('127.0.0.1', cfg['gateway_port']), controller, engine)
        listener = threading.Thread(target=gateway.serve_forever,
                                    kwargs={'poll_interval': .1}, daemon=True)
        listener.start()
        status, _ = request_json(gateway.server_port, '/runtime/load', {'model': model},
                                cfg.get('startup_timeout', 180)+10)
        if status != 200 or controller.status()['state'] != 'idle' or not engine.ready(model):
            raise RuntimeError('preloaded model not ready')
        owned = descendants(process_table(), engine.process.pid)
        if not owned:
            raise RuntimeError('owned identities unavailable')
        memory = owned_memory(owned)
        receipt['memory_samples'].append({'phase': 'preloaded', 'at': now(),
            'owned_memory': memory, 'global_gpu_mib': global_memory()})
        if not has_owned_gpu_allocation(memory):
            raise RuntimeError('owned GPU allocation unavailable')
        initial_native = native_reading_snapshot(engine)
        receipt['native_before_request'] = initial_native
        if initial_native.get('status') != 'ok' or initial_native.get('live'):
            raise RuntimeError('native request already active or health unavailable')
        prompt = controlled_prompt() if phase == 'prefill' else decode_prompt()
        output_limit = 32 if phase == 'prefill' else 512
        receipt['requested_phase'] = phase
        receipt['input'] = {'kind': 'deterministic public '+phase+' test',
                           'bytes_utf8': len(prompt.encode()),
                           'sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                           'max_tokens': output_limit, 'temperature': 0, 'top_p': 1}
        body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': prompt}],
                           'stream': True, 'max_tokens': output_limit,
                           'temperature': 0, 'top_p': 1}).encode()
        client = socket.create_connection(('127.0.0.1', gateway.server_port), timeout=2)
        sent_at = time.monotonic()
        client.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n'
                       b'Content-Type: application/json\r\nContent-Length: '+
                       str(len(body)).encode()+b'\r\n\r\n'+body)
        reader = threading.Thread(target=receive, daemon=True)
        reader.start()
        receipt['phase_observations'] = observations = []
        qualified = False
        deadline = sent_at+30
        while time.monotonic() < deadline:
            native = native_reading_snapshot(engine)
            state = controller.status()
            stream = evidence.snapshot()
            observations.append({'at': now(), 'seconds_since_request':
                round(time.monotonic()-sent_at, 6), 'controller': state,
                'native': native, 'client_stream': stream})
            window = prefill_window if phase == 'prefill' else decode_window
            if window(state, native, stream):
                receipt['phase_at_disconnect'] = observations[-1]
                qualified = True
                break
            if ((phase == 'prefill' and stream['output_fragments'])
                    or stream['terminal'] or stream['error']
                    or state['state'] == 'fault'):
                break
            reader_stop.wait(.05)
        abort_at = time.monotonic()
        receipt['qualified_'+phase+'_disconnect'] = qualified
        reader_stop.set()
        client.shutdown(socket.SHUT_RDWR)
        if reader is not None:
            reader.join(2)
            receipt['reader_drained'] = not reader.is_alive()
        client.close()
        client = None
        if not qualified:
            receipt['phase_result'] = 'HOLD: qualified native '+phase+' window not established'
        deadline = abort_at+60
        while time.monotonic() < deadline:
            state = controller.status()['state']
            if state == 'fault':
                raise RuntimeError('cleanup fault; do not restart')
            if state == 'unloaded' and engine.process is None:
                receipt['unloaded_after_disconnect_s'] = round(time.monotonic()-abort_at, 6)
                break
            threading.Event().wait(.05)
        else:
            raise TimeoutError('generation cancellation cleanup unconfirmed after 60 seconds')
        survivors = surviving_identities(owned, process_table())
        receipt['surviving_owned_identities'] = survivors
        if survivors is None or survivors:
            raise RuntimeError('owned process release unconfirmed')
        receipt['memory_samples'].append({'phase': 'after_cleanup', 'at': now(),
            'owned_memory': owned_memory(owned), 'global_gpu_mib': global_memory()})
        receipt['client_stream_after'] = evidence.snapshot()
        entries = receipt['stop_entries']
        stopped = qualified_prefill_stop if phase == 'prefill' else qualified_decode_stop
        if (qualified and stopped(entries, evidence.snapshot())
                and engine.stops and all(row['observed_survivors'] == [] for row in engine.stops)
                and free_port(cfg['engine_port'])):
            receipt[phase+'_cancel_result'] = 'PASS_SCOPED'
    except Exception as exc:
        receipt['failure_class'] = type(exc).__name__
    finally:
        reader_stop.set()
        if client is not None:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            if reader is not None:
                reader.join(2)
                receipt['reader_drained'] = not reader.is_alive()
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
            if controller.status()['state'] == 'fault' or engine.unresolved_ownership:
                receipt['cleanup_hold'] = 'No restart or cleanup retry without ownership inspection'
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--phase', choices=('prefill', 'decode'), default='prefill')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    receipt = {'scope': 'one source-defined native '+args.phase+' API abort; not GUI/shutdown',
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
                run(cfg, args.model, receipt, args.phase)
        except Exception as exc:
            receipt['failure_class'] = type(exc).__name__
        finally:
            receipt['finished_at'] = now()
            json.dump(receipt, output, indent=2)
            output.write('\n')
    ok = not any(key.endswith('error_class') or key == 'failure_class' for key in receipt)
    if args.run:
        ok &= (receipt.get(args.phase+'_cancel_result') == 'PASS_SCOPED'
               and receipt.get('cleanup_confirmed_by_controller') is True
               and receipt.get('requests_drained') is True
               and receipt.get('reader_drained') is True
               and all(receipt.get('test_ports_free_after', {}).values()))
    print(json.dumps({key: receipt.get(key) for key in (
        'prefill_cancel_result', 'decode_cancel_result', 'phase_result', 'phase_at_disconnect',
        'unloaded_after_disconnect_s', 'surviving_owned_identities',
        'cleanup_confirmed_by_controller', 'failure_class', 'cleanup_hold')}))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
