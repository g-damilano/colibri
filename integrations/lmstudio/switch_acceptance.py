"""One opt-in A -> B -> A real distinct-weight API switching sequence.

Manual A/B selection, then JIT return to A. No profile mutation, downloads, GUI
input, artificial timing or alias-as-distinct-model acceptance.
"""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import threading
import time
from gateway import Gateway
from lifecycle import Controller
from host_acceptance import (ObservedEngine, body_for, descendants, free_port, now,
                             process_table, request_json, surviving_identities,
                             validate_config)
from idle_acceptance import global_memory
from loading_cancel_acceptance import has_owned_gpu_allocation
from windows_memory import owned_memory


def distinct_inputs(cfg, first, second):
    validate_config(cfg, first)
    validate_config(cfg, second)
    if first == second or set(cfg['models']) != {first, second}:
        raise ValueError('exactly two distinct configured IDs required')
    result = []
    for name in (first, second):
        argv = cfg['models'][name]['argv']
        if argv.count('--model') != 1 or argv.count('--model-id') != 1:
            raise ValueError('explicit model directory and native model-ID required')
        if argv[argv.index('--model-id')+1] != name:
            raise ValueError('native ID must equal exact gateway selection')
        directory = Path(argv[argv.index('--model')+1]).resolve()
        config = directory/'config.json'
        link = directory/'gguf.json'
        descriptor = json.loads(link.read_text(encoding='utf-8'))
        weights = Path(descriptor['gguf']).resolve()
        if descriptor.get('mode') != 'link' or not weights.is_file():
            raise ValueError('existing linked GGUF weights required by this probe')
        with weights.open('rb') as source:
            if source.read(4) != b'GGUF':
                raise ValueError('GGUF header missing')
        result.append((directory, weights, {
            'id': name, 'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
            'descriptor_sha256': hashlib.sha256(link.read_bytes()).hexdigest(),
            'weight_bytes': weights.stat().st_size,
            'weight_full_hash': None,
            'weight_hash_scope': 'Existing path/file-identity/header/size checked, not a full multi-GB weight hash'}))
    if (result[0][0] == result[1][0] or result[0][1] == result[1][1]
            or result[0][1].samefile(result[1][1])):
        raise ValueError('alias pair refused: distinct installed weights required')
    return [row[2] for row in result]


def switch_pass(receipt, first, second):
    phases = receipt.get('completed_phases', [])
    return (receipt.get('unknown_id_refused_without_start') is True
            and [row.get('model') for row in phases] == [first, second, first]
            and all(row.get('native_ids') == [row['model']]
                    and row.get('output', {}).get('exact_event_model') is True
                    and row.get('output', {}).get('output_chunks', 0) > 0
                    and row.get('output', {}).get('done') is True for row in phases)
            and [row['model'] for row in receipt.get('engine_starts', [])] == [first, second, first]
            and len(receipt.get('reclaimed_stops', [])) == 3
            and all(row.get('survivors') == [] for row in receipt['reclaimed_stops'])
            and receipt.get('cleanup_confirmed') is True
            and receipt.get('requests_drained') is True
            and receipt.get('ports_free_after') == {'gateway_port': True, 'engine_port': True}
            and receipt.get('surviving_owned_identities') == [])


def exact_stream(port, model, timeout, diagnostic=None):
    """Consume only counters/timing/model IDs; never persist generated text."""
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    started = time.monotonic()
    output_chunks = 0
    done = finish = False
    first = None
    diagnostic = {} if diagnostic is None else diagnostic
    diagnostic.update({'sse_events': 0, 'output_chunks': 0, 'done': False, 'finish': False,
                       'model_mismatch': False, 'error_event': False})
    try:
        connection.request('POST', '/v1/chat/completions', json.dumps(body_for(model)),
                           {'Content-Type': 'application/json'})
        response = connection.getresponse()
        diagnostic['http_status'] = response.status
        if response.status != 200 or 'text/event-stream' not in response.getheader('Content-Type', ''):
            raise RuntimeError('successful SSE required')
        for line in response:
            if time.monotonic()-started > timeout:
                raise TimeoutError('bounded stream deadline')
            if not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                done = True
                diagnostic['done'] = True
                continue
            event = json.loads(data)
            diagnostic['sse_events'] += 1
            diagnostic['model_mismatch'] |= event.get('model') != model
            diagnostic['error_event'] |= bool(event.get('error'))
            if event.get('error') or event.get('model') != model:
                raise RuntimeError('SSE error or incorrect exact event model')
            for choice in event.get('choices', []):
                delta = choice.get('delta') or {}
                if delta.get('content') or delta.get('reasoning_content'):
                    output_chunks += 1
                    if first is None:
                        first = time.monotonic()-started
                finish |= choice.get('finish_reason') is not None
            diagnostic.update({'output_chunks': output_chunks, 'finish': finish})
        if not (done and finish and output_chunks):
            raise RuntimeError('completed generated output required')
        return {'exact_event_model': True, 'output_chunks': output_chunks,
                'done': done, 'finish': finish, 'first_output_s': round(first, 6),
                'total_s': round(time.monotonic()-started, 6)}
    finally:
        connection.close()


def run(cfg, first, second, receipt, diagnostic_second=False):
    receipt['inputs'] = distinct_inputs(cfg, first, second)
    if not all(free_port(cfg[key]) for key in ('gateway_port', 'engine_port')):
        raise RuntimeError('test port occupied; no adoption')
    owned = {}
    controller = gateway = listener = None
    receipt['reclaimed_stops'] = []
    receipt['completed_phases'] = []

    class SwitchingEngine(ObservedEngine):
        def start_cancellable(self, name, cancelled):
            if self.process is not None or surviving_identities(owned, process_table()) != []:
                raise RuntimeError('previous owned identities unresolved; no next start')
            super().start_cancellable(name, cancelled)
            current = descendants(process_table(), self.process.pid)
            if not current:
                raise RuntimeError('new engine ownership unavailable')
            owned.update(current)

        def stop(self):
            if self.process is None:
                return super().stop()
            current = descendants(process_table(), self.process.pid)
            if not current:
                raise RuntimeError('stop ownership unavailable; do not adopt')
            owned.update(current)
            entry = {'at': now(), 'owned_identities': current,
                     'before': owned_memory(current), 'gpu_before': global_memory()}
            receipt['reclaimed_stops'].append(entry)
            super().stop()
            entry.update({'after': owned_memory(current), 'gpu_after': global_memory(),
                          'survivors': surviving_identities(current, process_table())})
            if entry['survivors'] != []:
                raise RuntimeError('owned cleanup not confirmed before next load')

    try:
        receipt['gpu_before'] = global_memory()
        engine = SwitchingEngine(cfg)
        receipt['engine_starts'] = engine.starts
        receipt['engine_stops'] = engine.stops
        controller = Controller(cfg['models'], engine, cfg.get('idle_ttl', 180))
        gateway = Gateway(('127.0.0.1', cfg['gateway_port']), controller, engine)
        listener = threading.Thread(target=gateway.serve_forever,
                                    kwargs={'poll_interval': .1}, daemon=True)
        listener.start()
        status, catalogue = request_json(cfg['gateway_port'], '/v1/models')
        if status != 200 or [row['id'] for row in catalogue['data']] != list(cfg['models']):
            raise RuntimeError('gateway catalogue mismatch')
        receipt['catalogue_ids'] = [row['id'] for row in catalogue['data']]
        unknown = first+'-not-configured'
        status, _ = request_json(cfg['gateway_port'], '/runtime/load', {'model': unknown})
        receipt['unknown_id_refused_without_start'] = (
            status == 404 and not engine.starts and controller.status()['state'] == 'unloaded')
        if not receipt['unknown_id_refused_without_start']:
            raise RuntimeError('unknown exact ID was not refused')
        sequence = (second,) if diagnostic_second else (first, second, first)
        for index, model in enumerate(sequence):
            started = time.monotonic()
            mode = 'manual' if index < 2 else 'JIT'
            if mode == 'manual':
                status, _ = request_json(cfg['gateway_port'], '/runtime/load',
                    {'model': model}, min(cfg.get('startup_timeout', 180), 180)+30)
                if status != 200:
                    raise RuntimeError('manual real load/switch failed')
            attempt = {'model': model, 'mode': mode, 'stream_diagnostic': {}}
            receipt.setdefault('phase_attempts', []).append(attempt)
            output = exact_stream(cfg['gateway_port'], model, 240, attempt['stream_diagnostic'])
            deadline = time.monotonic()+5
            while controller.status()['active'] and time.monotonic() < deadline:
                threading.Event().wait(.02)
            state = controller.status()
            native_status, native = request_json(cfg['engine_port'], '/v1/models')
            ids = [row['id'] for row in native['data']]
            if (state['state'] != 'idle' or state['model'] != model or state['fault']
                    or native_status != 200 or ids != [model]
                    or len(engine.starts) != index+1):
                raise RuntimeError('exact selection, warm reuse or new process count mismatch')
            current = descendants(process_table(), engine.process.pid)
            if not current:
                raise RuntimeError('live phase ownership unavailable')
            owned.update(current)
            memory = owned_memory(current)
            if not has_owned_gpu_allocation(memory):
                raise RuntimeError('positive owned GPU allocation required for each selected model')
            receipt['completed_phases'].append({
                'model': model, 'mode': mode, 'at': now(),
                'operation_s_including_observers': round(time.monotonic()-started, 6),
                'controller': state, 'native_ids': ids, 'output': output,
                'owned_identities': current, 'owned_memory': memory, 'global_gpu_mib': global_memory()})
        status, state = request_json(cfg['gateway_port'], '/runtime/unload', {})
        if status != 200 or state['state'] != 'unloaded':
            raise RuntimeError('final explicit unload failed')
    finally:
        if gateway is not None:
            gateway.begin_shutdown()
            gateway.shutdown()
            gateway.server_close()
            receipt['requests_drained'] = gateway.drain_requests(60)
        if listener is not None:
            listener.join(2)
        if controller is not None:
            try:
                controller.unload()
                receipt['final_state'] = controller.status()
                receipt['cleanup_confirmed'] = (
                    engine.process is None and controller.status()['state'] == 'unloaded')
            except Exception as exc:
                receipt['cleanup_error_class'] = type(exc).__name__
        receipt['owned_identities'] = owned
        receipt['surviving_owned_identities'] = surviving_identities(owned, process_table())
        receipt['gpu_after'] = global_memory()
        receipt['ports_free_after'] = {
            key: free_port(cfg[key]) for key in ('gateway_port', 'engine_port')}
    if (diagnostic_second and receipt.get('cleanup_confirmed') is True
            and receipt.get('surviving_owned_identities') == []
            and receipt.get('requests_drained') is True
            and all(receipt['ports_free_after'].values())):
        receipt['diagnostic_result'] = 'SECOND_MODEL_STREAM_PASSED; not switching acceptance'
    elif switch_pass(receipt, first, second):
        receipt['switch_result'] = 'PASS_SCOPED'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--first', required=True)
    parser.add_argument('--second', required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--diagnose-second', action='store_true',
                        help='one bounded second-model stream only; never switching acceptance')
    args = parser.parse_args()
    receipt = {'scope': 'one distinct-weight A/B/A manual and JIT API switching sequence; not GUI',
               'mode': 'LIVE' if args.run else 'PREFLIGHT', 'created_at': now()}
    if args.diagnose_second:
        receipt['scope'] = 'one second-model stream diagnosis; not switching acceptance'
    with args.receipt.open('x', encoding='utf-8') as output:
        try:
            cfg = json.loads(args.config.read_text(encoding='utf-8'))
            receipt['inputs'] = distinct_inputs(cfg, args.first, args.second)
            receipt['ports_available'] = {
                key: free_port(cfg[key]) for key in ('gateway_port', 'engine_port')}
            if not all(receipt['ports_available'].values()):
                raise RuntimeError('test ports occupied')
            if args.run:
                run(cfg, args.first, args.second, receipt, args.diagnose_second)
        except Exception as exc:
            receipt['failure_class'] = type(exc).__name__
        finally:
            receipt['finished_at'] = now()
            json.dump(receipt, output, indent=2)
            output.write('\n')
    print(json.dumps({key: receipt.get(key) for key in (
        'switch_result', 'failure_class', 'cleanup_error_class', 'completed_phases',
        'surviving_owned_identities', 'ports_free_after')}))
    return 0 if (not receipt.get('failure_class') and
                 (not args.run or receipt.get('switch_result') == 'PASS_SCOPED'
                  or (args.diagnose_second and receipt.get('diagnostic_result')))) else 1


if __name__ == '__main__':
    raise SystemExit(main())
