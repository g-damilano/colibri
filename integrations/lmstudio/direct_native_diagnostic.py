"""One direct-native request equivalent to the retained R24 B gateway request."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from host_acceptance import (ObservedEngine, body_for, descendants, free_port, now,
                             process_table, request_json, surviving_identities)
from idle_acceptance import global_memory
from switch_acceptance import distinct_inputs, exact_stream
from windows_memory import owned_memory


def empty_terminal(value):
    return (value.get('http_status') == 200 and value.get('done') is True
            and value.get('finish') is True and value.get('output_chunks') == 0
            and value.get('sse_events', 0) > 0
            and value.get('model_mismatch') is False and value.get('error_event') is False)


def compare(direct, gateway):
    if empty_terminal(direct) and empty_terminal(gateway):
        return 'EMPTY_COMPLETION_REPRODUCED_WITHOUT_GATEWAY'
    if direct.get('output_chunks', 0) > 0 and empty_terminal(gateway):
        return 'DIRECT_OUTPUT_DIFFERS_FROM_RETAINED_GATEWAY_CASE'
    return 'HOLD: incomplete or non-equivalent stream evidence'


def run(cfg, first, second, reference, receipt):
    receipt['inputs'] = distinct_inputs(cfg, first, second)
    if not all(free_port(cfg[key]) for key in ('gateway_port', 'engine_port')):
        raise RuntimeError('test ports occupied; no adoption')
    prior = reference['phase_attempts'][0]
    if prior['model'] != second or not empty_terminal(prior['stream_diagnostic']):
        raise ValueError('expected retained R24 empty second-model diagnostic')
    receipt['gateway_stream_reference'] = prior['stream_diagnostic']
    receipt['request_body_sha256'] = hashlib.sha256(
        json.dumps(body_for(second)).encode()).hexdigest()
    receipt['request_settings'] = {'max_tokens': 32, 'temperature': 0.0, 'top_p': 1.0,
                                   'stream': True, 'prompt_source': 'unchanged host_acceptance.body_for'}
    engine = ObservedEngine(cfg)
    receipt['engine_starts'] = engine.starts
    receipt['engine_stops'] = engine.stops
    owned = {}
    try:
        receipt['gpu_before'] = global_memory()
        engine.start(second)
        owned = descendants(process_table(), engine.process.pid)
        if not owned:
            raise RuntimeError('owned engine creation identities unavailable')
        status, catalogue = request_json(cfg['engine_port'], '/v1/models')
        receipt['native_catalogue_ids'] = [row['id'] for row in catalogue['data']]
        if status != 200 or receipt['native_catalogue_ids'] != [second]:
            raise RuntimeError('incorrect exact native selection')
        receipt['memory_loaded'] = owned_memory(owned)
        receipt['gpu_loaded'] = global_memory()
        diagnostic = receipt['direct_stream'] = {}
        started = time.monotonic()
        try:
            receipt['stream_output'] = exact_stream(cfg['engine_port'], second, 240, diagnostic)
        except RuntimeError:
            if not empty_terminal(diagnostic):
                raise
            receipt['expected_product_failure'] = 'terminal empty completion; no output accepted'
        receipt['request_observation_s'] = round(time.monotonic()-started, 6)
        receipt['comparison'] = compare(diagnostic, receipt['gateway_stream_reference'])
        receipt['gateway_port_remained_free'] = free_port(cfg['gateway_port'])
    finally:
        engine.stop()
        receipt['owned_identities'] = owned
        receipt['surviving_owned_identities'] = surviving_identities(owned, process_table())
        receipt['memory_after'] = owned_memory(owned) if owned else None
        receipt['gpu_after'] = global_memory()
        receipt['ports_free_after'] = {
            key: free_port(cfg[key]) for key in ('gateway_port', 'engine_port')}
        receipt['cleanup_confirmed'] = (engine.process is None
            and receipt['surviving_owned_identities'] == []
            and all(receipt['ports_free_after'].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--first', required=True)
    parser.add_argument('--second', required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    receipt = {'scope': 'one direct-native diagnosis; not switching acceptance',
               'mode': 'LIVE' if args.run else 'PREFLIGHT', 'created_at': now()}
    with args.receipt.open('x', encoding='utf-8') as output:
        try:
            cfg = json.loads(args.config.read_text(encoding='utf-8'))
            reference_bytes = args.reference.read_bytes()
            receipt['reference_sha256'] = hashlib.sha256(reference_bytes).hexdigest()
            receipt['inputs'] = distinct_inputs(cfg, args.first, args.second)
            if args.run:
                run(cfg, args.first, args.second, json.loads(reference_bytes), receipt)
        except Exception as exc:
            receipt['failure_class'] = type(exc).__name__
        finally:
            receipt['finished_at'] = now()
            json.dump(receipt, output, indent=2)
            output.write('\n')
    ok = not receipt.get('failure_class')
    if args.run:
        ok &= receipt.get('cleanup_confirmed') is True and not receipt.get('comparison', 'HOLD').startswith('HOLD')
    print(json.dumps({key: receipt.get(key) for key in (
        'comparison', 'direct_stream', 'gateway_stream_reference', 'failure_class',
        'surviving_owned_identities', 'cleanup_confirmed', 'ports_free_after')}))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
