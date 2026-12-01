"""Opt-in native LM Studio regression. No settings overrides or downloads.

Use an exact existing model key, an installed lms executable and a private
key file. The runner creates a unique instance and unloads only that identifier.
It records stream completion metrics, never generated text or credentials.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time
import urllib.request
import uuid


def now():
    return datetime.now(timezone.utc).isoformat()


def instances(rows):
    return {v['id'] for row in rows for v in row.get('loaded_instances', [])}


def native_stream(base, key, identifier):
    body = {'model': identifier, 'messages': [{'role': 'user', 'content':
            'Reply with one short greeting.'}], 'stream': True,
            'max_tokens': 32, 'temperature': 0, 'top_p': 1}
    request = urllib.request.Request(base+'/v1/chat/completions',
        data=json.dumps(body).encode(), headers={'Authorization': 'Bearer '+key,
        'Content-Type': 'application/json'})
    start = time.monotonic()
    first = None
    chunks = 0
    done = finish = False
    with urllib.request.urlopen(request, timeout=120) as response:
        if response.status != 200 or 'text/event-stream' not in response.headers.get('Content-Type', ''):
            raise RuntimeError('native stream did not return successful SSE')
        for raw in response:
            if time.monotonic()-start > 120:
                raise TimeoutError('native inference observation deadline')
            if not raw.startswith(b'data:'):
                continue
            data = raw[5:].strip()
            if data == b'[DONE]':
                done = True
                continue
            event = json.loads(data)
            if event.get('error'):
                raise RuntimeError('native SSE error')
            for choice in event.get('choices', []):
                delta = choice.get('delta') or {}
                if delta.get('content') or delta.get('reasoning_content'):
                    chunks += 1
                    if first is None:
                        first = time.monotonic()-start
                finish |= choice.get('finish_reason') is not None
    if not (done and finish and chunks):
        raise RuntimeError('native stream lacks output/terminal evidence')
    return {'first_output_s': round(first, 6),
            'total_s': round(time.monotonic()-start, 6),
            'output_chunks': chunks, 'done': done, 'finish': finish}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--lms', type=Path, required=True)
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    base = 'http://127.0.0.1:1234'
    key = args.key_file.read_text(encoding='utf-8-sig').strip()
    if not key or '\n' in key or '\r' in key:
        raise ValueError('expected a single credential in the private key file')
    identifier = 'colibri-native-regression-'+uuid.uuid4().hex
    receipt = {'scope': 'native LM Studio API regression; not GUI or Colibri parity',
               'started_at': now(), 'mode': 'LIVE' if args.run else 'PREFLIGHT',
               'test_identifier': identifier,
               'native_model_key_sha256': hashlib.sha256(args.model.encode()).hexdigest(),
               'settings_overrides_supplied': False, 'cases': []}

    def models():
        request = urllib.request.Request(base+'/api/v1/models',
                    headers={'Authorization': 'Bearer '+key})
        with urllib.request.urlopen(request, timeout=15) as response:
            return json.load(response)['models']

    def cli(*argv):
        result = subprocess.run([str(args.lms), *argv], capture_output=True,
                                timeout=180, check=False)
        # Do not persist raw CLI output: it can contain local paths/model keys.
        if result.returncode:
            raise RuntimeError('native CLI operation failed')

    def runtimes():
        result = subprocess.run([str(args.lms), 'runtime', 'ls'], capture_output=True,
                                timeout=30, check=True)
        return hashlib.sha256(result.stdout).hexdigest()

    # Reserve the new receipt before any live operation; never overwrite evidence.
    with args.receipt.open('x', encoding='utf-8') as output:
        attempted = False
        try:
            rows = models()
            if instances(rows):
                raise RuntimeError('native models already loaded; no eviction authorized')
            selected = [row for row in rows if row['key'] == args.model and row['type'] == 'llm']
            if len(selected) != 1:
                raise ValueError('exact existing LLM key required')
            row = selected[0]
            receipt['model'] = {k: row.get(k) for k in
                               ('architecture', 'format', 'size_bytes', 'quantization')}
            before = runtimes()
            receipt['runtime_listing_before_sha256'] = before
            receipt['catalogue_count_before'] = len(rows)
            if args.run:
                if instances(models()):
                    raise RuntimeError('native ownership changed before load')
                attempted = True
                start = time.monotonic()
                cli('load', args.model, '--identifier', identifier, '--yes')
                receipt['load_elapsed_s'] = round(time.monotonic()-start, 6)
                loaded = models()
                owned = [i for r in loaded if r['key'] == args.model
                         for i in r.get('loaded_instances', []) if i['id'] == identifier]
                if len(owned) != 1:
                    raise RuntimeError('unique test instance not confirmed')
                receipt['instance_config'] = owned[0].get('config')
                for label in ('native_first', 'native_warm'):
                    receipt['cases'].append({'id': label, 'result': 'PASS',
                                            **native_stream(base, key, identifier)})
        except Exception as exc:
            receipt['failure_class'] = type(exc).__name__
        finally:
            if attempted:
                try:
                    # Never use --all or unload a pre-existing instance.
                    if identifier in instances(models()):
                        cli('unload', identifier)
                    receipt['test_instance_absent_after'] = identifier not in instances(models())
                except Exception as exc:
                    receipt['cleanup_error_class'] = type(exc).__name__
            try:
                after = models()
                receipt['loaded_instances_after'] = len(instances(after))
                receipt['catalogue_count_after'] = len(after)
                receipt['runtime_listing_after_sha256'] = runtimes()
                receipt['runtime_listing_unchanged'] = receipt.get(
                    'runtime_listing_before_sha256') == receipt['runtime_listing_after_sha256']
            except Exception as exc:
                receipt['postcheck_error_class'] = type(exc).__name__
            receipt['finished_at'] = now()
            json.dump(receipt, output, indent=2)
            output.write('\n')
    passed = not any(k.endswith('error_class') or k == 'failure_class' for k in receipt)
    if args.run:
        passed &= (len(receipt['cases']) == 2 and receipt.get('test_instance_absent_after') is True
                   and receipt.get('runtime_listing_unchanged') is True)
    print(json.dumps({'result': 'PASS_SCOPED' if passed else 'HOLD_OR_FAIL',
                      'cases': receipt['cases'],
                      'test_instance_absent_after': receipt.get('test_instance_absent_after'),
                      'runtime_listing_unchanged': receipt.get('runtime_listing_unchanged')}))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
