"""Offline actual-template comparison; opt-in paired raw-native prompt experiment.

No installed source edits. Never record generated text or private model paths.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
from jinja2.sandbox import ImmutableSandboxedEnvironment
from host_acceptance import (ObservedEngine, body_for, descendants, free_port, now,
                             process_table, request_json, surviving_identities)
from idle_acceptance import global_memory
from windows_memory import owned_memory


EXTRA_THINK = '<think>\n\n</think>\n\n'


def mismatch_only_think(native, shipped):
    return native == shipped+EXTRA_THINK and native != shipped


def output_summary(response, model):
    if response.get('model') != model:
        raise ValueError('incorrect exact response model')
    choices = response.get('choices', [])
    if len(choices) != 1 or not isinstance(choices[0].get('text'), str):
        raise ValueError('one raw text completion required')
    choice = choices[0]
    finish = choice.get('finish_reason')
    if finish not in ('stop', 'length'):
        raise ValueError('terminal stop/length required')
    return {'exact_model': True, 'text_bytes': len(choice['text'].encode('utf-8')),
            'non_whitespace_output': bool(choice['text'].strip()), 'finish_reason': finish,
            'usage': {key: value for key, value in response.get('usage', {}).items()
                      if key in ('prompt_tokens', 'completion_tokens', 'total_tokens')
                      and type(value) is int}}


def filter_summary(text, server):
    """Apply actual installed chat filters to raw output, retaining counts only."""
    content, reasoning = [], []
    splitter = server.ThinkingStreamSplit(reasoning.append, content.append,
        initial_thinking=server.starts_in_reasoning(False, True))
    stops, ignore = server.stop_policy({}, True)
    stop = server.StopFilter(stops, splitter.feed, ignore)
    stop.feed(text)
    stop.finish()
    splitter.finish()
    return {'raw_bytes': len(text.encode()), 'chat_content_bytes': len(''.join(content).encode()),
            'chat_reasoning_bytes': len(''.join(reasoning).encode()),
            'stop_triggered': stop.stopped(),
            'stop_marker_offsets': {marker: text.find(marker) for marker in stops}}


def load_prompts(cfg, model):
    spec = cfg['models'][model]
    argv = spec['argv']
    directory = Path(argv[argv.index('--model')+1])
    native_dir = Path(argv[1]).parent
    # Actual installed module, imported for pure rendering only. No engine load.
    sys.path.insert(0, str(native_dir))
    server = importlib.import_module('openai_server')
    if Path(server.__file__).resolve() != (native_dir/'openai_server.py').resolve():
        raise RuntimeError('unexpected native module origin')
    template_path = directory/'tokenizer_config.json'
    template = json.loads(template_path.read_text(encoding='utf-8'))['chat_template']
    messages = body_for(model)['messages']
    shipped = ImmutableSandboxedEnvironment().from_string(template).render(
        messages=messages, tools=None, add_generation_prompt=True)
    rendered = server.tune_chat_prompt(str(directory), messages[0]['content'])
    if spec.get('env', {}).get('COLI_THINK') not in (None, '0'):
        raise ValueError('probe requires original no-thinking defaults')
    sequences, ignore = server.stop_policy(body_for(model), True)
    report = {
        'native_server_sha256': hashlib.sha256((native_dir/'openai_server.py').read_bytes()).hexdigest(),
        'tokenizer_config_sha256': hashlib.sha256(template_path.read_bytes()).hexdigest(),
        'jinja_version': importlib.import_module('jinja2').__version__,
        'native_arch': server.ARCH, 'native_chat_flavor': server.CHAT_FLAVOR,
        'mismatch_only_extra_think': mismatch_only_think(rendered, shipped),
        'native_prompt_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
        'shipped_prompt_sha256': hashlib.sha256(shipped.encode()).hexdigest(),
        'native_extra_suffix': EXTRA_THINK, 'shipped_generation_suffix': '<|im_start|>assistant\n',
        'native_implicit_stops': list(sequences), 'ignore_leading_stop': ignore}
    return rendered, shipped, report


def paired_run(cfg, model, prompts, receipt, filter_check=False):
    if not all(free_port(cfg[key]) for key in ('gateway_port', 'engine_port')):
        raise RuntimeError('test port occupied; no adoption')
    engine = ObservedEngine(cfg)
    receipt['engine_starts'] = engine.starts
    receipt['engine_stops'] = engine.stops
    owned = {}
    try:
        receipt['gpu_before'] = global_memory()
        engine.start(model)
        owned = descendants(process_table(), engine.process.pid)
        if not owned:
            raise RuntimeError('owned identities unavailable')
        receipt['memory_loaded'] = owned_memory(owned)
        receipt['gpu_loaded'] = global_memory()
        receipt['raw_completions'] = []
        cases = list(zip(('native_rendered_control', 'shipped_template'), prompts))
        if filter_check:
            cases = cases[:1]
        for label, prompt in cases:
            # Raw completions bypass chat's reasoning/tool/implicit-stop filtering.
            # Same engine/settings, no extra EOS/stop overrides or weight changes.
            status, response = request_json(cfg['engine_port'], '/v1/completions', {
                'model': model, 'prompt': prompt, 'stream': False,
                'max_tokens': 32, 'temperature': 0.0, 'top_p': 1.0}, timeout=90)
            if status != 200:
                raise RuntimeError('raw native completion failed')
            receipt['raw_completions'].append({'prompt_case': label, 'http_status': status,
                                               **output_summary(response, model)})
            if filter_check:
                receipt['raw_filter_simulation'] = filter_summary(
                    response['choices'][0]['text'], sys.modules['openai_server'])
        rows = receipt['raw_completions']
        if not filter_check:
            receipt['prompt_suffix_causal_recovery'] = (
                receipt['rendering']['mismatch_only_extra_think']
                and not rows[0]['non_whitespace_output'] and rows[1]['non_whitespace_output'])
    finally:
        engine.stop()
        receipt['owned_identities'] = owned
        receipt['surviving_owned_identities'] = surviving_identities(owned, process_table())
        receipt['gpu_after'] = global_memory()
        receipt['ports_free_after'] = {
            key: free_port(cfg[key]) for key in ('gateway_port', 'engine_port')}
        receipt['cleanup_confirmed'] = (engine.process is None
            and receipt['surviving_owned_identities'] == []
            and all(receipt['ports_free_after'].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--filter-check', action='store_true',
                        help='one control raw request plus actual offline chat-filter simulation')
    args = parser.parse_args()
    receipt = {'scope': 'actual template comparison and optional paired raw-native diagnosis; not switching',
               'created_at': now(), 'mode': 'LIVE' if args.run else 'OFFLINE'}
    with args.receipt.open('x', encoding='utf-8') as output:
        try:
            cfg = json.loads(args.config.read_text(encoding='utf-8'))
            native, shipped, receipt['rendering'] = load_prompts(cfg, args.model)
            if args.run:
                paired_run(cfg, args.model, (native, shipped), receipt, args.filter_check)
        except Exception as exc:
            receipt['failure_class'] = type(exc).__name__
        finally:
            receipt['finished_at'] = now()
            json.dump(receipt, output, indent=2)
            output.write('\n')
    print(json.dumps({key: receipt.get(key) for key in (
        'rendering', 'raw_completions', 'prompt_suffix_causal_recovery', 'raw_filter_simulation',
        'failure_class', 'cleanup_confirmed', 'surviving_owned_identities')}))
    return 0 if (not receipt.get('failure_class') and
                 (not args.run or receipt.get('cleanup_confirmed') is True)) else 1


if __name__ == '__main__':
    raise SystemExit(main())
