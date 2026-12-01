"""One Windows launch_session.py shutdown during confirmed real decode.

Use a separate private SDK project copy. Keep the client connected until the
supervisor is signalled. No console broadcast, force-kill or GUI input.
"""
import argparse
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import threading
import time
from gateway import ProcessEngine
from host_acceptance import (descendants, free_port, now, process_table,
                             request_json, surviving_identities, validate_config)
from idle_acceptance import global_memory
from launch_session import inspect
from loading_cancel_acceptance import has_owned_gpu_allocation
from prefill_cancel_acceptance import (StreamEvidence, decode_prompt, decode_window,
                                       native_reading_snapshot)
from windows_memory import owned_memory


def session_roles(table, holder_pid, supervisor_pid, gateway_pid):
    """Require the actual gateway and sole watcher as supervisor direct children."""
    if table is None:
        raise RuntimeError('process table unavailable')
    owned = descendants(table, holder_pid)
    if not owned or supervisor_pid not in owned or gateway_pid not in owned:
        raise RuntimeError('session ownership graph not established')
    children = [pid for pid, (parent, _) in table.items() if parent == supervisor_pid]
    if len(children) != 2 or gateway_pid not in children:
        raise RuntimeError('gateway/watcher direct-child graph not established')
    watcher_pid = next(pid for pid in children if pid != gateway_pid)
    return {'holder': holder_pid, 'supervisor': supervisor_pid,
            'gateway': gateway_pid, 'watcher': watcher_pid}


def shutdown_qualified(receipt):
    return (receipt.get('decode_phase_confirmed') is True
            and receipt.get('signal', {}).get('sent') is True
            and receipt['signal'].get('broadcast') is False
            and receipt.get('session_exit') == 0
            and receipt.get('server_closed_stream') is True
            and receipt.get('client_kept_open_at_signal') is True
            and receipt.get('reader_drained') is True
            and receipt.get('stream_after', {}).get('terminal') is False
            and receipt.get('surviving_owned_identities') == []
            and receipt.get('ports_free_after') == {'gateway_port': True, 'engine_port': True})


def listener_pid(port):
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive',
        '-Command', f"@(Get-NetTCPConnection -State Listen -LocalPort {int(port)}).OwningProcess | ConvertTo-Json -Compress"],
        capture_output=True, text=True, timeout=15, check=True)
    value = json.loads(result.stdout)
    if type(value) is not int or value <= 0:
        raise RuntimeError('single owned gateway listener not established')
    return value


def run(config, cfg, model, project, node, receipt_path, receipt):
    if os.name != 'nt':
        raise RuntimeError('Windows host experiment only')
    control = Path(__file__).with_name('windows_session_control.py').resolve()
    metadata = receipt_path.with_suffix('.control.json')
    log_path = receipt_path.with_suffix('.session.log')
    if metadata.exists() or log_path.exists():
        raise FileExistsError('control/log evidence already exists')
    if (Path.home()/'.lmstudio/extensions/plugins/local/colibri-runtime').exists():
        raise RuntimeError('persistent test plugin identity already in use')
    holder = client = reader = None
    reader_stop = threading.Event()
    evidence = StreamEvidence()
    owned = {}
    roles = None
    signal_attempted = False

    def signal_session():
        nonlocal signal_attempted
        if signal_attempted:
            raise RuntimeError('do not retry an uncertain signal')
        table = process_table()
        if (table is None or not roles or any(
                pid not in table or table[pid][1] != owned[pid] for pid in roles.values())):
            raise RuntimeError('owned role creation identities changed; no signal')
        signal_attempted = True
        if receipt.get('decode_phase_confirmed'):
            _, state = request_json(cfg['gateway_port'], '/health', timeout=.5)
            native = native_reading_snapshot(ProcessEngine(cfg))
            stream = evidence.snapshot()
            receipt['immediately_before_signal'] = {
                'at': now(), 'controller': state, 'native': native, 'client_stream': stream}
            if not decode_window(state, native, stream):
                receipt['decode_phase_confirmed'] = False
        started = time.monotonic()
        result = subprocess.run([sys.executable, str(control), '--signal',
            '--console-pid', str(roles['holder']), '--group-pid', str(roles['supervisor'])],
            capture_output=True, text=True, timeout=10)
        receipt['signal_control_elapsed_s'] = round(time.monotonic()-started, 6)
        receipt['signal_helper_exit'] = result.returncode
        response = json.loads(result.stdout)
        receipt['signal'] = response
        receipt['signal_control_started_monotonic'] = started
        if result.returncode != 0 or response.get('sent') is not True:
            raise RuntimeError('targeted supervisor signal unconfirmed; no broadcast fallback')

    def receive():
        try:
            while not reader_stop.is_set():
                readable, _, _ = select.select([client], [], [], .05)
                if readable:
                    data = client.recv(8192)
                    if not data:
                        receipt['server_closed_stream'] = True
                        return
                    evidence.feed(data)
        except (OSError, ValueError, TypeError) as exc:
            if not reader_stop.is_set():
                receipt['server_closed_stream'] = True
                receipt['stream_close_class'] = type(exc).__name__

    try:
        receipt['gpu_before'] = global_memory()
        with log_path.open('x', encoding='utf-8') as log:
            holder = subprocess.Popen([sys.executable, str(control), '--hold',
                '--project', str(project), '--config', str(config), '--node', str(node),
                '--metadata', str(metadata)], cwd=project, stdout=log,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NEW_CONSOLE)
            deadline = time.monotonic()+120
            handshake = None
            while time.monotonic() < deadline:
                if holder.poll() is not None:
                    raise RuntimeError('session holder exited before readiness')
                try:
                    handshake = json.loads(metadata.read_text(encoding='utf-8'))
                    if handshake['console_holder_pid'] != holder.pid:
                        raise RuntimeError('unexpected console holder')
                    status, state = request_json(cfg['gateway_port'], '/health', timeout=.5)
                    if status == 200 and state['state'] == 'unloaded':
                        table = process_table()
                        roles = session_roles(table, holder.pid, handshake['supervisor_pid'],
                                              listener_pid(cfg['gateway_port']))
                        owned.update(descendants(table, holder.pid))
                        break
                except (OSError, ValueError, KeyError, TypeError):
                    pass
                threading.Event().wait(.1)
            else:
                raise TimeoutError('real supervised session readiness not established')
            receipt['roles'] = roles
            receipt['initial_state'] = state
            status, catalogue = request_json(cfg['gateway_port'], '/v1/models')
            if status != 200 or [row['id'] for row in catalogue['data']] != list(cfg['models']):
                raise RuntimeError('supervised gateway catalogue mismatch')
            status, _ = request_json(cfg['gateway_port'], '/runtime/load', {'model': model},
                                    cfg.get('startup_timeout', 180)+10)
            if status != 200:
                raise RuntimeError('actual model load failed')
            current = descendants(process_table(), holder.pid)
            if not current:
                raise RuntimeError('loaded session ownership unavailable')
            owned.update(current)
            memory = owned_memory(owned)
            receipt['memory_samples'] = [{'phase': 'preloaded_session', 'at': now(),
                'owned_memory': memory, 'global_gpu_mib': global_memory()}]
            if not has_owned_gpu_allocation(memory):
                raise RuntimeError('session GPU allocation unavailable')
            # Read-only native HTTP adapter: never starts/adopts/stops a process.
            adapter = ProcessEngine(cfg)
            native = native_reading_snapshot(adapter)
            if native.get('status') != 'ok' or native.get('live'):
                raise RuntimeError('native request already active or health unavailable')
            prompt = decode_prompt()
            receipt['input'] = {'kind': 'R22 public decode prompt', 'max_tokens': 512,
                               'temperature': 0, 'top_p': 1}
            body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': prompt}],
                               'stream': True, 'max_tokens': 512, 'temperature': 0, 'top_p': 1}).encode()
            client = socket.create_connection(('127.0.0.1', cfg['gateway_port']), timeout=2)
            sent_at = time.monotonic()
            client.sendall(b'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n'
                b'Content-Type: application/json\r\nContent-Length: '+str(len(body)).encode()+
                b'\r\n\r\n'+body)
            reader = threading.Thread(target=receive, daemon=True)
            reader.start()
            receipt['phase_observations'] = observations = []
            deadline = sent_at+30
            qualified = False
            while time.monotonic() < deadline:
                native = native_reading_snapshot(adapter)
                _, state = request_json(cfg['gateway_port'], '/health', timeout=.5)
                stream = evidence.snapshot()
                observations.append({'at': now(), 'seconds_since_request':
                    round(time.monotonic()-sent_at, 6), 'controller': state,
                    'native': native, 'client_stream': stream})
                if decode_window(state, native, stream):
                    receipt['phase_before_signal'] = observations[-1]
                    qualified = True
                    break
                if stream['terminal'] or stream['error'] or state['state'] == 'fault':
                    break
                threading.Event().wait(.05)
            receipt['decode_phase_confirmed'] = qualified
            # Deliberately KEEP THE CLIENT OPEN. Only the targeted supervisor
            # event initiates service/worker shutdown, not a client disconnect.
            receipt['client_kept_open_at_signal'] = client.fileno() >= 0
            signal_session()
            receipt['session_exit'] = holder.wait(timeout=105)
            receipt['session_exit_after_signal_control_s'] = round(
                time.monotonic()-receipt['signal_control_started_monotonic'], 6)
        if reader is not None:
            reader.join(5)
            receipt['reader_drained'] = not reader.is_alive()
        receipt['stream_after'] = evidence.snapshot()
        receipt['surviving_owned_identities'] = surviving_identities(owned, process_table())
        receipt['ports_free_after'] = {
            key: free_port(cfg[key]) for key in ('gateway_port', 'engine_port')}
        receipt['memory_samples'].append({'phase': 'after_supervised_shutdown', 'at': now(),
            'owned_memory': owned_memory(owned), 'global_gpu_mib': global_memory()})
        if shutdown_qualified(receipt):
            receipt['active_shutdown_result'] = 'PASS_SCOPED'
        else:
            receipt['phase_result'] = 'HOLD: active supervised shutdown conditions not all established'
    except Exception as exc:
        receipt['failure_class'] = type(exc).__name__
    finally:
        # On an unqualified startup/phase, attempt one targeted orderly cleanup
        # only when validated owned roles exist. Never retry an uncertain signal.
        if holder is not None and holder.poll() is None:
            if roles is not None and not signal_attempted:
                try:
                    signal_session()
                    receipt['session_exit'] = holder.wait(timeout=105)
                except Exception as exc:
                    receipt['cleanup_error_class'] = type(exc).__name__
            if holder.poll() is None:
                receipt['cleanup_hold'] = 'Inspect owned console before restart; no broadcast/force-kill fallback'
        reader_stop.set()
        if client is not None:
            if reader is not None:
                reader.join(2)
            client.close()
        if owned:
            receipt['owned_identities'] = dict(owned)
            receipt['fresh_final_survivors'] = surviving_identities(owned, process_table())
        receipt['gpu_after'] = global_memory()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--node', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    receipt = {'scope': 'one actual launch_session decode-phase targeted shutdown; no GUI',
               'mode': 'LIVE' if args.run else 'PREFLIGHT', 'created_at': now()}
    with args.receipt.open('x', encoding='utf-8') as output:
        try:
            cfg, _, report, _, _ = inspect(args.config, project=args.project,
                                           explicit_node=args.node)
            validate_config(cfg, args.model)
            receipt['preflight'] = report
            if not report['ready_to_attempt_build']:
                raise RuntimeError('session preflight blocked')
            if args.run:
                run(args.config.resolve(), cfg, args.model, args.project.resolve(),
                    args.node.resolve(), args.receipt.resolve(), receipt)
        except Exception as exc:
            receipt['failure_class'] = type(exc).__name__
        finally:
            receipt['finished_at'] = now()
            json.dump(receipt, output, indent=2)
            output.write('\n')
    ok = not any(key.endswith('error_class') or key in ('failure_class', 'cleanup_hold')
                 for key in receipt)
    if args.run:
        ok &= (receipt.get('active_shutdown_result') == 'PASS_SCOPED'
               and receipt.get('fresh_final_survivors') == [])
    print(json.dumps({key: receipt.get(key) for key in (
        'active_shutdown_result', 'phase_result', 'phase_before_signal', 'signal',
        'session_exit', 'server_closed_stream', 'surviving_owned_identities',
        'failure_class', 'cleanup_hold')}))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
