"""Owned-console bootstrap and targeted Windows supervisor CTRL_BREAK delivery.

The holder owns a new console. The real supervisor gets a NEW_PROCESS_GROUP
inside it, so its PID is a valid target group, unlike a NEW_CONSOLE root alone.
Never broadcast to group zero or force-terminate session processes.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys


def require_target(console_pid, group_pid, members):
    if (type(console_pid) is not int or type(group_pid) is not int
            or console_pid <= 0 or group_pid <= 0 or console_pid == group_pid):
        raise ValueError('separate positive console and supervisor group IDs required')
    if console_pid not in members or group_pid not in members:
        raise RuntimeError('owned console membership not established; no signal sent')


def signal_supervisor(console_pid, group_pid):
    if os.name != 'nt':
        raise RuntimeError('Windows console control only')
    require_target(console_pid, group_pid, {console_pid, group_pid})
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.FreeConsole()
    if not kernel.AttachConsole(console_pid):
        raise OSError(ctypes.get_last_error(), 'cannot attach test-owned console')
    try:
        ids = (ctypes.c_uint32*1024)()
        count = kernel.GetConsoleProcessList(ids, len(ids))
        if not 0 < count <= len(ids):
            raise RuntimeError('console membership unavailable; no signal sent')
        require_target(console_pid, group_pid, set(ids[:count]))
        if not kernel.GenerateConsoleCtrlEvent(1, group_pid):
            raise OSError(ctypes.get_last_error(), 'targeted supervisor signal failed')
        return {'sent': True, 'event': 'CTRL_BREAK_EVENT',
                'target_group': group_pid, 'console_pid': console_pid,
                'console_process_count': count, 'broadcast': False}
    finally:
        kernel.FreeConsole()


def hold_session(project, config, node, metadata):
    if os.name != 'nt':
        raise RuntimeError('Windows console holder only')
    launcher = Path(__file__).with_name('launch_session.py').resolve()
    if not launcher.is_file() or not config.is_file() or not node.is_file():
        raise ValueError('existing launcher, private profile and Node required')
    # Exclusive-create BEFORE launch. This is an ephemeral handshake, not a
    # mutable acceptance receipt. Final outcome is reported by process exit/log.
    with metadata.open('x', encoding='utf-8') as output:
        child = subprocess.Popen(
            [sys.executable, str(launcher), str(config), '--project', str(project),
             '--node', str(node), '--run'],
            cwd=project, stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        json.dump({'console_holder_pid': os.getpid(), 'supervisor_pid': child.pid,
                   'supervisor_new_process_group': True}, output)
        output.flush()
    code = child.wait()
    print(json.dumps({'supervisor_pid': child.pid, 'supervisor_exit': code}), flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--hold', action='store_true')
    mode.add_argument('--signal', action='store_true')
    parser.add_argument('--project', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--node', type=Path)
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--console-pid', type=int)
    parser.add_argument('--group-pid', type=int)
    args = parser.parse_args()
    try:
        if args.signal:
            print(json.dumps(signal_supervisor(args.console_pid, args.group_pid)), flush=True)
            return 0
        if any(value is None for value in (args.project, args.config, args.node, args.metadata)):
            raise ValueError('holder arguments missing')
        return hold_session(args.project.resolve(), args.config.resolve(),
                            args.node.resolve(), args.metadata.resolve())
    except (OSError, ValueError, RuntimeError) as exc:
        # No raw paths/argv or private profile content in diagnostics.
        print(json.dumps({'control_error_class': type(exc).__name__}), flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
