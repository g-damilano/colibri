"""Delegate to the installed coli with an isolated native-process repair."""
import argparse
import importlib
from pathlib import Path
import runpy
import sys
from native_leading_role_repair import install


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-launcher', type=Path, required=True)
    parser.add_argument('native_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    argv = args.native_args
    if argv[:1] == ['--']:
        argv = argv[1:]
    if (not argv or argv[0] != 'serve' or argv.count('--model') != 1
            or argv.count('--host') != 1 or argv[argv.index('--host')+1] != '127.0.0.1'):
        raise ValueError('existing loopback serve arguments required')
    launcher = args.native_launcher.resolve()
    if launcher.name != 'coli' or not launcher.is_file():
        raise ValueError('existing coli launcher required')
    sys.path.insert(0, str(launcher.parent))
    server = importlib.import_module('openai_server')
    if Path(server.__file__).resolve() != launcher.parent/'openai_server.py':
        raise RuntimeError('unexpected native module origin')
    install(server, Path(argv[argv.index('--model')+1]))
    sys.argv = [str(launcher), *argv]
    runpy.run_path(str(launcher), run_name='__main__')


if __name__ == '__main__':
    main()
