"""Reproduce the published CPU results from a clean checkout."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-install', action='store_true',
                        help='Use the active Python environment, which must match requirements.txt.')
    args = parser.parse_args()
    if sys.version_info[:2] not in {(3, 11), (3, 12), (3, 13), (3, 14)} or sys.maxsize < 2**32:
        parser.error('Use 64-bit CPython 3.11–3.14.')
    python = Path(sys.executable)
    if not args.no_install:
        environment = ROOT / '.venv-reproduce'
        python = environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if not python.is_file():
            venv.EnvBuilder(with_pip=True).create(environment)
        status = subprocess.call([str(python), '-m', 'pip', 'install', '-r', str(ROOT / 'requirements.txt')],
                                 cwd=ROOT)
        if status:
            print('Dependency installation failed. If the pins are already installed, use --no-install.',
                  file=sys.stderr)
            return status
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), MPLBACKEND='Agg')
    return subprocess.call([str(python), '-m', 'kgrepair.reproduction'], cwd=ROOT, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
