"""Resolve an installed Node executable without changing PATH or installing."""
import os
from pathlib import Path
import shutil


def find_node(explicit=None):
    if explicit is None:
        return shutil.which('node')
    path=Path(explicit).expanduser().resolve()
    if not path.is_file() or (os.name=='nt' and path.suffix.lower()!='.exe'):
        raise ValueError('explicit node must be an existing executable')
    return str(path)
