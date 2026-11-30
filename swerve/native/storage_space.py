"""Fail clearly on insufficient space instead of polling a server quota."""
from pathlib import Path
import shutil


def wait_for_space(required_bytes, reason, *, disk_path):
    path = Path(disk_path)
    while not path.exists():
        path = path.parent
    if shutil.disk_usage(path).free < required_bytes:
        raise OSError(f'Not enough storage for {reason} at {path}')


