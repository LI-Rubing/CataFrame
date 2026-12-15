#!/usr/bin/env python3
"""Copy pinned upstream source from existing checkouts; never download models."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

PINS = {
    'prism': ('2c781b7a9d9997acb2f46dd340ed6920edf4c3bb', ['main_act.py']),
    'videosum': ('1fc094f694321b38caa15e8792e6fa41f387196a', [
        'src/uid.py', 'src/videosum.py', 'src/inception.py', 'src/videoreader.py',
        'src/_methods/scda.py', 'src/_methods/uid.py', 'src/_methods/inception.py',
        'src/_methods/time.py', 'src/_methods/__init__.py', 'src/__init__.py', 'LICENSE']),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=PINS, required=True)
    p.add_argument('--checkout', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    a = p.parse_args()
    commit, names = PINS[a.method]
    actual = subprocess.check_output(['git', '-C', str(a.checkout), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != commit:
        raise ValueError(f'Upstream commit mismatch: expected {commit}, got {actual}')
    target = a.run_dir / ('official' if a.method == 'prism' else 'official_v008')
    hashes = {}
    for name in names:
        # git show reads the pinned object, independent of dirty checkout files.
        data = subprocess.check_output(['git', '-C', str(a.checkout), 'show', f'{commit}:{name}'])
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.read_bytes() != data:
            raise FileExistsError(f'Refusing to overwrite {dest}')
        if not dest.exists():
            with dest.open('xb') as handle:
                handle.write(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    print(json.dumps({'upstream_commit': commit, 'files': hashes}, indent=2))


if __name__ == '__main__':
    main()
