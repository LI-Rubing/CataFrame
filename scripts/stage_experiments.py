#!/usr/bin/env python3
"""Stage frozen experiment sources into a separate, configurable run directory."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

SOURCE_ROOT = Path(__file__).resolve().parents[1] / 'experiments' / 'frozen'
MARKER = re.compile(r'@@(CATAFRAME_[A-Z0-9_]+)@@')


def stage(destination: Path, config: dict[str, str]) -> dict:
    destination = destination.resolve()
    repository = SOURCE_ROOT.parents[1]
    if destination == repository or repository in destination.parents:
        raise ValueError('Run directory must be outside the source repository')
    paths = {k: str(v) for k, v in config.items()}
    paths['CATAFRAME_RUNS_ROOT'] = str(destination)
    paths.setdefault('CATAFRAME_PYTHON', sys.executable)
    paths.setdefault('CATAFRAME_CODE_ROOT', str(repository))
    files = sorted(p for p in SOURCE_ROOT.rglob('*') if p.suffix in {'.py', '.md'})
    required = sorted(set().union(*(set(MARKER.findall(p.read_text())) for p in files)))
    missing = [k for k in required if not paths.get(k)]
    if missing:
        raise ValueError('Missing configuration keys: ' + ', '.join(missing))
    # Plain substitution is deliberately restricted to paths safe inside quoted Python strings.
    if any(any(c in v for c in "'\"\\\n\r") for v in paths.values()):
        raise ValueError('Configuration paths must not contain quotes, backslashes or newlines')
    rendered = []
    for p in files:
        text = MARKER.sub(lambda m: paths[m[1]], p.read_text())
        if p.suffix == '.py':
            ast.parse(text, filename=str(p))
        target = destination / p.relative_to(SOURCE_ROOT)
        if target.exists() and target.read_text() != text:
            raise FileExistsError(f'Refusing to overwrite different source: {target}')
        rendered.append((target, text))
    # All checks finish before writing. Existing results, jobs, logs and claims are untouched.
    for target, text in rendered:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with target.open('x') as handle:
                handle.write(text)
    record = {'source_files': len(rendered), 'files': {
        str(p.relative_to(destination)): hashlib.sha256(t.encode()).hexdigest() for p, t in rendered}}
    audit = destination / 'STAGED_SOURCE_MANIFEST.json'
    if not audit.exists():
        with audit.open('x') as handle:
            json.dump(record, handle, indent=2)
            handle.write('\n')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    record = stage(args.destination, json.loads(args.config.read_text()))
    print(f"Staged {record['source_files']} source files into {args.destination}")


if __name__ == '__main__':
    main()
