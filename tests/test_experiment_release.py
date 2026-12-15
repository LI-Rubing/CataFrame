"""Verify deployable snapshots without importing any experiment worker or GPU framework."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[1]


def staging_module():
    spec = importlib.util.spec_from_file_location('stage_experiments', REPO / 'scripts/stage_experiments.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frozen_source_hashes_and_syntax():
    manifest = json.loads((REPO / 'experiments/SOURCE_MANIFEST.json').read_text())
    assert manifest['files']
    for row in manifest['files']:
        data = (REPO / row['file']).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row['release_sha256'], row['file']
        if row['file'].endswith('.py'):
            ast.parse(data, filename=row['file'])


def test_staging_is_idempotent_and_protects_existing_files(tmp_path):
    module = staging_module()
    config = json.loads((REPO / 'experiments/paths.example.json').read_text())
    destination = tmp_path / 'runs'
    first = module.stage(destination, config)
    assert module.stage(destination, config) == first
    assert first['source_files'] > 0
    for rel in first['files']:
        text = (destination / rel).read_text()
        assert '@@CATAFRAME_' not in text
        if rel.endswith('.py'):
            ast.parse(text)
    rel = next(iter(first['files']))
    (destination / rel).write_text('# existing edited source\n')
    with pytest.raises(FileExistsError):
        module.stage(destination, config)
    assert (destination / rel).read_text() == '# existing edited source\n'


def test_missing_paths_fail_before_writing(tmp_path):
    destination = tmp_path / 'runs'
    with pytest.raises(ValueError, match='Missing configuration'):
        staging_module().stage(destination, {})
    assert not destination.exists()
