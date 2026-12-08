"""Resolve portable release paths at the boundary of code, manifests and weights."""
import functools
import json
import os
from pathlib import Path, PurePosixPath

MARKER = '.cpdsr-runtime.json'
RELEASE_DIRS = {'checkpoints', 'pretrained', 'references', 'manifests', 'src'}


@functools.lru_cache(maxsize=512)
def release_root(anchor):
    for parent in Path(anchor).resolve().parents:
        if (parent / 'config/assets.json').is_file():
            return parent
    raise RuntimeError('Cannot locate release root from ' + str(anchor))


def runtime_root(anchor):
    return _runtime_root(anchor, os.environ.get('CPDSR_RUNTIME'))


@functools.lru_cache(maxsize=512)
def _runtime_root(anchor, configured):
    root = release_root(anchor)
    if configured:
        p = Path(configured).expanduser()
        return p.resolve() if p.is_absolute() else (root / p).resolve()
    for parent in Path(anchor).resolve().parents:
        if (parent / MARKER).is_file():
            return parent
    return root / '.runtime'


def runtime_path(value='', *, anchor):
    p = Path(value).expanduser()
    if p.is_absolute():
        return str(p)
    runtime = runtime_root(anchor)
    data, references = _locations(str(release_root(anchor)), str(runtime))
    if value in references:
        return references[value]
    for prefix, location in data:
        if value == prefix or value.startswith(prefix + '/'):
            return str(Path(location) / value[len(prefix):].lstrip('/'))
    return str(runtime / p)


@functools.lru_cache(maxsize=32)
def _locations(root, runtime):
    marker = Path(runtime) / MARKER
    config = json.loads(marker.read_text()) if marker.is_file() else {}
    data = [(key.rstrip('/'), str((Path(runtime) / path).resolve()))
            for key, path in config.get('data_paths', {}).items()]
    catalog = json.loads((Path(root) / 'config/assets.json').read_text())
    references = {r['source']: str(Path(root) / r['relative']) for r in catalog['assets']
                  if r.get('kind') == 'reference'}
    return sorted(data, key=lambda item: -len(item[0])), references


@functools.lru_cache(maxsize=16)
def _prefixes(root):
    catalog = json.loads((Path(root) / 'config/assets.json').read_text())
    result = {'CP-DSR', 'CosyVoice', 'GPT-SoVITS', 'TORGO', 'LibriTTS', 'UASpeech',
              'CDSD', 'models', 'maskgct_whisper_s2a', 'TORGO_PATIENT_VOICE_EVAL',
              'conda_envs', 'hf_cache', 'ffmpeg_bin'}
    for row in catalog['assets']:
        result.add(PurePosixPath(row['source']).parts[0])
    return result


def resolve_records(value, *, anchor):
    if isinstance(value, dict):
        for key in list(value):
            item = resolve_records(value[key], anchor=anchor)
            resolved_key = resolve_records(key, anchor=anchor) if isinstance(key, str) else key
            if resolved_key != key:
                del value[key]
            value[resolved_key] = item
        return value
    if isinstance(value, list):
        return [resolve_records(v, anchor=anchor) for v in value]
    if isinstance(value, tuple):
        return tuple(resolve_records(v, anchor=anchor) for v in value)
    if isinstance(value, str) and '\n' not in value and '/' in value:
        p = PurePosixPath(value)
        if p.is_absolute():
            try:
                relative = Path(value).relative_to(runtime_root(anchor))
            except ValueError:
                return value
            return runtime_path(relative.as_posix(), anchor=anchor)
        if not p.is_absolute() and '..' not in p.parts:
            first = p.parts[0]
            if first in RELEASE_DIRS:
                return str(release_root(anchor) / value)
            root = str(release_root(anchor))
            configured, _ = _locations(root, str(runtime_root(anchor)))
            if first in _prefixes(root) or any(value == prefix or value.startswith(prefix + '/') for prefix, _ in configured):
                return runtime_path(value, anchor=anchor)
    return value


def bindings(anchor):
    def load(handle, *args, **kwargs):
        return resolve_records(json.load(handle, *args, **kwargs), anchor=anchor)

    def loads(text, *args, **kwargs):
        return resolve_records(json.loads(text, *args, **kwargs), anchor=anchor)

    def checkpoint(*args, **kwargs):
        import torch
        return resolve_records(torch.load(*args, **kwargs), anchor=anchor)

    return functools.partial(runtime_path, anchor=anchor), load, loads, checkpoint


def resolve_arguments(namespace, *, anchor):
    for key, value in vars(namespace).items():
        setattr(namespace, key, resolve_records(value, anchor=anchor))
    return namespace
