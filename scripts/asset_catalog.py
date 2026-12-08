"""Load runtime component paths and reject ambiguous or escaping aliases."""
import json
from pathlib import PurePosixPath


def checkpoint_components(root):
    """Include tokenizer/config sidecars as well as tensors in coverage checks."""
    for path in sorted((root / 'checkpoints').rglob('*')):
        if path.is_file() and path.suffix.lower() not in {'.md', '.rst'}:
            yield path.relative_to(root).as_posix()


def unregistered_checkpoints(root, rows):
    registered = {row['relative'] for row in rows}
    return [name for name in checkpoint_components(root) if name not in registered]


def read_catalog(root):
    rows = json.loads((root / 'config/assets.json').read_text(encoding='utf-8'))['assets']
    models = json.loads((root/'config/model_files.json').read_text())['assets']
    rows += [r for r in models if (root/r['relative']).is_file()]
    assets = {}
    aliases = {}
    for row in rows:
        relative = row['relative']
        path = PurePosixPath(relative)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('Invalid component path: ' + relative)
        previous = assets.get(relative)
        identity = {k: row[k] for k in ('bytes', 'sha256') if k in row}
        if previous is not None and previous != identity:
            raise ValueError('Conflicting component identity: ' + relative)
        assets[relative] = identity
        source = row.get('source')
        if source and (PurePosixPath(source).is_absolute() or '..' in PurePosixPath(source).parts):
            raise ValueError('Runtime alias must be relative: '+source)
        if source in aliases and aliases[source] != relative:
            raise ValueError('Conflicting runtime alias: ' + str(source))
        if source:
            aliases[source] = relative
    return {'assets': rows, 'missing': []}
