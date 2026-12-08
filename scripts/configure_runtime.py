"""Materialize a relocated runtime without modifying the frozen source snapshot."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from relocate_manifest import rewrite
from asset_catalog import read_catalog, unregistered_checkpoints
from runtime_patches import apply_portability_patch

def rebase_text(text,runtime):
    return text

def contained(root,path):
    return path.resolve().is_relative_to(root.resolve())

def alias_location_safe(root, path):
    # Inspect the location, not an existing link's destination. Parent links
    # must still stay inside the runtime so writes cannot escape through them.
    absolute=Path(os.path.abspath(path))
    return absolute.is_relative_to(root.resolve()) and contained(root,absolute.parent)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    root=args.root.resolve(); dest=(args.output or root/'.runtime').resolve()
    if not contained(root,dest) or dest==root or dest.exists():
        parser.error('Use a new runtime directory strictly inside the release root; existing runtimes are never overwritten')
    config_file=args.config.resolve()
    config=json.loads(config_file.read_text())
    queue=read_catalog(root)['assets']
    unregistered=unregistered_checkpoints(root, queue)
    if unregistered:
        raise RuntimeError('Unregistered checkpoint components: '+', '.join(unregistered))
    path_map=config.get('data_paths',{})
    if not all(isinstance(k,str) and isinstance(v,str) and k and not Path(k).is_absolute()
               and '..' not in Path(k).parts for k,v in path_map.items()):
        parser.error('data_paths keys must be relative runtime prefixes')
    def configured_path(value):
        value=Path(value).expanduser()
        return value.resolve() if value.is_absolute() else (config_file.parent/value).resolve()
    path_map={k:str(configured_path(v)) for k,v in path_map.items()}
    missing=[]; aliases=[]; rewritten=[]; patches=[]
    source_hashes=json.loads((root/'config/source_files.json').read_text())
    expected={r['path']:r['sha256'] for r in source_hashes}
    missing_source=[name for name in expected if not (root/name).is_file()]
    if missing_source:
        raise RuntimeError('Source snapshot is incomplete: '+', '.join(missing_source[:5]))
    for origin in (root/'src').rglob('*'):
        if not origin.is_file(): continue
        relative=origin.relative_to(root).as_posix()
        if relative not in expected: continue
        raw=origin.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected[relative]:
            raise RuntimeError('Frozen source changed: '+relative)
        if relative.startswith('src/cpdsr/'):
            out=dest/'CP-DSR'/origin.relative_to(root/'src/cpdsr')
        elif relative.startswith('src/third_party/cosyvoice/'):
            out=dest/'CosyVoice'/origin.relative_to(root/'src/third_party/cosyvoice')
        elif relative.startswith('src/third_party/gpt_sovits/'):
            out=dest/'GPT-SoVITS'/origin.relative_to(root/'src/third_party/gpt_sovits')
        elif relative.startswith('src/metric_suite/'):
            out=dest/'TORGO_PATIENT_VOICE_EVAL'/origin.relative_to(root/'src/metric_suite')
        else: continue
        out.parent.mkdir(parents=True,exist_ok=True)
        try:
            text=raw.decode('utf-8-sig')
            new=rebase_text(text,dest)
            new,applied=apply_portability_patch(relative,new)
            patches.extend({'path':relative,'patch':name} for name in applied)
            if origin.suffix=='.py': ast.parse(new,filename=relative)
            out.write_text(new,encoding='utf-8')
            if text!=new: rewritten.append(relative)
        except UnicodeDecodeError:
            out.write_bytes(raw)
        if origin.suffix=='.sh': out.chmod(0o755)
    # Exact retained references take precedence over an external bulk data root.
    # This does not change text fields, row order or canonical manifests.
    path_map=dict(path_map)
    for row in queue:
        top=row['source'].split('/')[0]
        path_map.setdefault(top,str(dest/top))
    path_map.update({r['source']:str(root/r['relative']) for r in queue
                     if r['kind']=='reference' and (root/r['relative']).is_file()})
    for row in queue:
        original=row['source']
        asset=root/row['relative']
        source=Path(original)
        if source.is_absolute() or '..' in source.parts:
            raise ValueError('Runtime aliases must be relative: '+original)
        link=dest/source
        if not contained(root,asset) or not alias_location_safe(dest,link):
            raise ValueError('Asset alias escapes the release/runtime: '+original)
        if not asset.is_file(): missing.append(row['relative']); continue
        link.parent.mkdir(parents=True,exist_ok=True)
        if link.exists() or link.is_symlink():
            # Config files can also occur in the frozen source. Exact selected asset wins only here.
            if link.is_dir(): raise RuntimeError('Asset alias collides with directory: '+str(link))
            link.unlink()
        if row['kind']=='manifest':
            shutil.copyfile(asset,link)
        else:
            link.symlink_to(os.path.relpath(asset,link.parent))
        aliases.append(str(link.relative_to(dest)))
    for alias in config.get('asset_aliases',[]):
        link=dest/alias['runtime_path']
        asset=root/alias['release_path']
        if not alias_location_safe(dest,link) or not contained(root,asset):
            raise ValueError('Explicit alias escapes release/runtime')
        if not asset.exists(): missing.append(alias['release_path']);continue
        if link.exists() or link.is_symlink():
            if link.resolve()!=asset.resolve():
                raise ValueError('Explicit alias conflicts with an existing runtime path: '+str(link))
            continue
        link.parent.mkdir(parents=True,exist_ok=True)
        link.symlink_to(os.path.relpath(asset,link.parent),target_is_directory=asset.is_dir())
    for name,path in config.get('python_envs',{}).items():
        if name not in {'seedvc','jasper','qwen3tts','unit_based','wenet'}: parser.error('Unknown environment alias '+name)
        target=configured_path(path)
        if not (target/'bin/python').is_file(): missing.append('Python environment: '+str(target));continue
        link=dest/'conda_envs'/name;link.parent.mkdir(parents=True,exist_ok=True);link.symlink_to(target,target_is_directory=True)
        if name=='unit_based':
            alias=dest/'CP-DSR/baselines/Unit-based DSR/environment/venv'
            alias.parent.mkdir(parents=True,exist_ok=True)
            alias.symlink_to(os.path.relpath(target,alias.parent),target_is_directory=True)
    (dest/'.cpdsr-runtime.json').write_text(json.dumps({'release':os.path.relpath(root,dest),
        'data_paths':{k:os.path.relpath(configured_path(v),dest) for k,v in config.get('data_paths',{}).items()}},indent=2)+'\n')
    print(json.dumps({'runtime':str(dest),'rewritten':len(rewritten),'aliases':len(aliases),'missing':len(missing)}))
    raise SystemExit(1 if missing else 0)

if __name__=='__main__': main()
