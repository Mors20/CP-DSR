"""Check component presence and byte integrity, not end-to-end inference."""
import argparse
import hashlib
import json
from pathlib import Path
from asset_catalog import read_catalog, unregistered_checkpoints

def inspect(root, verify_hash=False):
    issues=[]; checked=0; verified=0
    queue_path=root/'config/assets.json'
    if not queue_path.exists():
        return {'ready':False,'scope':'component_integrity','issues':['Missing component configuration'],'checked':0,'hash_verified':0}
    queue=read_catalog(root)
    issues.extend('Unregistered checkpoint component: '+name
                  for name in unregistered_checkpoints(root, queue['assets']))
    expected={r['relative']:r for r in queue['assets']}
    for rel,r in expected.items():
        path=(root/rel).resolve()
        if not path.is_relative_to(root.resolve()):
            issues.append('Escaping asset path: '+rel); continue
        if not path.is_file(): issues.append('Missing: '+rel); continue
        checked+=1
        if path.stat().st_size!=r['bytes']: issues.append('Wrong size: '+rel); continue
        if verify_hash:
            digest=hashlib.sha256()
            md5=hashlib.md5()
            with path.open('rb') as file:
                for block in iter(lambda:file.read(8*1024*1024),b''):
                    digest.update(block);md5.update(block)
            if digest.hexdigest()!=r['sha256']: issues.append('SHA256 mismatch: '+rel)
            else: verified+=1
    for r in queue.get('missing',[]):
        issues.append('Source asset unresolved: '+(r.get('destination',str(r)) if isinstance(r,dict) else str(r)))
    experiment_files=list((root/'experiments').glob('*/experiment.json'))
    if len(experiment_files)!=4: issues.append('Four paper experiment configurations are required')
    return {'ready':not issues,'scope':'component_integrity','expected_files':len(expected),'checked':checked,'hash_verified':verified,'issues':issues}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--hash',action='store_true')
    a=p.parse_args(); result=inspect(a.root.resolve(),a.hash)
    print(json.dumps(result,indent=2)); raise SystemExit(0 if result['ready'] else 1)

if __name__=='__main__': main()
