import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from relocate_manifest import rewrite
from configure_runtime import rebase_text, alias_location_safe
from validate_release import inspect
from asset_catalog import read_catalog, unregistered_checkpoints
from runtime_patches import apply_portability_patch, CDSD_INFER

class ReleaseToolsTest(unittest.TestCase):
    def test_checkpoint_coverage_includes_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); directory=root/'checkpoints/example'; directory.mkdir(parents=True)
            (directory/'model.pt').write_bytes(b'weights')
            (directory/'config.json').write_text('{}')
            (directory/'README.md').write_text('Example')
            rows=[{'relative':'checkpoints/example/model.pt'}]
            self.assertEqual(unregistered_checkpoints(root, rows), ['checkpoints/example/config.json'])
    def test_unregistered_checkpoint_fails_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'config').mkdir(); (root/'checkpoints').mkdir()
            (root/'config/model_files.json').write_text('{"assets":[]}')
            (root/'config/assets.json').write_text('{"assets": []}')
            (root/'checkpoints/model.pt').write_bytes(b'weights')
            result=inspect(root)
            self.assertFalse(result['ready'])
            self.assertIn('Unregistered checkpoint component: checkpoints/model.pt',result['issues'])
    def test_path_only_rewrite(self):
        row={'src':'/old/audio/a.wav','tgt':'/old/tts/a.wav','text':'/old/audio/a.wav','tag':'x','phone_ids':[1,2]}
        result=rewrite(row,{'/old':'/new','/old/audio':'/data'})
        self.assertEqual(result['src'],'/data/a.wav')
        self.assertEqual(result['tgt'],'/new/tts/a.wav')
        self.assertEqual(result['text'],row['text'])
        self.assertEqual(result['phone_ids'],row['phone_ids'])
        self.assertEqual(row['src'],'/old/audio/a.wav')
    def test_prefix_boundary(self):
        self.assertEqual(rewrite({'src':'/oldest/a.wav'},{'/old':'/new'})['src'],'/oldest/a.wav')
    def test_runtime_creation_preserves_relative_source(self):
        text='p="CP-DSR/checkpoints/model.pt"; x=3'
        self.assertEqual(rebase_text(text,'/new'),text)
    def test_existing_alias_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); runtime=root/'runtime';runtime.mkdir()
            asset=root/'model.pt';asset.write_bytes(b'weights')
            link=runtime/'model.pt'
            try: link.symlink_to(asset)
            except OSError as error: self.skipTest(str(error))
            self.assertTrue(alias_location_safe(runtime,link))
            self.assertFalse(alias_location_safe(runtime,runtime/'..'/'escape.pt'))
    def test_parent_link_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); runtime=root/'runtime';runtime.mkdir()
            outside=root/'outside';outside.mkdir()
            try: (runtime/'parent').symlink_to(outside,target_is_directory=True)
            except OSError as error: self.skipTest(str(error))
            self.assertFalse(alias_location_safe(runtime,runtime/'parent'/'model.pt'))
    def test_incomplete_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(inspect(Path(tmp))['ready'])
    def test_component_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'config').mkdir();(root/'experiments').mkdir()
            (root/'a.pt').write_bytes(b'test')
            row={'relative':'a.pt','bytes':4,'sha256':hashlib.sha256(b'test').hexdigest()}
            (root/'config/model_files.json').write_text('{"assets":[]}')
            (root/'config/assets.json').write_text(json.dumps({'assets':[row]}))
            result=inspect(root,True)
            self.assertEqual(result['hash_verified'],1)
            self.assertFalse(result['ready'])
            (root/'a.pt').write_bytes(b'fail')
            self.assertFalse(inspect(root,True)['ready'])

    def test_components_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'config').mkdir()
            extra={'relative':'extra.pt','bytes':3,'source':'x/extra.pt','kind':'pretrained'}
            (root/'config/model_files.json').write_text('{"assets":[]}')
            (root/'config/assets.json').write_text(json.dumps({'assets':[extra]}))
            self.assertEqual(read_catalog(root)['assets'],[extra])
            self.assertIn('Missing: extra.pt',inspect(root)['issues'])

    def test_component_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'config').mkdir()
            row={'relative':'../a.pt','bytes':9}
            (root/'config/model_files.json').write_text('{"assets":[]}')
            (root/'config/assets.json').write_text(json.dumps({'assets':[row]}))
            with self.assertRaises(ValueError): read_catalog(root)

    def test_conflicting_assets_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'config').mkdir()
            (root/'config/model_files.json').write_text('{"assets":[]}')
            (root/'config/assets.json').write_text(json.dumps({'assets':[
                {'relative':'a.pt','bytes':3},{'relative':'a.pt','bytes':4}]}))
            with self.assertRaises(ValueError):read_catalog(root)

    def test_frontend_override_is_explicit(self):
        original='    parser.add_argument("--checkpoint", required=True)\n    saved = SimpleNamespace(**checkpoint["args"])\n'
        text,patches=apply_portability_patch(CDSD_INFER,original)
        self.assertIn('--frontend-checkpoint", required=True',text)
        self.assertIn('saved.w2v_ckpt = args.frontend_checkpoint',text)
        self.assertEqual(len(patches),1)
        self.assertEqual(apply_portability_patch('unrelated.py',original),(original,[]))
        with self.assertRaises(ValueError):apply_portability_patch(CDSD_INFER,'changed source')

if __name__=='__main__': unittest.main()
