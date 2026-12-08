"""Exercise relocation and path boundaries without loading speech models."""
from collections import OrderedDict
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from release_paths import bindings, runtime_path, resolve_records, runtime_root


class RelativePathsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'release'
        (self.root / 'config').mkdir(parents=True)
        (self.root / 'config/assets.json').write_text(json.dumps({'assets': [
            {'source': 'CP-DSR/checkpoints/model.pt', 'relative': 'checkpoints/model.pt'}]}))
        self.runtime = self.root / '.runtime-nested/run'
        self.anchor = self.runtime / 'CP-DSR/infer.py'
        self.anchor.parent.mkdir(parents=True)
        self.anchor.touch()
        (self.runtime / '.cpdsr-runtime.json').write_text('{}')

    def test_location_independent_of_cwd(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(runtime_root(self.anchor), self.runtime)
            self.assertEqual(runtime_path('TORGO/a.wav', anchor=self.anchor), str(self.runtime/'TORGO/a.wav'))

    def test_model_metadata_preserves_mapping_and_weights(self):
        tensor_sentinel = object()
        state = OrderedDict(args={'w2v_ckpt':'CP-DSR/checkpoints/stage1'}, weights=tensor_sentinel)
        state._metadata = {'version': 1}
        resolved = resolve_records(state, anchor=self.anchor)
        self.assertIs(resolved, state)
        self.assertIs(resolved['weights'], tensor_sentinel)
        self.assertEqual(resolved._metadata, {'version':1})
        self.assertEqual(resolved['args']['w2v_ckpt'], str(self.runtime/'CP-DSR/checkpoints/stage1'))

    def test_json_audio_keys_and_model_identifiers(self):
        _, _, loads, _ = bindings(self.anchor)
        result = loads(json.dumps({'src':'TORGO/a.wav','text':'hello world',
                                   'model':'microsoft/wavlm-large','rate':16000}))
        self.assertEqual(result['src'], str(self.runtime/'TORGO/a.wav'))
        self.assertEqual(result['model'], 'microsoft/wavlm-large')
        self.assertEqual(result['text'], 'hello world')
        self.assertEqual(result['rate'], 16000)

    def test_relative_override_is_release_relative(self):
        with patch.dict(os.environ, {'CPDSR_RUNTIME':'other-runtime'}):
            self.assertEqual(runtime_root(self.anchor), self.root/'other-runtime')

    def test_release_file_and_external_path(self):
        result = resolve_records({'checkpoint':'checkpoints/model.pt','audio':'/external/a.wav'}, anchor=self.anchor)
        self.assertEqual(result['checkpoint'], str(self.root/'checkpoints/model.pt'))
        self.assertEqual(result['audio'], '/external/a.wav')

    def test_external_data_mapping_from_runtime_marker(self):
        (self.runtime / '.cpdsr-runtime.json').write_text(json.dumps({'data_paths':{'TORGO':'../../external-data/TORGO'}}))
        result=resolve_records({'src':'TORGO/M05/a.wav'}, anchor=self.anchor)
        self.assertEqual(result['src'],str((self.runtime/'../../external-data/TORGO/M05/a.wav').resolve()))
        absolute=resolve_records({'src':str(self.runtime/'TORGO/M05/a.wav')},anchor=self.anchor)
        self.assertEqual(absolute['src'],result['src'])


if __name__ == '__main__':
    unittest.main()
