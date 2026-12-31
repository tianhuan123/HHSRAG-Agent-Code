import json
from pathlib import Path
import tempfile
import unittest
from build_dynamic_manifest import load_records


class Tests(unittest.TestCase):
    def load(self,source,name='Corpus.json'):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/name
            path.write_text(source,encoding='utf-8')
            return load_records(path)
    def test_jsonl_with_json_suffix(self):
        rows=[{'title':'a','context':'aa'},{'title':'b','context':'bb'}]
        self.assertEqual(self.load('\n'.join(json.dumps(r) for r in rows)),rows)
    def test_array_with_jsonl_suffix(self):
        rows=[{'question':'q','answer':'a'}]
        self.assertEqual(self.load(json.dumps(rows),'Question.jsonl'),rows)
    def test_single_record(self):
        row={'question':'q','answer':'a'}
        self.assertEqual(self.load(json.dumps(row)),[row])
    def test_bom_blank_lines(self):
        self.assertEqual(len(self.load('\ufeff\n{"title":"a"}\n\n{"title":"b"}\n')),2)
    def test_multiline_sequence(self):
        self.assertEqual(len(self.load('{\n"title":"a"\n}\n{\n"title":"b"\n}')),2)
    def test_broken_second_record(self):
        with self.assertRaisesRegex(ValueError,'line 2'):
            self.load('{"title":"a"}\n{"title":}\n')
    def test_empty(self):
        with self.assertRaisesRegex(ValueError,'empty'):self.load('  \n')
    def test_wrapper_and_mapping(self):
        self.assertEqual(self.load('{"data":[{"title":"a"}]}'),[{'title':'a'}])
        self.assertEqual(self.load('{"001":{"title":"a"}}'),[{'title':'a','id':'001'}])


if __name__=='__main__': unittest.main()
