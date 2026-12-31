import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def load(path):
    spec=importlib.util.spec_from_file_location('isolated',ROOT/path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class Tests(unittest.TestCase):
    def test_comma_title(self):
        m=load('Core/Query/query_structure.py')
        self.assertEqual(m.comparison_pair('Which film was released earlier, School For Girls or I, His Father?'),['School For Girls','I, His Father'])
    def test_accent_and_initial(self):
        m=load('Core/Query/query_structure.py')
        self.assertEqual(m.bridge_queries('',[{'text':'The film was directed by Éric Rohmer.'}]),['Éric Rohmer'])
        self.assertEqual(m.bridge_queries('',[{'text':'The film was directed by J. Smith.'}]),['J. Smith'])
    def test_between(self):
        m=load('Core/Query/query_structure.py')
        self.assertEqual(m.comparison_pair('Who was born earlier between Alice and Bob?'),['Alice','Bob'])
    def test_official_aliases_and_guard(self):
        m=load('dynamic-manifest-eval/official_aliases.py')
        with tempfile.TemporaryDirectory() as folder:
            dev=Path(folder)/'dev.json';alias=Path(folder)/'id_aliases.json'
            dev.write_text(json.dumps([{'_id':'1','question':'Country?','answer':'United States','answer_id':'Q30'},{'_id':'2','question':'Yes?','answer':'yes'}]))
            alias.write_text(json.dumps({'Q_id':'Q30','aliases':['United States'],'demonyms':['American']})+'\n')
            manifest={'old_questions':[{'id':'1','question':'Country?','answers':['custom']}],'updated_questions':[{'id':'2','question':'Yes?','answers':['yes']}]}
            audit=m.attach_aliases(manifest,dev,alias)
            self.assertEqual(set(manifest['old_questions'][0]['answers']),{'United States','American'})
            self.assertEqual(manifest['updated_questions'][0]['answers'],['yes'])
            self.assertFalse(audit['questions'][1]['has_answer_id'])
            manifest['old_questions'][0]['question']='Different?'
            with self.assertRaises(ValueError):m.attach_aliases(manifest,dev,alias)
    def test_date_prompt(self):
        text=(ROOT/'Core/Query/evidence_qa.py').read_text()
        self.assertIn('birth, death, release or founding',text)

if __name__=='__main__':unittest.main()
