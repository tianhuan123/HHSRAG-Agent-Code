import json,tempfile,unittest
from pathlib import Path
from run_frozen_validation import collect_history,freeze_code
class Tests(unittest.TestCase):
 def test_history_collect(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);history=p/'Results';history.mkdir();manifest=p/'manifest.json'
   manifest.write_text(json.dumps({'dataset':'2WikiMultiHopQA','old_questions':[{'id':'2WikiMultiHopQA:A','question':'Question A?'}],'updated_questions':[]}))
   (history/'predictions.jsonl').write_text(json.dumps({'question_id':'2WikiMultiHopQA:B','question':'Question B?'})+'\n',encoding='utf-8')
   (history/'bridge_comparison.jsonl').write_text(json.dumps({'question_id':'2WikiMultiHopQA:A','question':'Question A?'})+'\n',encoding='utf-8')
   data,inputs=collect_history({'dataset':'2WikiMultiHopQA','exclude_manifest_paths':[manifest],'history_roots':[history]})
   self.assertEqual({q['id'] for q in data['old_questions']},{'A','B'});self.assertEqual(len(inputs),3)
 def test_missing_history_rejected(self):
  with self.assertRaises(FileNotFoundError):collect_history({'dataset':'2WikiMultiHopQA','exclude_manifest_paths':['MISSING_manifest.json'],'history_roots':[]})
 def test_snapshot_and_hash(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);files={'Core/Query/evidence_selection.py':'question_relation_sentences_v3','Core/Query/bridge_retrieval.py':'duplicate_entity_relation','Core/Query/HhsQuery.py':'x','Core/GraphRAG.py':'x','dynamic-manifest-eval/run_manifest_eval.py':'x','dynamic-manifest-eval/run_bridge_comparison_three.py':'x','Option/Method/HHSRAG.yaml':'x'}
   for name,text in files.items():
    f=p/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(text)
   config={'project_dir':p,'freeze_dir':p/'freeze'};out=freeze_code(config)
   data=json.loads((out/'freeze_manifest.json').read_text());self.assertEqual(len(data['files']),7)
   self.assertEqual((out/'snapshot/Core/Query/bridge_retrieval.py').read_text(),'duplicate_entity_relation')
   with self.assertRaises(FileExistsError):freeze_code(config)
if __name__=='__main__':unittest.main()
