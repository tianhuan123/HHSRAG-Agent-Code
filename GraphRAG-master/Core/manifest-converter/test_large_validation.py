import hashlib,json,tempfile,unittest
from pathlib import Path
from build_dynamic_manifest import convert
from run_heldout_manifest import check,exclude_questions
from run_large_validation import check_frozen
class Tests(unittest.TestCase):
 def test_fifty_fifty_protocol_and_repeatability(self):
  records=[{'_id':str(i),'question':f'Question {i}?','answer':f'A{i}','context':[[f'Person {i}',[f'Person {i} worked at Company {i}.']],[f'Company {i}',[f'Company {i} is in City {i}.']]],'supporting_facts':[[f'Person {i}',0],[f'Company {i}',0]]} for i in range(130)]
  prior={'dataset':'2WikiMultiHopQA','old_questions':[{'id':str(i),'question':f'Question {i}?'} for i in range(20)],'updated_questions':[]}
  kept,excluded,_=exclude_questions(records,[prior],'2WikiMultiHopQA')
  args=(kept,None,'2WikiMultiHopQA',50,50,48,2,'one',True)
  m,_,_=convert(*args);self.assertEqual(len(m['old_questions']),50);self.assertEqual(len(m['updated_questions']),50)
  self.assertTrue(check(m,excluded)['structural_checks_passed']);self.assertEqual(m,convert(*args)[0])
 def test_frozen_code_tamper(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);f=p/'Core/Query/a.py';f.parent.mkdir(parents=True);f.write_text('original')
   freeze=p/'freeze';freeze.mkdir();(freeze/'freeze_manifest.json').write_text(json.dumps({'files':[{'path':'Core/Query/a.py','sha256':hashlib.sha256(f.read_bytes()).hexdigest()}]}))
   config={'project_dir':p,'freeze_dir':freeze};check_frozen(config);f.write_text('changed')
   with self.assertRaises(ValueError):check_frozen(config)
if __name__=='__main__':unittest.main()
