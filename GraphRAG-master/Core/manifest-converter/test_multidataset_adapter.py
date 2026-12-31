import unittest,hashlib
from run_multidataset_manifest import adapt
from build_dynamic_manifest import convert
class Tests(unittest.TestCase):
 def test_musique_local_index_and_zero_id(self):
  qs=[];corpus=[]
  for i in range(4):
   question=f'Question {i}?';digest=hashlib.md5(question.encode()).hexdigest()
   qs.append({'id':i,'question':question,'answer':f'A{i}','answerable':True,'question_decomposition':[{'paragraph_support_idx':0},{'paragraph_support_idx':3}]})
   for idx in [0,3]:corpus.append({'id':idx,'idx':idx,'corresponding_question_md5':digest,'title':f'Title{i}_{idx}','context':f'Unique body {i} {idx}.','is_supporting':True})
  rows,a=adapt(qs,corpus,'MuSiQue');self.assertEqual(rows[0]['_id'],'0')
  m,_,_=convert(rows,corpus,'MuSiQue',2,2,49,2,'one',True)
  allq=m['old_questions']+m['updated_questions'];self.assertEqual({q['source_id'] for q in allq},{'0','1','2','3'})
  for q in allq:self.assertEqual(len(q['support_doc_ids']),2)
 def test_md5_or_missing_support_rejected(self):
  q={'id':0,'question':'Q?','answer':'A','question_decomposition':[{'paragraph_support_idx':3}]}
  with self.assertRaises(ValueError):adapt([q],[],'MuSiQue')
  digest=hashlib.md5(b'Q?').hexdigest()
  with self.assertRaises(ValueError):adapt([q],[{'idx':0,'corresponding_question_md5':digest}],'MuSiQue')
 def test_hotpot_exact_titles(self):
  qs=[{'_id':str(i),'question':f'Q{i}?','answer':'yes','supporting_facts':[[f'Person{i}',0],[f'Other{i}',0]]} for i in range(4)]
  corpus=[{'title':title,'context':title+' biography.'} for i in range(4) for title in [f'Person{i}',f'Other{i}']]
  rows,_=adapt(qs,corpus,'HotpotQA');m,_,_=convert(rows,corpus,'HotpotQA',2,2,49,2,'one',True)
  self.assertEqual(len(m['old_questions']),2)
if __name__=='__main__':unittest.main()
