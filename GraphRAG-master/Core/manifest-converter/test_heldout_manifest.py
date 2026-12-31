import unittest
from run_heldout_manifest import exclude_questions,check
from build_dynamic_manifest import convert
class Tests(unittest.TestCase):
 def test_exclusion_and_protocol(self):
  rows=[{'_id':str(i),'question':f'Question {i}?','answer':f'A{i}','context':[[f'Person {i}',[f'Person {i} worked at Company {i}.']],[f'Company {i}',[f'Company {i} is in City {i}.']]],'supporting_facts':[[f'Person {i}',0],[f'Company {i}',0]]} for i in range(10)]
  prior={'dataset':'2WikiMultiHopQA','old_questions':[{'id':'2WikiMultiHopQA:0','question':'Question 0?'}],'updated_questions':[{'id':'2WikiMultiHopQA:1','question':'Question 1?'}]}
  kept,excluded,removed=exclude_questions(rows,[prior],'2WikiMultiHopQA')
  self.assertEqual(removed,['0','1'])
  m,_,_=convert(kept,None,'2WikiMultiHopQA',2,2,46,2,'one',True)
  self.assertEqual(check(m,excluded)['question_id_overlap'],[])
  self.assertEqual(m,convert(kept,None,'2WikiMultiHopQA',2,2,46,2,'one',True)[0])
 def test_namespace_and_llm_guard(self):
  prior={'dataset':'2WikiMultiHopQA','old_questions':[{'id':'2WikiMultiHopQA:1','question':'Q1'}],'updated_questions':[]}
  kept,_,_=exclude_questions([{'id':'2WikiMultiHopQA:2','question':'Q2'}],[prior],'2WikiMultiHopQA')
  self.assertEqual(kept[0]['_id'],'2')
  with self.assertRaises(ValueError):exclude_questions([{'id':'3','question':'Q3','evidence_status':'llm_approved'}],[prior],'2WikiMultiHopQA')
if __name__=='__main__':unittest.main()
