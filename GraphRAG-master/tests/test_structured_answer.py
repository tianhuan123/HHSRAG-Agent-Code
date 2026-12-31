import importlib.util
from pathlib import Path
import unittest
p=Path(__file__).resolve().parent/'Core/Query/structured_answer.py'
s=importlib.util.spec_from_file_location('check',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Tests(unittest.TestCase):
 def test_release_order(self):
  spec=m.task('Which film was released more recently, A or B?',['A','B'],{})
  evidence=[{'id':'E1','text':'A was released in 1964.'},{'id':'E2','text':'B is a 1929 film.'}]
  value={'dates':[{'alternative':'A','attribute':'release','date':'1964','evidence_id':'E1','quote':'A was released in 1964.'},{'alternative':'B','attribute':'release','date':'1929','evidence_id':'E2','quote':'B is a 1929 film.'}]}
  self.assertEqual(m.validate(value,spec,evidence)[0],'A')
  spec['direction']='earlier';self.assertEqual(m.validate(value,spec,evidence)[0],'B')
  value['dates'][1]['date']='1964';value['dates'][1]['quote']='B is a 1964 film.'
  with self.assertRaises(ValueError):m.validate(value,spec,evidence)
 def test_partial_date_overlap(self):
  self.assertEqual(m.interval('1964')[0].year,1964)
  with self.assertRaises(ValueError):m.interval('1964-02-31')
 def test_final_hop(self):
  spec={'kind':'relation_chain','subject':'Person A','steps':['father','father']}
  evidence=[{'id':'E1','text':'Person A is the son of Person B.'},{'id':'E2','text':'Person B is the son of Person C.'}]
  links=[{'subject':'Person A','relation':'father','object':'Person B','evidence_id':'E1','quote':evidence[0]['text']},{'subject':'Person B','relation':'father','object':'Person C','evidence_id':'E2','quote':evidence[1]['text']}]
  self.assertEqual(m.validate({'answer':'Person C','links':links},spec,evidence)[0],'Person C')
  with self.assertRaises(ValueError):m.validate({'answer':'Person B','links':links},spec,evidence)
  links[1]['subject']='Person A'
  with self.assertRaises(ValueError):m.validate({'answer':'Person C','links':links},spec,evidence)
 def test_workplace_and_abstention(self):
  spec=m.task('Where does the director of film Example work at?',[],{'subject':'Example'})
  self.assertEqual(spec['steps'],['director','workplace'])
  self.assertEqual(m.validate({'insufficient':True},spec,[])[0],'Insufficient evidence')
 def test_no_task(self):self.assertEqual(m.task('Who won?',[],{}),{})
if __name__=='__main__':unittest.main()
