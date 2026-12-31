import asyncio,importlib.util,json,sys,types,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parent/'Core/Query'
ns='budget_test';sys.modules[ns]=types.ModuleType(ns)
def module(name,path=None):
 p=path or ROOT/(name+'.py');spec=importlib.util.spec_from_file_location(ns+'.'+name,p)
 m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m
 source=p.read_text(encoding='utf-8-sig').replace('Core.Query.',ns+'.');exec(compile(source,str(p),'exec'),m.__dict__);return m
# helpers included unchanged for standalone tests
module('query_structure');module('evidence_selection');module('regex_bridge_retrieval');b=module('bridge_retrieval')
class Router:
 def __init__(self):self.calls=[]
 async def run_baseline_debug_retrieval_pipeline(self,query,gold_answers):
  self.calls.append(query);assert gold_answers==[]
  return {'fused_chunk_records':[{'text':'Parent B\nParent B is the son of Grandparent C.','chunk_key':'B'}]}
class LLM:
 def __init__(self,values):self.values=values;self.calls=0
 async def aask(self,prompt,max_tokens):
  self.calls+=1;return json.dumps(self.values[min(self.calls-1,len(self.values)-1)])
class Tests(unittest.TestCase):
 def test_two_hops(self):
  llm=LLM([{'queries':[{'entity':'Parent B','relation':'parent','query':'Parent B','quote':'Child A is the daughter of Parent B.','evidence_id':'E1'}]}, {'queries':[{'entity':'Grandparent C','relation':'parent','query':'Grandparent C','quote':'Parent B is the son of Grandparent C.','evidence_id':'E2'}]}])
  router=Router();_,audit=asyncio.run(b.retrieve_bridges(router,'Who is Child A grandfather?',{'initial':[{'text':'Child A\nChild A is the daughter of Parent B.','chunk_key':'A'}]},[],{},llm=llm,mode='path'))
  self.assertEqual(router.calls,['Parent B','Grandparent C']);self.assertEqual(audit['model_calls'],2)
 def test_ungrounded(self):
  llm=LLM([{'queries':[{'entity':'Invented','query':'Invented','quote':'Invented','evidence_id':'E1'}]}]);r=Router()
  _,a=asyncio.run(b.retrieve_bridges(r,'Who?',{'initial':[{'text':'Known\nKnown person.','chunk_key':'A'}]},[],{},llm=llm,mode='path'))
  self.assertEqual(r.calls,[]);self.assertEqual(a['stop_reason'],'no_grounded_next_step')
 def test_budget_and_duplicate(self):
  items=[{'entity':'Child A','relation':'relation '+str(i),'query':'Child A '+str(i),'quote':'Child A','evidence_id':'QUESTION'} for i in range(10)]
  r=Router();_,a=asyncio.run(b.retrieve_bridges(r,'Child A',{},[],{},llm=LLM([{'queries':items}]),mode='path'))
  self.assertLessEqual(len(r.calls),6);self.assertEqual(len(r.calls),3)
  self.assertEqual(a['model_calls'],2)
 def test_entity_relation_duplicate_across_rounds(self):
  one={'entity':'Child A','relation':'Father','query':'Child A father','quote':'Child A','evidence_id':'QUESTION'}
  two=dict(one,query='Child A biological father',relation='father!')
  r=Router();_,a=asyncio.run(b.retrieve_bridges(r,'Child A',{},[],{},llm=LLM([{'queries':[one]},{'queries':[two]}]),mode='path'))
  self.assertEqual(len(r.calls),1)
  self.assertEqual(a['rounds'][1]['rejected'][0]['reason'],'duplicate_entity_relation')
 def test_distinct_relations_allowed(self):
  items=[{'entity':'Child A','relation':rel,'query':'Child A '+rel,'quote':'Child A','evidence_id':'QUESTION'} for rel in ['father','mother']]
  r=Router();_,a=asyncio.run(b.retrieve_bridges(r,'Child A',{},[],{},llm=LLM([{'queries':items},{'complete':True,'queries':[]}]),mode='path'))
  self.assertEqual(len(r.calls),2)
 def test_missing_relation_rejected(self):
  item={'entity':'Child A','query':'Child A father','quote':'Child A','evidence_id':'QUESTION'}
  r=Router();_,a=asyncio.run(b.retrieve_bridges(r,'Child A',{},[],{},llm=LLM([{'queries':[item]}]),mode='path'))
  self.assertEqual(r.calls,[]);self.assertEqual(a['rounds'][0]['rejected'][0]['reason'],'missing_relation')
 def test_name_and_title_grounding(self):
  self.assertTrue(b.name_in('Edward Harley, 5th Earl of Oxford','Edward Harley 5th Earl of Oxford father'))
  ev=[{'id':'E1','text':'Edward Harley, 5th Earl of Oxford\nHe was the son of John Harley.'}]
  item={'entity':'Edward Harley, 5th Earl of Oxford','quote':'He was the son of John Harley.','evidence_id':'E1'}
  self.assertIn('document_title',b.grounded_entity(item,{'E1':ev[0]['text']},ev,'Who?'))
  item['entity']='Unrelated Person'
  with self.assertRaises(ValueError):b.grounded_entity(item,{'E1':ev[0]['text']},ev,'Who?')
 def test_gate(self):
  views={'initial':[{'text':'Film A\nReleased in 1980.','chunk_key':'A'},{'text':'Film B\nReleased in 1990.','chunk_key':'B'}]}
  gate=b.selective_gate('Which film was released first, Film A or Film B?',views,['Film A','Film B'],{})
  self.assertFalse(gate['run_path'])
  self.assertTrue(b.selective_gate('Who?',views,[],{})['run_path'])
 def test_complete(self):
  r=Router();_,a=asyncio.run(b.retrieve_bridges(r,'Who?',{},[],{},llm=LLM([{'complete':True,'queries':[]}]),mode='path'))
  self.assertEqual(a['model_calls'],1);self.assertEqual(r.calls,[])
if __name__=='__main__':unittest.main()
