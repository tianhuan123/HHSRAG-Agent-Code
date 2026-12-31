import asyncio,copy,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from manifest_evaluator import validate,evaluate
from smoke_subset import make_smoke_manifest
from official_aliases import attach_aliases
from controlled_protocol import lookup

def fixture():
 def q(i,a,s,t=None):return {'id':i,'question':i+'?','answers':[a],'support_doc_ids':s,**({'case_id':i,'update_type':t} if t else {})}
 types=('entity_attribute_update','bridge_replacement','theme_expansion')
 before=[q('a','old alpha',['d1'],types[0]),q('b','old beta',['d2'],types[1])]
 return {'schema_version':'controlled_update.v1','dataset':'test','initial_doc_ids':['d0','d1','d2'],'initial_docs':['control','attribute old','bridge old'],'update_doc_ids':['u1','u2','u3'],'update_docs':['attribute new','bridge new','theme new'],'old_questions':[q('o','control',['d0'])],'changed_questions_before':before,'updated_questions':[q('a','new alpha',['u1'],types[0]),q('b','new beta',['u2'],types[1]),q('c','theme',['u3'],types[2])],'protocol':{'type':'controlled_counterfactual_update','facts_modified':True,'type_counts':dict.fromkeys(types,1)}}
class Tests(unittest.TestCase):
 def test_pairs_and_smoke(self):
  m=fixture();validate(m);x=make_smoke_manifest(m,{'enabled':True,'per_type':1,'old_questions':1,'initial_docs':3});validate(x)
  self.assertEqual(set(x['initial_doc_ids']),{'d0','d1','d2'})
  m['changed_questions_before'][0]['answers']=['new alpha']
  with self.assertRaises(ValueError):validate(m)
 def test_alias_protection_and_lookup(self):
  m=fixture()
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);dev=[{'_id':q['id'],'question':q['question'],'answer':q['answers'][0]} for q in m['old_questions']+m['changed_questions_before']+[m['updated_questions'][2]]]
   (p/'dev').write_text(json.dumps(dev));(p/'alias').write_text('[]');attach_aliases(m,p/'dev',p/'alias')
   self.assertEqual(m['updated_questions'][0]['answers'],['new alpha'])
   self.assertEqual(lookup(m)[('changed_before','a')]['answers'],['old alpha'])
 def test_full_flow(self):
  class Engine:
   def __init__(self):
    self.updated=False;self.calls=[];self.prompt=0;self.completion=0
    async def aask(*a,**k):return ''
    self.llm=SimpleNamespace(aask=aask)
   async def insert(self,docs):self.calls.append('insert')
   async def dynamic_insert(self,docs,**kw):self.calls.append('update');self.updated=True;self.prompt+=10;return {}
   async def query_with_details(self,q):
    self.calls.append(q)
    pred={'o?':'control','a?':'new alpha' if self.updated else 'old alpha','b?':'new beta' if self.updated else 'old beta','c?':'theme'}[q]
    doc={'o?':'d0','a?':'u1' if self.updated else 'd1','b?':'u2' if self.updated else 'd2','c?':'u3'}[q]
    return {'answer':pred,'answer_trace':{'evidence':[{'doc_id':doc}]}}
  with tempfile.TemporaryDirectory() as t:
   e=Engine();s=asyncio.run(evaluate(e,fixture(),t,{'prompt_tokens':'prompt','completion_tokens':'completion'}))
   self.assertEqual(e.calls,['insert','o?','a?','b?','update','o?','a?','b?','c?'])
   self.assertEqual(s['changed_before']['EM'],100)
   self.assertEqual(s['controlled_results']['macro_average']['F1'],100)
   self.assertEqual(s['controlled_results']['macro_average']['Recall@5'],100)
   self.assertEqual(s['update_tokens']['total_tokens'],10)
   self.assertTrue((Path(t)/'controlled_summary.json').exists())
