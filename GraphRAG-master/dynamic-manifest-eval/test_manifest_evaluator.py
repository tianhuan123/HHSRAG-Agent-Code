import asyncio
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from manifest_evaluator import validate,score,evaluate

M={'schema_version':'dynamic_manifest.v1','dataset':'test','initial_docs':['old'],'initial_doc_ids':['d1'],'update_docs':['new'],'update_doc_ids':['d2'],
'old_questions':[{'id':'q1','question':'old?','answers':['The apple'],'support_doc_ids':['d1']}],
'updated_questions':[{'id':'q2','question':'new?','answers':['yes'],'support_doc_ids':['d1','d2']}]}

class Tests(unittest.TestCase):
    def test_normalized_and_non_substring(self):
        self.assertEqual(score('Apple',['The apple']),(1,1))
        self.assertEqual(score('yes, because reasons',['yes']),(0,0))
        self.assertEqual(score('red apple',['apple']),(0,2/3))
    def test_leakage_rejected(self):
        m=copy.deepcopy(M);m['update_doc_ids']=['d1']
        with self.assertRaises(ValueError):validate(m)
    def test_full_sequence_and_token_stage(self):
        class Engine:
            def __init__(self):
                self.events=[];self.prompt=0;self.completion=0
                async def aask(*args,**kwargs):return ''
                self.llm=SimpleNamespace(aask=aask)
            async def insert(self,docs):self.events.append(('insert',docs));self.prompt+=100
            async def query_with_details(self,q):
                self.events.append(('query',q));self.prompt+=10
                return {'pred_answer':'apple' if q=='old?' else 'yes'}
            async def dynamic_insert(self,docs,**kwargs):
                self.events.append(('update',docs));self.prompt+=20;self.completion+=4
                return {'num_new_chunks':1}
        with tempfile.TemporaryDirectory() as out:
            e=Engine();s=asyncio.run(evaluate(e,M,out,{'prompt_tokens':'prompt','completion_tokens':'completion'}))
            self.assertEqual([a for a,b in e.events],['insert','query','update','query','query'])
            self.assertEqual(s['update_tokens']['total_tokens'],24)
            self.assertEqual(s['old_before']['EM'],100)
            self.assertTrue((Path(out)/'table4_3.csv').exists())
    def test_unknown_tokens_remain_null(self):
        from manifest_evaluator import token_snapshot,token_delta
        s=token_snapshot(SimpleNamespace(),{})
        self.assertIsNone(token_delta(s,s)['total_tokens'])
