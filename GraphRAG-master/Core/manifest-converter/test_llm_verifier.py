import copy
import json
import tempfile
import unittest
from pathlib import Path
from evidence_tools import prepare,merge
from llm_evidence_verifier import verify_file,validate_proposal
from test_evidence_tools import QUESTIONS,CORPUS


class MockClient:
    def __init__(self,accept=True,bad_quote=False):
        self.accept=accept;self.bad_quote=bad_quote;self.calls=0
    def call(self,system,payload,model=None):
        self.calls+=1
        base={'accepted':self.accept,'supports_answer':self.accept,'multi_document_necessary':self.accept,'confidence':.99,'reason':'person -> college -> city'}
        if 'proposal' not in payload:
            docs=payload['documents']
            # Choose the test's actual pair; candidate IDs order is irrelevant.
            docs=[d for d in docs if d['title'] in ('Alice','Rose College')]
            base.update(support_doc_ids=[d['doc_id'] for d in docs],evidence_steps=[{'doc_id':d['doc_id'],'quote':'fabricated' if self.bad_quote else d['text'],'role':'link'} for d in docs])
        return base,{'usage':{'prompt_tokens':10}}


class Tests(unittest.TestCase):
    def setup_case(self,out):
        q,r,c=prepare(QUESTIONS[:1],CORPUS,'2WikiMultiHopQA')
        p=Path(out)/'evidence_review.json';p.write_text(json.dumps(r))
        settings={'enabled':True,'model':'mock','max_questions':10,'candidate_limit':6,'document_char_limit':12000,'confidence_threshold':.9}
        return q,p,settings
    def test_accept_and_explicit_merge(self):
        with tempfile.TemporaryDirectory() as out:
            q,p,s=self.setup_case(out);client=MockClient()
            result,counts=verify_file(p,CORPUS,out,s,client)
            r=json.loads(result.read_text())
            self.assertEqual(counts['llm_approved'],1)
            self.assertEqual(client.calls,2)
            self.assertEqual(len(merge(q,r,CORPUS)[0]),0)
            self.assertEqual(len(merge(q,r,CORPUS,allow_llm_verified=True)[0]),1)
            cached=MockClient()
            verify_file(p,CORPUS,out,s,cached)
            self.assertEqual(cached.calls,0)
    def test_api_error_remains_pending_and_reports_detail(self):
        class Failed:
            def call(self,*args): return None, {'error':'HTTP 401: invalid API key'}
        with tempfile.TemporaryDirectory() as out:
            q,p,s=self.setup_case(out)
            result,c=verify_file(p,CORPUS,out,s,Failed())
            row=json.loads(result.read_text())[0]
            self.assertEqual(c['pending'],1)
            self.assertIn('HTTP 401',row['llm_error'])
    def test_fabricated_quote_rejected(self):
        with tempfile.TemporaryDirectory() as out:
            q,p,s=self.setup_case(out)
            _,c=verify_file(p,CORPUS,out,s,MockClient(bad_quote=True))
            self.assertEqual(c['llm_rejected'],1)
    def test_semantic_rejection(self):
        with tempfile.TemporaryDirectory() as out:
            q,p,s=self.setup_case(out)
            _,c=verify_file(p,CORPUS,out,s,MockClient(accept=False))
            self.assertEqual(c['llm_approved'],0)
    def test_checker_disagreement(self):
        class Disagree(MockClient):
            def call(self,system,payload,model=None):
                v,raw=super().call(system,payload,model)
                if 'proposal' in payload:v['accepted']=False
                return v,raw
        with tempfile.TemporaryDirectory() as out:
            q,p,s=self.setup_case(out)
            _,c=verify_file(p,CORPUS,out,s,Disagree())
            self.assertEqual(c['llm_rejected'],1)


if __name__=='__main__':unittest.main()
