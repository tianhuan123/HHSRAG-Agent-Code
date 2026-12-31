import json
import tempfile
import unittest
from pathlib import Path
from evidence_tools import corpus_registry
from evidence_retrieval import EvidenceRetriever, excerpt
import test_llm_verifier as fixtures
from test_evidence_tools import CORPUS
from llm_evidence_verifier import verify_file, PROPOSER, CHECKER


class RetrievalTests(unittest.TestCase):
    def test_middle_and_footer_preserved_with_budget(self):
        text='irrelevant filler. '*700+' Universal travel adapters and 10,000 mAh power bank. '+'irrelevant filler. '*700+' Published by Wired on 2023-11-25.'
        result=excerpt(text,'Universal travel adapters 10,000 mAh power bank Wired 2023-11-25',2400)
        self.assertIn('Universal travel adapters',result)
        self.assertIn('Published by Wired on 2023-11-25.',result)
        self.assertLessEqual(len(result),2400)
        for part in result.split('\n[omitted]\n'):self.assertIn(part,text)

    def test_source_diversity_and_total_budget(self):
        corpus=[{'title':str(i),'text':'phone hardware software news '*100+' Published by The Verge.'} for i in range(12)]
        corpus.append({'title':'Age','text':'phone hardware. Published by The Age.'})
        reg=corpus_registry(corpus)
        docs,info=EvidenceRetriever(reg).retrieve({'question':'Compare phone hardware in The Verge and The Age','candidates':[]},
            {'candidate_limit':4,'source_candidate_limit':1,'document_char_limit':1000,'total_document_char_limit':2000})
        self.assertTrue(any(d['title']=='Age' for d in docs.values()))
        self.assertTrue(any('The Verge' in d['text'] for d in docs.values()))
        self.assertLessEqual(info['supplied_text_characters'],2000)

    def test_negative_requires_contradiction(self):
        for prompt in (PROPOSER,CHECKER):
            self.assertIn('missing mentions, or failed search NEVER prove no',prompt)
            self.assertIn('one document alone refutes',prompt)

    def test_changed_retrieval_policy_rechecks_cached_rejection(self):
        with tempfile.TemporaryDirectory() as out:
            _,p,s=fixtures.Tests().setup_case(out)
            verify_file(p,CORPUS,out,s,fixtures.MockClient(accept=False))
            s['source_candidate_limit']=2
            client=fixtures.MockClient()
            path,counts=verify_file(p,CORPUS,out,s,client)
            self.assertEqual(client.calls,2)
            self.assertEqual(counts['llm_approved'],1)
            self.assertIn('candidate_doc_ids',json.loads(path.read_text())[0]['llm_retrieval'])

if __name__=='__main__':unittest.main()
