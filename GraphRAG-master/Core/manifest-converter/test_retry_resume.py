import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import test_llm_verifier as fixtures
from test_evidence_tools import CORPUS
from evidence_tools import digest
from llm_evidence_verifier import ChatClient, verify_file, atomic_write

class RetryTests(unittest.TestCase):
    def test_length_retries_increase_budget_and_preserve_responses(self):
        requests=[]
        class Response:
            def __init__(self,data):self.data=data
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self):return json.dumps(self.data).encode()
        def respond(req,**kwargs):
            requests.append(json.loads(req.data))
            return Response({'choices':[{'finish_reason':'length' if len(requests)==1 else 'stop','message':{'content':'' if len(requests)==1 else '{"accepted":false}'}}],'usage':{'completion_tokens':1}})
        with patch.dict('os.environ',{'LLM_API_KEY':'test-key'}),patch('urllib.request.urlopen',side_effect=respond):
            verdict,raw=ChatClient({'base_url':'https://example.com','model':'mock','max_output_tokens':8192,'retries':2}).call('JSON',{})
        self.assertEqual([r['max_tokens'] for r in requests],[8192,16384])
        self.assertFalse(verdict['accepted'])
        self.assertEqual(len(raw['attempts']),2)

    def test_legacy_policy_migrates_without_rejudging(self):
        with tempfile.TemporaryDirectory() as out:
            _,p,s=fixtures.Tests().setup_case(out)
            path,_=verify_file(p,CORPUS,out,s,fixtures.MockClient())
            summary_path=Path(out)/'llm_verification_summary.json'
            summary=json.loads(summary_path.read_text())
            summary['policy']['max_output_tokens']=8192
            old_hash=digest(json.dumps(summary['policy'],sort_keys=True,ensure_ascii=False))
            summary['policy_sha256']=old_hash
            summary_path.write_text(json.dumps(summary))
            rows=json.loads(path.read_text());rows[0]['llm_policy_sha256']=old_hash;path.write_text(json.dumps(rows))
            s['max_output_tokens']=16384
            client=fixtures.MockClient();_,counts=verify_file(p,CORPUS,out,s,client)
            self.assertEqual(client.calls,0)
            self.assertEqual(counts['llm_approved'],1)

    def test_save_failure_leaves_checkpoint_and_old_file(self):
        with tempfile.TemporaryDirectory() as out:
            p=Path(out)/'review.json';p.write_text('["old"]')
            with patch('os.replace',side_effect=PermissionError),patch('time.sleep'):
                with self.assertRaisesRegex(PermissionError,'最新结果保留'):
                    atomic_write(p,['new'])
            self.assertEqual(json.loads(p.read_text()),['old'])
            self.assertEqual(json.loads(p.with_name(p.name+'.tmp').read_text()),['new'])
