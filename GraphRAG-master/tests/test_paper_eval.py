"""Self-contained protocol tests; not performance evidence for real RAG."""
import asyncio
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE/'Core/Evaluation/DynamicBench'
# Load new modules only, avoiding unavailable full-project dependencies.
namespace = 'paper_tests'
package = types.ModuleType(namespace)
package.__path__ = [str(PKG)]
sys.modules[namespace] = package
for name in ('qa_metrics','paper_eval'):
    spec = importlib.util.spec_from_file_location(namespace+'.'+name, PKG/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
from paper_tests.paper_eval import run_protocol, UsageLedger, export_tables
from paper_tests.qa_metrics import score_answer


class FakeRunner:
    def __init__(self, fail=False):
        self._static_built = False
        self.digimon = self
        self.ledger = UsageLedger()
        self.updated = False
        self.fail = fail
    async def build_static_corpus_once(self, cases, base_docs):
        self._static_built = True
        self.ledger.record(500,50)  # initial build must be excluded
    async def dynamic_insert(self, docs):
        self.updated = True
        self.ledger.record(100,10)
        self.ledger.record(20,2)  # retry must be included
        return {'ok':True}
    async def _query_with_details(self, q):
        self.ledger.record(40,4)  # query tokens must be excluded
        if self.fail and q == 'Where does Bob work?' and self.updated:
            raise RuntimeError('query failure')
        return {'pred_answer': 'Rome' if 'Bob' in q else 'Berlin'}
    def _extract_pred(self, out):
        return out['pred_answer']


class Tests(unittest.TestCase):
    def manifest(self):
        return json.loads((HERE/'manifest.example.json').read_text())
    def test_scores(self):
        self.assertEqual(score_answer('The Rome!', ['Rome'], 'HotpotQA')['em'],1)
        self.assertEqual(score_answer('New', ['New York'], 'MuSiQue')['em'],0)
        self.assertAlmostEqual(score_answer('New', ['New York'], 'MuSiQue')['f1'],2/3)
        self.assertEqual(score_answer('yes extra', ['yes'], 'HotpotQA')['f1'],0)
        self.assertEqual(score_answer('Roma', ['Rome','Roma'], '2WikiMultiHopQA')['em'],1)
    def test_protocol_and_tokens(self):
        runner = FakeRunner()
        with tempfile.TemporaryDirectory() as dest:
            result = asyncio.run(run_protocol(runner,self.manifest(),dest,token_counter=runner.ledger.snapshot))
            self.assertEqual(result['stability']['OE-B'],100)
            self.assertEqual(result['stability']['UE'],100)
            self.assertEqual(result['efficiency']['IT'],.12)
            self.assertEqual(result['efficiency']['OT'],.012)
            self.assertTrue((Path(dest)/'table4-3.tex').exists())
            with self.assertRaises(ValueError):
                asyncio.run(run_protocol(runner,self.manifest(),dest))
    def test_error_denominator_and_missing_usage(self):
        with tempfile.TemporaryDirectory() as dest:
            result = asyncio.run(run_protocol(FakeRunner(True),self.manifest(),dest))
            self.assertEqual(result['stability']['OE-A'],0)
            self.assertEqual(result['metadata']['query_errors'],1)
            self.assertIsNone(result['efficiency']['IT'])
            with self.assertRaises(ValueError):
                export_tables([result,result],dest)
    def test_incomplete_usage(self):
        runner = FakeRunner()
        async def ready():
            runner.ledger.record(None,None)
        with tempfile.TemporaryDirectory() as dest:
            result = asyncio.run(run_protocol(runner,self.manifest(),dest,token_counter=runner.ledger.snapshot,update_ready=ready))
            self.assertIsNone(result['efficiency']['IT'])


if __name__ == '__main__':
    unittest.main()
