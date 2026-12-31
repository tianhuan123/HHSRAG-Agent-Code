"""Run directly in IDE; no model, index or third-party dependency required."""
import asyncio
import importlib.util
import sys
import types
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parent/'Core'/'Query'
# Isolate small helpers from Core.Query's heavy package initializer.
namespace='patch_offline'
sys.modules[namespace]=types.ModuleType(namespace)
def load(name):
    spec=importlib.util.spec_from_file_location(namespace+'.'+name,ROOT/(name+'.py'))
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    spec.loader.exec_module(module);return module
structure=load('query_structure');selection=load('evidence_selection')
# Execute helper imports against the isolated namespace, without altering Core.
source=(ROOT/'bridge_retrieval.py').read_text().replace('Core.Query.',namespace+'.')
bridge=types.ModuleType(namespace+'.bridge_retrieval');exec(compile(source,str(ROOT/'bridge_retrieval.py'),'exec'),bridge.__dict__)

class Tests(unittest.TestCase):
    def test_director_single_of(self):
        c=structure.relation_chain('Where does the director of film Le Trio En Si Bémol work at?')
        self.assertEqual(c['subject'],'Le Trio En Si Bémol')
    def test_grandparent_generations(self):
        c=structure.relation_chain("Who is Sir Tancred Robinson, 3Rd Baronet's paternal grandfather?")
        self.assertEqual(c['steps'],['father','father'])
        c=structure.relation_chain('Who is the maternal grandmother of Alice?')
        self.assertEqual(c['subject'],'Alice');self.assertEqual(c['steps'],['mother','mother'])
    def test_possessive_work(self):
        c=structure.relation_chain("Where does Michael Reagan's mother work at?")
        self.assertEqual(c['subject'],'Michael Reagan');self.assertEqual(c['steps'],['mother','workplace'])
    def test_existing_comparison_and_inlaw(self):
        self.assertEqual(structure.comparison_pair('Which film, School For Girls or I, His Father?'),['School For Girls','I, His Father'])
        self.assertEqual(structure.relation_chain('Who is the sibling-in-law of Tharrawaddy Min?')['kind'],'kinship_chain')
    def test_nonrelation(self):
        self.assertEqual(structure.relation_chain('Who was born first out of Alice and Bob?'),{})
    def test_end_to_end_bridge_and_pack(self):
        movie={'chunk_key':'movie','text':'Le trio en si bémol\nA comedy directed by Éric Rohmer in 1988.'}
        person={'chunk_key':'person','text':'Éric Rohmer\nHe edited Cahiers du cinéma from 1957 to 1963.'}
        class Router:
            def __init__(self):self.calls=[]
            async def run_baseline_debug_retrieval_pipeline(self,query,gold_answers):
                self.calls.append((query,gold_answers))
                return {'fused_chunk_records':[person if query=='Éric Rohmer' else movie]}
        r=Router();q='Where does the director of film Le Trio En Si Bémol work at?'
        extra,audit=asyncio.run(bridge.retrieve_bridges(r,q,{'initial':[movie]},[],structure.relation_chain(q)))
        self.assertEqual(audit['extracted_bridge_queries'],['Éric Rohmer'])
        self.assertEqual(r.calls,[('Le Trio En Si Bémol',[]),('Éric Rohmer',[])])
        evidence=selection.pack(q,extra)
        self.assertIn('person',[e['chunk_key'] for e in evidence])
        self.assertEqual(audit['runs'][1]['returned_documents'][0]['title'],'Éric Rohmer')
    def test_disabled_has_no_calls(self):
        class Router:
            async def run_baseline_debug_retrieval_pipeline(self,**kwargs):raise AssertionError('Unexpected query')
        rows,audit=asyncio.run(bridge.retrieve_bridges(Router(),'What year?',{},[],{}))
        self.assertEqual(rows,[]);self.assertFalse(audit['enabled'])

if __name__=='__main__':unittest.main()
