import ast
import asyncio
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from typing import Dict,Iterable,Any,List,Union,Optional
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def function(file,name,cls=None):
    tree=ast.parse((ROOT/file).read_text())
    if cls:tree=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)
    ns=dict(Dict=Dict,Iterable=Iterable,Any=Any,List=List,Union=Union,Optional=Optional,np=np,asyncio=asyncio,BaseModel=type("BaseModel",(),{}))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(file),'exec'),ns)
    return ns[name],ns

def module(file):
    spec=importlib.util.spec_from_file_location('unit',ROOT/file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class Tests(unittest.TestCase):
    def test_chunk_indices_do_not_collide_and_duplicate_stable(self):
        fn,_=function('Core/Storage/ChunkKVStorage.py','upsert','ChunkKVStorage')
        store=SimpleNamespace(_data={},_chunk={},_key_to_index={},_np_keys=None)
        a=SimpleNamespace(index=0);b=SimpleNamespace(index=0);newa=SimpleNamespace(index=0)
        asyncio.run(fn(store,'a',a));asyncio.run(fn(store,'b',b));asyncio.run(fn(store,'a',newa))
        self.assertEqual(store._key_to_index,{'a':0,'b':1})
        self.assertIs(store._data[1],b);self.assertEqual(newa.index,0)
    def test_recursive_method_overrides_defaults(self):
        fn,ns=function('Option/Config2.py','merge_dict');ns['merge_dict']=fn
        self.assertEqual(fn([{'graph':{'a':1,'b':2}},{'graph':{'a':3}}]),{'graph':{'a':3,'b':2}})
    def test_existing_hnsw_appends_new_entities(self):
        fn,ns=function('Core/Index/HyperbolicHNSWIndex.py','build_index','HyperbolicHNSWIndex')
        class Store:
            def __init__(self):self.index=SimpleNamespace(ntotal=1);self.dim=2;self.hyp_store={'old':np.zeros(2)};self.id_map=['old']
            def add_batch(self,ids,z):
                self.id_map.extend(ids)
                for i,nid in enumerate(ids):self.hyp_store[nid]=z[i]
                self.index.ntotal+=len(ids)
            def save(self):pass
        store=Store()
        asyncio.run(fn(store,[{'entity_name':'old','embedding':[1,1]},{'entity_name':'new','embedding':[2,2]}],[],False))
        self.assertEqual(store.id_map,['old','new']);self.assertEqual(store.index.ntotal,2)
        self.assertTrue(np.all(store.hyp_store['old']==0))
    def test_bridge_removal_degrades_path(self):
        m=module('Core/Common/structural_counterfactual.py')
        result=m.verify_bridge('new',['A','B'],{'A':{'new','old1'},'B':{'new','old2'}})
        self.assertTrue(result['tested']);self.assertGreater(result['closure_drop'],0)
    def test_redundant_bridge_removal_survives(self):
        m=module('Core/Common/structural_counterfactual.py')
        result=m.verify_bridge('new',['A','B'],{'A':{'new','old'},'B':{'new','old'}})
        self.assertEqual(result['closure_drop'],0)
    def test_isolated_evidence_is_not_conflict(self):
        m=module('Core/Common/structural_counterfactual.py')
        result=m.verify_bridge('new',['A'],{'A':{'new'}})
        self.assertFalse(result['tested']);self.assertFalse(result['semantic_conflict_verified'])
    def test_api_and_estimates_separate(self):
        meter=module('Core/Common/UsageAudit.py').UsageAudit()
        meter.record({'prompt_tokens':7,'completion_tokens':3},'api')
        meter.record({'prompt_tokens':100,'completion_tokens':50},'estimate')
        meter.record(None,'api');d=meter.snapshot()
        self.assertEqual(d['input_tokens'],7);self.assertEqual(d['output_tokens'],3)
        self.assertEqual(d['missing_usage'],2);self.assertEqual(d['estimated_responses'],1)
    def test_update_missing_usage_does_not_become_zero(self):
        m=module('dynamic-manifest-eval/manifest_evaluator.py')
        out=m.token_delta({'prompt_tokens':0,'completion_tokens':0,'missing_usage':0},
                          {'prompt_tokens':7,'completion_tokens':3,'missing_usage':1})
        self.assertIsNone(out['total_tokens']);self.assertEqual(out['observed_prompt_tokens'],7)
    def test_provider_usage_recorded_without_legacy_calc_usage(self):
        fn,ns=function('Core/Provider/BaseLLM.py','_update_costs','BaseLLM')
        ns['BaseModel']=type('BaseModel',(),{});ns['logger']=SimpleNamespace(error=lambda x:None)
        audit=module('Core/Common/UsageAudit.py').UsageAudit()
        instance=SimpleNamespace(config=SimpleNamespace(calc_usage=False),pricing_plan='test',model='test',cost_manager=None,_get_usage_audit=lambda:audit)
        fn(instance,{'prompt_tokens':2,'completion_tokens':1},usage_source='api')
        self.assertEqual(audit.snapshot()['input_tokens'],2)

if __name__=='__main__':unittest.main()
