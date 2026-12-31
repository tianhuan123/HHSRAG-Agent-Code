"""IDE diagnostic: saved old_after prompts from three branches; no retrieval."""
import asyncio,json,hashlib,os,sys
from pathlib import Path
from datetime import datetime
from uuid import uuid4
from run_manifest_eval import find_project_root
CONFIG={'comparison_path':r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Results\manifest_dynamic\20261005_203723_24c51538\sentence_repack_20261005_211253_60f1750a\bridge_comparison.jsonl',
        'method_config':'Option/Method/HHSRAG.yaml','dataset':'2WikiMultiHopQA','repeats':3}

def select(path):
    rows=[json.loads(l) for l in Path(path).read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    found=[r for r in rows if r['stage']=='old_after' and r['question']=="Where did Julia Drusilla's father die?"]
    if len(found)!=3 or {r['mode'] for r in found}!={'regex','path','selective'}:raise ValueError('Expected exactly three Julia old_after records')
    for r in found:
        t=r['details']['answer_trace']
        if t.get('structured_validation') or t.get('relation_validation'):raise ValueError('Requires saved ordinary-answer prompts')
        if not t.get('prompt'):raise ValueError('Missing prompt')
    return found

async def main():
    rows=select(CONFIG['comparison_path']);root=find_project_root(Path(__file__).resolve().parent)
    if root is None:raise FileNotFoundError('Place script in project dynamic-manifest-eval')
    os.chdir(root);sys.path.insert(0,str(root))
    from Option.Config2 import Config
    import Core.Provider.OpenaiApi
    from Core.Provider.LLMProviderRegister import create_llm_instance
    opt=Config.parse(root/CONFIG['method_config'],dataset_name=CONFIG['dataset']);opt.llm.stream=False
    llm=create_llm_instance(opt.llm)
    out=Path(CONFIG['comparison_path']).parent/('julia_replay_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]);out.mkdir()
    result=[]
    for trial in range(CONFIG['repeats']):
        ordered=rows[trial%3:]+rows[:trial%3]
        for row in ordered:
            t=row['details']['answer_trace'];raw=await llm.aask(t['prompt'],max_tokens=1024)
            value=json.loads(raw) if isinstance(raw,str) else raw
            allowed={e['id'] for e in t['evidence']}
            if not isinstance(value,dict) or not isinstance(value.get('answer'),str) or not isinstance(value.get('evidence_ids'),list):raise ValueError('Invalid output')
            if any(c not in allowed for c in value['evidence_ids']):raise ValueError('Unknown evidence ID')
            if value['answer'].strip().lower()!='insufficient evidence' and not value['evidence_ids']:raise ValueError('Missing citations')
            record={'mode':row['mode'],'trial':trial+1,'original_prediction':row['prediction'],'answer':value['answer'],
                    'prompt_sha256':hashlib.sha256(t['prompt'].encode()).hexdigest(),'raw_response':str(raw),
                    'germanicus_contains_antioch':any('Antioch' in e['text'] for e in t['evidence'] if (e.get('document_provenance') or {}).get('title')=='Germanicus')}
            result.append(record)
            with (out/'replay.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    (out/'summary.json').write_text(json.dumps({'results':result,'temperature':getattr(opt.llm,'temperature',None),
        'model':getattr(opt.llm,'model',None),'note':'Saved prompts only. No retrieval or benchmark replacement. Each branch has different saved context; compare cautiously.'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('结果目录：',out)
if __name__=='__main__':asyncio.run(main())
