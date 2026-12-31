"""Run in IDE from the project root or any project subfolder."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
from controlled_protocol import groups as protocol_groups
import sys
from datetime import datetime
from uuid import uuid4

def find_project_root(start):
    start=Path(start).resolve()
    for candidate in (start,*start.parents):
        if (candidate/'Core'/'GraphRAG.py').is_file() and (candidate/'Option'/'Config2.py').is_file():
            return candidate
    return None

script_dir=Path(__file__).resolve().parent
project_dir=find_project_root(script_dir) or script_dir
sys.path.insert(0,str(project_dir))
dataset_dir=r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Core\manifest-converter\data-convert'
dataset_name='hotpotqa'  # hotpotqa / musique / 2WikiMultiHopQA
CONFIG={
    'resume_run_dir':r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Results\hotpotqa_v1\20261006_130049_d27d4047',
    'manifest_path':dataset_dir+rf'\{dataset_name}\dynamic_100_100_seed49\manifest.json',
    'official_dev_path':dataset_dir+rf'\{dataset_name}\official_dev.json',
    'official_alias_path':dataset_dir+rf'\{dataset_name}\id_aliases.json',
    'method_config':str(project_dir/'Option'/'Method'/'HHSRAG.yaml'),
    'config_dataset_name':dataset_name,  # 必须是Config.parse支持的名称；与manifest标签可不同
    'output_root':str(project_dir/'Results'/'hotpotqa_v1'),
    'answer_mode':'evidence_qa',  # 统一证据生成；legacy保留原职业/属性候选逻辑
    'mode':'evaluate',  # 首次validate；检查通过后改evaluate再运行
    # 填实际LLM累计usage计数器属性路径；必须不因get_last_stage_cost调用而清零。
    # 示例路径仅作说明：llm.cost_manager.total_prompt_tokens。未配置则输出空值。
    'token_counter_paths':{},
    'smoke': {
        'enabled': True,
        'old_questions': 100,
        'new_questions': 100,
        'initial_docs': 5000,
        'seed': 45,
    },
}

async def main():
    from manifest_evaluator import validate,evaluate,save
    source=Path(CONFIG['resume_run_dir'])
    path=source/'effective_manifest.json'
    metadata=json.loads((source/'run_metadata.json').read_text(encoding='utf-8-sig'))
    prior_progress=json.loads((source/'progress.json').read_text(encoding='utf-8-sig'))
    if prior_progress.get('status')!='failed' or 'old_before' not in prior_progress or 'update_sec' not in prior_progress:
        raise ValueError('This recovery requires a failed run after the update')
    if not path.is_file():
        path=Path(metadata['manifest_path'])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata['manifest_sha256']:
        raise ValueError('Effective manifest hash mismatch')
    manifest=json.loads(path.read_text(encoding='utf-8-sig'))
    prior=[json.loads(line) for line in (source/'predictions.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    groups=protocol_groups(manifest)
    allowed={(stage,q['id']):q for stage,questions in groups.items() for q in questions}
    chosen={}
    for record in prior:
        key=(record['stage'],record['question_id'])
        q=allowed.get(key)
        if q is None or record['question']!=q['question'] or record['gold_answers']!=q['answers']:
            raise ValueError('Prior prediction does not match effective manifest')
        if record['status']=='error':
            if record.get('error_type')=='malformed_json' or record.get('error','').startswith('JSONDecodeError('):
                record=dict(record,error_type='malformed_json',em=0.,f1=0.)
            else:
                raise ValueError('Non-JSON query error requires investigation')
        elif record['status']!='ok':
            raise ValueError('Unknown prior status')
        previous=chosen.get(key)
        if previous is None or (previous['status']=='error' and record['status']=='ok'):
            chosen[key]=record
        elif previous['status']=='ok' and record['status']=='ok':
            raise ValueError('Duplicate successful query')
    successes=list(chosen.values())  # Includes terminal malformed-JSON errors.
    for stage,questions in groups.items():
        retained_ids={r['question_id'] for r in successes if r['stage']==stage}
        if retained_ids!={q['id'] for q in questions[:len(retained_ids)]}:
            raise ValueError('Retained records must form a prefix in each stage')
    if len([r for r in successes if r['stage']=='old_before'])!=len(manifest['old_questions']):
        raise ValueError('old_before must be complete')
    if metadata.get('bridge_mode')!='selective' or metadata.get('config_dataset_name')!=CONFIG['config_dataset_name']:
        raise ValueError('Dataset/branch mismatch')
    alias_audit=json.loads((source/'alias_audit.json').read_text(encoding='utf-8-sig'))
    audit=validate(manifest);print(json.dumps(audit,ensure_ascii=False,indent=2))
    if CONFIG['mode']=='validate':
        print('恢复检查通过，各阶段保留数：',{stage:sum(r['stage']==stage for r in successes) for stage in groups});return
    if CONFIG['mode']!='evaluate':raise ValueError('mode必须是validate或evaluate')
    root=find_project_root(script_dir)
    if root is None:raise FileNotFoundError('无法找到包含Core/GraphRAG.py与Option/Config2.py的项目根目录。请把两个入口文件放入项目目录或其子目录。')
    config_path=Path(CONFIG['method_config'])
    if not config_path.is_absolute():config_path=root/config_path
    if not config_path.is_file():raise FileNotFoundError('方法配置不存在：'+str(config_path))
    if hashlib.sha256(config_path.read_bytes()).hexdigest()!=metadata['method_config_sha256']:
        raise ValueError('Method YAML changed since original run')
    # Config2.default() runs during import and reads project-relative YAML paths.
    os.chdir(root)
    sys.path.insert(0,str(root))
    print('项目工作目录：',root,flush=True)
    print('方法配置：',config_path,flush=True)
    os.environ.setdefault('OMP_NUM_THREADS','1')
    from Core.GraphRAG import GraphRAG
    from Option.Config2 import Config
    run_id=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]
    out=Path(CONFIG['output_root'])/run_id
    out.mkdir(parents=True,exist_ok=False)
    opt=Config.parse(config_path,dataset_name=CONFIG['config_dataset_name'])
    if hasattr(opt.llm,'stream'):opt.llm.stream=False  # 实验使用非流式响应以读取API usage
    # Unique workspace prevents existing static or updated index leakage.
    opt.working_dir=str(out/'index_workspace')
    opt.index_name='manifest_fresh_'+run_id
    save(out/'run_metadata.json',{'manifest_path':str(path),'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
         'method_config_path':str(config_path),'method_config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
         'working_dir':opt.working_dir,'index_name':opt.index_name,'dataset_label':manifest['dataset'],
         'config_dataset_name':CONFIG['config_dataset_name'],'fresh_workspace_enforced':True,'bridge_mode':'selective'})
    save(out/'effective_manifest.json',manifest)
    save(out/'recovery_audit.json',{'source_run':str(source),'policy':'reconstructed_index_retained_completed_queries',
        'retained_successes':sum(r['status']=='ok' for r in successes),'retained_errors':sum(r['status']=='error' for r in successes),'original_progress':prior_progress,'prior_failures':[r for r in prior if r['status']!='ok'],
        'warning':'Fresh index reconstruction; no guarantee of identical retrieval. Do not pool as seamless original-run results.'})
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as stream:
        for record in successes:stream.write(json.dumps(record,ensure_ascii=False)+'\n')
    (out/'prior_predictions.jsonl').write_bytes((source/'predictions.jsonl').read_bytes())
    for name in ('query_details.jsonl','query_failures.jsonl'):
        if (source/name).is_file():(out/name).write_bytes((source/name).read_bytes())
    save(out/'alias_audit.json',alias_audit)
    print('结果目录：',out,flush=True)
    engine=GraphRAG(config=opt)
    original_query=engine.query_with_details
    async def selective_query(query):
        if engine._querier is None:raise RuntimeError('Query engine not initialized')
        engine._querier._bridge_mode='selective'
        return await original_query(query)
    engine.query_with_details=selective_query
    summary=await evaluate(engine,manifest,out,CONFIG['token_counter_paths'],answer_mode=CONFIG['answer_mode'],resume_records=successes)
    print('评测完成：',summary['status']);print('结果目录：',out)

if __name__=='__main__':asyncio.run(main())
