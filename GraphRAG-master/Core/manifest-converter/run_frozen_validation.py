"""Run in IDE: snapshot installed code; exclude historical questions; no model calls."""
import hashlib,json,shutil,copy
from pathlib import Path
from datetime import datetime,timezone
from run_heldout_manifest import run as build_split,question_id

project_dir=Path(r'D:\Program Files (x86)\pythonTest\GraphRAG-master')
dataset_dir=project_dir/'Core'/'manifest-converter'/'data-convert'
base=dataset_dir/'2WikiMultiHopQA'
CONFIG={
 'project_dir':project_dir,
 'dataset':'2WikiMultiHopQA',
 'corpus_path':base/'Corpus.json',
 'questions_path':base/'official_dynamic_output'/'questions_verified.json',
 'exclude_manifest_paths':[Path(__file__).resolve().parent/'known_development_questions.json',base/'official_dynamic_output'/'manifest.json',base/'official_dynamic_validation_01'/'manifest.json'],
 # Add other historical result directories here if they were saved elsewhere.
 'history_roots':[project_dir/'Results'],
 'output_dir':base/'official_dynamic_validation_02',
 'freeze_dir':base/'dhhs_code_freeze_01',
 'old_count':10,'new_count':10,'seed':47,
}

def collect_history(config):
    dataset=config['dataset'];questions={};inputs=[]
    def add(q):
        if not isinstance(q,dict) or not q.get('question'):return
        value=q.get('question_id') or q.get('source_id') or q.get('_id') or q.get('id')
        if value is None:return
        ident=question_id({'id':value},dataset)
        if ':' in ident:raise ValueError('Unexpected question namespace: '+ident)
        questions[(ident,' '.join(q['question'].casefold().split()))]={'id':ident,'question':q['question']}
    for value in config['exclude_manifest_paths']:
        path=Path(value)
        if not path.is_file():raise FileNotFoundError('Historical manifest missing: '+str(path))
        data=json.loads(path.read_text(encoding='utf-8-sig'))
        if data.get('dataset')!=dataset:raise ValueError('Historical dataset mismatch')
        for group in ('old_questions','updated_questions'):
            for q in data[group]:add(q)
        inputs.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    for value in config['history_roots']:
        root=Path(value)
        if not root.is_dir():raise FileNotFoundError('Historical result root missing: '+str(root))
        paths=sorted(set(root.rglob('predictions*.jsonl'))|set(root.rglob('bridge_comparison*.jsonl'))|set(root.rglob('effective_manifest.json')))
        for path in paths:
            if path.suffix=='.json':
                data=json.loads(path.read_text(encoding='utf-8-sig'))
                if data.get('dataset')!=dataset:continue
                for group in ('old_questions','updated_questions'):
                    for q in data.get(group,[]):add(q)
            else:
                for line in path.read_text(encoding='utf-8-sig').splitlines():
                    if line.strip():add(json.loads(line))
            inputs.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    if not questions:raise ValueError('No historical questions collected')
    return {'dataset':dataset,'old_questions':list(questions.values()),'updated_questions':[]},inputs

def freeze_code(config):
    root=Path(config['project_dir']);out=Path(config['freeze_dir'])
    if out.exists():raise FileExistsError('Freeze directory already exists: '+str(out))
    required=['Core/Query/evidence_selection.py','Core/Query/bridge_retrieval.py','Core/Query/HhsQuery.py','Core/GraphRAG.py',
              'dynamic-manifest-eval/run_manifest_eval.py','dynamic-manifest-eval/run_bridge_comparison_three.py','Option/Method/HHSRAG.yaml']
    for name in required:
        if not (root/name).is_file():raise FileNotFoundError('Missing installed file: '+name)
    selection=(root/required[0]).read_text(encoding='utf-8-sig');bridge=(root/required[1]).read_text(encoding='utf-8-sig')
    if 'question_relation_sentences_v3' not in selection or 'duplicate_entity_relation' not in bridge:
        raise ValueError('Install sentence-selection and entity-relation dedup patches before freeze')
    paths=set()
    for name in ('Core','Option','dynamic-manifest-eval'):
        for path in (root/name).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix.lower() in {'.py','.yaml','.yml'}:paths.add(path)
    out.mkdir(parents=True,exist_ok=False);files=[]
    for path in sorted(paths):
        relative=path.relative_to(root);dest=out/'snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
        files.append({'path':relative.as_posix(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'files':files,
      'protocol':{'modes':['regex','path','selective'],'old_questions':10,'new_questions':10,'initial_docs':100,'smoke_seed':45,'split_seed':47,
      'answer_mode':'evidence_qa','final_fragments':12,'final_chars':24000,'planner_calls_max':2,'retrieval_calls_max':6},
      'note':'Installed source/config snapshot. Runtime packages, provider backend and nondeterminism are not frozen. Config snapshot may contain private credentials; do not upload snapshot.'}
    (out/'freeze_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return out

def main(config=CONFIG):
    out=Path(config['output_dir'])
    if out.exists():raise FileExistsError('Validation output exists; will not overwrite: '+str(out))
    history,inputs=collect_history(config)
    for value in ('corpus_path','questions_path'):
        if not Path(config[value]).is_file():raise FileNotFoundError(str(config[value]))
    freeze=freeze_code(config)
    hist=freeze/'development_questions.json';hist.write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding='utf-8')
    split_config=dict(config,exclude_manifest_paths=[hist])
    manifest,audit=build_split(split_config)
    audit.update(history_inputs=inputs,freeze_manifest_path=str(freeze/'freeze_manifest.json'),
       freeze_manifest_sha256=hashlib.sha256((freeze/'freeze_manifest.json').read_bytes()).hexdigest(),
       exclusion_scope='Listed manifests and predictions/bridge comparison/effective manifest files under configured history roots. Unlisted earlier experiments cannot be certified.')
    (out/'split_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print('代码冻结记录：',freeze/'freeze_manifest.json')
    print('排除历史问题ID数：',len(set(q['id'] for q in history['old_questions'])))
    print('下一步把run_manifest_eval.py的manifest_path设为：',out/'manifest.json')
    print('保持smoke 10/10/100 seed45，运行run_bridge_comparison_three.py。')
if __name__=='__main__':main()
