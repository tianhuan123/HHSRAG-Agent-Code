"""IDE: build larger untouched split, reusing existing frozen source."""
import hashlib,json
from pathlib import Path
from run_frozen_validation import collect_history
from run_heldout_manifest import run as build_split

project_dir=Path(r'D:\Program Files (x86)\pythonTest\GraphRAG-master')
base=project_dir/'Core/manifest-converter/data-convert/2WikiMultiHopQA'
CONFIG={
 'project_dir':project_dir,'dataset':'2WikiMultiHopQA',
 'corpus_path':base/'Corpus.json','questions_path':base/'official_dynamic_output/questions_verified.json',
 'exclude_manifest_paths':[Path(__file__).resolve().parent/'known_development_questions.json',
                           base/'official_dynamic_output/manifest.json',
                           base/'official_dynamic_validation_01/manifest.json',
                           base/'official_dynamic_validation_02/manifest.json',
                           base / 'official_dynamic_validation_03_large/manifest.json'],
 'history_roots':[project_dir/'Results'],
 'output_dir':base/'official_dynamic_validation_04_large',
 'freeze_dir':base/'dhhs_code_freeze_01',
 'old_count': 100,
 'new_count': 100,
 'seed': 49,
 'initial_docs': 5000,
 'smoke_seed': 45,
}

def check_frozen(config):
 root=Path(config['project_dir']);stamp=Path(config['freeze_dir'])/'freeze_manifest.json'
 data=json.loads(stamp.read_text(encoding='utf-8-sig'));changed=[]
 for entry in data['files']:
  if entry['path']=='dynamic-manifest-eval/run_manifest_eval.py':continue
  p=root/entry['path']
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=entry['sha256']:changed.append(entry['path'])
 if changed:raise ValueError('Frozen code changed: '+str(changed))
 return stamp

def main(config=CONFIG):
 out=Path(config['output_dir'])
 if out.exists():raise FileExistsError('Will not overwrite existing split: '+str(out))
 stamp=check_frozen(config);history,inputs=collect_history(config)
 # Exclusion artifact is outside the source snapshot; never replace the old freeze.
 history_path=out.parent/(out.name+'_excluded_questions.json')
 if history_path.exists():raise FileExistsError('Exclusion file exists; preserve prior attempt and use a new output name')
 history_path.write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding='utf-8')
 manifest,audit=build_split(dict(config,exclude_manifest_paths=[history_path]))
 audit.update(history_inputs=inputs,freeze_manifest_path=str(stamp),freeze_manifest_sha256=hashlib.sha256(stamp.read_bytes()).hexdigest(),
   planned_evaluation={'old_questions':config['old_count'],'new_questions':config['new_count'],'initial_docs':config['initial_docs'],'smoke_seed':config['smoke_seed'],'split_seed':config['seed']},
   exclusion_scope='Listed manifests, packaged known IDs and configured historical result roots; unlisted earlier runs cannot be certified.')
 (out/'split_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
 print('保持原代码冻结记录：',stamp)
 print('新manifest：',out/'manifest.json')
 print('排除历史问题ID数：',len(set(q['id'].split(':')[-1] for q in history['old_questions'])))
 print('评测smoke设为old_questions=50,new_questions=50,initial_docs=1000,seed=45')
 print('改好配置后运行verify_large_validation.py，再运行run_bridge_comparison_three.py。')
if __name__=='__main__':main()
