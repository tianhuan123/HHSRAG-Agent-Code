"""IDE preflight for larger split; no model calls."""
import json,hashlib,runpy
from pathlib import Path
from run_large_validation import CONFIG,check_frozen

def main(config=CONFIG):
 stamp=check_frozen(config);root=Path(config['project_dir']);out=Path(config['output_dir'])
 entry=root/'dynamic-manifest-eval/run_manifest_eval.py'
 c=runpy.run_path(str(entry),run_name='large_preflight')['CONFIG']
 expected={'enabled':True,'old_questions':config['old_count'],'new_questions':config['new_count'],'initial_docs':config['initial_docs'],'seed':config['smoke_seed']}
 if any(c['smoke'].get(k)!=v for k,v in expected.items()):raise ValueError('Use expected smoke settings: '+str(expected))
 if c['mode']!='evaluate' or c['answer_mode']!='evidence_qa':raise ValueError('Use evaluate / evidence_qa')
 if Path(c['manifest_path']).resolve()!=(out/'manifest.json').resolve():raise ValueError('Select the new large manifest')
 manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8-sig'))
 if len(manifest['old_questions'])!=config['old_count'] or len(manifest['updated_questions'])!=config['new_count']:raise ValueError('Generated split counts do not match')
 audit={'freeze_manifest_sha256':hashlib.sha256(stamp.read_bytes()).hexdigest(),'manifest_sha256':hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest(),
  'smoke':expected,'evaluation_entry_sha256':hashlib.sha256(entry.read_bytes()).hexdigest(),'manifest_path':str(out/'manifest.json')}
 (out/'freeze_preflight.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
 print('冻结代码及大规模配置检查通过。运行run_bridge_comparison_three.py。')
if __name__=='__main__':main()
