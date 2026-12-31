"""IDE preflight: confirm frozen code and intended evaluation configuration."""
import hashlib,json,runpy
from pathlib import Path
from run_frozen_validation import CONFIG

def main():
    root=Path(CONFIG['project_dir']);freeze=Path(CONFIG['freeze_dir']);out=Path(CONFIG['output_dir'])
    stamp=json.loads((freeze/'freeze_manifest.json').read_text(encoding='utf-8-sig'));changed=[]
    for entry in stamp['files']:
        # This entry must change to select the new manifest; validate its CONFIG below.
        if entry['path']=='dynamic-manifest-eval/run_manifest_eval.py':continue
        path=root/entry['path']
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:changed.append(entry['path'])
    if changed:raise ValueError('Frozen files changed: '+str(changed))
    namespace=runpy.run_path(str(root/'dynamic-manifest-eval/run_manifest_eval.py'),run_name='freeze_preflight')
    config=namespace['CONFIG'];smoke=config['smoke']
    if Path(config['manifest_path']).resolve()!=(out/'manifest.json').resolve():raise ValueError('manifest_path must point to new validation manifest')
    if config['mode']!='evaluate' or config['answer_mode']!='evidence_qa':raise ValueError('Use evaluate / evidence_qa')
    expected={'enabled':True,'old_questions':10,'new_questions':10,'initial_docs':100,'seed':45}
    if any(smoke.get(k)!=v for k,v in expected.items()):raise ValueError('Keep smoke 10/10/100 seed45')
    audit={'freeze_manifest_sha256':hashlib.sha256((freeze/'freeze_manifest.json').read_bytes()).hexdigest(),
           'checked_frozen_files':len(stamp['files'])-1,'manifest_path':str(out/'manifest.json'),'smoke':smoke,
           'evaluation_entry_sha256':hashlib.sha256((root/'dynamic-manifest-eval/run_manifest_eval.py').read_bytes()).hexdigest()}
    (out/'freeze_preflight.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print('冻结代码及新题集评测配置检查通过。现在运行run_bridge_comparison_three.py。')
if __name__=='__main__':main()
