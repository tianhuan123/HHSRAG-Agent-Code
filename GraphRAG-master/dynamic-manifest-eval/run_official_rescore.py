"""IDE entry: rescore saved first predictions without querying or overwriting them."""
import json
from pathlib import Path
from datetime import datetime
from official_aliases import attach_aliases
from controlled_protocol import lookup, controlled, summarize
from manifest_evaluator import score
dataset_dir=r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Core\manifest-converter\data-convert'
dataset_name='2WikiMultiHopQA'  # hotpotqa / musique / 2WikiMultiHopQA
# Change these four paths in the IDE before running.
RUN_DIR=Path(rf'D:\Program Files (x86)\pythonTest\GraphRAG-master\Results\manifest_dynamic\20261005_124625_5c878d0f')
OFFICIAL_DEV=Path(dataset_dir+rf'\{dataset_name}\official_dev.json')
OFFICIAL_ALIASES=Path(dataset_dir+rf'\{dataset_name}\id_aliases.json')


def main():
    manifest=json.loads((RUN_DIR/'effective_manifest.json').read_text(encoding='utf-8-sig'))
    audit=attach_aliases(manifest,OFFICIAL_DEV,OFFICIAL_ALIASES)
    by_id=lookup(manifest)
    records=[]
    for line in (RUN_DIR/'predictions.jsonl').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():continue
        original=json.loads(line);q=by_id[(original['stage'],str(original['question_id']))]
        if original['question'].strip()!=q['question'].strip():raise ValueError('Prediction question mismatch')
        em,f1=score(original['prediction'],q['answers']) if original.get('status')=='ok' else (0.,0.)
        records.append(dict(original,first_em=original['em'],first_f1=original['f1'],em=em,f1=f1,gold_answers=q['answers'],case_id=q.get('case_id'),update_type=q.get('update_type'),scoring_policy=audit['policy']))
    out=RUN_DIR/('official_rescore_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(exist_ok=False)
    (out/'predictions_rescored.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in records)+'\n',encoding='utf-8')
    summary={}
    for stage in sorted({r['stage'] for r in records}):
        selected=[r for r in records if r['stage']==stage]
        summary[stage]={'n':len(selected),'EM':100*sum(r['em'] for r in selected)/len(selected),'F1':100*sum(r['f1'] for r in selected)/len(selected)}
    if controlled(manifest):summary['controlled_results']=summarize(records)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'alias_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print('离线重评分完成：',out)

if __name__=='__main__':main()
