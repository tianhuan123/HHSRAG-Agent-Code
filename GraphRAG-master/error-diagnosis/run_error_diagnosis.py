"""Run in IDE. Offline only: no model calls and no changes to evaluation data."""
import json
from pathlib import Path
from datetime import datetime
CONFIG={
    'result_dir':None, # None finds latest Results/manifest_dynamic; or absolute result folder
    'output_dir':None, # None creates diagnosis_* inside the selected result folder
}

def records(path):return [json.loads(l) for l in Path(path).read_text(encoding='utf-8-sig').splitlines() if l.strip()]

def diagnose(manifest,predictions,details,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    docs=dict(zip(manifest.get('initial_doc_ids',[])+manifest.get('update_doc_ids',[]),manifest['initial_docs']+manifest['update_docs']))
    questions={q['id']:q for q in manifest['old_questions']+manifest.get('updated_questions',manifest.get('new_questions',[]))}
    by={(r['stage'],r['question_id']):r for r in details};grouped={}
    for r in predictions:
        if r['em']<1:grouped.setdefault(r['question_id'],[]).append(r)
    summaries=[]
    for number,(ident,wrong) in enumerate(grouped.items(),1):
        q=questions.get(ident,{});support=q.get('support_doc_ids',[]);cases=[]
        for r in wrong:
            d=by.get((r['stage'],ident),{});coverage=d.get('support_coverage',{});stages=coverage.get('stages',{})
            final=stages.get('generation_context',{});recall=final.get('document_recall_observed')
            category='needs_diagnostic_data' if recall is None else ('document_coverage_incomplete' if recall<1 else 'facts_or_generation_or_annotation_need_review')
            cases.append({'stage':r['stage'],'prediction':r['prediction'],'category':category,'coverage':coverage,
                          'answer_trace':d.get('details',{}).get('answer_trace',{}),
                          'filter_audit':d.get('details',{}).get('filter_audit',{})})
        payload={'question_id':ident,'question':wrong[0]['question'],'gold_answers_for_offline_review_only':wrong[0]['gold_answers'],
                 'annotation_reason':q.get('evidence_reason'),'support_documents_for_offline_review_only':[{'doc_id':did,'text':docs.get(did),'available_in_manifest':did in docs} for did in support],
                 'cases':cases,'note':'Review bundle only. Do not supply gold answers or annotated documents to the production query. Coverage does not establish semantic support.'}
        (out/f'case_{number:02d}.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
        summaries.append({'case':number,'question_id':ident,'question':wrong[0]['question'],'categories':sorted({c['category'] for c in cases}),
                          'context_document_recall':[c['coverage'].get('stages',{}).get('generation_context',{}).get('document_recall_observed') for c in cases]})
    (out/'summary.json').write_text(json.dumps({'unique_wrong_questions':len(summaries),'cases':summaries},ensure_ascii=False,indent=2),encoding='utf-8')
    return summaries

def run():
    script=Path(__file__).resolve()
    root=next((p for p in script.parents if (p/'Core/GraphRAG.py').exists()),None)
    if CONFIG['result_dir']:
        result=Path(CONFIG['result_dir'])
    else:
        if root is None:raise ValueError('请设置result_dir为本次结果目录完整路径')
        files=list((root/'Results/manifest_dynamic').glob('*/predictions.jsonl'))
        if not files:raise FileNotFoundError('没有评测记录')
        result=max(files,key=lambda p:p.stat().st_mtime).parent
    manifest=json.loads((result/'effective_manifest.json').read_text(encoding='utf-8-sig'))
    out=Path(CONFIG['output_dir']) if CONFIG['output_dir'] else result/('diagnosis_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    summaries=diagnose(manifest,records(result/'predictions.jsonl'),records(result/'query_details.jsonl'),out)
    print('不同错题数：',len(summaries));print('诊断目录：',out)
if __name__=='__main__':run()
