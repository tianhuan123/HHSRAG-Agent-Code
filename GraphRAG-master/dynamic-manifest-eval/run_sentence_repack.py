"""IDE: repack saved Julia evidence; no retrieval or model calls."""
import json,sys,hashlib
from pathlib import Path
from datetime import datetime
from uuid import uuid4
from run_manifest_eval import find_project_root
CONFIG={'comparison_path':r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Results\manifest_dynamic\20261005_203723_24c51538\bridge_comparison.jsonl'}

def repack_row(row,selection,group_evidence):
    import copy
    out=copy.deepcopy(row);trace=out['details']['answer_trace'];old=trace['evidence']
    raw=out['details']['_application_raw_records']['fused_chunk_records']
    bykey={r['chunk_key']:r for r in raw};titles=[selection._title(bykey[e['chunk_key']]) for e in old]
    allowance=24000//len(old);new=[]
    for e in old:
        r=bykey[e['chunk_key']];source=selection.text_of(r)
        # Same documents, same order and E IDs: only sentence selection changes.
        text,spans=selection.excerpt(source,row['question'],allowance,[t for t in titles if t!=selection._title(r)])
        if not text:raise ValueError('No complete sentence fits existing allowance')
        v=dict(e,text=text,source_spans=spans,original_chars=len(source),excerpt_policy='question_relation_sentences_v3')
        v['sentence_selection_audit']={'fragment_char_allowance':allowance,'rendered_chars':len(text)}
        new.append(v)
    prefix,marker,suffix=trace['prompt'].rpartition('\nEVIDENCE:\n')
    if not marker:raise ValueError('Saved prompt has no EVIDENCE separator')
    original_groups=trace['document_groups']
    if json.loads(suffix)!=original_groups:raise ValueError('Evidence payload differs from saved groups')
    groups=group_evidence(new)
    trace.update(evidence=new,document_groups=groups,prompt=prefix+marker+json.dumps(groups,ensure_ascii=False))
    out['sentence_repack_diagnostic']={'original_prompt_sha256':hashlib.sha256(row['details']['answer_trace']['prompt'].encode()).hexdigest(),
       'note':'Saved prediction remains original, not a prediction under the new prompt. Only evidence sentence selection changed; documents/order/IDs/budget fixed.'}
    return out

def main():
    root=find_project_root(Path(__file__).resolve().parent)
    if root is None:raise FileNotFoundError('Place script in project dynamic-manifest-eval')
    sys.path.insert(0,str(root))
    from Core.Query import evidence_selection as selection
    from Core.Query.document_provenance import group_evidence
    from run_julia_prompt_replay import select
    rows=select(CONFIG['comparison_path'])
    if 'question_relation_sentences_v3' not in Path(selection.__file__).read_text(encoding='utf-8-sig'):raise RuntimeError('Install new evidence_selection.py first')
    changed=[repack_row(r,selection,group_evidence) for r in rows]
    out=Path(CONFIG['comparison_path']).parent/('sentence_repack_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8]);out.mkdir()
    (out/'bridge_comparison.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in changed),encoding='utf-8')
    audit=[{'mode':r['mode'],'total_chars':sum(len(e['text']) for e in r['details']['answer_trace']['evidence']),
            'germanicus_contains_antioch':any('Antioch' in e['text'] for e in r['details']['answer_trace']['evidence'] if e['document_provenance'].get('title')=='Germanicus')} for r in changed]
    (out/'repack_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print('新提示词文件：',out/'bridge_comparison.jsonl')
    print('将run_julia_prompt_replay.py顶部comparison_path改成上述文件，再运行。')
if __name__=='__main__':main()
