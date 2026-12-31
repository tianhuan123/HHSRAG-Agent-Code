"""IDE: official MuSiQue dev paragraphs -> mapped corpus/questions/manifest."""
import copy,json,hashlib
from collections import Counter
from pathlib import Path
from build_dynamic_manifest import load_records,Registry,contexts,convert
base=Path(r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Core\manifest-converter\data-convert\musique')
CONFIG={'source_path':base/'musique_ans_v1.0_dev.jsonl','output_dir':base/'official_dynamic_output_rebuild',
        'old_count':100,'new_count':100,'seed':49}

def prepare(source):
    registry=Registry();questions=[];seen=set();hist=Counter();support_count=0
    for q0 in source:
        if q0.get('answerable') is not True:raise ValueError('Expected answerable official split')
        q=copy.deepcopy(q0);ident=str(q['id'])
        if ident in seen:raise ValueError('Duplicate question ID')
        seen.add(ident);q['_id']=ident
        local={};marked=set()
        for p in contexts(q):
            idx=str(p['local_idx'])
            if idx in local:raise ValueError('Duplicate local index in '+ident)
            if not p['text']:raise ValueError('Empty paragraph')
            local[idx]=registry.add({'title':p['title'],'context':p['text']})
            if p['support']:marked.add(idx)
        steps=q['question_decomposition'];refs={str(s['paragraph_support_idx']) for s in steps}
        if not refs<=local.keys():raise ValueError('Missing support in '+ident)
        if refs!=marked:raise ValueError('Support flags and decomposition differ in '+ident)
        q['support_doc_ids']=sorted({local[idx] for idx in refs})
        q['source_local_doc_map']={idx:doc for idx,doc in local.items()}
        q['evidence_status']='source_annotation'
        questions.append(q);hist[len(steps)]+=1;support_count+=len(refs)
    corpus=[{'id':d['id'],'title':d['title'],'context':d['text']} for d in registry.docs.values()]
    return questions,corpus,{'source_questions':len(source),'mapped_questions':len(questions),'unique_corpus_documents':len(corpus),'hop_counts':dict(hist),'support_references_checked':support_count,'missing_support_indices':0,'support_flag_mismatches':0,'mapping_policy':'question-local indices resolved before global title/body deduplication'}

def run(config=CONFIG):
    out=Path(config['output_dir'])
    if out.exists():raise FileExistsError('Will not overwrite: '+str(out))
    rows=load_records(config['source_path']);qs,corpus,audit=prepare(rows)
    manifest,catalog,report=convert(qs,corpus,'MuSiQue',config['old_count'],config['new_count'],config['seed'],2,'one',True)
    audit['source_sha256']=hashlib.sha256(Path(config['source_path']).read_bytes()).hexdigest()
    manifest['protocol'].update(llm_evidence_used=False,source_split='MuSiQue-Ans v1.0 dev',source_sha256=audit['source_sha256'])
    out.mkdir(parents=True,exist_ok=False)
    for name,value in [('Corpus.json',corpus),('Question.json',qs),('questions_verified.json',qs),('manifest.json',manifest),('document_catalog.json',catalog),('conversion_report.json',report),('mapping_audit.json',audit)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    print('输出目录：',out);print('映射检查：',audit);print('manifest转换：',{k:v for k,v in report.items() if k not in ['rejected','rejection_reasons']})
    return audit,report
if __name__=='__main__':run()
