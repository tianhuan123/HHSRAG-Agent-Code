"""IDE-only independent validation split; no model calls."""
import copy
import hashlib
import json
from pathlib import Path
from build_dynamic_manifest import convert, load_records

dataset_dir=r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Core\manifest-converter\data-convert'
dataset_name='2WikiMultiHopQA'
base=Path(dataset_dir)/dataset_name
CONFIG={
    'dataset':dataset_name,
    'corpus_path':base/'Corpus.json',
    # Use source questions with original official support evidence already restored.
    'questions_path':base/'official_dynamic_output'/'questions_verified.json',
    'exclude_manifest_paths':[base/'official_dynamic_output'/'manifest.json'],
    # Add effective_manifest.json paths from any earlier development runs, if different.
    'output_dir':base/'official_dynamic_validation_01',
    'old_count':10,'new_count':10,'seed':46,
}

def raw_id(value,dataset):
    value=str(value);prefix=dataset+':'
    while value.startswith(prefix):value=value[len(prefix):]
    return value

def question_id(q,dataset):
    value=q.get('source_id') or q.get('_id') or q.get('id')
    if value is None:raise ValueError('Missing original question ID')
    return raw_id(value,dataset)

def exclude_questions(records,manifests,dataset):
    excluded=set();texts=set()
    for m in manifests:
        if m.get('dataset')!=dataset:raise ValueError('Excluded manifest dataset mismatch')
        for group in ('old_questions','updated_questions'):
            for q in m[group]:
                excluded.add(question_id(q,dataset))
                texts.add(' '.join(q['question'].casefold().split()))
    if not excluded:raise ValueError('No development IDs excluded')
    kept=[];removed=[]
    for row in records:
        ident=question_id(row,dataset)
        text=' '.join(str(row.get('question') or row.get('query') or '').casefold().split())
        if ident in excluded or text in texts:removed.append(ident);continue
        if row.get('evidence_status')=='llm_approved':raise ValueError('LLM evidence mapping is not permitted in this official split')
        q=copy.deepcopy(row)
        # Avoid a double namespace prefix from previously normalized records.
        q['_id']=ident
        kept.append(q)
    return kept,excluded,removed

def check(manifest,excluded):
    ids=[question_id(q,manifest['dataset']) for g in ('old_questions','updated_questions') for q in manifest[g]]
    overlap=set(ids)&excluded
    if overlap or len(ids)!=len(set(ids)):raise ValueError('Question overlap or duplicate ID')
    initial=set(manifest['initial_doc_ids']);updates=set(manifest['update_doc_ids'])
    if initial&updates:raise ValueError('Document stage ID overlap')
    if set(manifest['initial_docs'])&set(manifest['update_docs']):raise ValueError('Duplicate indexed text across stages')
    for q in manifest['old_questions']:
        if not set(q['support_doc_ids'])<=initial:raise ValueError('Old support withheld')
    for q in manifest['updated_questions']:
        support=set(q['support_doc_ids'])
        if not support&updates or not support<=initial|updates:raise ValueError('Invalid new support protocol')
    return {'question_id_overlap':sorted(overlap),'selected_raw_question_ids':ids,'excluded_raw_question_ids':sorted(excluded),'structural_checks_passed':True}

def run(config=CONFIG):
    out=Path(config['output_dir'])
    if out.exists():raise FileExistsError('Use a new output directory; will not overwrite: '+str(out))
    paths=[Path(config['questions_path']),Path(config['corpus_path'])]+[Path(p) for p in config['exclude_manifest_paths']]
    if not config['exclude_manifest_paths']:raise ValueError('At least one prior manifest required')
    for path in paths:
        if not path.is_file():raise FileNotFoundError('Input missing: '+str(path))
    records=load_records(paths[0]);corpus=load_records(paths[1])
    manifests=[json.loads(p.read_text(encoding='utf-8-sig')) for p in paths[2:]]
    eligible,excluded,removed=exclude_questions(records,manifests,config['dataset'])
    m,catalog,report=convert(eligible,corpus,config['dataset'],config['old_count'],config['new_count'],config['seed'],2,'one',True)
    audit=check(m,excluded)
    audit.update(source_question_count=len(records),removed_count=len(removed),removed_ids=removed,
                 input_files=[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
                 note='No overlap with listed development manifests; documents may overlap. Does not certify absence from unlisted prior runs or semantic correctness.')
    m['protocol'].update(llm_evidence_used=False,split_purpose='validation_after_code_freeze',excluded_question_count=len(excluded))
    out.mkdir(parents=True,exist_ok=False)
    for name,value in [('manifest.json',m),('document_catalog.json',catalog),('conversion_report.json',report),('split_audit.json',audit)]:
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    print('新manifest：',out/'manifest.json')
    print('问题ID交集：',audit['question_id_overlap'])
    print('旧/新题：',len(m['old_questions']),len(m['updated_questions']))
    print('完整初始库/更新文档：',len(m['initial_docs']),len(m['update_docs']))
    print('评测时仍用smoke初始100篇；必需支持超预算时增加initial_docs。')
    return m,audit

if __name__=='__main__':run()
