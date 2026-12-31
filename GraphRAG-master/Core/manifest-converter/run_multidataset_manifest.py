"""IDE configuration for supplied separated HotpotQA/MuSiQue files."""
import copy,json,hashlib
from collections import defaultdict
from pathlib import Path
from build_dynamic_manifest import load_records,convert,text,norm

dataset_dir=Path(r'D:\Program Files (x86)\pythonTest\GraphRAG-master\Core\manifest-converter\data-convert')
dataset_name='musique'  # hotpotqa / musique
CONFIG={'dataset':{'hotpotqa':'HotpotQA','musique':'MuSiQue'}[dataset_name],
 'questions_path':dataset_dir/dataset_name/'Question.json',
 'corpus_path':dataset_dir/dataset_name/'Corpus.json',
 'output_dir':dataset_dir/dataset_name/'dynamic_100_100_seed49',
 'old_count':100,'new_count':100,'seed':49,
 'exclude_manifest_paths':[],  # Add prior manifests for this dataset, if any.
}

class ParagraphConflict(ValueError):
    def __init__(self,digest,index,old,new):
        self.detail={'question_md5':digest,'local_idx':index,'first_record':old,'second_record':new,
          'reason':'Different title/body or contradictory support flags; not merged.'}
        super().__init__('Conflicting local paragraph: '+digest+':'+index)

def merge_duplicate(old,new,digest,index):
    # Global IDs and unrelated metadata do not determine local paragraph identity.
    same=(norm(old.get('title',''))==norm(new.get('title','')) and norm(text(old))==norm(text(new)))
    left=old.get('is_supporting');right=new.get('is_supporting')
    contradiction=isinstance(left,bool) and isinstance(right,bool) and left!=right
    if not same or contradiction:raise ParagraphConflict(digest,index,old,new)
    merged=dict(old)
    if not isinstance(left,bool) and isinstance(right,bool):merged['is_supporting']=right
    return merged

def adapt(questions,corpus,dataset):
    rows=[];audit={'dataset':dataset,'input_questions':len(questions),'unanswerable_excluded':0,'equivalent_duplicate_paragraphs_merged':0}
    groups=defaultdict(dict)
    if dataset=='MuSiQue':
        for p in corpus:
            digest=p.get('corresponding_question_md5')
            if not isinstance(digest,str) or p.get('idx') is None:raise ValueError('MuSiQue corpus needs corresponding_question_md5 and idx')
            index=str(p['idx'])
            groups[digest].setdefault(index,[]).append(p)
    for q0 in questions:
        if q0.get('answerable') is False:audit['unanswerable_excluded']+=1;continue
        q=copy.deepcopy(q0)
        ident=q.get('_id') if q.get('_id') is not None else q.get('id')
        if ident is None:raise ValueError('Question missing source ID')
        q['_id']=str(ident)  # Preserve numeric zero IDs (generic converter uses truthiness).
        if dataset=='MuSiQue':
            digest=hashlib.md5(q['question'].encode('utf-8')).hexdigest()
            local=groups.get(digest)
            if not local:raise ValueError('No exact question-MD5 paragraph group for question '+str(ident))
            steps=q.get('question_decomposition')
            if not isinstance(steps,list) or not steps:raise ValueError('Missing MuSiQue decomposition')
            refs={str(step['paragraph_support_idx']) for step in steps}
            resolved={}
            for idx,variants in local.items():
                first=variants[0]
                try:
                    merged=first
                    for variant in variants[1:]:
                        merged=merge_duplicate(merged,variant,digest,idx)
                        audit['equivalent_duplicate_paragraphs_merged']+=1
                    resolved[idx]=merged
                except ParagraphConflict:
                    if idx not in refs and all(p.get('is_supporting') is False for p in variants):
                        audit.setdefault('ambiguous_non_support_indices',[]).append({'question_id':str(ident),'question_md5':digest,'idx':idx,'record_count':len(variants),'titles':[p.get('title') for p in variants]})
                        # Retained in global corpus; not an unambiguous local index.
                        continue
                    raise
            for ref in refs:
                if ref not in resolved:raise ValueError('Missing supporting local paragraph '+str(ident)+':'+ref)
                if resolved[ref].get('is_supporting') is False:raise ValueError('Support flag contradicts decomposition '+str(ident)+':'+ref)
            marked={idx for idx,p in resolved.items() if p.get('is_supporting') is True}
            if marked and marked!=refs:raise ValueError('Support flags differ from decomposition for '+str(ident))
            q['paragraphs']=[dict(p,is_supporting=idx in refs) for idx,p in sorted(resolved.items())]
            q['corresponding_question_md5']=digest
        elif dataset=='HotpotQA':
            if not isinstance(q.get('supporting_facts'),list) or not q['supporting_facts']:raise ValueError('Missing HotpotQA supporting_facts')
        else:raise ValueError('Use HotpotQA or MuSiQue')
        rows.append(q)
    return rows,audit

def main(config=CONFIG):
 out=Path(config['output_dir'])
 if out.exists():raise FileExistsError('Will not overwrite: '+str(out))
 questions=load_records(config['questions_path']);corpus=load_records(config['corpus_path'])
 try:
  rows,audit=adapt(questions,corpus,config['dataset'])
 except ParagraphConflict as exc:
  diagnostic=out.parent/(out.name+'_paragraph_conflict.json')
  diagnostic.parent.mkdir(parents=True,exist_ok=True)
  diagnostic.write_text(json.dumps(exc.detail,ensure_ascii=False,indent=2),encoding='utf-8')
  print('真实冲突诊断文件：',diagnostic)
  raise
 excluded=set();texts=set()
 for name in config['exclude_manifest_paths']:
  m=json.loads(Path(name).read_text(encoding='utf-8-sig'))
  if m['dataset']!=config['dataset']:raise ValueError('Excluded manifest dataset mismatch')
  for group in ('old_questions','updated_questions'):
   for q in m[group]:
    excluded.add(str(q.get('source_id') or q['id'].split(':',1)[-1]));texts.add(' '.join(q['question'].casefold().split()))
 rows=[q for q in rows if q['_id'] not in excluded and ' '.join(q['question'].casefold().split()) not in texts]
 m,catalog,report=convert(rows,corpus,config['dataset'],config['old_count'],config['new_count'],config['seed'],2,'one',True)
 selected=[q for g in ('old_questions','updated_questions') for q in m[g]]
 overlap={q['source_id'] for q in selected}&excluded
 if overlap:raise ValueError('Historical question overlap')
 audit.update(excluded_question_ids=sorted(excluded),question_id_overlap=sorted(overlap),
  selected_question_ids=[q['source_id'] for q in selected],
  source_files=[{'path':str(config[k]),'sha256':hashlib.sha256(Path(config[k]).read_bytes()).hexdigest()} for k in ['questions_path','corpus_path']])
 m['protocol'].update(llm_evidence_used=False,split_purpose='multidataset_frozen_method_validation')
 out.mkdir(parents=True,exist_ok=False)
 for name,value in [('manifest.json',m),('document_catalog.json',catalog),('conversion_report.json',report),('split_audit.json',audit)]:
  (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
 print('新manifest：',out/'manifest.json');print('转换统计：', {k:v for k,v in report.items() if k not in ['rejected','rejection_reasons']})
 print('检查conversion_report中的缺失或歧义支持文档，不可用相似标题代替。')
if __name__=='__main__':main()
