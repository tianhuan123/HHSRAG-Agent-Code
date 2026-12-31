"""Stable IDs, original evidence recovery, local BM25 candidates, reviewed merge.
No LLM calls. Candidate ranking is never treated as ground-truth evidence.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
import unicodedata
from build_dynamic_manifest import Registry, load_records, normalize_question, digest, text


def question_id(question):
    normalized = ' '.join(unicodedata.normalize('NFKC',str(question)).split())
    if not normalized:
        raise ValueError('Empty question')
    return 'qsha256-'+digest(normalized)


def evidence_signature(row):
    if row.get('_resolved_evidence_key') is not None:
        return json.dumps(row['_resolved_evidence_key'],sort_keys=True,ensure_ascii=False)
    value = {k: row.get(k) for k in ('support_doc_ids','supporting_doc_ids','supporting_facts','supporting_paragraphs','answerable')}
    value['decomposition'] = [{k:step.get(k) for k in ('question','answer','paragraph_support_idx')}
                              for step in row.get('question_decomposition',[]) or []]
    value['paragraphs'] = [{k:para.get(k) for k in ('idx','title','paragraph_text','text','context','is_supporting')}
                           for para in row.get('paragraphs',[]) or [] if isinstance(para,dict)]
    value['context'] = row.get('context')
    return json.dumps(value,sort_keys=True,ensure_ascii=False)


def attach_musique_paragraphs(rows, corpus):
    groups=defaultdict(list)
    for doc in corpus:
        if isinstance(doc,dict) and doc.get('corresponding_question_md5'):
            groups[str(doc['corresponding_question_md5']).lower()].append(doc)
    if not groups:
        return rows, {'split_format_detected':False,'linked':0,'unmatched':0}
    result=[];linked=unmatched=0
    for row in rows:
        item=dict(row)
        if item.get('paragraphs') or item.get('context') or item.get('contexts'):
            result.append(item);continue
        raw=str(item.get('question') or item.get('query') or '')
        hashes={hashlib.md5(q.encode('utf-8')).hexdigest() for q in (raw,raw.strip(),' '.join(raw.split()))}
        if item.get('question_md5'): hashes.add(str(item['question_md5']).lower())
        matches=[h for h in sorted(hashes) if h in groups]
        if len(matches)!=1:
            item['_musique_link_error']='missing or ambiguous question MD5 group'
            unmatched+=1;result.append(item);continue
        local={};conflict=False
        for doc in groups[matches[0]]:
            if 'idx' not in doc:
                conflict=True;break
            para={'idx':doc['idx'],'title':str(doc.get('title','')),
                  'paragraph_text':text(doc),'is_supporting':doc.get('is_supporting') is True}
            key=str(doc['idx'])
            if key in local and local[key]!=para:
                conflict=True;break
            local[key]=para
        if conflict:
            item['_musique_link_error']='duplicate conflicting local idx or missing idx'
            unmatched+=1
        else:
            item['paragraphs']=[local[k] for k in sorted(local)]
            item['matched_question_md5']=matches[0];linked+=1
        result.append(item)
    return result,{'split_format_detected':True,'linked':linked,'unmatched':unmatched}


def assign_ids(rows, audit=None, conflict_policy='error'):
    if conflict_policy not in ('error','exclude'):
        raise ValueError('Unknown duplicate conflict policy')
    groups={}
    for row in rows:
        q=str(row.get('question') or row.get('query') or '').strip()
        ident=question_id(q)
        item=dict(row,question=q,id=ident)
        if row.get('id') is not None and row['id']!=ident:
            item['original_id']=row['id']
        if row.get('_id') is not None:
            item['original_id']=row['_id']
        answers=row.get('answers',row.get('answer',row.get('gold_answers')))
        if isinstance(answers,str): answers=[answers]
        if isinstance(answers,dict): answers=answers.get('text')
        if not isinstance(answers,list) or not answers or any(not isinstance(a,str) or not a.strip() for a in answers):
            raise ValueError('Missing or unsupported gold answers for '+ident)
        item['answers']=list(dict.fromkeys(a.strip() for a in answers))
        groups.setdefault(ident,[]).append(item)
    result=[]
    for ident,group in groups.items():
        previous=group[0]
        reasons=[]
        if any(set(x['answers'])!=set(previous['answers']) for x in group):
            reasons.append('different gold answers')
        if any(evidence_signature(x)!=evidence_signature(previous) for x in group):
            reasons.append('different evidence')
        if any(set(x.get('answer_aliases',[]) or [])!=set(previous.get('answer_aliases',[]) or []) for x in group):
            reasons.append('different answer aliases')
        if reasons:
            if conflict_policy=='error':
                raise ValueError('Duplicate question conflict ('+', '.join(reasons)+'): '+ident)
            if audit is not None:
                audit.append({'question_id':ident,'status':'excluded_conflict',
                              'reason':', '.join(reasons),'record_count':len(group),
                              'records':[{'original_id':x.get('original_id'),'question':x['question'],
                                          'answers':x['answers'],'answer_aliases':x.get('answer_aliases',[]),
                                          'evidence_signature':evidence_signature(x),
                                          'question_decomposition':x.get('question_decomposition',[])} for x in group]})
            continue
        result.append(previous)
        if audit is not None:
            for item in group[1:]:
                audit.append({'question_id':ident,'status':'merged_duplicate',
                              'kept_original_id':previous.get('original_id'),
                              'removed_original_id':item.get('original_id'),
                              'reason':'same question, answers and resolved evidence'})
    return result


def corpus_registry(corpus):
    reg=Registry()
    for doc in corpus:
        reg.add(doc)
    return reg


def corpus_fingerprint(reg):
    return digest(json.dumps([(d,reg.docs[d]['indexed_text']) for d in sorted(reg.docs)],ensure_ascii=False))


def answer_fingerprint(q):
    return digest(json.dumps({'answers':q['answers'],'aliases':q.get('answer_aliases',[])},ensure_ascii=False,sort_keys=True))


def tokens(s):
    return re.findall(r"[a-z0-9]+",str(s).lower())


class BM25:
    def __init__(self,reg):
        self.reg=reg;self.postings=defaultdict(dict);self.lengths={}
        for ident,d in reg.docs.items():
            counts=Counter(tokens(d['indexed_text']))
            self.lengths[ident]=sum(counts.values())
            for term,count in counts.items():
                self.postings[term][ident]=count
        self.n=len(self.lengths)
        self.avg=sum(self.lengths.values())/max(1,self.n)
    def retrieve(self,question,k=20,allowed_ids=None):
        scores=defaultdict(float)
        for term in set(tokens(question)):
            posting=self.postings.get(term,{})
            idf=math.log(1+(self.n-len(posting)+.5)/(len(posting)+.5))
            for ident,tf in posting.items():
                if allowed_ids is not None and ident not in allowed_ids:continue
                denominator=tf+1.2*(.25+.75*self.lengths[ident]/max(1,self.avg))
                scores[ident]+=idf*tf*2.2/denominator
        ranked=heapq.nsmallest(k,scores,key=lambda d:(-scores[d],d))
        return [{'doc_id':d,'score':scores[d],'title':self.reg.docs[d]['title'],
                 'excerpt':self.reg.docs[d]['text'][:2500]} for d in ranked]


def original_lookup(rows):
    by_id={}
    for row in rows or []:
        ident=question_id(row['question']) if row.get('question') else str(row.get('question_id',''))
        if not ident:
            raise ValueError('Original evidence mapping requires question or question_id')
        if ident in by_id:
            raise ValueError('Duplicate original mapping key '+ident)
        by_id[ident]=row
    return by_id


def prepare(questions,corpus,dataset,top_k=20,original_evidence=None):
    source_count=len(questions)
    excluded_unanswerable=sum(row.get('answerable') is False for row in questions)
    questions=[row for row in questions if row.get('answerable') is not False]
    association={'split_format_detected':False,'linked':0,'unmatched':0}
    if dataset=='MuSiQue':
        questions,association=attach_musique_paragraphs(questions,corpus)
    duplicate_audit=[]
    reg=corpus_registry(corpus)
    for row in questions:
        if row.get('_musique_link_error'):
            continue
        try:
            resolved=normalize_question(row,dataset,reg,2)
            row['_resolved_evidence_key']=resolved['support_doc_ids']
        except (ValueError,TypeError,KeyError):
            pass
    questions=assign_ids(questions,duplicate_audit,conflict_policy='exclude')
    index=BM25(reg);fingerprint=corpus_fingerprint(reg)
    originals=original_lookup(original_evidence)
    reviews=[];recovery_errors=[]
    for q in questions:
        extra=originals.get(q['id']) or originals.get(str(q.get('original_id')))
        augmented=dict(q)
        if extra:
            for key in ('support_doc_ids','supporting_doc_ids','supporting_facts'):
                if key in extra:
                    augmented[key]=extra[key]
        try:
            if augmented.get('_musique_link_error'):
                raise ValueError(augmented['_musique_link_error'])
            recovered=normalize_question(augmented,dataset,reg,2)
            mapping={'question_id':q['id'],'question':q['question'],'answers':q['answers'],
                     'corpus_sha256':fingerprint,'answers_sha256':answer_fingerprint(q),
                     'support_doc_ids':recovered['support_doc_ids'],
                     'supporting_sentences':recovered['supporting_sentences'],
                     'status':'original_annotation','provenance':'original source annotation',
                     'reviewer':None,'supports_answer':None,'multi_hop_verified':None,
                     'evidence_reason':'Recovered existing source support annotation'}
        except (ValueError,TypeError,KeyError) as exc:
            recovery_errors.append({'question_id':q['id'],'reason':str(exc)})
            mapping={'question_id':q['id'],'question':q['question'],'answers':q['answers'],
                     'corpus_sha256':fingerprint,'answers_sha256':answer_fingerprint(q),
                     'support_doc_ids':[],'status':'pending','provenance':'bm25_candidates',
                     'reviewer':'','supports_answer':False,'multi_hop_verified':False,'evidence_reason':'','evidence_steps':[],
                     'candidates':index.retrieve(q['question'],top_k)}
        reviews.append(mapping)
    return questions,reviews,{'schema_version':'evidence_mapping.v1','corpus_sha256':fingerprint,
                              'deduplication':{'source_questions':source_count,'excluded_unanswerable':excluded_unanswerable,'removed_duplicates':sum(r['status']=='merged_duplicate' for r in duplicate_audit),'excluded_conflict_questions':sum(r['status']=='excluded_conflict' for r in duplicate_audit),'excluded_conflict_records':sum(r.get('record_count',0) for r in duplicate_audit if r['status']=='excluded_conflict'),'rows':duplicate_audit},
                              'musique_association':association,
                              'original_recovered':sum(r['status']=='original_annotation' for r in reviews),
                              'pending':sum(r['status']=='pending' for r in reviews),
                              'recovery_errors':recovery_errors,
                              'documents':[reg.docs[d] for d in sorted(reg.docs)]}


def merge(questions,mapping,corpus,require_all=False,allow_llm_verified=False):
    questions=assign_ids(questions);reg=corpus_registry(corpus)
    fingerprint=corpus_fingerprint(reg);by_id={};audit=[];result=[]
    known={q['id'] for q in questions}
    for row in mapping:
        key=str(row.get('question_id',''))
        if key not in known:
            raise ValueError('Mapping references unknown question '+key)
        if key in by_id:
            raise ValueError('Duplicate evidence mapping '+key)
        by_id[key]=row
    allowed=('approved','original_annotation','llm_approved') if allow_llm_verified else ('approved','original_annotation')
    for q in questions:
        row=by_id.get(q['id'])
        if not row or row.get('status') not in allowed:
            audit.append({'question_id':q['id'],'status':'excluded_unverified'})
            continue
        if row.get('corpus_sha256')!=fingerprint or row.get('answers_sha256')!=answer_fingerprint(q):
            raise ValueError('Corpus or answers changed since evidence preparation: '+q['id'])
        if row.get('question') and question_id(row['question'])!=q['id']:
            raise ValueError('Question text does not match mapping ID')
        if row['status'] in ('approved','llm_approved'):
            if row.get('supports_answer') is not True or row.get('multi_hop_verified') is not True:
                raise ValueError('Approved mapping needs answer and multi-hop verification')
            if not str(row.get('reviewer','')).strip() or not str(row.get('evidence_reason','')).strip():
                raise ValueError('Approved mapping needs reviewer and evidence_reason')
        refs=row.get('support_doc_ids')
        if not isinstance(refs,list):
            raise ValueError('support_doc_ids must be a list')
        ids=sorted({reg.resolve_ref(ref) for ref in refs})
        if len(ids)<2:
            raise ValueError('Multi-hop evidence requires at least two distinct documents')
        if row['status'] in ('approved','llm_approved'):
            covered=set()
            for step in row.get('evidence_steps',[]):
                doc=reg.resolve_ref(step.get('doc_id',''))
                quote=' '.join(str(step.get('quote','')).split())
                body=' '.join(reg.docs[doc]['text'].split())
                if doc not in ids or not quote or quote not in body or not str(step.get('role','')).strip():
                    raise ValueError('Evidence step must quote a selected document and state its reasoning role')
                covered.add(doc)
            if covered!=set(ids):
                raise ValueError('Every selected support document needs a quoted evidence step')
        item=dict(q,support_doc_ids=ids,evidence_status=row['status'],
                  evidence_provenance=row.get('provenance'),evidence_reviewer=row.get('reviewer'),
                  evidence_reason=row.get('evidence_reason'))
        result.append(item);audit.append({'question_id':q['id'],'status':'included','support_doc_ids':ids})
    if require_all and len(result)!=len(questions):
        raise ValueError('Not all questions have verified evidence')
    return result,{'included':len(result),'excluded':len(questions)-len(result),'rows':audit,
                   'corpus_sha256':fingerprint}


def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare')
    p.add_argument('--questions',required=True);p.add_argument('--corpus',required=True)
    p.add_argument('--dataset',default='2WikiMultiHopQA',choices=['HotpotQA','MuSiQue','2WikiMultiHopQA'])
    p.add_argument('--out',required=True);p.add_argument('--top-k',type=int,default=20)
    p.add_argument('--original-evidence')
    p=sub.add_parser('merge')
    p.add_argument('--questions',required=True);p.add_argument('--corpus',required=True)
    p.add_argument('--mapping',required=True);p.add_argument('--out',required=True)
    p.add_argument('--require-all',action='store_true')
    a=parser.parse_args()
    if a.command=='prepare':
        if a.top_k<1: parser.error('--top-k must be positive')
        q,r,c=prepare(load_records(a.questions),load_records(a.corpus),a.dataset,a.top_k,
                       load_records(a.original_evidence) if a.original_evidence else None)
        out=Path(a.out)
        write(out/'questions_with_ids.json',q);write(out/'evidence_review.json',r)
        write(out/'evidence_catalog.json',c)
        print(f'original evidence: {c["original_recovered"]}; pending review: {c["pending"]}')
    else:
        q,audit=merge(load_records(a.questions),load_records(a.mapping),load_records(a.corpus),a.require_all)
        write(a.out,q);write(str(a.out)+'.audit.json',audit)
        print(f'included: {audit["included"]}; excluded unverified: {audit["excluded"]}')


if __name__=='__main__':
    main()
