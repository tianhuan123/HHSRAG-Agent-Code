#!/usr/bin/env python3
"""Build evidence-arrival manifests from original QA data, without changing facts.
Standard library only. Source gold answers never enter indexed documents.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

DATASETS = {'hotpotqa':'HotpotQA', 'hotpot':'HotpotQA', 'musique':'MuSiQue',
            '2wikimultihopqa':'2WikiMultiHopQA', '2wiki':'2WikiMultiHopQA'}


def norm(x):
    return ' '.join(str(x).split())


def digest(x):
    return hashlib.sha256(x.encode('utf-8')).hexdigest()


def text(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return ' '.join(text(x) for x in value).strip()
    if isinstance(value, dict):
        for key in ('paragraph_text','text','content','context','sentences'):
            if value.get(key):
                return text(value[key])
    return ''


def load_records(path):
    """Detect JSON array/object or whitespace-separated JSON records by content.
    Handles JSONL saved with a .json suffix; malformed records report their line.
    """
    path = Path(path)
    source = path.read_text(encoding='utf-8-sig')
    if not source.strip():
        raise ValueError(f'{path}: data file is empty')
    try:
        value = json.loads(source)
    except json.JSONDecodeError as exc:
        if exc.msg != 'Extra data':
            raise ValueError(f'{path}: invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}') from exc
        decoder = json.JSONDecoder()
        values = []
        offset = 0
        while offset < len(source):
            while offset < len(source) and source[offset].isspace():
                offset += 1
            if offset == len(source):
                break
            try:
                item, offset = decoder.raw_decode(source, offset)
            except json.JSONDecodeError as error:
                raise ValueError(f'{path}: invalid record at line {error.lineno}, column {error.colno}: {error.msg}') from error
            if not isinstance(item, (dict, str)):
                raise ValueError(f'{path}: each sequential JSON record must be an object or document string')
            values.append(item)
        return values
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for key in ('data', 'questions', 'corpus', 'documents', 'records'):
            if isinstance(value.get(key), list):
                return value[key]
        # A file containing a single question/document is also a record list.
        if any(key in value for key in ('question', 'query', 'title', 'text', 'context', 'paragraph_text')):
            return [value]
        if value and all(isinstance(v, (str, dict)) for v in value.values()):
            return [dict(v, id=k) if isinstance(v, dict) else {'id': k, 'text': v} for k, v in value.items()]
    raise ValueError(f'{path}: expected a JSON array, record object, wrapped array, id->document map, or JSONL')


def contexts(q):
    raw = q.get('paragraphs') or q.get('context') or q.get('contexts') or []
    if isinstance(raw, dict):
        if 'title' in raw and 'sentences' in raw and isinstance(raw['title'], list):
            if len(raw['title']) != len(raw['sentences']):
                raise ValueError('context title/sentences lengths differ')
            raw = [[t,s] for t,s in zip(raw['title'],raw['sentences'])]
        else:
            raw = [[t,s] for t,s in raw.items()]
    result = []
    for i, p in enumerate(raw):
        if isinstance(p,(list,tuple)) and len(p)==2:
            p = {'title':p[0], 'sentences':p[1]}
        if not isinstance(p,dict):
            raise ValueError('Context paragraph must be a dict or [title, sentences]')
        result.append({'title':str(p.get('title','')), 'text':text(p),
                       'local_idx':str(p.get('idx',p.get('id',i))),
                       'support':p.get('is_supporting') is True})
    return result


class Registry:
    def __init__(self):
        self.docs = {}
        self.aliases = defaultdict(set)
        self.titles = defaultdict(set)
        self.bodies = defaultdict(set)

    def add(self, p):
        if isinstance(p,str):
            p={'text':p}
        body = text(p)
        title = str(p.get('title','')).strip()
        if not body:
            raise ValueError('Corpus document is empty')
        ident = 'doc-'+digest(norm(title)+'\n'+norm(body))[:24]
        self.docs.setdefault(ident, {'id':ident,'title':title,'text':body,
                                   'indexed_text':(title+'\n'+body).strip()})
        for key in ('id','_id','doc_id','document_id'):
            if key in p:
                self.aliases[str(p[key])].add(ident)
        if title:
            self.titles[norm(title)].add(ident)
        self.bodies[norm(body)].add(ident)
        return ident

    def local_match(self,p):
        exact = 'doc-'+digest(norm(p['title'])+'\n'+norm(p['text']))[:24]
        if exact in self.docs:
            return exact
        body_matches=self.bodies.get(norm(p['text']),set())
        if len(body_matches)==1:
            return next(iter(body_matches))
        return None

    def resolve_ref(self, ref):
        ref=str(ref)
        if ref in self.docs:
            return ref
        found=self.aliases.get(ref,set())
        if not found:
            found=self.titles.get(norm(ref),set())
        if len(found)!=1:
            raise ValueError('Missing or ambiguous support reference: '+ref)
        return next(iter(found))

    def equivalent_group(self,ident):
        # Withhold every same-body or same-title variant to avoid obvious leakage.
        group={ident}; queue=[ident]
        while queue:
            d=self.docs[queue.pop()]
            linked=set(self.bodies[norm(d['text'])])
            if d['title']:
                linked |= self.titles[norm(d['title'])]
            for x in linked-group:
                group.add(x);queue.append(x)
        return group


def normalize_question(q, dataset, registry, min_support):
    if q.get('answerable') is False:
        raise ValueError('unanswerable')
    question = str(q.get('question') or q.get('query') or '').strip()
    if not question:
        raise ValueError('missing question')
    answers=q.get('answers',q.get('answer',q.get('gold_answers',[])))
    if isinstance(answers,str):
        answers=[answers]
    if isinstance(answers,dict):
        answers=answers.get('text',[])
    if isinstance(answers,str):
        answers=[answers]
    aliases=q.get('answer_aliases') or []
    if isinstance(aliases,str):
        aliases=[aliases]
    if not isinstance(answers,list) or not isinstance(aliases,list):
        raise ValueError('unsupported answers schema')
    answers=list(dict.fromkeys(str(a).strip() for a in answers+aliases if isinstance(a,str) and a.strip()))
    if not answers:
        raise ValueError('missing gold answers')
    pars=contexts(q)
    local_titles=defaultdict(set);local_indices={}
    for p in pars:
        ident=registry.local_match(p)
        local_titles[norm(p['title'])].add(ident)
        if p['local_idx'] in local_indices:
            raise ValueError('duplicate local paragraph index')
        local_indices[p['local_idx']]=ident
    supports=set();sentences=[]
    def add_title(title, sent_id=None):
        if norm(title) in local_titles:
            matches=local_titles[norm(title)]
            if len(matches)!=1 or None in matches:
                raise ValueError('support context absent from corpus or ambiguous: '+str(title))
            ident=next(iter(matches))
        else:
            ident=registry.resolve_ref(title)
        supports.add(ident)
        if sent_id is not None:
            sentences.append({'doc_id':ident,'sentence_idx':sent_id})
    explicit=q.get('support_doc_ids') or q.get('supporting_doc_ids')
    if explicit:
        for ref in explicit:
            supports.add(registry.resolve_ref(ref))
    else:
        for p in pars:
            if p['support']:
                ident=local_indices[p['local_idx']]
                if ident is None:
                    raise ValueError('support paragraph absent from supplied corpus')
                supports.add(ident)
        sf=q.get('supporting_facts') or q.get('supporting_paragraphs') or []
        if isinstance(sf,dict):
            titles=sf.get('title',[]);sids=sf.get('sent_id',[None]*len(titles))
            if len(titles)!=len(sids):
                raise ValueError('supporting_facts column lengths differ')
            sf=list(zip(titles,sids))
        for fact in sf:
            if isinstance(fact,(list,tuple)) and len(fact)>=2:
                add_title(fact[0],fact[1])
            elif isinstance(fact,dict):
                if fact.get('doc_id') is not None:
                    supports.add(registry.resolve_ref(fact['doc_id']))
                elif fact.get('title') is not None:
                    add_title(fact['title'],fact.get('sent_id'))
                elif fact.get('idx') is not None:
                    ident=local_indices.get(str(fact['idx']))
                    if ident is None:
                        raise ValueError('support index missing from corpus')
                    supports.add(ident)
                else:
                    raise ValueError('unsupported support record')
            elif isinstance(fact,(str,int)):
                supports.add(registry.resolve_ref(fact))
            else:
                raise ValueError('unsupported support annotation')
        # MuSiQue official decomposition records can also identify support indices.
        for step in q.get('question_decomposition',[]) or []:
            ref=step.get('paragraph_support_idx')
            if ref is not None:
                ident=local_indices.get(str(ref))
                if ident is None:
                    raise ValueError('decomposition support missing from corpus')
                supports.add(ident)
    if len(supports)<min_support:
        raise ValueError('insufficient resolved support documents')
    source_id=str(q.get('_id') or q.get('id') or digest(question)[:24])
    return {'id':dataset+':'+source_id,'source_id':source_id,'question':question,
            'answers':answers,'support_doc_ids':sorted(supports),
            'supporting_sentences':sentences,'question_type':q.get('type'),
            'source_question_decomposition':q.get('question_decomposition',[]),
            'evidence_status':q.get('evidence_status','source_annotation'),
            'evidence_provenance':q.get('evidence_provenance'),
            'evidence_reviewer':q.get('evidence_reviewer'),
            'evidence_reason':q.get('evidence_reason')}


def convert(records, corpus, dataset, old_count=100, new_count=100, seed=42,
            min_support=2, holdout='one', strict_counts=False):
    registry=Registry();rejected=[]
    if corpus is None:
        for q in records:
            for p in contexts(q):
                if p['text']:
                    registry.add(p)
    else:
        for p in corpus:
            registry.add(p)
    candidates=[];seen_ids=set();seen_questions=set()
    for i,q in enumerate(records):
        try:
            candidate=normalize_question(q,dataset,registry,min_support)
            if candidate['id'] in seen_ids or norm(candidate['question']).lower() in seen_questions:
                raise ValueError('duplicate question or id')
            seen_ids.add(candidate['id']);seen_questions.add(norm(candidate['question']).lower())
            candidates.append(candidate)
        except (ValueError,TypeError,KeyError) as exc:
            rejected.append({'row':i,'source_id':q.get('id',q.get('_id')), 'reason':str(exc)})
    random.Random(seed).shuffle(candidates)
    old=candidates[:old_count]
    protected=set().union(*(set(q['support_doc_ids']) for q in old)) if old else set()
    frequency=Counter(d for q in candidates for d in q['support_doc_ids'])
    added=[];withheld=set()
    for q in candidates[old_count:]:
        if len(added)>=new_count:
            break
        options=[]
        for d in q['support_doc_ids']:
            group=registry.equivalent_group(d)
            if not group & protected:
                options.append((frequency[d],d,group))
        if holdout=='all':
            group=set().union(*(registry.equivalent_group(d) for d in q['support_doc_ids']))
            if group & protected:
                continue
        elif options:
            _,_,group=min(options,key=lambda x:(x[0],x[1]))
        else:
            continue
        withheld |= group
        added.append(dict(q,update_type='evidence_arrival', gold_answer_changed=False))
    if not old or not added:
        raise ValueError('Cannot form nonempty old and update question sets. Check support annotations or reduce --old-count')
    if strict_counts and (len(old)<old_count or len(added)<new_count):
        raise ValueError(f'Insufficient eligible questions: old={len(old)}, update={len(added)}')
    initial=set(registry.docs)-withheld
    for q in old:
        assert set(q['support_doc_ids']) <= initial
    for q in added:
        missing=set(q['support_doc_ids']) & withheld
        assert missing
        q['withheld_support_doc_ids']=sorted(missing)
    initial_ids=sorted(initial);update_ids=sorted(withheld)
    manifest={
        'schema_version':'dynamic_manifest.v1','dataset':dataset,
        'fresh_engine_confirmed':True,'old_questions_unaffected':True,
        'initial_docs':[registry.docs[d]['indexed_text'] for d in initial_ids],
        'update_docs':[registry.docs[d]['indexed_text'] for d in update_ids],
        'initial_doc_ids':initial_ids,'update_doc_ids':update_ids,
        'old_questions':old,'updated_questions':added,
        'protocol':{'type':'evidence_arrival','seed':seed,'holdout':holdout,
                    'facts_modified':False,'uses_real_timestamps':False,
                    'old_question_check':'all annotated support documents remain in initial corpus',
                    'semantic_noninterference_manually_verified':False,
                    'fresh_engine_confirmed_note':'run with fresh-engine factory; this flag does not inspect disk',
                    'pre_update_answerability':'at least one annotated supporting document withheld; no guarantee all alternate evidence absent'},
    }
    report={'dataset':dataset,'source_questions':len(records),'eligible_questions':len(candidates),
            'old_requested':old_count,'old_selected':len(old),'update_requested':new_count,
            'update_selected':len(added),'initial_docs':len(initial),'update_docs':len(withheld),
            'rejected_count':len(rejected),'rejection_reasons':dict(Counter(r['reason'] for r in rejected)),
            'rejected':rejected,'counts_complete':len(old)==old_count and len(added)==new_count}
    return manifest,{'documents':[registry.docs[d] for d in sorted(registry.docs)]},report



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',required=True,choices=sorted(DATASETS))
    p.add_argument('--questions',required=True)
    p.add_argument('--corpus',help='Optional authoritative corpus; if omitted, pool original QA contexts')
    p.add_argument('--out',required=True)
    p.add_argument('--old-count',type=int,default=100)
    p.add_argument('--new-count',type=int,default=100)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--min-support',type=int,default=2)
    p.add_argument('--holdout',choices=('one','all'),default='one')
    p.add_argument('--strict-counts',action='store_true')
    p.add_argument('--evidence-map',help='Reviewed mapping from evidence_tools prepare')
    args=p.parse_args()
    if min(args.old_count,args.new_count,args.min_support)<1:
        p.error('counts and min-support must be positive')
    questions=load_records(args.questions)
    corpus=load_records(args.corpus) if args.corpus else None
    evidence_audit=None
    if args.evidence_map:
        if corpus is None:
            p.error('--evidence-map requires --corpus')
        from evidence_tools import merge
        questions,evidence_audit=merge(questions,load_records(args.evidence_map),corpus)
    manifest,catalog,report=convert(questions,corpus,
        DATASETS[args.dataset],args.old_count,args.new_count,args.seed,args.min_support,args.holdout,args.strict_counts)
    if evidence_audit is not None:
        report['evidence_merge']=evidence_audit
    manifest['protocol']['source_questions_sha256']=hashlib.sha256(Path(args.questions).read_bytes()).hexdigest()
    if args.corpus:
        manifest['protocol']['source_corpus_sha256']=hashlib.sha256(Path(args.corpus).read_bytes()).hexdigest()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    for name,data in [('manifest.json',manifest),('document_catalog.json',catalog),('conversion_report.json',report)]:
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('rejected','rejection_reasons')},ensure_ascii=False,indent=2))
    if not report['counts_complete']:
        print('WARNING: requested question counts not reached; inspect conversion_report.json')



if __name__=='__main__':
    main()
