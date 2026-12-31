#!/usr/bin/env python3
"""Controlled counterfactual QA update builder. Python 3.10+, stdlib only."""
import argparse
import copy
import hashlib
import json
import os
import random
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

from source_adapter import Registry, contexts, normalize_question, load_records, DATASETS

TYPES=('entity_attribute_update','bridge_replacement','theme_expansion')
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
def key(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:24]
def canon(x):return re.sub(r'[^\w]+',' ',str(x).casefold()).strip()
def prepare(args):
    rows=load_records(args.questions);corpus=load_records(args.corpus) if args.corpus else None
    reg=Registry()
    for p in corpus or [p for q in rows for p in contexts(q)]:reg.add(p)
    # MuSiQue separate corpus: scope paragraph indices to the question, never globally.
    scoped={}
    for p in corpus or []:
        if isinstance(p,dict) and p.get('corresponding_question_md5'):
            scoped.setdefault(p['corresponding_question_md5'],[]).append(p)
    accepted=[];rejected=[];seen=set()
    for raw in rows:
        q=copy.deepcopy(raw)
        if args.dataset=='MuSiQue' and not contexts(q):
            h=hashlib.md5(q.get('question','').encode()).hexdigest()
            pars=scoped.get(h,[])
            if pars:q['paragraphs']=pars
        try:
            n=normalize_question(q,args.dataset,reg,2)
            if n['id'] in seen:raise ValueError('duplicate question ID')
            seen.add(n['id']);n['source_evidences']=q.get('evidences',[])
            n['support_documents']=[reg.docs[d] for d in n['support_doc_ids']]
            accepted.append(n)
        except Exception as e:rejected.append({'source_id':q.get('_id',q.get('id')),'reason':str(e)})
    write(args.out,{'dataset':args.dataset,'documents':reg.docs,'questions':accepted,'rejected':rejected})
    print('可用问题',len(accepted),'拒绝',len(rejected))
SCHEMA='''Return JSON only: {"eligible":true,"question":original question,"answers_after":["answer"],"chain_before":[{"subject":"entity","relation":"relation","object":"entity/value","doc_id":"source ID","quote":"EXACT source substring"}],"chain_after":[{"subject":"entity","relation":"relation","object":"entity/value","source_doc_id":"source ID","quote":"exact original quote if unchanged, otherwise new fact sentence"}],"change":{"edge_index":0,"old_object":"old","new_object":"new"},"reason":"explanation"}. If unsuitable return {"eligible":false,"reason":"why"}.'''
def call(args,messages,model):
    token=os.environ.get(args.key_env)
    if not token:raise ValueError('未设置 API Key 环境变量 '+args.key_env)
    body=json.dumps({'model':model,'messages':messages,'temperature':0,'response_format':{'type':'json_object'}}).encode()
    request=urllib.request.Request(args.base_url.rstrip('/')+'/chat/completions',data=body,headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request,timeout=120) as r:result=json.load(r)
            return json.loads(result['choices'][0]['message']['content'])
        except Exception:
            if attempt==2:raise
            time.sleep(2**attempt)
def validate(q,c,typ):
    if not c.get('eligible'):raise ValueError(c.get('reason','ineligible'))
    if c.get('question')!=q['question']:raise ValueError('question changed')
    ans=c.get('answers_after',[])
    if not isinstance(ans,list) or not ans or not all(isinstance(a,str) and canon(a) for a in ans):raise ValueError('bad answers')
    if {canon(a) for a in ans}&{canon(a) for a in q['answers']}:raise ValueError('answers unchanged or aliases overlap')
    before=c.get('chain_before',[]);after=c.get('chain_after',[])
    if len(before)<2 or len(before)!=len(after):raise ValueError('need equal-length multi-hop chains')
    docs={d['id']:d for d in q['support_documents']};changed=[]
    for i,(b,a) in enumerate(zip(before,after)):
        for f in ('subject','relation','object','quote'):
            if not isinstance(b.get(f),str) or not b[f].strip() or not isinstance(a.get(f),str) or not a[f].strip():raise ValueError('missing edge field')
        if b.get('doc_id') not in docs or b['quote'] not in docs[b['doc_id']]['text']:raise ValueError('unanchored old fact')
        if a.get('source_doc_id')!=b['doc_id']:raise ValueError('source mapping changed')
        if i and canon(before[i-1]['object'])!=canon(b['subject']):raise ValueError('old chain disconnected')
        if i and canon(after[i-1]['object'])!=canon(a['subject']):raise ValueError('new chain disconnected')
        if (b['subject'],b['relation'],b['object'])!=(a['subject'],a['relation'],a['object']):changed.append(i)
        elif a['quote']!=b['quote']:raise ValueError('unchanged fact quote changed')
        if a['subject'].casefold() not in a['quote'].casefold() or a['object'].casefold() not in a['quote'].casefold():raise ValueError('new sentence lacks explicit entities')
    if len({b['doc_id'] for b in before})<2:raise ValueError('not cross-document')
    idx=c.get('change',{}).get('edge_index')
    if not isinstance(idx,int) or isinstance(idx,bool) or not 0<=idx<len(before):raise ValueError('bad changed index')
    b,a=before[idx],after[idx]
    if b['subject']!=a['subject'] or b['relation']!=a['relation'] or b['object']==a['object']:raise ValueError('change must replace object of same relation')
    if c['change'].get('old_object')!=b['object'] or c['change'].get('new_object')!=a['object']:raise ValueError('change metadata mismatch')
    if typ==TYPES[0] and (idx!=len(before)-1 or changed!=[idx]):raise ValueError('attribute must change only terminal edge')
    if typ==TYPES[1] and (idx==len(before)-1 or any(i<idx for i in changed)):raise ValueError('bridge must change an intermediate edge')
    if not any(canon(a)==canon(after[-1]['object']) for a in ans):raise ValueError('answer not chain endpoint')
    if not any(canon(a)==canon(before[-1]['object']) for a in q['answers']):raise ValueError('old answer not chain endpoint')
    return c

def generate(args):
    data = json.loads(Path(args.prepared).read_text(encoding='utf-8-sig'))
    out = Path(args.out)
    cache = (
        json.loads(out.read_text(encoding='utf-8-sig'))
        if out.exists()
        else {'input_hash': key(data), 'cases': [], 'failures': []}
    )
    if cache['input_hash']!=key(data):raise ValueError('cache belongs to different prepared data')
    done={c['case_id'] for c in cache['cases']};qs=list(data['questions']);random.Random(args.seed).shuffle(qs)
    for typ in TYPES[:2]:
        for q in qs[:args.max_candidates]:
            cid=key([q['id'],typ,args.seed,args.model,args.verifier_model])
            if cid in done:continue
            payload={'question':q,'type':typ}
            instruction='Construct a CONTROLLED COUNTERFACTUAL benchmark, not real-world news. Recover an explicit simple multi-hop chain from source evidence. Preserve the question. For entity_attribute_update change only the final relation object. For bridge_replacement replace one non-final object and supply a coherent alternate downstream chain. Prefer plausible type-compatible entities; invented entities are allowed but label counterfactual. Never insert the final answer into an intermediate update sentence. Quote exact source substrings; reject comparison/yes-no or ambiguous questions. '+SCHEMA
            try:
                c=validate(q,call(args,[{'role':'system','content':instruction},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],args.model),typ)
                review=call(args,[{'role':'system','content':'Independently audit this counterfactual QA case. Check old quotes entail all old relations; question is answered uniquely by each complete chain; changed relation is type-compatible; bridge update still requires multiple hops; all new sentences entail their stated relations; no unresolved ambiguity. Return JSON {"approved":true/false,"reason":"..."}. Never approve missing evidence.'},{'role':'user','content':json.dumps({'source':q,'candidate':c,'type':typ},ensure_ascii=False)}],args.verifier_model)
                cache['cases'].append({'case_id':cid,'source_id':q['id'],'update_type':typ,'candidate':c,'review':review,'generator_model':args.model,'verifier_model':args.verifier_model,'human_approved':False})
                done.add(cid)
            except Exception as e:cache['failures'].append({'source_id':q['id'],'type':typ,'reason':str(e)})
            write(out,cache);print(typ,q['id'],'处理完成',flush=True)
    print('候选',len(cache['cases']),'自动通过',sum(c['review'].get('approved') is True for c in cache['cases']))

def export(args):
    data=json.loads(Path(args.prepared).read_text(encoding='utf-8-sig'));cache=json.loads(Path(args.candidates).read_text(encoding='utf-8-sig'))
    if cache['input_hash']!=key(data):raise ValueError('input hash mismatch')
    reg=Registry()
    for d in data['documents'].values():reg.add(d)
    docs=copy.deepcopy(data['documents']);qmap={q['id']:q for q in data['questions']};selected=[];blocked=set();used=set();reserved_entities=set()
    for typ in TYPES[:2]:
        pool=[c for c in cache['cases'] if c['update_type']==typ and c['review'].get('approved') is True and (args.allow_auto_verified or c.get('human_approved') is True)]
        random.Random(args.seed).shuffle(pool);n=0
        for c in pool:
            q=qmap[c['source_id']];v=validate(q,c['candidate'],typ)
            footprint=set().union(*(reg.equivalent_group(d) for d in q['support_doc_ids']))
            # Conservative entity exclusion across cases and old controls.
            entities={canon(e['subject']) for e in v['chain_before']+v['chain_after']}|{canon(e['object']) for e in v['chain_before']+v['chain_after']}
            if entities&reserved_entities or q['id'] in used or footprint&blocked or any(any(e in canon(docs[d]['text']) for e in entities if len(e)>2) for d in blocked):continue
            selected.append((q,c,footprint,entities));used.add(q['id']);blocked|=footprint;reserved_entities|=entities;n+=1
            if n==args.per_type:break
        if n!=args.per_type:raise ValueError(f'{typ}: only {n}/{args.per_type} nonoverlapping approved cases')
    # Expansion: withheld original evidence, no fabricated facts. Protect all changed-case supports.
    qs=list(data['questions']);random.Random(args.seed).shuffle(qs);exp=[];withheld=set()
    all_entities=set().union(*(x[3] for x in selected))
    def affected(q):return any(e in canon(q['question']+' '+' '.join(docs[d]['text'] for d in q['support_doc_ids'])) for e in all_entities if len(e)>2)
    for q in qs:
        if q['id'] in used or affected(q):continue
        group=set().union(*(reg.equivalent_group(d) for d in q['support_doc_ids']))
        if group&blocked:continue
        exp.append(q);withheld|=group;blocked|=group;used.add(q['id'])
        if len(exp)==args.per_type:break
    if len(exp)!=args.per_type:raise ValueError('insufficient nonoverlapping theme expansion cases')
    old=[q for q in qs if q['id'] not in used and not set(q['support_doc_ids'])&blocked and not affected(q)][:args.old_count]
    if len(old)!=args.old_count:raise ValueError('insufficient unaffected control questions')
    initial=set(docs)-withheld
    required=set().union(*(set(q['support_doc_ids']) for q in old+[x[0] for x in selected]))
    if args.initial_docs:
        if len(required)>args.initial_docs:raise ValueError('initial budget smaller than required evidence')
        rest=sorted(initial-required);random.Random(args.seed).shuffle(rest);initial=required|set(rest[:args.initial_docs-len(required)])
        if len(initial)!=args.initial_docs:raise ValueError('insufficient initial corpus for exact budget')
    before=[];after=[];update=set(withheld);audit=[]
    for q,c,_,entities in selected:
        v=c['candidate'];newids=[];details=[]
        for i,(b,a) in enumerate(zip(v['chain_before'],v['chain_after'])):
            if (b['subject'],b['relation'],b['object'])==(a['subject'],a['relation'],a['object']):newids.append(b['doc_id']);continue
            sentence=a['quote'];prefix='Controlled knowledge snapshot, update batch 1. '
            if i==v['change']['edge_index']:
                prefix+=f"For {a['subject']}, the recorded {a['relation']} relation to {b['object']} is superseded. The current relation is given below. "
            text=prefix+sentence;ident='update-'+key([c['case_id'],i,text]);docs[ident]={'id':ident,'title':a['subject'],'text':text,'indexed_text':a['subject']+'\n'+text};update.add(ident);newids.append(ident)
            details.append({'doc_id':ident,'source_doc_id':b['doc_id'],'old_quote':b['quote'],'new_quote':sentence})
        base={k:copy.deepcopy(q[k]) for k in ('id','source_id','question','answers','support_doc_ids')};base.update(case_id=c['case_id'],update_type=c['update_type'])
        before.append(base);post=copy.deepcopy(base);post.update(answers=v['answers_after'],support_doc_ids=list(dict.fromkeys(newids)),gold_answer_changed=True);after.append(post)
        audit.append(dict(c,document_changes=details,semantic_noninterference='entity-string screening; not a semantic proof'))
    for q in exp:
        after.append({**{k:copy.deepcopy(q[k]) for k in ('id','source_id','question','answers','support_doc_ids')},'case_id':key([q['id'],'expansion']),'update_type':TYPES[2],'gold_answer_changed':False})
    for q in after:
        if not set(q['support_doc_ids'])<=initial|update:raise ValueError('missing post-update support')
    result={'schema_version':'controlled_update.v1','dataset':data['dataset'],'initial_docs':[docs[d]['indexed_text'] for d in sorted(initial)],'initial_doc_ids':sorted(initial),'update_docs':[docs[d]['indexed_text'] for d in sorted(update)],'update_doc_ids':sorted(update),'old_questions':[{k:q[k] for k in ('id','source_id','question','answers','support_doc_ids')} for q in old],'changed_questions_before':before,'updated_questions':after,'protocol':{'type':'controlled_counterfactual_update','seed':args.seed,'facts_modified':True,'uses_real_timestamps':False,'type_counts':dict(Counter(q['update_type'] for q in after)),'update_delivery':'append_with_explicit_supersession','annotation_status':'automatic_verified' if args.allow_auto_verified else 'human_reviewed','fresh_engine_required':True,'old_question_protection':'support exclusion plus entity-string screening; semantic noninterference not proven','theme_expansion':'all annotated support document equivalents withheld; alternate evidence may remain'}}
    out=Path(args.out);write(out/'manifest.json',result);write(out/'corpus.json',{'documents':[docs[d] for d in sorted(initial|update)]});write(out/'audit.json',audit);print('导出成功',result['protocol']['type_counts'])

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='stage',required=True)
    a=s.add_parser('prepare');a.add_argument('--questions',required=True);a.add_argument('--corpus');a.add_argument('--dataset',choices=sorted(set(DATASETS.values())),required=True);a.add_argument('--out',required=True)
    a=s.add_parser('generate');a.add_argument('--prepared',required=True);a.add_argument('--out',required=True);a.add_argument('--base-url',required=True);a.add_argument('--model',required=True);a.add_argument('--verifier-model',required=True);a.add_argument('--key-env',default='UPDATE_API_KEY');a.add_argument('--seed',type=int,default=42);a.add_argument('--max-candidates',type=int,default=100)
    a=s.add_parser('export');a.add_argument('--prepared',required=True);a.add_argument('--candidates',required=True);a.add_argument('--out',required=True);a.add_argument('--per-type',type=int,default=10);a.add_argument('--old-count',type=int,default=30);a.add_argument('--initial-docs',type=int,default=0);a.add_argument('--seed',type=int,default=42);a.add_argument('--allow-auto-verified',action='store_true')
    args=p.parse_args()
    if getattr(args,'per_type',1)<1 or getattr(args,'old_count',1)<1: p.error('counts must be positive')
    globals()[args.stage](args)
if __name__=='__main__':main()
