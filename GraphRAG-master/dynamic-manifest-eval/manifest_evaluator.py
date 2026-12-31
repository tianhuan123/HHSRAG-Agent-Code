"""Sequential evidence-arrival evaluation. No gold answers enter query calls."""
import csv
import json
import re
import string
import time
import traceback
from controlled_protocol import controlled, validate_pairs, summarize
from collections import Counter
from pathlib import Path
from support_coverage import SupportCoverage
from Core.Query.document_provenance import DocumentRegistry


def normalized(value):
    value=str(value).lower()
    value=''.join(c for c in value if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',value).split())


def score(prediction,answers):
    if not isinstance(answers,list) or not answers:raise ValueError('Missing answer aliases')
    pred=normalized(prediction);em=0.;f1=0.
    for answer in answers:
        gold=normalized(answer);em=max(em,float(pred==gold))
        p=pred.split();g=gold.split()
        if pred in ('yes','no','noanswer') or gold in ('yes','no','noanswer'):
            val=float(pred==gold)
        elif not p or not g:val=float(p==g)
        else:
            common=sum((Counter(p)&Counter(g)).values())
            val=2*common/(len(p)+len(g))
        f1=max(f1,val)
    return em,f1


def validate(m):
    if m.get('schema_version') not in ('dynamic_manifest.v1','controlled_update.v1'):raise ValueError('Unsupported manifest schema')
    for stage in ('initial','update'):
        docs=m[stage+'_docs'];ids=m[stage+'_doc_ids']
        if not docs or len(docs)!=len(ids) or len(ids)!=len(set(ids)):raise ValueError('Invalid '+stage+' docs/IDs')
        if any(not isinstance(d,str) or not d.strip() for d in docs):raise ValueError('Document must be nonempty text')
    initial=set(m['initial_doc_ids']);update=set(m['update_doc_ids'])
    if initial&update:raise ValueError('Initial/update ID leakage')
    if set(m['initial_docs'])&set(m['update_docs']):raise ValueError('Duplicate document text across stages')
    seen=set()
    for group in ('old_questions','updated_questions'):
        if not m[group]:raise ValueError('Empty question group')
        for q in m[group]:
            if q['id'] in seen:raise ValueError('Duplicate question ID')
            seen.add(q['id'])
            if not q['question'].strip() or not q['answers']:raise ValueError('Empty question/answers')
            support=set(q['support_doc_ids'])
            if not support<=initial|update or not support:raise ValueError('Unknown support ID')
            if group=='old_questions' and not support<=initial:raise ValueError('Old evidence withheld')
            if group=='updated_questions' and not support&update:raise ValueError('No newly arriving support')
    validate_pairs(m,normalized)
    return {'initial_docs':len(initial),'update_docs':len(update),'old_questions':len(m['old_questions']),
            'new_questions':len(m['updated_questions']),'dataset_label':m['dataset'],
            'protocol':m.get('protocol',{}),'note':'Structural validation only; does not certify semantic evidence or dataset identity'}


def save(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding='utf-8')


def answer_text(raw):
    if isinstance(raw,str):return raw
    if isinstance(raw,dict):
        for key in ('pred_answer','answer','final_answer'):
            if isinstance(raw.get(key),str):return raw[key]
    raise ValueError('Query output has no recognized answer string')


def token_snapshot(engine,paths):
    """Only configured cumulative counters; unavailable is null, never zero."""
    if not paths:
        llm=getattr(engine,'llm',None)
        getter=getattr(llm,'get_usage_audit',None)
        if callable(getter):
            audit=getter()
            return {'prompt_tokens':audit['input_tokens'],'completion_tokens':audit['output_tokens'],
                    'missing_usage':audit['missing_usage'],'api_responses':audit['api_responses'],
                    'estimated_responses':audit['estimated_responses'],'source':'api_usage_audit'}
    result={}
    for field,path in paths.items():
        try:
            cur=engine
            for part in path.split('.'):cur=cur[part] if isinstance(cur,dict) else getattr(cur,part)
            if not isinstance(cur,(float,int)) or isinstance(cur,bool) or cur<0:raise ValueError()
            result[field]=cur
        except (AttributeError,KeyError,TypeError,ValueError):result[field]=None
    return result


def token_delta(before,after):
    result={}
    for key in ('prompt_tokens','completion_tokens'):
        a=before.get(key);b=after.get(key)
        result[key]=b-a if a is not None and b is not None and b>=a else None
    if after.get('missing_usage',0)>before.get('missing_usage',0):
        result['observed_prompt_tokens']=result['prompt_tokens']
        result['observed_completion_tokens']=result['completion_tokens']
        result['prompt_tokens']=None;result['completion_tokens']=None
    result['total_tokens']=result['prompt_tokens']+result['completion_tokens'] if result['prompt_tokens'] is not None and result['completion_tokens'] is not None else None
    result['missing_usage_delta']=after.get('missing_usage',0)-before.get('missing_usage',0)
    return result


def rss():
    try:
        import psutil
        return psutil.Process().memory_info().rss/(1024**2)
    except ImportError:return None


async def evaluate(engine,m,out,token_paths=None,answer_mode="evidence_qa", resume_records=None):
    if answer_mode not in {"evidence_qa", "legacy"}:raise ValueError("Unknown answer_mode")
    engine._manifest_evidence_qa = answer_mode == "evidence_qa"
    audit=validate(m);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    save(out/'manifest_validation.json',audit)
    records=[];token_paths=token_paths or {}
    retained={(r["stage"],r["question_id"]):r for r in (resume_records or []) if r["status"]=="ok" or r.get("error_type")=="malformed_json"}
    coverage=SupportCoverage(m)
    registry=DocumentRegistry()
    registry.add(m.get("initial_doc_ids",[]),m["initial_docs"])
    engine._manifest_document_registry=registry
    progress={'status':'running','protocol':audit,'token_counter_paths':token_paths,'answer_mode':answer_mode}
    async def stage(label,questions):
        for q in questions:
            previous=retained.get((label,q['id']))
            if previous is not None:
                previous=dict(previous,case_id=q.get('case_id'),update_type=q.get('update_type'))
                if previous['question']!=q['question'] or previous['gold_answers']!=q['answers']:
                    raise ValueError('Resume question/answers mismatch')
                records.append(previous)
                print(label,len([r for r in records if r['stage']==label]),'/',len(questions),'retained',flush=True)
                continue
            start=time.perf_counter()
            calls=[]
            api_responses=[]
            previous_observer=getattr(engine.llm,"_response_observer",None)
            engine.llm._response_observer=api_responses.append
            recoverable=False
            original_aask=engine.llm.aask
            async def audited_aask(*args,**kwargs):
                t=time.perf_counter(); before_call=token_snapshot(engine,token_paths)
                entry={'args':args,'kwargs':kwargs}
                try:
                    response=await original_aask(*args,**kwargs)
                    entry['response']=response
                    return response
                except Exception:
                    entry['traceback']=traceback.format_exc()
                    raise
                finally:
                    entry['latency_sec']=time.perf_counter()-t
                    entry['usage']=token_delta(before_call,token_snapshot(engine,token_paths))
                    calls.append(entry)
            engine.llm.aask=audited_aask
            try:
                raw=await engine.query_with_details(q['question'])
                latency=time.perf_counter()-start
                with (out/'query_details.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps({'stage':label,'question_id':q['id'],'question':q['question'],'details':raw,'support_coverage':coverage.diagnose(raw,q)},ensure_ascii=False,default=str)+'\n')
                prediction=answer_text(raw);em,f1=score(prediction,q['answers'])
                recalls=coverage.context_recall(raw,q)
                record={'stage':label,'question_id':q['id'],'question':q['question'],'gold_answers':q['answers'],
                        'prediction':prediction,'em':em,'f1':f1,'latency_sec':latency,'status':'ok'}
            except Exception as exc:
                record={'stage':label,'question_id':q['id'],'question':q['question'],'gold_answers':q['answers'],
                        'prediction':'','em':0.,'f1':0.,'latency_sec':time.perf_counter()-start,'status':'error','error':repr(exc)}
                failure={'stage':label,'question_id':q['id'],'question':q['question'],
                         'traceback':traceback.format_exc(),'llm_calls':calls,'api_responses':api_responses}
                recoverable=isinstance(exc,json.JSONDecodeError)
                record['error_type']='malformed_json' if recoverable else 'query_exception'
                with (out/'query_failures.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(failure,ensure_ascii=False,default=str)+'\n')
            finally:
                engine.llm.aask=original_aask
                engine.llm._response_observer=previous_observer
            record.update(case_id=q.get('case_id'),update_type=q.get('update_type'))
            record.update(recalls if record['status']=='ok' else {'recall_at_5':0.,'recall_at_10':0.})
            records.append(record)
            with (out/'predictions.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(record,ensure_ascii=False)+'\n')
            print(label,len([r for r in records if r['stage']==label]),'/',len(questions),record['status'],flush=True)
            if record['status']=='error' and not recoverable:raise RuntimeError('Query failed; partial predictions saved: '+record['error'])
        selected=[r for r in records if r['stage']==label]
        return {'n':len(selected),'error_count':sum(r['status']=='error' for r in selected),'EM':100*sum(r['em'] for r in selected)/len(selected),
                'F1':100*sum(r['f1'] for r in selected)/len(selected),
                'latency_sec':sum(r['latency_sec'] for r in selected)/len(selected)}
    try:
        print('构建初始索引：',len(m['initial_docs']),'篇',flush=True)
        start=time.perf_counter();await engine.insert(m['initial_docs'])
        progress['static_build_sec']=time.perf_counter()-start
        if resume_records:
            progress['resume_policy']='reconstructed_index_retained_completed_queries'
            progress['comparability_note']='Index rebuilt; not seamless continuation of original in-memory state'
            progress['retained_success_count']=sum(r['status']=='ok' for r in retained.values())
            progress['retained_error_count']=sum(r['status']=='error' for r in retained.values())
        audit_getter=getattr(getattr(engine,'llm',None),'get_usage_audit',None)
        if callable(audit_getter) and audit_getter().get('invalid_responses',0):
            raise RuntimeError('建图期间存在空响应/无效JSON；禁止继续评测该索引。请调整LLM配置后以新工作空间运行。')
        progress['old_before']=await stage('old_before',m['old_questions']);save(out/'progress.json',progress)
        if controlled(m):
            progress['changed_before']=await stage('changed_before',m['changed_questions_before']);save(out/'progress.json',progress)
        chunk_getter=getattr(engine,'_dhhs_get_chunk_dict',None)
        old_chunks=set(await chunk_getter()) if callable(chunk_getter) else None
        before=token_snapshot(engine,token_paths);start=time.perf_counter()
        update=await engine.dynamic_insert(m['update_docs'],update_id='manifest_batch_1',rebuild_graph=False,update_query_context=True)
        progress['update_sec']=time.perf_counter()-start
        if callable(audit_getter) and audit_getter().get('invalid_responses',0):
            raise RuntimeError('增量更新存在空响应或无效JSON，停止评测。')
        after=token_snapshot(engine,token_paths)
        progress['update_tokens']=token_delta(before,after)
        progress['update_counter_before']=before;progress['update_counter_after']=after
        save(out/'dynamic_update_details.json',update)
        if old_chunks is not None:
            current_chunks=set(await chunk_getter())
            progress['chunk_retention']={'old_count':len(old_chunks),'after_count':len(current_chunks),'lost_old_chunks':len(old_chunks-current_chunks)}
            if old_chunks-current_chunks:raise RuntimeError('Incremental insert lost old chunks; inspect DocChunk append/build fallback')
            if not current_chunks-old_chunks:raise RuntimeError('No new chunks added; inspect dynamic_insert and deduplication')
        registry.add(m.get("update_doc_ids",[]),m["update_docs"])
        progress['old_after']=await stage('old_after',m['old_questions'])
        progress['new_after']=await stage('new_after',m['updated_questions'])
        if controlled(m):
            progress['controlled_results']=summarize(records)
            save(out/'controlled_summary.json',progress['controlled_results'])
            with (out/'update_types.csv').open('w',newline='',encoding='utf-8-sig') as f:
                w=csv.DictWriter(f,fieldnames=['update_type','n','EM','F1','Recall@5','Recall@10']);w.writeheader()
                for typ,values in progress['controlled_results']['by_update_type'].items():w.writerow(dict(update_type=typ,**values))
        progress['rss_after_update_and_queries_mb']=rss()
        progress['query_error_count']=sum(r['status']=='error' for r in records)
        progress['completion_note']='All scheduled queries attempted; malformed JSON counts as zero, no automatic retry'
        progress['status']='complete';save(out/'progress.json',progress)
        with (out/'table4_3.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=['dataset','method','old_n','new_n','old_EM_before','old_F1_before','old_EM_after','old_F1_after','delta_EM','delta_F1','new_EM','new_F1'])
            writer.writeheader();a=progress['old_before'];b=progress['old_after'];c=progress['new_after']
            writer.writerow(dict(dataset=m['dataset'],method='D-HHSRAG',old_n=a['n'],new_n=c['n'],old_EM_before=a['EM'],old_F1_before=a['F1'],old_EM_after=b['EM'],old_F1_after=b['F1'],delta_EM=b['EM']-a['EM'],delta_F1=b['F1']-a['F1'],new_EM=c['EM'],new_F1=c['F1']))
        with (out/'table4_4.csv').open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=['dataset','method','update_docs','update_sec','update_prompt_tokens','update_completion_tokens','update_total_tokens','query_latency_sec','process_RSS_MB'])
            writer.writeheader();t=progress['update_tokens'];n=b['n']+c['n']
            writer.writerow(dict(dataset=m['dataset'],method='D-HHSRAG',update_docs=len(m['update_docs']),update_sec=progress['update_sec'],update_prompt_tokens=t['prompt_tokens'],update_completion_tokens=t['completion_tokens'],update_total_tokens=t['total_tokens'],query_latency_sec=(b['latency_sec']*b['n']+c['latency_sec']*c['n'])/n,process_RSS_MB=progress['rss_after_update_and_queries_mb']))
        return progress
    except Exception as exc:
        progress.update(status='failed',error=repr(exc));save(out/'progress.json',progress);raise
