"""IDE paired comparison on one index; alternating order, separately stored scores."""
import asyncio
import json
import time
from collections import defaultdict
import run_manifest_eval as entry
import manifest_evaluator as evaluator

MODES=('regex','path','selective')
original_evaluate=evaluator.evaluate
async def paired_evaluate(engine,manifest,out,token_paths=None,answer_mode='evidence_qa'):
    from pathlib import Path
    out=Path(out);rows=[];count=0
    lookup={q['question']:q for group in ('old_questions','updated_questions') for q in manifest[group]}
    n=len(manifest['old_questions']);original_query=engine.query_with_details
    async def paired(query):
        nonlocal count
        stage='old_before' if count<n else 'old_after' if count<2*n else 'new_after'
        offset=count%len(MODES);order=list(MODES[offset:]+MODES[:offset]);count+=1
        results={};q=lookup[query]
        for mode in order:
            engine._querier._bridge_mode=mode
            before=evaluator.token_snapshot(engine,token_paths or {});start=time.perf_counter()
            raw=await original_query(query)
            elapsed=time.perf_counter()-start;after=evaluator.token_snapshot(engine,token_paths or {})
            prediction=evaluator.answer_text(raw);em,f1=evaluator.score(prediction,q['answers'])
            row={'stage':stage,'question_id':q['id'],'question':query,'mode':mode,'execution_order':order,
                 'prediction':prediction,'em':em,'f1':f1,'latency_sec':elapsed,
                 'query_tokens':evaluator.token_delta(before,after),'details':raw}
            rows.append(row);results[mode]=raw
            with (out/'bridge_comparison.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=False,default=str)+'\n')
        return results['regex'] # Standard evaluator outputs remain explicitly regex baseline.
    engine.query_with_details=paired
    try:result=await original_evaluate(engine,manifest,out,token_paths,answer_mode)
    finally:engine.query_with_details=original_query
    summary={}
    for stage in ('old_before','old_after','new_after'):
        summary[stage]={}
        for mode in MODES:
            selected=[r for r in rows if r['stage']==stage and r['mode']==mode]
            summary[stage][mode]={'n':len(selected),'EM':100*sum(r['em'] for r in selected)/len(selected),
                'F1':100*sum(r['f1'] for r in selected)/len(selected),
                'latency_sec':sum(r['latency_sec'] for r in selected)/len(selected),
                'mean_query_tokens':sum(r['query_tokens']['total_tokens'] for r in selected)/len(selected) if all(r['query_tokens']['total_tokens'] is not None for r in selected) else None}
    evaluator.save(out/'bridge_comparison_summary.json',{'results':summary,
      'protocol':'one fresh index; same question and update state; rotating three-mode branch order; identical answering/scoring code',
      'limitations':'Different branch invocations repeat initial retrieval and generation. Service non-determinism and query-cache effects can remain. Model planning cost is additional and reported. Standard progress latency includes both branches; use this comparison summary for per-mode latency.'})
    return result

evaluator.evaluate=paired_evaluate
if __name__=='__main__':asyncio.run(entry.main())
