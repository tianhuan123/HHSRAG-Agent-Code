"""Bounded bridge retrieval with document diagnostics, no evaluation labels."""
from Core.Query.query_structure import bridge_queries
from Core.Query.evidence_selection import _mentions, _title, key_of


def summarize(records):
    out=[];seen=set()
    for r in records:
        meta=r.get('document_provenance') or {}
        item={'chunk_key':key_of(r),'doc_id':meta.get('doc_id'),'title':_title(r)}
        key=(item['chunk_key'],item['doc_id'],item['title'])
        if key not in seen:seen.add(key);out.append(item)
    return out


async def retrieve_bridges(router, question, views, pair, chain, registry=None):
    extra=[]
    audit={'enabled':bool(pair or chain),'anchor_queries':[], 'anchor_sources':[], 'extracted_bridge_queries':[], 'runs':[]}
    if not audit['enabled']:return extra,audit
    anchors=[a for a in (pair or [chain.get('subject','')])[:2] if a]
    audit['anchor_queries']=anchors
    async def retrieve(query,kind):
        sub=await router.run_baseline_debug_retrieval_pipeline(query=query,gold_answers=[])
        rows=[r for key in ('fused_chunk_records','global_chunk_records','local_chunk_records') for r in (sub.get(key,[]) or []) if isinstance(r,dict)]
        if registry:rows=registry.attach(rows)
        extra.extend(rows)
        audit['runs'].append({'query':query,'kind':kind,'returned_record_count':len(rows),'returned_documents':summarize(rows)})
    for anchor in anchors:await retrieve(anchor,'question_anchor')
    rows=[r for records in views.values() for r in records]+extra
    sources=[r for r in rows if any(_mentions(anchor,_title(r)) for anchor in anchors)]
    audit['anchor_sources']=summarize(sources)
    bridges=bridge_queries(question,sources)
    audit['extracted_bridge_queries']=bridges
    for bridge in bridges:await retrieve(bridge,'source_bridge')
    return extra,audit
