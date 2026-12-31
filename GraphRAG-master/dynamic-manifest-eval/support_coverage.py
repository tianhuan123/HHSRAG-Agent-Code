"""Offline document-provenance diagnostic, never provided to the engine."""
import re

def norm(text):return re.sub(r'\s+',' ',str(text)).strip()

class SupportCoverage:
    def __init__(self,manifest):
        self.docs={}
        for texts_key,ids_key in [('initial_docs','initial_doc_ids'),('update_docs','update_doc_ids')]:
            for ident,text in zip(manifest.get(ids_key,[]),manifest.get(texts_key,[])):
                self.docs[str(ident)]=norm(text)
        self.cache={}
    def identify(self,record):
        # Verify against manifest documents; do not infer from answer strings.
        text=norm(record.get('text') or record.get('chunk_text') or record.get('content') or '')
        key=(str(record.get('chunk_key') or record.get('key') or ''),text,str(record.get('doc_id') or record.get('document_id') or ''))
        if key in self.cache:return self.cache[key]
        explicit=str(record.get('doc_id') or record.get('document_id') or '')
        if explicit in self.docs:matches=[explicit]
        elif len(text)>=80:matches=[ident for ident,doc in self.docs.items() if text in doc]
        else:matches=[]
        self.cache[key]=matches
        return matches
    def stage(self,records,support):
        mapped=set();unmapped=0;ambiguous=0
        for r in records:
            if not isinstance(r,dict):continue
            ids=self.identify(r)
            if len(ids)==1:mapped.update(ids)
            elif len(ids)>1:ambiguous+=1
            else:unmapped+=1
        hit=sorted(set(support)&mapped)
        return {'support_docs_hit':hit,'support_docs_not_observed':sorted(set(support)-mapped),
                'document_recall_observed':len(hit)/len(support) if support else None,
                'unmapped_chunks':unmapped,'ambiguous_chunks':ambiguous,
                'mapping_complete':unmapped==0 and ambiguous==0}
    def diagnose(self,raw,question):
        support=question.get('support_doc_ids') or [];raw=raw if isinstance(raw,dict) else {}
        views=raw.get('_application_raw_records',{}) or {}
        initial=[]
        for name in ['global_chunk_records','local_chunk_records','theme_chunk_records','micro_chunk_records',
                     'structure_chunk_records','reasoning_chunk_records','routeb_support_chunk_records','retry_support_chunk_records']:
            initial.extend(views.get(name,[]) or [])
        if not initial:initial=views.get('fusion_before_rerank',[]) or views.get('fused_chunk_records',[]) or []
        fused=views.get('fused_chunk_records',[]) or []
        # Excerpts may have several disjoint spans: identify using their full originating chunk.
        lookup={str(r.get('chunk_key') or r.get('key') or ''):r for r in fused if isinstance(r,dict)}
        context=[lookup.get(str(e.get('chunk_key')),e) for e in (raw.get('answer_trace',{}) or {}).get('evidence',[])]
        stages={'initial_retrieval':self.stage(initial,support),
                'fusion_before_rerank':self.stage(views.get('fusion_before_rerank',[]) or [],support),
                'fusion_after_rerank':self.stage(views.get('fusion_after_rerank',[]) or [],support),
                'final_fusion':self.stage(fused,support),'generation_context':self.stage(context,support)}
        for name,records in (views.get('filter_stage_records',{}) or {}).items():
            stages[name]=self.stage(records,support)
        lost={}
        for ident in support:
            hits={name:ident in stage['support_docs_hit'] for name,stage in stages.items()}
            lost[ident]='not_observed_in_initial_retrieval' if not hits['initial_retrieval'] else (
                'lost_by_fusion' if not hits['final_fusion'] else ('lost_by_context_selection' if not hits['generation_context'] else 'present_in_context'))
        return {'support_doc_ids':support,'stages':stages,'document_status':lost,
                'note':'Document provenance only, not sentence-level or semantic support. Unmapped/ambiguous chunks make absence uncertain; disjoint excerpts may omit required facts.'}

    def context_recall(self,raw,question):
        raw=raw if isinstance(raw,dict) else {}
        views=raw.get('_application_raw_records',{}) or {}
        fused=views.get('fused_chunk_records',[]) or []
        full={str(r.get('chunk_key') or r.get('key') or ''):r for r in fused if isinstance(r,dict)}
        evidence=(raw.get('answer_trace',{}) or {}).get('evidence',[]) or []
        ids=[];unmapped=0
        for e in evidence:
            if not isinstance(e,dict):continue
            found=self.identify(full.get(str(e.get('chunk_key')),e))
            if len(found)!=1:unmapped+=1;continue
            if found[0] not in ids:ids.append(found[0])
        support=set(question['support_doc_ids'])
        return {**{f'recall_at_{k}':len(set(ids[:k])&support)/len(support) for k in (5,10)},'context_unmapped_or_ambiguous':unmapped,'context_evidence_count':len(evidence)}
