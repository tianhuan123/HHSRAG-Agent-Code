"""Question-only lexical reranking and balanced evidence packing (no labels)."""
import math
import re
from collections import Counter

STOP=set('a an the is are was were be been being do does did has have had to of and or in on at for by with from as it its this that these those who what which when where how according article report reported claim claims between while then also recently now'.split())
def terms(text):
    return [w for w in re.findall(r"[a-z0-9]+",str(text).lower()) if w not in STOP and len(w)>1]
def text_of(r):return str(r.get('text') or r.get('chunk_text') or r.get('content') or '').strip()
def key_of(r):return str(r.get('chunk_key') or r.get('key') or r.get('chunk_id') or '')

def _title(r):
    meta=r.get('document_provenance') or {}
    return str(meta.get('title') or text_of(r).split('\n',1)[0]).strip()

def _normal(text):
    return ' '.join(re.findall(r"[a-z0-9]+",str(text).lower()))

def _mentions(title,text):
    title=_normal(title)
    return len(title)>=4 and (' '+title+' ') in (' '+_normal(text)+' ')

def rerank(question,views,limit=24):
    pool=[];by_key={};by_text={}
    for name,records in views.items():
        for rank,r in enumerate(records or []):
            if not isinstance(r,dict):continue
            text=text_of(r);key=key_of(r);signature=' '.join(text.lower().split())
            if not text:continue
            old=by_key.get(key) if key else None
            old=old or by_text.get(signature)
            if old is not None:
                old['selection_views']=sorted(set(old['selection_views']+[name]));continue
            item=dict(r);item['selection_views']=[name];item['selection_original_rank']=rank
            pool.append(item)
            if key:by_key[key]=item
            by_text[signature]=item
    query=set(terms(question));counts=[Counter(terms(text_of(r))) for r in pool]
    df=Counter(t for c in counts for t in query if t in c)
    idf={t:math.log(1+(len(pool)-df[t]+.5)/(df[t]+.5)) for t in query}
    avg=sum(sum(c.values()) for c in counts)/max(1,len(counts))
    for r,c in zip(pool,counts):
        length=sum(c.values());score=0.
        for t in query:
            tf=c[t]
            if tf:score+=idf[t]*tf*2.2/(tf+1.2*(.25+.75*length/max(1,avg)))
        r['selection_lexical_score']=score
        r['selection_terms']=sorted(query.intersection(c))
    # Candidate-to-candidate entity links recover bridge documents whose titles
    # occur in a question anchor document, but not in the question itself.
    anchors=[r for r in pool if _mentions(_title(r),question)]
    reachable={key_of(r) or _normal(text_of(r)) for r in anchors}
    frontier=list(anchors)
    for depth in range(1,3):
        next_frontier=[]
        for r in pool:
            ident=key_of(r) or _normal(text_of(r))
            if ident in reachable:continue
            parents=[a for a in frontier if _mentions(_title(r),text_of(a))]
            if parents:
                r['selection_bridge_depth']=depth
                r['selection_bridge_parents']=[key_of(a) for a in parents]
                reachable.add(ident);next_frontier.append(r)
        frontier=next_frontier
    for r in anchors:r['selection_anchor']=True
    # Coverage gain favors complementary question terms, not gold-document IDs.
    selected=[];covered=set();remaining=list(pool)
    while remaining and len(selected)<limit:
        def utility(r):
            gain=sum(idf[t] for t in set(r['selection_terms'])-covered)
            prior=1/(1+r['selection_original_rank'])
            structural=8.0 if r.get('selection_anchor') else 6.0/max(1,r.get('selection_bridge_depth',1)) if r.get('selection_bridge_depth') else 0.0
            return r['selection_lexical_score']+.8*gain+.15*prior+structural
        winner=max(remaining,key=utility)
        if not winner['selection_terms'] and not winner.get('selection_bridge_depth') and selected:break
        remaining.remove(winner);selected.append(winner);covered.update(winner['selection_terms'])
    for rank,r in enumerate(selected,1):r['selection_rank']=rank
    return selected,{'candidate_count':len(pool),'selected_count':len(selected),'query_terms':sorted(query),'covered_terms':sorted(covered),'method':'bm25_question_term_coverage_with_entity_bridges','anchor_keys':[key_of(r) for r in anchors],'bridge_keys':[key_of(r) for r in pool if r.get('selection_bridge_depth')]}

OMISSION = "\n[... intervening source text omitted ...]\n"

def sentence_spans(text):
    """Split on paragraph/sentence boundaries, never arbitrary character windows."""
    spans=[]
    start=0
    for match in re.finditer(r"\n[ \t]*\n|(?<=[.!?。！？])\s+(?=[A-Z0-9\u4e00-\u9fff])",text):
        end=match.start()
        while start<end and text[start].isspace():start+=1
        while end>start and text[end-1].isspace():end-=1
        if end>start:spans.append((start,end))
        start=match.end()
    end=len(text)
    while start<end and text[start].isspace():start+=1
    while end>start and text[end-1].isspace():end-=1
    if end>start:spans.append((start,end))
    return spans

def render_spans(text,chosen):
    chosen=sorted(chosen);parts=[]
    for i,(start,end) in enumerate(chosen):
        if i:
            prev=chosen[i-1][1]
            parts.append(text[prev:start] if not text[prev:start].strip() else OMISSION)
        parts.append(text[start:end])
    return ''.join(parts)

# Relation families are question cues, not answers or entity-specific rules.
RELATION_FAMILIES={
 'death':(r'\b(?:die|died|death|dead|killed)\b',r'\b(?:died|death|dead|killed|assassinated|executed|buried)\b'),
 'birth':(r'\b(?:born|birth|birthplace)\b',r'\b(?:born|birth|birthplace)\b'),
 'parent':(r'\b(?:father|mother|parent|grandfather|grandmother|grandparent|son|daughter)\b',r'\b(?:father|mother|parents?|sons?|daughters?|children|child)\b'),
 'spouse':(r'\b(?:wife|husband|spouse|married|marriage)\b',r'\b(?:wife|husband|spouse|married|marriage|widow)\b'),
 'work':(r'\b(?:work|works|worked|employer|company|occupation)\b',r'\b(?:work|works|worked|employer|employed|joined|signed|contract|company|studio|occupation)\b'),
 'nationality':(r'\b(?:country|nationality|citizenship)\b',r'\b(?:country|nationality|citizenship|citizen|national|empire|dynasty|kingdom)\b'),
 'release':(r'\b(?:released|release|published|publication)\b',r'\b(?:released|release|published|publication|premiered)\b'),
 'founding':(r'\b(?:founded|founding|established|formation)\b',r'\b(?:founded|founding|established|formation|formed)\b'),
 'director':(r'\b(?:director|directed)\b',r'\b(?:director|directed|filmmaker)\b'),
}

def sentence_priority(sentence,question,linked_titles=()):
    active=[(name,pattern) for name,(cue,pattern) in RELATION_FAMILIES.items() if re.search(cue,question,re.I)]
    hits=[name for name,pattern in active if re.search(pattern,sentence,re.I)]
    # Target attributes precede bridge relations; both outrank lexical-only matches.
    target=any(name in {'death','birth','work','nationality','release','founding'} for name in hits)
    links=sum(_mentions(title,sentence) for title in linked_titles)
    lexical=len(set(terms(question)).intersection(terms(sentence)))
    return (int(target),int(bool(hits)),min(links,2),len(hits),lexical)

def excerpt(text,question,budget,linked_titles=()):
    if len(text)<=budget:return text,[{'start':0,'end':len(text)}]
    units=sentence_spans(text)
    ranked=sorted(units,key=lambda span:(tuple(-x for x in sentence_priority(text[span[0]:span[1]],question,linked_titles)),span[0]))
    chosen=[]
    for span in ranked:
        if len(render_spans(text,chosen+[span]))<=budget:chosen.append(span)
    return render_spans(text,chosen),[{'start':a,'end':b} for a,b in sorted(chosen)]

def pack(question,records,top_k=12,char_budget=24000):
    unique,_=rerank(question,{'fused':records},limit=top_k)
    evidence=[]
    if not unique:return evidence
    # Reserve space for every selected fragment before assigning any long text.
    allowance=char_budget//len(unique)
    titles=[_title(r) for r in unique if _title(r)]
    for r in unique:
        txt,spans=excerpt(text_of(r),question,allowance,[t for t in titles if t!=_title(r)])
        if not txt:continue
        evidence.append({'id':f'E{len(evidence)+1}','chunk_key':key_of(r),'text':txt,'source_spans':spans,'original_chars':len(text_of(r)), 'document_provenance':r.get('document_provenance',{}), 'excerpt_policy':'question_relation_sentences_v3', 'sentence_selection_audit':{'active_relations':[name for name,(cue,_) in RELATION_FAMILIES.items() if re.search(cue,question,re.I)],'fragment_char_allowance':allowance,'rendered_chars':len(txt),'selected_sentence_count':len(spans)}, 'source_edge_may_be_partial':bool(txt and (not spans or spans[0]['start']==0 or spans[-1]['end']==len(text_of(r))))})
    return evidence


def filter_audit(stages,selectivity,decision):
    def brief(records):
        return [{"chunk_key":key_of(r),"position":i+1,"score":r.get("score"),
                 "lexical_score":r.get("selection_lexical_score"),
                 "selection_rank":r.get("selection_rank"),
                 "scv_label":r.get("dhhs_scv_label",r.get("scv_label"))}
                for i,r in enumerate(records or [])]
    snapshots={k:brief(v) for k,v in stages.items()}
    transitions=[]
    for before,after,reason in [("before_selectivity","after_selectivity","selectivity_top_k"),
                                ("after_selectivity","after_structural_decision","structural_decision")]:
        kept={key_of(r) for r in stages.get(after,[])}
        for r in snapshots.get(before,[]):
            transitions.append(dict(r,stage=reason,kept=r["chunk_key"] in kept,
                                    reason="retained" if r["chunk_key"] in kept else reason))
    return {"snapshots":snapshots,"transitions":transitions,
            "selectivity":dict(selectivity or {}),"structural_decision":dict(decision or {})}
