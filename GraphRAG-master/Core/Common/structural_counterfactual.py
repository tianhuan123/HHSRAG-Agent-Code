"""Bounded local entity ablation; structural necessity, not semantic truth."""
from collections import defaultdict,deque


def verify_bridge(chunk_key,entities,entity_to_chunks,max_chunks=128,max_targets=24):
    chunk_key=str(chunk_key);entities=sorted(set(str(e) for e in entities if str(e)))
    local={chunk_key}
    targets=set()
    for ent in entities:
        targets.update(str(c) for c in entity_to_chunks.get(ent,[]) if str(c)!=chunk_key)
    targets=sorted(targets)[:max_targets]
    local.update(targets)
    # Include bounded alternative routes so direct redundancy can survive ablation.
    maps={str(e):set(str(c) for c in cs) for e,cs in entity_to_chunks.items()}
    for ent in sorted(maps):
        if maps[ent]&local:
            for ck in sorted(maps[ent]):
                if len(local)>=max_chunks:break
                local.add(ck)
    adjacency=defaultdict(set)
    for ent in sorted(maps):
        chunks=maps[ent]&local
        if ent in entities:chunks.add(chunk_key)
        if not chunks:continue
        en=('e',ent)
        for ck in chunks:
            cn=('c',ck);adjacency[en].add(cn);adjacency[cn].add(en)
    def coverage(removed=None):
        reached={('c',chunk_key)};queue=deque(reached)
        while queue:
            node=queue.popleft()
            for nxt in adjacency[node]:
                if nxt==removed or nxt in reached:continue
                reached.add(nxt);queue.append(nxt)
        return sum(('c',ck) in reached for ck in targets)/len(targets) if targets else 0.
    before=coverage();trials=[]
    for ent in entities:
        if not maps.get(ent,set())-{chunk_key}:continue
        after=coverage(('e',ent))
        trials.append({'bridge_entity':ent,'closure_before':before,'closure_after':after,
                       'closure_drop':max(0.,before-after)})
    best=max(trials,key=lambda t:(t['closure_drop'],t['bridge_entity'])) if trials else None
    return {'method':'local_entity_ablation','scope':'bounded chunk/entity incidence neighborhood',
            'target_chunks':targets,'num_local_chunks':len(local),'max_chunks':max_chunks,
            'target_limit':max_targets,'trials':trials,'tested':bool(trials),
            'bridge_entity':best['bridge_entity'] if best else '',
            'closure_before':before,'closure_after':best['closure_after'] if best else before,
            'closure_drop':best['closure_drop'] if best else 0.,
            'semantic_conflict_verified':False}
