"""Small evidence-preserving subset for pipeline checks only."""
from controlled_protocol import controlled, smoke
import copy
import random


def make_smoke_manifest(manifest,settings):
    if not settings.get('enabled',False):return manifest
    if controlled(manifest):return smoke(manifest,settings)
    rng=random.Random(int(settings.get('seed',42)))
    old_count=int(settings.get('old_questions',2));new_count=int(settings.get('new_questions',2))
    doc_budget=int(settings.get('initial_docs',30))
    if min(old_count,new_count,doc_budget)<1:raise ValueError('Smoke limits must be positive')
    if len(manifest['old_questions'])<old_count or len(manifest['updated_questions'])<new_count:
        raise ValueError('Smoke question request exceeds manifest')
    old=rng.sample(manifest['old_questions'],old_count)
    new=rng.sample(manifest['updated_questions'],new_count)
    required=set(d for q in old+new for d in q['support_doc_ids'])
    initial=dict(zip(manifest['initial_doc_ids'],manifest['initial_docs']))
    update=dict(zip(manifest['update_doc_ids'],manifest['update_docs']))
    keep_initial=required&initial.keys();keep_update=required&update.keys()
    if len(keep_initial)>doc_budget:
        raise ValueError('Required support docs exceed initial_docs limit; increase smoke.initial_docs')
    extras=sorted(initial.keys()-keep_initial)
    rng.shuffle(extras)
    keep_initial.update(extras[:max(0,doc_budget-len(keep_initial))])
    subset=copy.deepcopy(manifest)
    # Preserve original document order and ID/text alignment.
    for name,keep in [('initial',keep_initial),('update',keep_update)]:
        pairs=[(d,t) for d,t in zip(manifest[name+'_doc_ids'],manifest[name+'_docs']) if d in keep]
        subset[name+'_doc_ids']=[d for d,t in pairs];subset[name+'_docs']=[t for d,t in pairs]
    subset['old_questions']=old;subset['updated_questions']=new
    subset.setdefault('protocol',{})['smoke_subset']={
        'seed':int(settings.get('seed',42)),'source_initial_docs':len(initial),
        'source_update_docs':len(update),'required_support_retained':True,
        'purpose':'pipeline smoke test; not formal benchmark results'}
    return subset
