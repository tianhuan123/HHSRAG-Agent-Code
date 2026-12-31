"""Controlled-update validation, paired selection and stage-aware scoring."""
from collections import Counter
import copy,random,re
TYPES=('entity_attribute_update','bridge_replacement','theme_expansion')
def controlled(m):return m.get('protocol',{}).get('type')=='controlled_counterfactual_update'
def groups(m):
 return {'old_before':m['old_questions'],'old_after':m['old_questions'],'new_after':m['updated_questions'],**({'changed_before':m['changed_questions_before']} if controlled(m) else {})}
def lookup(m):return {(stage,str(q['id'])):q for stage,qs in groups(m).items() for q in qs}
def validate_pairs(m,normalize):
 if not controlled(m):return
 if m.get('schema_version')!='controlled_update.v1':raise ValueError('Controlled schema required')
 if m.get('protocol',{}).get('facts_modified') is not True:raise ValueError('Controlled updates must mark facts_modified')
 after={};before={};initial=set(m['initial_doc_ids'])
 for q in m['updated_questions']:
  cid=q.get('case_id');typ=q.get('update_type')
  if not cid or cid in after or typ not in TYPES:raise ValueError('Invalid/duplicate update case')
  after[cid]=q
 for q in m.get('changed_questions_before',[]):
  cid=q.get('case_id')
  if not cid or cid in before:raise ValueError('Invalid/duplicate before case')
  before[cid]=q
  post=after.get(cid)
  if not post or post['update_type'] not in TYPES[:2]:raise ValueError('Before case has no changed after pair')
  if q['id']!=post['id'] or q['question']!=post['question'] or q.get('update_type')!=post['update_type']:raise ValueError('Changed pair mismatch')
  if not q.get('answers') or not set(q.get('support_doc_ids',[])) or not set(q['support_doc_ids'])<=initial:raise ValueError('Before support missing')
  if {normalize(a) for a in q['answers']}&{normalize(a) for a in post['answers']}:raise ValueError('Old/new answers overlap')
 if set(before)!={cid for cid,q in after.items() if q['update_type'] in TYPES[:2]}:raise ValueError('Changed pairs incomplete')
 counts=dict(Counter(q['update_type'] for q in after.values()))
 if set(counts)!=set(TYPES) or m['protocol'].get('type_counts')!=counts:raise ValueError('Type counts mismatch')
 # Full exports are balanced; smoke subsets are balanced too.
 if len(set(counts.values()))!=1:raise ValueError('Three update types must be balanced')

def smoke(m,settings):
 rng=random.Random(int(settings.get('seed',42)));n=int(settings.get('per_type',1));oldn=int(settings.get('old_questions',2));budget=int(settings.get('initial_docs',30))
 if min(n,oldn,budget)<1:raise ValueError('Smoke limits must be positive')
 if oldn>len(m['old_questions']):raise ValueError('Too many old questions')
 old=rng.sample(m['old_questions'],oldn);new=[]
 for typ in TYPES:
  pool=[q for q in m['updated_questions'] if q['update_type']==typ]
  if len(pool)<n:raise ValueError('Insufficient smoke type '+typ)
  new+=rng.sample(pool,n)
 cases={q['case_id'] for q in new};before=[q for q in m['changed_questions_before'] if q['case_id'] in cases]
 required={d for q in old+new+before for d in q['support_doc_ids']}
 initial=dict(zip(m['initial_doc_ids'],m['initial_docs']));update=dict(zip(m['update_doc_ids'],m['update_docs']))
 ki=required&initial.keys();ku=required&update.keys()
 if len(ki)>budget:raise ValueError('Required old/new supports exceed initial budget')
 extras=sorted(initial.keys()-ki);rng.shuffle(extras);ki.update(extras[:budget-len(ki)])
 result=copy.deepcopy(m)
 for name,keep in [('initial',ki),('update',ku)]:
  pairs=[(i,t) for i,t in zip(m[name+'_doc_ids'],m[name+'_docs']) if i in keep];result[name+'_doc_ids']=[i for i,t in pairs];result[name+'_docs']=[t for i,t in pairs]
 result.update(old_questions=old,updated_questions=new,changed_questions_before=before)
 result['protocol']['type_counts']=dict(Counter(q['update_type'] for q in new))
 result['protocol']['smoke_subset']={'per_type':n,'seed':settings.get('seed',42),'purpose':'pipeline smoke test; not formal benchmark','paired_support_retained':True}
 return result

def summarize(records):
 def metrics(rows):
  n=len(rows)
  return {'n':n,'EM':100*sum(r['em'] for r in rows)/n if n else None,'F1':100*sum(r['f1'] for r in rows)/n if n else None,**{f'Recall@{k}':100*sum(r.get(f'recall_at_{k}',0) or 0 for r in rows)/n if n else None for k in (5,10)}}
 post=[r for r in records if r['stage']=='new_after'];types={typ:metrics([r for r in post if r.get('update_type')==typ]) for typ in TYPES}
 macro={k:sum(x[k] for x in types.values())/3 if all(x[k] is not None for x in types.values()) else None for k in ('EM','F1','Recall@5','Recall@10')}
 return {'by_update_type':types,'macro_average':macro,'note':'Recall counts unmapped/ambiguous context evidence as unobserved; see provenance diagnostics'}
