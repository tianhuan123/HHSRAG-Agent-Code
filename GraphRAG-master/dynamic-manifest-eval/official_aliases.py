"""Official answer-ID aliases for scoring only; never supplied to query calls."""
from controlled_protocol import controlled
import hashlib
import json
from pathlib import Path


def load_aliases(path):
    text=Path(path).read_text(encoding='utf-8-sig')
    try:
        rows=json.loads(text)
        if isinstance(rows,dict) and 'Q_id' in rows:rows=[rows]
    except json.JSONDecodeError:
        rows=[json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(rows,list):raise ValueError('Expected official Q_id/aliases/demonyms records')
    result={}
    for row in rows:
        key=row['Q_id'];values=row.get('aliases',[])+row.get('demonyms',[])
        if not isinstance(key,str) or any(not isinstance(v,str) for v in values):raise ValueError('Invalid alias record')
        result.setdefault(key,set()).update(values)
    return result


def attach_aliases(manifest,dev_path,alias_path):
    dev=json.loads(Path(dev_path).read_text(encoding='utf-8-sig'))
    if not isinstance(dev,list):raise ValueError('official_dev.json must be the original record list')
    by_id={str(row['_id']):row for row in dev}
    if len(by_id)!=len(dev):raise ValueError('Duplicate official question IDs')
    aliases=load_aliases(alias_path)
    audit={'policy':'official_answer_id_aliases_and_demonyms','questions':[]}
    for group in ('old_questions','updated_questions','changed_questions_before'):
        for q in manifest.get(group,[]):
            if controlled(manifest) and group=='updated_questions' and q.get('update_type') in ('entity_attribute_update','bridge_replacement'):
                audit['questions'].append({'id':q['id'],'group':group,'policy':'preserve_verified_counterfactual_answers','scoring_answers':list(q['answers'])})
                continue
            question_id=str(q['id'])
            official=by_id.get(question_id)
            if official is None:
                prefix=str(manifest.get('dataset',''))+':'
                if prefix != ':' and question_id.startswith(prefix):
                    official=by_id.get(question_id[len(prefix):])
            if official is None:raise ValueError('Question ID missing from official dev: '+str(q['id']))
            if official['question'].strip()!=q['question'].strip():raise ValueError('Question differs from official dev: '+str(q['id']))
            answer=official['answer'];answer_id=official.get('answer_id')
            if not isinstance(answer,str):raise ValueError('Invalid official answer')
            if answer_id and answer_id not in aliases:raise ValueError('Missing official answer alias ID: '+str(answer_id))
            base=list(q['answers'])
            # Rebuild from the authoritative answer, not potentially custom aliases.
            q['answers']=list(dict.fromkeys([answer]+sorted(aliases.get(answer_id,[]))))
            q['answer_id']=answer_id
            audit['questions'].append({'id':q['id'],'group':group,'answer_id':answer_id,'previous_answers':base,'scoring_answers':q['answers'],'has_answer_id':bool(answer_id)})
    for name,path in [('official_dev',dev_path),('official_aliases',alias_path)]:
        audit[name]={'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    return audit
