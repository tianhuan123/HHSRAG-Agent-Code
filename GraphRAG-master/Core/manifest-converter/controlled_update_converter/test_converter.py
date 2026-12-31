import unittest,tempfile,json
from pathlib import Path
from argparse import Namespace
from convert import prepare,validate,export,key
class ConversionTest(unittest.TestCase):
 def test_pipeline(self):
  with tempfile.TemporaryDirectory() as t:
   t=Path(t);rows=[]
   for i in range(5):
    rows.append({'id':str(i),'question':f'Where does Leader{i} work?', 'answer':f'Place{i}', 'context':[[f'Leader{i}',[f'Leader{i} leads Team{i}.']],[f'Team{i}',[f'Team{i} works in Place{i}.']]],'supporting_facts':[[f'Leader{i}',0],[f'Team{i}',0]]})
   (t/'q.json').write_text(json.dumps(rows))
   prepare(Namespace(questions=t/'q.json',corpus=None,dataset='HotpotQA',out=t/'p.json'))
   d=json.loads((t/'p.json').read_text());cases=[]
   for i,typ in enumerate(('entity_attribute_update','bridge_replacement')):
    q=d['questions'][i];docs={x['title']:x for x in q['support_documents']}
    b=[{'subject':f'Leader{i}','relation':'leads','object':f'Team{i}','doc_id':docs[f'Leader{i}']['id'],'quote':f'Leader{i} leads Team{i}.'},{'subject':f'Team{i}','relation':'works in','object':f'Place{i}','doc_id':docs[f'Team{i}']['id'],'quote':f'Team{i} works in Place{i}.'}]
    a=[dict(x,source_doc_id=x['doc_id']) for x in b]
    if i==0:a[1].update(object='NewPlaceA',quote='Team0 works in NewPlaceA.');idx=1
    else:a[0].update(object='NewTeamB',quote='Leader1 leads NewTeamB.');a[1].update(subject='NewTeamB',object='NewPlaceB',quote='NewTeamB works in NewPlaceB.');idx=0
    c={'eligible':True,'question':q['question'],'answers_after':[a[-1]['object']],'chain_before':b,'chain_after':a,'change':{'edge_index':idx,'old_object':b[idx]['object'],'new_object':a[idx]['object']}}
    validate(q,c,typ);cases.append({'case_id':str(i),'source_id':q['id'],'update_type':typ,'candidate':c,'review':{'approved':True},'human_approved':True})
    bad=json.loads(json.dumps(c));bad['chain_before'][0]['quote']='invented quote'
    with self.assertRaises(ValueError):validate(q,bad,typ)
   (t/'c.json').write_text(json.dumps({'input_hash':key(d),'cases':cases}))
   args=Namespace(prepared=t/'p.json',candidates=t/'c.json',out=t/'out',per_type=1,old_count=1,initial_docs=0,seed=42,allow_auto_verified=False)
   export(args);m=json.loads((t/'out/manifest.json').read_text())
   self.assertEqual(set(m['protocol']['type_counts'].values()),{1})
   self.assertEqual(len(m['changed_questions_before']),2)
   self.assertFalse(set(m['initial_doc_ids'])&set(m['update_doc_ids']))
   for q in m['changed_questions_before']:self.assertTrue(set(q['support_doc_ids'])<=set(m['initial_doc_ids']))
   args.per_type=2
   with self.assertRaises(ValueError):export(args)
if __name__=='__main__':unittest.main()
