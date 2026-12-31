import copy
import json
import tempfile
import unittest
from pathlib import Path
from build_dynamic_manifest import convert, load_records


def hotpot():
    return [{'_id':str(i),'question':f'Where did person {i} study?', 'answer':f'College {i}',
             'context':[[f'Person {i}',[f'Person {i} studied at College {i}.']],
                        [f'College {i}',[f'College {i} is in Town {i}.']]],
             'supporting_facts':[[f'Person {i}',0],[f'College {i}',0]]} for i in range(6)]


class Tests(unittest.TestCase):
    def check(self,m):
        initial=set(m['initial_doc_ids']);updates=set(m['update_doc_ids'])
        self.assertFalse(initial & updates)
        for q in m['old_questions']:
            self.assertTrue(set(q['support_doc_ids'])<=initial)
        for q in m['updated_questions']:
            self.assertTrue(set(q['support_doc_ids']) & updates)
            self.assertTrue(set(q['support_doc_ids'])<=initial|updates)
    def test_hotpot_and_reproducibility(self):
        args=(hotpot(),None,'HotpotQA',2,2,42)
        m,c,r=convert(*args)
        self.check(m)
        self.assertEqual(m,convert(*args)[0])
        self.assertEqual(len(m['old_questions']),2)
        self.assertEqual(len(m['updated_questions']),2)
    def test_musique(self):
        rows=[]
        for q in hotpot():
            rows.append({'id':q['_id'],'question':q['question'],'answer':q['answer'],
                         'answer_aliases':['Alias '+q['_id']], 'answerable':True,
                         'paragraphs':[{'idx':i,'title':t,'paragraph_text':' '.join(s),'is_supporting':True}
                                       for i,(t,s) in enumerate(q['context'])],
                         'question_decomposition':[{'paragraph_support_idx':0},{'paragraph_support_idx':1}]})
        m,_,_=convert(rows,None,'MuSiQue',2,2)
        self.check(m)
        self.assertEqual(len(m['updated_questions'][0]['answers']),2)
    def test_2wiki_and_columnar(self):
        rows=hotpot()
        for q in rows:
            q['context']={'title':[x[0] for x in q['context']], 'sentences':[x[1] for x in q['context']]}
            q['supporting_facts']={'title':[x[0] for x in q['supporting_facts']], 'sent_id':[0,0]}
        m,_,_=convert(rows,None,'2WikiMultiHopQA',2,2,holdout='all')
        self.check(m)
        for q in m['updated_questions']:
            self.assertEqual(q['support_doc_ids'],q['withheld_support_doc_ids'])
    def test_standard_corpus_ids(self):
        corpus=[];rows=[]
        for i in range(6):
            corpus.extend([{'id':f'{i}-a','title':f'{i}a','content':f'unique text a {i}'},
                           {'id':f'{i}-b','title':f'{i}b','context':f'unique text b {i}'}])
            rows.append({'id':str(i),'question':f'Q{i}','answers':[f'A{i}'],
                         'support_doc_ids':[f'{i}-a',f'{i}-b']})
        m,_,_=convert(rows,corpus,'HotpotQA',2,2)
        self.check(m)
    def test_duplicate_body_withheld(self):
        rows=hotpot()
        corpus=[{'title':t,'text':' '.join(s)} for q in rows for t,s in q['context']]
        corpus.extend({'title':t+' copy','text':' '.join(s)} for q in rows for t,s in q['context'])
        m,c,_=convert(rows,corpus,'HotpotQA',2,2)
        lookup={d['id']:d for d in c['documents']}
        initial_bodies={lookup[d]['text'] for d in m['initial_doc_ids']}
        update_bodies={lookup[d]['text'] for d in m['update_doc_ids']}
        self.assertFalse(initial_bodies & update_bodies)
    def test_missing_annotations_rejected(self):
        rows=hotpot();bad=copy.deepcopy(rows[0]);bad['_id']='bad';bad['question']='bad question';bad.pop('supporting_facts')
        m,_,r=convert(rows+[bad],None,'HotpotQA',2,2)
        self.assertEqual(r['rejected_count'],1)
        self.assertFalse(any(q['source_id']=='bad' for q in m['old_questions']+m['updated_questions']))
    def test_authoritative_corpus_missing_support(self):
        rows=hotpot();corpus=[{'title':t,'text':' '.join(s)} for q in rows[1:] for t,s in q['context']]
        _,_,r=convert(rows,corpus,'HotpotQA',1,2)
        self.assertEqual(r['rejected_count'],1)
    def test_jsonl_and_strict_counts(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'data.jsonl';path.write_text('\n'.join(json.dumps(q) for q in hotpot()))
            self.assertEqual(len(load_records(path)),6)
        with self.assertRaises(ValueError):
            convert(hotpot(),None,'HotpotQA',2,99,strict_counts=True)


if __name__=='__main__':
    unittest.main()
