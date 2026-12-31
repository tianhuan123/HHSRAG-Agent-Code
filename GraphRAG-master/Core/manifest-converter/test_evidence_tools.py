import copy
import unittest
from evidence_tools import assign_ids, prepare, merge, question_id
from build_dynamic_manifest import convert

CORPUS=[{'id':1,'title':'Alice','context':'Alice studied at Rose College.'},
        {'id':2,'title':'Rose College','context':'Rose College is in Berlin.'},
        {'id':3,'title':'Bob','context':'Bob studied at Green College.'},
        {'id':4,'title':'Green College','context':'Green College is in Rome.'},
        {'id':5,'title':'Eve','context':'Eve studied at Blue College.'},
        {'id':6,'title':'Blue College','context':'Blue College is in Paris.'}]
QUESTIONS=[{'question':'In which city is the college Alice attended?','answer':'Berlin'},
           {'question':'In which city is the college Bob attended?','answer':'Rome'},
           {'question':'In which city is the college Eve attended?','answer':'Paris'}]


def approve(rows,catalog):
    docs=catalog['documents']
    by_title={d['title']:d for d in docs}
    for row,(person,college) in zip(rows,[('Alice','Rose College'),('Bob','Green College'),('Eve','Blue College')]):
        selected=[by_title[person],by_title[college]]
        row.update(status='approved',reviewer='test fixture',supports_answer=True,multi_hop_verified=True,
                   evidence_reason='person -> attended college -> college city',
                   support_doc_ids=[d['id'] for d in selected],
                   evidence_steps=[{'doc_id':d['id'],'quote':d['text'],'role':'college link' if i==0 else 'city link'} for i,d in enumerate(selected)])


class Tests(unittest.TestCase):
    def test_stable_ids(self):
        ids=assign_ids(QUESTIONS)
        reversed_ids=assign_ids(list(reversed(QUESTIONS)))
        self.assertEqual([q['id'] for q in ids],list(reversed([q['id'] for q in reversed_ids])))
        self.assertEqual(question_id('a  b'),question_id('a b'))
        self.assertEqual(assign_ids(ids),ids)
    def test_pending_never_gold(self):
        q,r,c=prepare(QUESTIONS,CORPUS,'2WikiMultiHopQA')
        self.assertTrue(r[0]['candidates'])
        self.assertEqual(r[0]['support_doc_ids'],[])
        merged,audit=merge(q,r,CORPUS)
        self.assertEqual(merged,[])
        self.assertEqual(audit['excluded'],3)
    def test_original_recovery(self):
        q=copy.deepcopy(QUESTIONS)
        for row,refs in zip(q,[[1,2],[3,4],[5,6]]): row['support_doc_ids']=refs
        normalized,review,_=prepare(q,CORPUS,'2WikiMultiHopQA')
        self.assertTrue(all(r['status']=='original_annotation' for r in review))
        self.assertEqual(len(merge(normalized,review,CORPUS)[0]),3)
    def test_external_original_mapping(self):
        external=[{'question':q['question'],'support_doc_ids':refs} for q,refs in zip(QUESTIONS,[[1,2],[3,4],[5,6]])]
        _,review,c=prepare(QUESTIONS,CORPUS,'2WikiMultiHopQA',original_evidence=external)
        self.assertEqual(c['original_recovered'],3)
    def test_approved_to_manifest(self):
        q,r,c=prepare(QUESTIONS,CORPUS,'2WikiMultiHopQA')
        approve(r,c)
        merged,_=merge(q,r,CORPUS,True)
        manifest,_,_=convert(merged,CORPUS,'2WikiMultiHopQA',1,1)
        self.assertEqual(len(manifest['updated_questions']),1)
    def test_stale_corpus_rejected(self):
        q,r,c=prepare(QUESTIONS,CORPUS,'2WikiMultiHopQA');approve(r,c)
        changed=copy.deepcopy(CORPUS);changed[0]['context']+=' New fact.'
        with self.assertRaises(ValueError): merge(q,r,changed)
    def test_no_quotes_no_approval(self):
        q,r,c=prepare(QUESTIONS,CORPUS,'2WikiMultiHopQA');approve(r,c)
        r[0]['evidence_steps']=[]
        with self.assertRaises(ValueError): merge(q,r,CORPUS)
    def test_not_answer_only(self):
        q,r,c=prepare(QUESTIONS,CORPUS,'2WikiMultiHopQA');approve(r,c)
        r[0]['multi_hop_verified']=False
        with self.assertRaises(ValueError): merge(q,r,CORPUS)
    def test_duplicate_question_merged(self):
        audit=[]
        self.assertEqual(len(assign_ids(QUESTIONS+[QUESTIONS[0]],audit)),3)
        self.assertEqual(len(audit),1)
    def test_conflicting_answers_still_rejected(self):
        other=dict(QUESTIONS[0],answer='wrong')
        with self.assertRaises(ValueError): assign_ids(QUESTIONS+[other])
    def test_conflicts_excluded_without_stopping(self):
        other=dict(QUESTIONS[0],answer='wrong')
        q,r,c=prepare(QUESTIONS+[other],CORPUS,'2WikiMultiHopQA')
        self.assertEqual(len(q),2)
        self.assertEqual(c['deduplication']['excluded_conflict_questions'],1)
        self.assertEqual(c['deduplication']['excluded_conflict_records'],2)
        self.assertFalse(any(x['question']==QUESTIONS[0]['question'] for x in q))
    def test_same_support_different_decompositions(self):
        one=dict(QUESTIONS[0],support_doc_ids=[1,2],question_decomposition=[{'question':'first wording','paragraph_support_idx':0}])
        two=dict(QUESTIONS[0],support_doc_ids=[2,1],question_decomposition=[{'question':'other wording','paragraph_support_idx':1}])
        q,r,c=prepare([one,two]+QUESTIONS[1:],CORPUS,'2WikiMultiHopQA')
        self.assertEqual(len(q),3)
        self.assertEqual(c['deduplication']['removed_duplicates'],1)
    def test_conflicting_support_excluded(self):
        one=dict(QUESTIONS[0],support_doc_ids=[1,2])
        two=dict(QUESTIONS[0],support_doc_ids=[3,4])
        q,r,c=prepare([one,two]+QUESTIONS[1:],CORPUS,'2WikiMultiHopQA')
        self.assertEqual(len(q),2)
        self.assertEqual(c['deduplication']['excluded_conflict_questions'],1)

    def test_split_musique_md5_shuffled(self):
        import hashlib
        corpus=[];questions=[]
        for i,q in enumerate(QUESTIONS):
            md5=hashlib.md5(q['question'].encode()).hexdigest()
            for idx,d in enumerate(CORPUS[2*i:2*i+2]):
                corpus.append(dict(d,idx=idx,is_supporting=True,corresponding_question_md5=md5))
            questions.append(dict(q,id=i,answerable=True,question_decomposition=[{'paragraph_support_idx':0},{'paragraph_support_idx':1}]))
        q,r,c=prepare(questions+questions[:1],list(reversed(corpus)),'MuSiQue')
        self.assertEqual(len(q),3)
        self.assertEqual(c['original_recovered'],3)
        self.assertEqual(c['deduplication']['removed_duplicates'],1)
        self.assertEqual(c['musique_association']['linked'],4)


if __name__=='__main__': unittest.main()
