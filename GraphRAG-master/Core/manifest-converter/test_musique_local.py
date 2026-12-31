import unittest,hashlib
from run_multidataset_manifest import adapt,ParagraphConflict
class Tests(unittest.TestCase):
 def records(self):
  q={'id':0,'question':'Q?','answer':'A','question_decomposition':[{'paragraph_support_idx':0},{'paragraph_support_idx':1}]}
  md5=hashlib.md5(b'Q?').hexdigest()
  ps=[{'idx':i,'title':str(i),'context':'Text '+str(i),'is_supporting':i<2,'corresponding_question_md5':md5} for i in range(3)]
  ps.append(dict(ps[-1],title='Another',context='Different text'))
  return q,ps
 def test_unused_distractors_preserved_global(self):
  q,ps=self.records();rows,audit=adapt([q],ps,'MuSiQue')
  self.assertEqual(len(ps),4);self.assertEqual({p['idx'] for p in rows[0]['paragraphs']},{0,1})
  self.assertEqual(audit['ambiguous_non_support_indices'][0]['idx'],'2')
 def test_referenced_conflict_rejected(self):
  q,ps=self.records();q['question_decomposition'].append({'paragraph_support_idx':2})
  with self.assertRaises(ParagraphConflict):adapt([q],ps,'MuSiQue')
 def test_unknown_flag_rejected(self):
  q,ps=self.records();ps[-1].pop('is_supporting')
  with self.assertRaises(ParagraphConflict):adapt([q],ps,'MuSiQue')
if __name__=='__main__':unittest.main()
