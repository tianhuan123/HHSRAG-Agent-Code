import unittest
from run_multidataset_manifest import merge_duplicate,ParagraphConflict
class Tests(unittest.TestCase):
 def test_metadata_ids(self):
  a={'id':1,'idx':3,'title':'Title','context':'Body text.','is_supporting':True}
  b=dict(a,id=200,extra='metadata')
  self.assertEqual(merge_duplicate(a,b,'hash','3'),a)
 def test_whitespace_only(self):
  a={'title':'Title','context':'Body text.'};b={'title':'Title','context':'Body  text.\n'}
  self.assertEqual(merge_duplicate(a,b,'h','3'),a)
 def test_body_conflict(self):
  with self.assertRaises(ParagraphConflict):merge_duplicate({'title':'T','context':'One.'},{'title':'T','context':'Two.'},'h','3')
 def test_support_conflict(self):
  with self.assertRaises(ParagraphConflict):merge_duplicate({'title':'T','context':'One.','is_supporting':True},{'title':'T','context':'One.','is_supporting':False},'h','3')
 def test_fill_missing_flag(self):
  a={'title':'T','context':'One.'};b=dict(a,is_supporting=True)
  self.assertTrue(merge_duplicate(a,b,'h','3')['is_supporting'])
if __name__=='__main__':unittest.main()
