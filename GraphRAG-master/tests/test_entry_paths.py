import tempfile
import unittest
from pathlib import Path
from run_manifest_eval import find_project_root

class PathTests(unittest.TestCase):
    def test_root_and_nested_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'Core').mkdir();(root/'Option').mkdir()
            (root/'Core'/'GraphRAG.py').touch();(root/'Option'/'Config2.py').touch()
            sub=root/'dynamic-manifest-eval';sub.mkdir()
            self.assertEqual(find_project_root(sub),root.resolve())
            self.assertEqual(find_project_root(root),root.resolve())
    def test_missing_project_returns_none(self):
        with tempfile.TemporaryDirectory() as temp:self.assertIsNone(find_project_root(temp))
