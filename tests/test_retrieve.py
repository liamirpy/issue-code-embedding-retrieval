import unittest
import numpy as np
from synthetic_retrieval_v1.retrieve import rank_files

class RetrievalTests(unittest.TestCase):
    def test_max_and_tie(self):
        q = np.eye(1, 256)[0]
        v = np.stack([q, -q, q])
        rows = rank_files(q, v, ['b.py', 'b.py', 'a.py'])
        self.assertEqual([x['file_path'] for x in rows], ['a.py', 'b.py'])
        self.assertEqual([x['score'] for x in rows], [1., 1.])
    def test_zero_vector_rejected(self):
        with self.assertRaises(ValueError):
            rank_files(np.ones(256), np.zeros((1,256)), ['a.py'])
    def test_bad_dimension_rejected(self):
        with self.assertRaises(ValueError):
            rank_files(np.ones(256), np.ones((1,10)), ['a.py'])
