import unittest
from math import fsum
from analyse import N, IDS, EDGES, pagerank, direct, personalization, transition, reference_networkx, reference_numpy

class TestPageRank(unittest.TestCase):
    def test_graph(self):
        self.assertEqual(N, len(set(IDS)))
        self.assertEqual(len(EDGES), len(set(EDGES)))
        for theme in (None, 0, 1, 2, 3):
            v = personalization(theme)
            self.assertAlmostEqual(sum(v), 1)
            for row in transition(v):
                self.assertAlmostEqual(sum(row), 1)
    def test_reference(self):
        for theme in (None, 0, 1, 2, 3):
            for alpha in (0, .5, .85, .95, .99):
                p,h = pagerank(alpha,theme)
                self.assertAlmostEqual(sum(p), 1)
                self.assertGreaterEqual(min(p), 0)
                self.assertLess(h[-1], 1e-12)
                self.assertLess(fsum(abs(a-b) for a,b in zip(p,direct(alpha,theme))), 1e-9)
    def test_zero(self):
        for theme in (None, 0, 1, 2, 3):
            self.assertEqual(pagerank(0,theme)[0], personalization(theme))
    def test_numpy(self):
        try:
            ref = reference_numpy()
        except ImportError:
            self.skipTest("NumPy non installé")
        self.assertLess(fsum(abs(a-b) for a,b in zip(pagerank()[0],ref)),1e-9)
    def test_networkx(self):
        try:
            ref = reference_networkx()
        except ImportError:
            self.skipTest("NetworkX et SciPy non installés")
        self.assertLess(fsum(abs(a-b) for a,b in zip(pagerank()[0],ref)),1e-9)

if __name__=="__main__":
    unittest.main()


