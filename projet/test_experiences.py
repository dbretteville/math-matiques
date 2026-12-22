import unittest
from experiences import PRE, GOAL, ancestors, goal_rank, play, sensitivity
from analyse import IDS, EDGES, pagerank

class TestExploration(unittest.TestCase):
    def test_prerequisites(self):
        for scores in [None, pagerank()[0], goal_rank()[0]]:
            for seed in range(10):
                reached = set()
                route = play(scores, seed)
                self.assertEqual(route[-1], GOAL)
                for node in route:
                    self.assertTrue(set(PRE.get(node, [])).issubset(reached))
                    self.assertNotIn(node, reached)
                    reached.add(node)
                self.assertTrue(ancestors(GOAL).issubset(reached))

    def test_goal_rank(self):
        scores, history = goal_rank()
        self.assertAlmostEqual(sum(scores), 1)
        self.assertLess(history[-1], 1e-12)
        for node, score in zip(IDS, scores):
            self.assertEqual(score > 1e-10, node in ancestors(GOAL))
        for seed in range(10):
            self.assertEqual(len(play(scores,seed)), len(ancestors(GOAL)))

    def test_sensitivity(self):
        rows = sensitivity()
        self.assertEqual(len(rows), len(EDGES))
        self.assertTrue(all(0 <= row[2] <= 2 + 1e-10 for row in rows))

if __name__ == "__main__":
    unittest.main()

