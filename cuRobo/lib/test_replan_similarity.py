"""无需 GPU：PYTHONPATH=cuRobo/lib python -m unittest test_replan_similarity"""

import unittest

import numpy as np

from planner_exec import evaluate_replan_similarity


class ReplanSimilarityTest(unittest.TestCase):
    def test_forward_path_near_old_is_accepted(self):
        goal = np.array([1.0, 0.0, 0.0])
        old = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
        new = np.array([[0.0, 0.02, 0.0], [0.5, 0.03, 0.0], [1.0, 0.0, 0.0]])
        ok, reason = evaluate_replan_similarity(old, new, goal)
        self.assertTrue(ok, reason)

    def test_reverse_path_is_rejected(self):
        goal = np.array([1.0, 0.0, 0.0])
        old = np.array([[0.4, 0.0, 0.0], [0.7, 0.0, 0.0], [1.0, 0.0, 0.0]])
        new = np.array([[0.4, 0.0, 0.0], [0.1, 0.0, 0.0], [1.0, 0.0, 0.0]])
        ok, reason = evaluate_replan_similarity(old, new, goal, reverse_slack=0.06)
        self.assertFalse(ok)
        self.assertIn("reverse", reason)

    def test_small_goal_retreat_within_slack_is_accepted(self):
        goal = np.array([1.0, 0.0, 0.0])
        old = np.array([[0.4, 0.0, 0.0], [0.7, 0.0, 0.0], [1.0, 0.0, 0.0]])
        new = np.array([[0.4, 0.0, 0.0], [0.36, 0.02, 0.0], [1.0, 0.0, 0.0]])
        ok, reason = evaluate_replan_similarity(
            old, new, goal, path_tol=0.12, reverse_slack=0.06
        )
        self.assertTrue(ok, reason)

    def test_large_detour_is_rejected(self):
        goal = np.array([1.0, 0.0, 0.0])
        old = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
        new = np.array([[0.0, 0.0, 0.0], [0.4, 0.4, 0.0], [1.0, 0.0, 0.0]])
        ok, reason = evaluate_replan_similarity(
            old, new, goal, path_tol=0.12, reverse_slack=0.5
        )
        self.assertFalse(ok)
        self.assertIn("deviate", reason)


if __name__ == "__main__":
    unittest.main()
