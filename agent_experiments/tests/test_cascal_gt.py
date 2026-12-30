"""Offline GT selection and optional integration with pinned CASCAL sources."""

from pathlib import Path
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from agent_experiments.phase1a import cascal_gt

REPO = Path(__file__).resolve().parents[1] / "data/phase1a/upstream/RoutingGenData"


class CascalGTTests(unittest.TestCase):
    def test_only_correct_questions_seed_clusters(self):
        scores = {0: [1, 0, 1], 1: [0, 1, 0], 2: [0, 0, 1]}
        self.assertEqual(cascal_gt._correct_questions([0, 1], scores, range(3)),
                         {0: [0], 1: [1], 2: []})

    @unittest.skipUnless((REPO / "code/CASCAL/train.py").is_file(), "Cache CASCAL sources first")
    def test_upstream_uses_training_groups_and_one_choice_per_query(self):
        groups = np.repeat([0, 1], 20)
        x = np.eye(2)[groups] + np.random.default_rng(8).normal(0, 0.01, (40, 2))
        y = np.eye(4)[groups + 2]
        with threadpool_limits(1):
            for order in ([1, 0, 1], [0]):
                actual = cascal_gt.predict(x, y, groups, np.eye(2)[order], 42, repo=REPO)
                np.testing.assert_array_equal(actual, np.array(order) + 2)
