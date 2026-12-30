"""Offline checks for the linear UniRoute LearnedMap solver."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from agent_experiments.phase1a import uniroute_converged as router


class UniRouteConvergenceTests(unittest.TestCase):
    def test_converges_and_recovers_known_experts(self):
        # Two clusters with distinct winning models, including 768-dimensional inputs.
        rng = np.random.default_rng(23)
        groups = np.repeat([0, 1], 60)
        for d in (3, 768):
            centers = np.eye(2, d)
            x = centers[groups] + rng.normal(0, 0.001, (120, d))
            with self.subTest(d=d), threadpool_limits(1):
                pred, info = router.predict(x, np.eye(2)[groups], groups, centers[[1, 0, 1]], 42, k=2)
                np.testing.assert_array_equal(pred, [1, 0, 1])
                self.assertEqual(info["status"], 0)
                self.assertLessEqual(info["gradient_inf"], 1e-5)
                json.dumps(info, allow_nan=False)

    def test_rejects_budget_exhaustion_false_success_and_nan(self):
        x = np.eye(2)
        with threadpool_limits(1):
            for success, norm in ((False, 0.), (True, 0.1), (True, np.nan)):
                fit = SimpleNamespace(success=success, status=0 if success else 1, nit=80,
                                      message="simulated stop", fun=0.5, jac=np.array([norm]))
                with self.subTest(success=success, norm=norm), patch.object(router, "minimize", return_value=fit):
                    with self.assertRaisesRegex(RuntimeError, "simulated stop"):
                        router.predict(x, x, [0, 1], x, 42, k=2)
