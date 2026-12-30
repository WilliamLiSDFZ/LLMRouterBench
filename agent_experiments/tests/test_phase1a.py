"""Offline integration checks for the separate validation-only paper runs."""

import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

from agent_experiments import run_phase1a as run
from agent_experiments.phase1a import embeddings, upstream


class Phase1ATests(unittest.TestCase):
    def test_modified_upstream_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "algorithm/mf.py"
            path.parent.mkdir()
            path.write_text("raise AssertionError('must not execute')")
            with self.assertRaisesRegex(ValueError, "Unverified"):
                upstream.load_definitions(path, ["TextMF"], {})

    def test_cache_resumes_by_text_and_handles_duplicate_questions(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(embeddings, "DATA", Path(tmp)), \
                patch.object(embeddings, "read_texts", return_value=["b", "a", "b"]), \
                patch.object(embeddings, "make_encoder", return_value=lambda batch: np.eye(2, 768)) as init, \
                redirect_stdout(io.StringIO()):
            v, config = embeddings.cached_vectors({}, "mpnet", "cpu", 1)
            again, _ = embeddings.cached_vectors({}, "mpnet", "cpu", 1)
            np.testing.assert_array_equal(v, again)
            np.testing.assert_array_equal(v[:, :2], [[0, 1], [1, 0], [0, 1]])
            self.assertTrue(config["cache"].startswith("mpnet-"))
            init.assert_called_once()

    def test_wrong_gecko_order_is_rejected(self):
        keys = dict(dataset=["a", "b"], split=["dev", "dev"], index=[1, 2])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gecko.npz"
            np.savez(path, **keys, x=np.ones((2, 768)))
            x, _ = embeddings.gecko_vectors(path, keys)
            self.assertEqual(x.shape, (2, 768))
            keys["index"] = [2, 1]
            with self.assertRaisesRegex(ValueError, "IDs"):
                embeddings.gecko_vectors(path, keys)

    def test_only_train_labels_and_validation_rows_are_used(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), threadpool_limits(1):
            root = Path(tmp)
            folder = root / "42"
            folder.mkdir()
            train, val = np.arange(100), np.arange(100, 120)
            np.savez(folder / "split.npz", train=train, validation=val)
            y = np.eye(3)[train % 3]
            np.save(folder / "train_scores.npy", y)
            np.save(folder / "validation_scores.npy", np.eye(3)[val % 3])
            x = np.arange(120, dtype=float)[:, None]
            keys = dict(dataset=np.array(["a", "b"] * 60), split=np.array(["dev"] * 120), index=np.arange(120))

            def router(fit, scores, groups, query, seed, *, k):
                np.testing.assert_array_equal(fit[:, 0], train)
                np.testing.assert_array_equal(scores, y)
                np.testing.assert_array_equal(groups, train % 2)
                self.assertFalse(np.array_equal(query[:, 0], val))
                return (query[:, 0].astype(int) + (k == 8)) % 3, {"status": 0, "iterations": 1, "gradient_inf": 0.0}

            with patch.object(run, "DATA", root), patch.object(run, "GRID", {"uniroute": (router, "k", (8, 16))}):
                result = run.run_split(42, root / "run", keys, list("ABC"), {"uniroute": "mpnet"},
                                       {"mpnet": x}, {}, None)
            self.assertEqual(result["best"]["method"], "uniroute_k_16")
            self.assertEqual(result["best"]["avg_acc"], 1)
            json.dumps(result, allow_nan=False)
            with (root / "run/42/validation/uniroute_k_16.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["model"] for r in rows], ["ABC"[i % 3] for i in val])
