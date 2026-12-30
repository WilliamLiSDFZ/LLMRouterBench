"""Offline tests for the No-KB loop and its macOS worker."""

import csv
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agent_experiments import run_experiment as run
from agent_experiments.executor import execute


class AgentTests(unittest.TestCase):
    def test_independent_drafts_selection_repair_and_order(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            folder = root / "42"
            folder.mkdir()
            x = np.arange(8).reshape(-1, 1)
            np.savez(root / "queries.npz", x=x, dataset=["a"] * 5 + ["b"] * 3,
                     index=np.arange(8), split=["dev"] * 8, models=["m0", "m1"])
            np.savez(folder / "split.npz", train=[0, 1, 5, 6], validation=[2, 3, 4, 7])
            np.save(folder / "train_scores.npy", np.eye(2)[[1, 0, 1, 0]])
            np.save(folder / "validation_scores.npy", np.eye(2)[[0, 1, 0, 1]])
            # No test scores or test indices are available.
            replies = [(json.dumps(dict(hypothesis=f"h{i}", code=f"c{i}")), 20) for i in range(5)]

            def fake_router(code, x_train, y, groups, x_eval, seed):
                np.testing.assert_array_equal(groups, [0, 0, 1, 1])
                if code == "c0":
                    return np.zeros(len(x_eval), dtype=int)
                if code == "c3":
                    return np.zeros(len(x_eval) + 1, dtype=int)
                return x_eval[:, 0] % 2

            out = root / "run"
            with patch.object(run, "DATA", root), patch.object(run.llm, "generate", side_effect=replies), \
                    patch.object(run, "execute", side_effect=fake_router):
                result = run.run_seed(None, "mock", 42, 5, out)
            self.assertEqual((result["valid"], result["best_id"], result["tokens"]), (4, 2, 100))
            self.assertEqual((out / "best_solution.py").read_text(), "c1")
            journal = json.loads((out / "journal.json").read_text())
            self.assertAlmostEqual(journal[0]["avg_acc"], 1 / 3)
            self.assertEqual([n["parent"] for n in journal], [None, None, None, 2, 4])
            self.assertEqual(journal[4]["action"], "repair")
            for i in range(1, 4):
                prompt = (out / f"nodes/{i:03d}/prompt.json").read_text()
                self.assertNotIn("history", prompt)
            with (out / "nodes/002/predictions.csv").open() as stream:
                self.assertEqual([r["model"] for r in csv.DictReader(stream)], ["m0", "m1", "m0", "m1"])

    @unittest.skipUnless(sys.platform == "darwin", "Requires macOS")
    def test_restricted_worker(self):
        x = np.ones((3, 4))
        args = x, np.ones((3, 2)), np.zeros(3), x, 42
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"LLM_API_KEY": "fake"}):
            hidden = Path(tmp) / "hidden.txt"
            hidden.write_text("private fixture")
            code = f"""
def predict(x_train, y_train, groups, x_eval, seed):
    import os, socket
    from sklearn.neighbors import NearestNeighbors
    assert 'LLM_API_KEY' not in os.environ
    try:
        open({str(hidden)!r}).read()
    except PermissionError:
        pass
    else:
        raise ValueError('Outside file was readable')
    try:
        socket.create_connection(('127.0.0.1', 1), timeout=1)
    except PermissionError:
        pass
    else:
        raise ValueError('Unexpected network access')
    return [0, 1, 0]
"""
            np.testing.assert_array_equal(execute(code, *args), [0, 1, 0])
            with self.assertRaisesRegex(ValueError, "timed out"):
                execute("while True: pass", *args, timeout=0.5)


if __name__ == "__main__":
    unittest.main()
