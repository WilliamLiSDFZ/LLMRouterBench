"""Replay Phase 1A validation choices on synthetic held-out rows."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agent_experiments import run_phase1a, run_test as final


class Phase1AReplayTests(unittest.TestCase):
    def test_paired_minilm(self):
        self.replay("minilm")

    def test_standalone_paper(self):
        self.replay("paper")

    def test_paper_with_minilm_reference(self):
        self.replay("paper", reference=True)

    def test_inconsistent_validation_winner_is_rejected(self):
        summary = dict(seed=42, papers={}, scores={})
        for k, acc in zip((8, 16, 32, 64), (0.6, 0.7, 0.7, 0.5)):
            summary["scores"][f"uniroute_k_{k}"] = acc
        summary["papers"]["uniroute"] = dict(method="uniroute_k_32", encoder="mpnet", avg_acc=0.7)
        with self.assertRaisesRegex(ValueError, "Invalid uniroute validation winner"):
            final.freeze_phase1a(summary, {"uniroute": "mpnet"}, {}, None)

    def test_frozen_cache_never_reencodes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(final.embeddings, "DATA", Path(tmp)), \
                patch.object(final.embeddings, "read_texts", return_value=["question"]), \
                patch.object(final.embeddings, "make_encoder", return_value=lambda batch: np.eye(1, 768)) as init, \
                redirect_stdout(io.StringIO()):
            load = final.embeddings.cached_vectors
            x, info = load({}, "mpnet", "cpu", 1)
            cache = info["cache"]
            np.testing.assert_array_equal(load({}, "mpnet", "cpu", 1, expected_cache=cache)[0], x)
            with self.assertRaisesRegex(ValueError, "validation cache"):
                load({}, "mpnet", "cpu", 1, expected_cache="different")
            (Path(tmp) / "phase1a" / cache / "000000.npy").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Missing validation"):
                load({}, "mpnet", "cpu", 1, expected_cache=cache)
            init.assert_called_once()

    def replay(self, profile, reference=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        folder = root / "42"
        folder.mkdir()
        ids = np.arange(100)
        x = np.column_stack((ids, ids % 7)).astype(float)
        np.savez(root / "queries.npz", x=x, dataset=np.where(ids < 40, "a", "b"),
                 index=ids, split=["all"] * len(x), models=["m0", "m1", "m2"])
        dev, test = ids[ids % 10 < 7], ids[ids % 10 >= 7]
        parts = dict(train=dev[::2], validation=dev[1::2], test=test)
        np.savez(folder / "split.npz", **parts)
        for part, rows in parts.items():
            np.save(folder / f"{part}_scores.npy", np.eye(3)[rows % 3])

        route = dict(cascal="qwen", embedllm="mpnet", uniroute="mpnet")
        vectors = dict(qwen=x + [0, 50], mpnet=x + [0, 100])
        repos = dict(cascal=root / "RoutingGenData", embedllm=root / "EmbedLLM")
        scores = {"cascal_threshold_0.1": 0.8, "embedllm_dim_232": 0.6, "embedllm_dim_512": 0.9,
                  "uniroute_k_16": 0.7}
        agent = None
        if profile == "minilm":
            route, vectors = dict.fromkeys(route, "minilm"), {"minilm": x}
            scores["no_kb"] = 0.95
        if profile == "minilm" or reference:
            agent = str(root / "agent")
            run = Path(agent) / "42/no_kb"
            node = run / "nodes/003"
            node.mkdir(parents=True)
            (run / "summary.json").write_text(json.dumps(dict(seed=42, attempts=10, best_id=3, avg_acc=0.95)))
            (run / "best_solution.py").write_text("agent")
            (node / "solution.py").write_text("agent")

        calls = []
        grid, papers = {}, {}

        def predictor(name, expected):
            def predict(train, labels, groups, query, seed, **kwargs):
                calls.append(name)
                self.assertEqual(kwargs, expected)
                features = vectors[route[name]]
                np.testing.assert_array_equal(train, features[dev])
                np.testing.assert_array_equal(labels, np.eye(3)[dev % 3])
                np.testing.assert_array_equal(groups, (dev >= 40).astype(int))
                np.testing.assert_array_equal(query, features[np.random.default_rng(seed).permutation(test)])
                # The validation winner fails on test and must still be the Oracle.
                pred = (query[:, 0].astype(int) + int(name == "embedllm")) % 3
                if name == "uniroute":
                    return pred, dict(status=0, iterations=1, gradient_inf=0.0)
                return pred
            return predict

        for name, param, values in [("cascal", "threshold", (0.1,)), ("embedllm", "dim", (232, 512)),
                                    ("uniroute", "k", (16,))]:
            method = f"{name}_{param}_{values[-1]}"
            papers[name] = dict(method=method, encoder=route[name], avg_acc=scores[method])
            options = {param: values[-1]}
            if name in repos:
                options["repo"] = repos[name]
            grid[name] = predictor(name, options), param, values
        record = dict(seed=42, papers=papers, best=papers["embedllm"], scores=scores)
        summary = dict(profile=profile, inputs=route, agent_run=None if reference else agent, results=[record],
                       encoders={k: {} for k in vectors}, commits={}, qwen_batch_size=1)
        (root / "summary.json").write_text(json.dumps(summary))
        args = ["run_test", "--paper-run", str(root)]
        if reference:
            args.extend(["--agent-run", agent])
        with patch.object(final, "DATA", root), patch.object(final, "RUNS", root / "runs"), \
                patch.object(final, "phase1a_inputs", return_value=(vectors, repos)), \
                patch.dict(run_phase1a.GRID, grid, clear=True), redirect_stdout(io.StringIO()), \
                patch.object(final.sys, "argv", args), \
                patch.object(final.sys, "platform", "darwin"), \
                patch.object(final, "execute", return_value=np.zeros(len(test), dtype=int)) as execute:
            final.main()
        self.assertCountEqual(calls, route.keys())
        self.assertEqual(execute.call_count, int(agent is not None))
        if agent:
            np.testing.assert_array_equal(execute.call_args.args[1], x[dev])
        out, = (root / "runs").iterdir()
        result, = json.loads((out / "summary.json").read_text())["results"]
        self.assertEqual("no_kb" in result["scores"], agent is not None)
        self.assertEqual("delta" in result, agent is not None)
        self.assertEqual({key for key in result["scores"] if key.startswith("kmeans64")},
                         {f"kmeans64_{key}" for key in route.values()})
        self.assertEqual(result["scores"]["uniroute"], 1)
        self.assertEqual(result["scores"]["paper_oracle"], 0)
        rows = out / "42/test"
        self.assertEqual((rows / "paper_oracle.csv").read_bytes(), (rows / "embedllm.csv").read_bytes())
