"""Synthetic checks for the train-only EmbedLLM adapter."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from agent_experiments.phase1a import embedllm_textmf as adapter

REPO = Path(__file__).resolve().parents[1] / "data/phase1a/upstream/EmbedLLM"


class EmbedLLMTests(unittest.TestCase):
    def test_pair_order_training_only_and_noise_free_routing(self):
        import torch
        from torch import nn

        x = np.eye(2, dtype=np.float32)
        calls = []

        class Spy(nn.Module):
            def __init__(self, question_embeddings, **options):
                super().__init__()
                self.Q = nn.Embedding.from_pretrained(question_embeddings)
                self.bias = nn.Parameter(torch.zeros(()))
                calls.append(options)

            def forward(self, model, prompt, test_mode=False):
                calls.append((self.training, test_mode, model.tolist(), prompt.tolist()))
                score = (self.Q(prompt) * torch.eye(2)[model]).sum(-1)
                # The second logit alone is constant. Route by the logit difference.
                return torch.stack((self.bias - score, torch.zeros_like(score)), dim=-1)

        def train(net, batches, **options):
            self.assertIsNone(options["test_loader"])
            self.assertEqual(options["lr"], 1e-4)
            self.assertEqual(options["weight_decay"], 1e-5)
            for _ in range(options["num_epochs"]):
                for models, prompts, _ in batches:
                    net(models, prompts)

        with patch.object(adapter, "load_definitions", return_value={"TextMF": Spy, "train": train}):
            pred = adapter.predict(x, x, [0, 1], x[[1, 0, 1]], 999, repo=REPO)
        self.assertEqual(calls[0], dict(model_embedding_dim=232, alpha=.05, num_models=2,
                                       num_prompts=2, text_dim=2))
        self.assertEqual(calls[1:-1], [(True, False, [0, 1, 0, 1], [0, 0, 1, 1])] * 50)
        self.assertEqual(calls[-1][:2], (False, True))
        np.testing.assert_array_equal(pred, [1, 0, 1])

    @unittest.skipUnless((REPO / "algorithm/mf.py").exists(), "Requires the cached EmbedLLM source")
    def test_author_model_predicts_each_query_independently(self):
        x = np.eye(2, dtype=np.float32)
        a = adapter.predict(x, x, [0, 1], x, 42, repo=REPO)
        b = adapter.predict(x, x, [0, 1], x[[1, 0, 1]], 42, repo=REPO)
        np.testing.assert_array_equal(b, a[[1, 0, 1]])
        self.assertTrue(np.all((a >= 0) & (a < 2)))


if __name__ == "__main__":
    unittest.main()
