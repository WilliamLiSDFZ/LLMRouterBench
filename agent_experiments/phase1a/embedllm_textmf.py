"""Use the author's TextMF and training function without their per-epoch test pass."""

from functools import partial

from tqdm import tqdm

from .upstream import load_definitions


def _skip_evaluation(net, loader, *args):
    # Upstream train() always formats two floats for its (disabled) progress log.
    # Neither value participates in fitting, checkpoint choice or our metrics.
    if loader is not None:
        raise ValueError("No evaluation data is allowed during TextMF training")
    return float("nan"), float("nan")


def predict(x_train, y_train, train_groups, x_eval, seed, *, dim=232, repo):
    import torch
    from torch import nn

    author = load_definitions(repo / "algorithm/mf.py", ["TextMF", "train"], dict(
        torch=torch, nn=nn, Adam=torch.optim.Adam, evaluate=_skip_evaluation,
        tqdm=partial(tqdm, disable=True), print=lambda *args: None))
    n, m = y_train.shape
    models = torch.arange(m).repeat(n)
    prompts = torch.arange(n).repeat_interleave(m)
    labels = torch.as_tensor(y_train, dtype=torch.long).flatten()
    batches = list(zip(models.split(2048), prompts.split(2048), labels.split(2048), strict=True))

    # The upstream script fixes initialization at 42 across data splits.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        net = author["TextMF"](question_embeddings=torch.as_tensor(x_train, dtype=torch.float32),
                               model_embedding_dim=dim, alpha=0.05, num_models=m,
                               num_prompts=n, text_dim=x_train.shape[1])
        author["train"](net, batches, test_loader=None, num_epochs=50, lr=1e-4,
                        device="cpu", model_num=m, weight_decay=1e-5)

        # Swap only the frozen lookup table. Broadcast questions against models.
        net.Q = nn.Embedding.from_pretrained(torch.as_tensor(x_eval, dtype=torch.float32))
        net.eval()
        with torch.no_grad():
            logits = net(torch.arange(m), torch.arange(len(x_eval))[:, None], test_mode=True)
            return (logits[..., 1] - logits[..., 0]).argmax(dim=1).numpy()
