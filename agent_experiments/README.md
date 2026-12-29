# Phase 1 · LLMRouterBench Performance

Run from the LLMRouterBench root with the project virtual environment and a
locally cached MiniLM encoder. The candidate models' answers
already live under `results/bench`. The fixed baselines run offline without API calls.

```bash
PY=.venv/bin/python
"$PY" -m agent_experiments.prepare_data
"$PY" -m agent_experiments.run_baselines --seed 42
"$PY" -m agent_experiments.run_baselines --all-seeds
```

On a fresh installation, install `agent_experiments/requirements.txt` in a
Python 3.11+ virtual environment. Download the pinned encoder once before
using offline mode.

```bash
python -m pip install -r agent_experiments/requirements.txt
python -c 'from sentence_transformers import SentenceTransformer; from agent_experiments.build_embeddings import ENCODER, REVISION; SentenceTransformer(ENCODER, revision=REVISION, device="cpu")'
```

## No-KB agent on macOS

Use the same prepared data as the baselines. Start CLIProxy and set
`LLM_BASE_URL` (including `/v1`), `LLM_API_KEY` and `LLM_MODEL` in the
repository root `.env`. Existing environment variables take precedence.
The agent uses OpenAI-compatible Chat Completions with JSON schema output.
It has no runtime dependency on MLEvolve.

```bash
# Three independent drafts and two additional attempts
.venv/bin/python -m agent_experiments.run_experiment --seed 42 --budget 5

# Separate runs for all five splits, up to 50 candidate submissions
.venv/bin/python -m agent_experiments.run_experiment --all-seeds --budget 10
```

Each attempt generates a complete router. After the independent drafts,
the agent improves the best validation candidate or spends one attempt
repairing failed code. Ties keep the earlier candidate. Invalid submissions
count toward the budget. Proxy failures stop the run after SDK retries.

The host scores choices, never passing validation labels to generated code.
A fresh macOS sandbox denies network access and limits reads to the runtime,
libraries and current job. It uses single-thread settings, a 60-second timeout
and sampled 2 GiB RSS limit. This runner only searches on validation.
Do not run generated Python directly in your shell.

Results go to `agent_experiments/runs/agent/<run>/<seed>/no_kb/`. Inspect
`summary.json`, `journal.json`, `best_solution.py` and `nodes/<id>/`. Each node
stores the prompt, code, validation predictions and metrics when available.
If every attempt fails, the summary records the train-best single score
separately and leaves the agent score empty.

```bash
.venv/bin/python -m unittest agent_experiments.test_phase1 agent_experiments.test_agent -v
```

## Layout

* `prepare_data.py` reads the release and builds the five splits. It calls
  `build_embeddings.py` to compute or reuse the MiniLM cache. One preparation
  command covers both steps. Skip it when the prepared inputs are already in place.
* `baselines/` holds random choice, best single, kNN, K-Means, logistic regression
  and MLP in separate files. `paper_methods/avengers.py` implements the
  Avengers-style decision rule. The runner fits the shared clusters once.
* `run_baselines.py` runs all seven methods. `evaluator.py` scores their choices.
  [The agent proposal](AGENT_PLAN.md) describes the next experiment in Chinese.

## Evaluation protocol

* Read the 15 datasets and 20 model IDs in `config/baseline_config.yaml`.
  Use one clean release. A missing model, inconsistent prompt or duplicate
  ID for a model stops preparation. A null score is logged and mapped to zero
  following the repository loader. Each original (dataset, split, index)
  remains a separate scored row, including repeated prompts.
* For each of 42, 999, 2024, 2025, 3407, group by exact prompt within each
  dataset, order groups by minimum index and shuffle with the benchmark seed.
  Reserve the outer 30% for test, following the
  [leaderboard guide](https://llmrouterbench.github.io/?track=performance&guide=1).
  Shuffle the remaining groups with an independent validation seed and use
  80% for fitting and 20% for validation. Round down the training group count
  separately in each dataset at both stages.
* Use frozen, L2-normalized 384-dimensional all-MiniLM-L6-v2 embeddings of
  `prompt`. The cache key covers the model, revision and ordered unique inputs.
  Each router returns one model ID per evaluation question. The evaluator
  computes the accuracy for each dataset and their unweighted mean (AvgAcc).
* The seven fixed methods are seeded random choice, the train-only best
  single model by macro accuracy, cosine 32-NN, Euclidean K-Means, an
  Avengers-style cluster router, one-vs-rest logistic regression and a
  64-hidden-unit MLP trained for 30 epochs. The two cluster routers share 64
  centers, ten initializations and per-cluster winners. Avengers-style picks
  by inner product with the original center, following the performance
  implementation with `top_k=max_router=1`. Model ties follow sorted model IDs.
* Baseline code receives training labels and evaluation embeddings. Raw answer
  files and saved score arrays must remain outside any future agent workspace.
  This runner is for trusted local baselines and provides no process sandbox.

## Final test

Only after freezing all methods and parameters, optionally run

```bash
"$PY" -m agent_experiments.run_baselines --all-seeds --test
```

This refits each fixed policy on the full outer 70% before scoring the held-out
30%. Keep validation and test numbers separate. The five random splits overlap.
Their sample SD describes split variability. For external comparison see
[Table 6](https://aclanthology.org/2026.findings-acl.1881.pdf#page=7) for
MiniLM and [Table 13](https://aclanthology.org/2026.findings-acl.1881.pdf#page=19)
for the main results. The local Avengers-style baseline has its own feature,
row preservation and implementation choices.

## Files and checks

Prepared inputs live in `agent_experiments/data/`. These include
`manifest.json`, `queries.npz`, a reusable embedding cache, and per-seed split
indices and score matrices. The runner reads these inputs without modifying them.

Each invocation writes `agent_experiments/runs/baselines/<run>/<seed>/<validation|test>/`.
The original validation run is under `initial/`. New runs use a timestamp.
Each directory contains `metrics.csv` (fractions in [0,1]) and one decisions CSV
per method with the original row keys and selected model name.

```bash
"$PY" -m unittest agent_experiments.test_phase1 -v
```
