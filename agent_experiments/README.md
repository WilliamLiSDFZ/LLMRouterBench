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

## Phase 1A · validation with upstream methods

Run from the repository root after preparation. Both profiles use the existing
inner splits. This step uses validation only. No agent generation or paid
embedding API is involved.

```bash
# Paper-oriented inputs. First use downloads the public weights if missing.
.venv/bin/python -m agent_experiments.run_phase1a --profile paper --all-seeds

# Matched MiniLM comparison. Replace RUN with a ten-attempt No-KB directory.
.venv/bin/python -m agent_experiments.run_phase1a --profile minilm --all-seeds \
    --agent-run agent_experiments/runs/agent/RUN
```

Use `--seed 42` in place of `--all-seeds` for one split. With no seed switch,
only seed 42 runs. Add `--methods embedllm uniroute` to run without loading
Qwen. The shared MiniLM profile accepts validation predictions from the earlier
No-KB run and rechecks row IDs and scores. The paper profile uses different
features, so compare each method with KMeans64 and MLP64 on its own inputs.
Cross-encoder differences include the representation and potentially the text.

| Method | Paper profile | Validation candidates in priority order |
|---|---|---|
| [CASCAL-GT Top-1](https://github.com/tianyiniu/RoutingGenData/tree/646eea5a466c300c9fe524f52758007a12eb10a3/code/CASCAL) | [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B), 4,096 dimensions, original question plus two newlines | merge distance 0.15, 0.10, 0.20 |
| [EmbedLLM TextMF](https://github.com/richardzhuang0412/EmbedLLM/blob/9b276305af1342188c2fc066e41d5dc8bdfea895/algorithm/mf.py) | [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), 768 dimensions, full prompt with the encoder's default truncation | latent dimension 232, 128, 512 |
| [UniRoute linear LearnedMap §5.2](https://proceedings.iclr.cc/paper_files/paper/2026/file/113ae3a9762ca2168f860a8501d6ae25-Paper-Conference.pdf#page=7) | Gecko 1B via `--gecko PATH` if available, otherwise MPNet as an explicit substitute | K = 8, 16, 32, 64 |

The Gecko input must be an NPZ with a finite `x` of shape (N, 768) and
`dataset`, `split`, `index` identical to the ordered arrays in `data/queries.npz`.
The runner checks the IDs but cannot establish the provenance of supplied vectors.

The code caches upstream Python files by pinned commit in
`data/phase1a/upstream/` and checks their SHA-256 before loading selected
definitions. CASCAL calls the authors' training and inference functions using
in-memory tables and the supervised GT variant. Only training group IDs are
used. The inference code combines three nearest clusters and returns one model.
EmbedLLM calls the authors' TextMF and train functions with 50 epochs, fixed
initialization 42, 2,048 pairs in question order, Adam at 0.0001, weight decay
0.00001 and noise 0.05. The per-epoch test callback is disabled and the last
epoch is evaluated with noise off. UniRoute keeps the previous linear objective.
L-BFGS-B must report success with a finite objective and maximum absolute
gradient at most 1e-5. Reaching the iteration limit fails the run.

Encoding runs locally on CUDA, MPS or CPU, in that preference order. Override
with `--device cpu` if needed. Qwen uses BF16 weights (about 15.1 GB), left
padding and normalized last-token vectors. The default `--qwen-batch-size 1`
limits peak memory. Each completed block of 128 distinct inputs is cached under
`data/phase1a/`. Repeating the command with the same device reuses these blocks.
Raw questions are taken from `origin_query` in the release and can omit context
from the formatted prompt. No query text is sent to an external service.

Results are under `runs/phase1a/<timestamp>/`. The summary records each method's
encoder, per-split winners, individual scores and solver diagnostics. Each
`<seed>/validation/` contains metrics and decision CSVs. The best paper excludes
baselines and No-KB. Ties keep the first candidate. Pass this run directory
to `run_test` after freezing the choices.

## Paper Oracle on macOS

Run from the repository root after preparation. No model service, network,
GPU, or new embeddings are required. These commands use validation only.

```bash
.venv/bin/python -m agent_experiments.run_paper_oracle --seed 42
.venv/bin/python -m agent_experiments.run_paper_oracle --all-seeds
```

To include paired differences, append `--agent-run agent_experiments/runs/agent/<timestamp>`
with the directory from a ten-attempt No-KB experiment. The runner checks
the winning node's row identifiers and recomputes its score. It never
executes the agent's saved source. Positive deltas favor the paper method.

Each seed uses the same five-input macOS worker as No-KB, including its
60-second timeout, single-thread settings and sampled 2 GiB RSS ceiling.
Each candidate fits only the training split. The evaluator receives the
validation labels. Ties keep the first configuration listed below.

| Local adaptation | Candidate grid | Control after selection |
| --- | --- | --- |
| [CASCAL-GT Top-1](https://aclanthology.org/2026.acl-long.1498.pdf#page=4) | Cosine merge threshold 0.10, 0.15, 0.20 | Seed clusters with all queries per group |
| [UniRoute LearnedMap](https://proceedings.iclr.cc/paper_files/paper/2026/file/113ae3a9762ca2168f860a8501d6ae25-Paper-Conference.pdf#page=7) | 8, 16, 32, 64 clusters | Hard assignment with the selected K |
| [EmbedLLM](https://proceedings.iclr.cc/paper_files/paper/2025/file/bf5e4b85d203481d6e37bd32d9600162-Paper-Conference.pdf#page=5) | 8, 16, 32 latent dimensions | Independent logistic regression |

These are constrained adaptations for the fixed, accuracy-only, 20-model
pool with frozen MiniLM embeddings. CASCAL uses anonymous training groups
as tasks and infers the task from the nearest training question. UniRoute
estimates per-cluster success rates on training rows, then fits the softmax
assignment by binary log loss with L-BFGS-B (80 iterations, L2 1e-4).
EmbedLLM uses a question projection, model vectors and a shared binary
decoder trained with NumPy Adam for 30 epochs (128 queries per batch,
learning rate 0.003, training-only Gaussian noise SD 0.01).
All hyperparameters outside the grid are fixed. No test-based epoch selection.

Each run writes `runs/paper_oracle/<timestamp>/summary.json` under
`agent_experiments/`. Each `<seed>/validation/` contains `metrics.csv`
for ten candidates, the selected `best_solution.py`, one predictions CSV
per configuration, and `ablations.csv` for three excluded controls. Scores
and deltas in files are fractions. The console reports differences in
percentage points. Each seed picks its own best validation configuration.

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
.venv/bin/python -m unittest discover -s agent_experiments/tests -v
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

Pass one validation directory per invocation. The runner detects its format.
Replace the uppercase run names with the corresponding directory names.

```bash
# Phase 1A with the paired MiniLM agent
.venv/bin/python -m agent_experiments.run_test --all-seeds \
    --paper-run agent_experiments/runs/phase1a/MINILM_RUN

# Phase 1A with paper encoders and an optional MiniLM reference
.venv/bin/python -m agent_experiments.run_test --all-seeds \
    --paper-run agent_experiments/runs/phase1a/PAPER_RUN \
    --agent-run agent_experiments/runs/agent/AGENT_RUN

# Original Paper Oracle
.venv/bin/python -m agent_experiments.run_test --all-seeds \
    --paper-run agent_experiments/runs/paper_oracle/ORIGINAL_RUN
```

For one split replace `--all-seeds` with `--seed 42`. The runner automatically
uses the paired agent when available. Unpaired Phase 1A runs can omit
`--agent-run` to skip No-KB. The original runner requires an agent. Agent
snapshots and original paper sources run in the macOS sandbox without LLM calls.

Each split refits the validation-selected configuration of each paper and
the selected agent node (if present) on train + validation. Paper Oracle
reuses the overall validation winner's predictions even if it loses on test.
The runner also scores Best Single and one KMeans64 and MLP64 per paper
encoder. Phase 1A reuses its validation adapters, verifies upstream commits
and encoder metadata, and requires the original Qwen/MPNet cache. Keep the
local adapters and prepared splits unchanged. No-KB always uses MiniLM.
The paper profile's difference from No-KB is a cross-encoder comparison.

`agent_experiments/runs/test/<run>/summary.json` includes the frozen choices,
scores, aggregate statistics and, when paired, differences by dataset and
split. Positive differences favor Paper Oracle over No-KB. Files use fractions and
the console reports differences in percentage points. See `<seed>/test/metrics.csv`
and the individual prediction CSVs for details.

To evaluate just the original seven fixed baselines, run

```bash
"$PY" -m agent_experiments.run_baselines --all-seeds --test
```

Both runners refit each policy on the full outer 70% before scoring the held-out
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
"$PY" -m unittest discover -s agent_experiments/tests -v
```
