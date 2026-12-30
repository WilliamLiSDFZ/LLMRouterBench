"""CASCAL-GT Top-1 using RoutingGenData's training and inference functions."""

from collections import defaultdict
from pathlib import Path
from random import Random
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .upstream import load_definitions


def _correct_questions(qids, scores, models):
    """Paper §3.2, GT variant. Only questions answered correctly seed each model."""
    return {m: [i for i in qids if scores[m][i] == 1] for m in models}


def predict(x_train, y_train, train_groups, x_eval, seed, *, threshold=0.15, repo):
    code = Path(repo) / "code"
    tables = {}
    models = list(range(y_train.shape[1]))
    scores = {m: dict(enumerate(col.tolist())) for m, col in enumerate(y_train.T)}

    # The upstream CLI exchanges JSON files and deletes the training directory.
    # Keep those tables local to this call, without granting filesystem access.
    paths = SimpleNamespace(isfile=tables.__contains__, isdir=lambda path: False)
    ns = dict(np=np, SKKMeans=KMeans, silhouette_score=silhouette_score,
              defaultdict=defaultdict, Dict=Dict, List=List, Optional=Optional, Tuple=Tuple,
              print=lambda *args: None, tqdm=lambda items, **kw: items,
              os=SimpleNamespace(path=paths, makedirs=lambda *args, **kw: None),
              read_json=tables.__getitem__, write_json=lambda obj, path: tables.__setitem__(path, obj),
              shuffle=Random(int(seed)).shuffle,
              build_preds_dict=lambda models, directory, field: scores,
              _majority_choice_correct=_correct_questions)
    load_definitions(code / "utils.py", ["l2_normalize"], ns)
    load_definitions(code / "CASCAL/train.py", [
        "_subject_groups", "_get_embedding_matrix", "_kmeans_auto", "_merge_close_centroids",
        "_assign_questions_to_centroids", "_compute_consensus_rankings_per_cluster",
        "_prune_redundant_centroids", "_recompute_centroids_from_assignments",
        "_compute_global_rankings", "_compute_subject_representatives", "train_router",
    ], ns)
    train = [dict(question_id=i, category=str(g)) for i, g in enumerate(train_groups)]
    ns["train_router"](train, models, dict(enumerate(x_train)), None, "fit",
                       random_state=0, use_weighted_clustering=False, merge_threshold=threshold)

    # Upstream enumerates available tasks from eval labels. Load all training
    # tasks instead. Its two-stage router infers a task from the query vector.
    subjects = ns["_subject_groups"](train)
    ns["_subject_groups"] = lambda rows: subjects
    load_definitions(code / "CASCAL/infer.py", [
        "_load_subject_tables", "_load_subject_representatives", "_load_global_rankings",
        "_route_to_subject", "_nearest_centroid_any_subject", "_nearest_centroids",
        "_compute_distance_weights", "_cluster_sampling_scores_sharp", "infer_router",
    ], ns)
    queries = [dict(question_id=i, category=None) for i in range(len(x_eval))]
    ns["infer_router"](queries, dict(enumerate(x_eval)), models, "fit", "predictions",
                       distance_threshold=0.5, k_nearest=3, save_diagnostics=False)
    return np.array([tables["predictions"][i][0][0] for i in range(len(x_eval))], dtype=int)
