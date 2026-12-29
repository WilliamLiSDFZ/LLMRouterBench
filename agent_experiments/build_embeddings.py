"""Build or reuse frozen MiniLM vectors in the original question order."""

import hashlib
import json

import numpy as np

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def encode(prompts, cache_dir):
    # Cache one embedding per distinct prompt. No fitted statistics from held-out data.
    unique = list(dict.fromkeys(prompts))
    digest = hashlib.sha256(json.dumps([ENCODER, REVISION, unique]).encode()).hexdigest()
    cache = cache_dir / f"minilm-{digest}.npy"
    if not cache.exists():
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(ENCODER, revision=REVISION, device="cpu", local_files_only=True)
        vectors = model.encode(unique, batch_size=64, show_progress_bar=True,
                               normalize_embeddings=True, convert_to_numpy=True)
        temporary = cache.with_suffix(".tmp.npy")
        np.save(temporary, vectors.astype(np.float32))
        temporary.replace(cache)
    else:
        print(f"Reusing {cache.name}")
    vectors = np.load(cache, allow_pickle=False)
    if vectors.shape != (len(unique), 384) or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid embedding cache: {cache}")
    index = {q: i for i, q in enumerate(unique)}
    return vectors[[index[q] for q in prompts]], cache.name
