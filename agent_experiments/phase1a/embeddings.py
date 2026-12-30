"""Frozen Phase 1A encoders, cached separately from the original MiniLM inputs."""

from hashlib import sha256
import json

import numpy as np

from ..prepare_data import ROOT, DATA

MODELS = {
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130", 768),
    "qwen": ("Qwen/Qwen3-Embedding-8B", "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af", 4096),
}


def read_texts(keys, name):
    """Recover only input text, in queries.npz order, using one fixed model's release files."""
    texts = {}
    for dataset, split in sorted(set(zip(keys["dataset"], keys["split"]))):
        directory = ROOT / "results/bench" / dataset / split / "Qwen3-8B"
        for path in sorted(directory.glob("*.json")):
            block = json.loads(path.read_bytes())
            if block.get("demo"):
                continue
            for row in block["records"]:
                key = (dataset, split, row["index"])
                if key in texts:
                    raise ValueError(f"Ambiguous source text for {key}")
                # RoutingGenData embeds question + two newlines. EmbedLLM embeds prompt.
                text = row["origin_query"] if name == "qwen" else row["prompt"]
                if isinstance(text, (list, dict)):
                    text = json.dumps(text)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Missing input text for {key}")
                texts[key] = text + "\n\n" if name == "qwen" else text
    return [texts[key] for key in zip(keys["dataset"], keys["split"], keys["index"], strict=True)]


def make_encoder(name, device, batch_size):
    import torch

    model_id, revision, _ = MODELS[name]
    if name == "mpnet":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_id, revision=revision, device=device)
        return lambda texts: model.encode(texts, batch_size=batch_size, show_progress_bar=False)

    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    model = AutoModel.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16,
                                      device_map={"": device}, use_safetensors=True).eval()

    @torch.inference_mode()
    def encode(texts):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                              max_length=16384, return_tensors="pt").to(device)
            hidden = model(**batch, use_cache=False).last_hidden_state
            vectors.append(torch.nn.functional.normalize(hidden[:, -1].float(), dim=1).cpu().numpy())
        return np.vstack(vectors)

    return encode


def cached_vectors(keys, name, device, batch_size, *, expected_cache=None):
    model_id, revision, dim = MODELS[name]
    texts = read_texts(keys, name)
    unique = sorted(set(texts), key=lambda t: (len(t), t))
    fingerprint = sha256(json.dumps([model_id, revision, device, unique]).encode()).hexdigest()
    folder = DATA / "phase1a" / f"{name}-{fingerprint}"
    if expected_cache is None:
        folder.mkdir(parents=True, exist_ok=True)
    elif folder.name != expected_cache:
        raise ValueError(f"{name} inputs differ from the validation cache")
    encoder = None
    vectors = np.empty((len(unique), dim), dtype=np.float32)
    for start in range(0, len(unique), 128):
        chunk = unique[start:start + 128]
        path = folder / f"{start:06d}.npy"
        if path.exists():
            values = np.load(path)
        elif expected_cache is not None:
            raise FileNotFoundError(f"Missing validation embedding chunk: {path}")
        else:
            if encoder is None:
                print(f"Loading {model_id} on {device} (batch={batch_size})", flush=True)
                encoder = make_encoder(name, device, batch_size)
            values = encoder(chunk)
        if values.shape != (len(chunk), dim) or not np.isfinite(values).all():
            raise ValueError(f"Invalid embedding chunk {path}")
        if not path.exists():
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, values)
            tmp.replace(path)
            print(f"  {name} {start + len(chunk)}/{len(unique)}", flush=True)
        vectors[start:start + len(chunk)] = values
    lookup = {text: i for i, text in enumerate(unique)}
    return vectors[[lookup[text] for text in texts]], dict(model=model_id, revision=revision,
            device=device, cache=folder.name, text="origin_query + two newlines" if name == "qwen" else "prompt")


def gecko_vectors(path, keys):
    """Use precomputed Gecko 1B vectors only if every question ID is aligned."""
    with np.load(path, allow_pickle=False) as data:
        if not all(np.array_equal(data[field], keys[field]) for field in ("dataset", "split", "index")):
            raise ValueError("Gecko IDs must match queries.npz in order")
        x = data["x"].astype(np.float32)
    if x.shape != (len(keys["index"]), 768) or not np.isfinite(x).all():
        raise ValueError("Expected finite Gecko vectors with 768 columns")
    return x, dict(model="Gecko 1B (user supplied)", file=str(path), sha256=sha256(x.tobytes()).hexdigest())
