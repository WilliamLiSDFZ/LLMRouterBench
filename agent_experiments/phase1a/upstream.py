"""Cache pinned author files and load only the definitions used by our adapters."""

import ast
from hashlib import sha256
from urllib.request import urlopen

from ..prepare_data import DATA

CACHE = DATA / "phase1a" / "upstream"
SOURCES = {
    "RoutingGenData": ("tianyiniu", "646eea5a466c300c9fe524f52758007a12eb10a3", {
        "LICENSE": "8db261ff7faa7d433af1f7938be80bb05d74e33557a8adc6b7ac8113d2b7e09c",
        "code/utils.py": "235492ed5b71e58c6608d5dfd3064b1999deec17def76e3beb9d8486692c7669",
        "code/CASCAL/train.py": "d6f216489b0979311c27a2de59253d649389c6926db868d2bf8cf813020a1eb7",
        "code/CASCAL/infer.py": "bc47fe4e89e76a1ee8054c2eb2b670f293410d5ef9ac090f1c770aef2839a0b7",
    }),
    "EmbedLLM": ("richardzhuang0412", "9b276305af1342188c2fc066e41d5dc8bdfea895", {
        "algorithm/mf.py": "93f2705009148bb8a3e695ea57be2affa8b36dea2e2d20fdd9a4978a82db4801",
    }),
}


def author_repo(name):
    owner, commit, files = SOURCES[name]
    repo = CACHE / name
    for filename, digest in files.items():
        path = repo / filename
        if path.exists():
            content = path.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/{owner}/{name}/{commit}/{filename}"
            with urlopen(url, timeout=60) as response:
                content = response.read()
        if sha256(content).hexdigest() != digest:
            raise ValueError(f"Upstream checksum mismatch: {path}")
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(content)
    return repo


def load_definitions(path, names, namespace):
    # Skip CLI, unrelated imports, global RNG changes and upstream evaluation.
    content = path.read_bytes()
    digest = sha256(content).hexdigest()
    if not any(digest == expected and path.as_posix().endswith("/" + filename)
               for _, _, files in SOURCES.values() for filename, expected in files.items()):
        raise ValueError(f"Unverified upstream code: {path}")
    tree = ast.parse(content, filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                 and node.name in names]
    if {node.name for node in tree.body} != set(names):
        raise ValueError(f"Missing upstream definitions in {path}")
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace
