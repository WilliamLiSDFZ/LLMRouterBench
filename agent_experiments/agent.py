"""Three independent drafts, then improve the strongest validation result."""

import json

TASK = """Design a CPU router to choose one of 20 models for each new query. Maximize
the unweighted mean of accuracy across 15 groups. Return JSON with a short testable
hypothesis (include your rationale) and complete Python source in code, no fences.
Implement predict(x_train, y_train, train_groups, x_eval, seed).
x_train and x_eval are unit-normalized 384-d query embeddings. y_train[i,j] is 1
if model j answered training query i correctly, else 0. Multiple or no models can
be correct. train_groups gives integer group IDs for training queries only.
Return a 1D integer array with one model ID (0..19) per x_eval row in input order.
Use only training data for fitting and tuning. Never infer labels from row order.
Use NumPy, SciPy or scikit-learn, one CPU thread, 60 seconds, 2 GiB. Set random
states from seed. No I/O, network, subprocesses or external resources."""


def propose(history, best, folder, sizes):
    attempt = len(history) + 1
    parent = None
    action = "draft"
    context = dict(attempt=attempt, sizes=sizes, task="Propose an independent routing algorithm.")
    if attempt > 3:
        last = history[-1]
        if ("error" in last and "hypothesis" in last and last["action"] != "repair"
                and (last["action"] == "improve" or best is None)):
            action, parent = "repair", last
            context["task"] = "Fix the reported error. Return the complete implementation."
        elif best is not None:
            action, parent = "improve", best
            context["task"] = ("Use the parent's validation evidence to identify one bottleneck. "
                               "Make one concrete improvement and explain why it should help.")
    if parent:
        context["parent"] = parent
        context["source"] = (folder / f"{parent['id']:03d}" / "solution.py").read_text()
        context["history"] = [(n["id"], n.get("hypothesis", "")[:240], n.get("avg_acc"))
                              for n in history]
    messages = [{"role": "system", "content": TASK},
                {"role": "user", "content": json.dumps(context)}]
    return action, parent["id"] if parent else None, messages


def parse_reply(raw):
    obj = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
    if not isinstance(obj, dict) or not all(isinstance(obj.get(k), str) and obj[k].strip()
                                            for k in ("hypothesis", "code")):
        raise ValueError("Expected nonempty hypothesis and code strings")
    return obj["hypothesis"], obj["code"].strip().removeprefix("```python").removesuffix("```")
