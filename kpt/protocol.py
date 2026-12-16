"""Record and check paired training configurations and every realized response length."""

import argparse
import hashlib
import json
from pathlib import Path

from .data import rows
from .model import SAMPLING
from .prompts import student_messages, teacher_messages


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def protocol(args, stream, model, tokenizer):
    # Record the exact ordered subset, including which reference was assigned to each problem.
    order = hashlib.sha256()
    for example in stream:
        order.update(digest([example.problem, example.reference_solution]).encode())
    return {
        **{k: v for k, v in vars(args).items() if k not in {"train", "output"}},
        "examples_sha256": order.hexdigest(),
        "messages_sha256": digest([student_messages("x"), teacher_messages("x", "r")]),
        "chat_template_sha256": digest(tokenizer.chat_template),
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "model_config": digest(model.config.to_dict()),
        "vocab_size": model.config.vocab_size,
        "eos": model.generation_config.eos_token_id,
        "sampling": dict(SAMPLING, do_sample=True),
        "loss": "detached_forward_kl_full_vocabulary",
    }


def check_pair(first: Path, second: Path) -> dict:
    configs = [json.loads((path / "config.json").read_text()) for path in (first, second)]
    methods = [cfg.pop("method") for cfg in configs]
    if set(methods) != {"kpt", "opsd"}:
        raise ValueError("Expected one KPT run and one OPSD run")
    a, b = configs
    diff = sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])
    if diff:
        raise ValueError(f"Unmatched protocol fields: {', '.join(diff)}")
    cap = a["max_new_tokens"]
    batch = a["batch_size"]
    report = {"max_new_tokens": cap, "steps": a["steps"], "batch_size": batch}
    for method, path in zip(methods, (first, second)):
        count = hits = total = peak = at_cap = 0
        for record in rows(path / "rollouts.jsonl"):
            n = record["length"]
            expected = (count // batch + 1, count % batch)
            if (record["step"], record["index"]) != expected:
                raise ValueError(f"{method} rollout order or count mismatch at {expected}")
            if record["max_new_tokens"] != cap or not 0 < n <= cap:
                raise ValueError(f"{method} rollout budget mismatch at {expected}")
            stop = record["stop"]
            if stop not in {"length", "eos"} or (stop == "length" and n != cap):
                raise ValueError(f"{method} unexplained stop at {expected}")
            total += n
            count += 1
            peak = max(peak, n)
            hits += int(stop == "length")
            at_cap += int(n == cap)
        if count != a["steps"] * batch:
            raise ValueError(f"{method} has incomplete rollout logs")
        report[method] = {
            "responses": count,
            "max_length": peak,
            "mean_length": total / count,
            "at_cap": at_cap,
            "length_stops": hits,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    print(json.dumps(check_pair(args.first, args.second)))


if __name__ == "__main__":
    main()
