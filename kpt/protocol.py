"""Record and check paired training configurations and every realized response length."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

from .answers import math_correct
from .data import problem, rows
from .model import SAMPLING
from .prompts import student_messages, teacher_messages

# Store the whole mapping in each run, so paired protocol hashes still match
# while old and corrected OPSD experiments have different fingerprints.
TRAINING_RULES = {
    "opsd": {"teacher": "initial", "clip_scope": "vocabulary"},
    **{
        method: {"teacher": "current", "clip_scope": "position"}
        for method in ("kpt", "tokenwise", "fixed", "linear")
    },
}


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
        "training_rules": TRAINING_RULES,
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
        alpha_sum = kl_sum = 0.0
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
            alpha_sum += record.get("alpha", 0) * n
            kl_sum += record.get("target_kl", 0)
            total += n
            count += 1
            peak = max(peak, n)
            hits += int(stop == "length")
            at_cap += int(n == cap)
        if count != a["steps"] * batch:
            raise ValueError(f"{method} has incomplete rollout logs")
        report[method] = {
            "training_rule": a.get("training_rules", {}).get(method, "legacy_unversioned"),
            "responses": count,
            "max_length": peak,
            "mean_length": total / count,
            "at_cap": at_cap,
            "length_stops": hits,
        }
        if "alpha" in record and "target_kl" in record:
            report[method].update(
                token_mean_alpha=alpha_sum / total, mean_response_kl=kl_sum / count
            )
    return report


def episode_metrics(path: Path, ends: list[int], gold: dict | None = None) -> list[dict]:
    """Aggregate actual cumulative optimizer boundaries. Gold answers stay outside training."""
    cfg = json.loads((path / "config.json").read_text())
    if (
        not ends
        or ends[-1] != cfg["steps"]
        or any(type(i) is not int or i <= j for i, j in zip(ends, [0] + ends))
    ):
        raise ValueError("Use increasing positive episode ends up to the final optimizer step")
    results = []
    logs = rows(path / "rollouts.jsonl")
    start = 0
    for episode, end in enumerate(ends, 1):
        lengths, nll, rewards = [], [], []
        for step in range(start + 1, end + 1):
            for index in range(cfg["batch_size"]):
                item = next(logs, None)
                if not item or (item["step"], item["index"]) != (step, index):
                    raise ValueError("Missing or unordered training records")
                lengths.append(item["length"])
                if cfg.get("record_diagnostics"):
                    nll.append(item["sampled_nll"])
                if gold is not None:
                    if "completion" not in item or item["problem_hash"] not in gold:
                        raise ValueError(
                            "Supply recorded diagnostics and matching offline verifier labels"
                        )
                    rewards.append(math_correct(gold[item["problem_hash"]], item["completion"]))
        raw = {"mean_length": fmean(lengths)}
        if nll:
            raw["sampled_nll"] = fmean(nll)
        if rewards:
            raw["reward"] = fmean(rewards)
        results.append(
            {"episode": episode, "end_step": end, "responses": len(lengths), "raw": raw}
        )
        if episode >= 8:
            results[-1]["trailing_8"] = {
                key: fmean(x["raw"][key] for x in results[-8:]) for key in raw
            }
        start = end
    if next(logs, None) is not None:
        raise ValueError("Unexpected extra rollouts")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument(
        "--episode-ends", type=Path, help="JSON array of cumulative optimizer steps"
    )
    parser.add_argument(
        "--answers", type=Path, help="Offline training-answer JSONL for verifier reward"
    )
    args = parser.parse_args()
    report = check_pair(args.first, args.second)
    if args.answers and not args.episode_ends:
        parser.error("--answers requires --episode-ends")
    if args.episode_ends:
        ends = json.loads(args.episode_ends.read_text())
        gold = None
        if args.answers:
            gold = {}
            for row in rows(args.answers):
                key = digest(problem(row))
                answer = str(row["answer"])
                if gold.setdefault(key, answer) != answer:
                    raise ValueError("Conflicting verifier answers")
        for path in (args.first, args.second):
            method = json.loads((path / "config.json").read_text())["method"]
            report[method]["episodes"] = episode_metrics(path, ends, gold)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
