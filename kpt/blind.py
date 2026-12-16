"""Prepare blinded paired comparisons and measure agreement after unblinding."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .data import rows

OPTIONS = ("win", "tie", "loss")


def packets(items, seed: int):
    """One independently shuffled A/B packet per rater. Retain the key separately."""
    if not items or len({item["id"] for item in items}) != len(items):
        raise ValueError("Expected one unique id per question")
    rng = random.Random(seed)
    tasks = []
    for index, item in enumerate(items):
        for other in ("base", "opsd"):
            tasks.append((index, item, other))
    key, sheets = {}, []
    for _ in range(3):
        rng.shuffle(tasks)
        sheet = []
        for index, item, other in tasks:
            code = f"{rng.getrandbits(128):032x}"
            first = rng.choice(["kpt", other])
            second = other if first == "kpt" else "kpt"
            key[code] = [index, other, "A" if first == "kpt" else "B"]
            sheet.append(
                {
                    "id": code,
                    "prompt": item["prompt"],
                    "A": item[first],
                    "B": item[second],
                    "vote": "",
                }
            )
        sheets.append(sheet)
    return key, sheets


def agreement(votes):
    """Fleiss' kappa on three-way decisions, after undoing left/right randomization."""
    totals = Counter()
    majority = Counter()
    observed = 0
    for counts in votes:
        if sum(counts.values()) != 3:
            raise ValueError("Each comparison needs exactly three judgments")
        totals.update(counts)
        decision, n = counts.most_common(1)[0]
        majority[decision if n >= 2 else "unresolved"] += 1
        observed += sum(v * (v - 1) for v in counts.values()) / 6
    n_items = len(votes)
    observed /= n_items
    chance = sum((totals[k] / (3 * n_items)) ** 2 for k in OPTIONS)
    return {
        "questions": n_items,
        "votes": dict(totals),
        "majority": dict(majority),
        "pairwise_agreement": observed,
        "fleiss_kappa": (observed - chance) / (1 - chance) if chance < 1 else None,
    }


def summarize(key, sheets):
    if len(sheets) != 3 or not key:
        raise ValueError("Supply the key and three completed packets")
    seen, counts = set(), {}
    for sheet in sheets:
        judged = set()
        for row in sheet:
            code = row["id"]
            if code in seen or code not in key:
                raise ValueError("Duplicate or unknown comparison")
            seen.add(code)
            index, other, side = key[code]
            task = (index, other)
            if task in judged or row["vote"] not in {"A", "B", "tie"}:
                raise ValueError(
                    "Expected one vote per comparison from each rater: A, B or tie"
                )
            judged.add(task)
            result = (
                "tie" if row["vote"] == "tie" else ("win" if row["vote"] == side else "loss")
            )
            counts.setdefault(task, Counter())[result] += 1
    if seen != set(key):
        raise ValueError("Incomplete judgments")
    return {
        other: agreement([v for (_, label), v in counts.items() if label == other])
        for other in ("base", "opsd")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--data", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, required=True)
    score = commands.add_parser("score")
    score.add_argument("--key", type=Path, required=True)
    score.add_argument("--sheets", type=Path, nargs=3, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        key, sheets = packets(list(rows(args.data)), args.seed)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "key.json").write_text(json.dumps(key))
        for i, sheet in enumerate(sheets, 1):
            with (args.output / f"rater-{i}.jsonl").open("x", encoding="utf-8") as f:
                for row in sheet:
                    print(json.dumps(row, ensure_ascii=False), file=f)
    else:
        print(
            json.dumps(
                summarize(json.loads(args.key.read_text()), [rows(p) for p in args.sheets])
            )
        )


if __name__ == "__main__":
    main()
