"""Deterministic, answer-free streams from local DeepMath JSONL (Appendix A.1)."""

import argparse
import json
import random
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path

from .answers import last_box, math_correct


def rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as source:
        for i, line in enumerate(source, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{i} must be a JSON object")
                yield row


def normalize(text: str) -> str:
    # Keep case and math symbols: A and a may denote different variables.
    return " ".join(unicodedata.normalize("NFKC", text).split())


def problem(row: dict) -> str:
    value = row.get("problem", row.get("question"))
    if not isinstance(value, str) or not normalize(value):
        raise ValueError("Expected a nonempty problem or question string")
    return value


def training_stream(path: Path) -> list[str]:
    stream = []
    seen = set()
    for row in rows(path):
        if row.keys() != {"problem"}:
            raise ValueError(
                "Training rows must contain only 'problem'. Run kpt-prepare first."
            )
        text = problem(row)
        key = normalize(text)
        if key in seen:
            raise ValueError("Duplicate training problem")
        seen.add(key)
        stream.append(text)
    return stream


def _consistent(reference: str, candidate: str) -> bool:
    if normalize(reference) == normalize(candidate):
        return True
    return math_correct(reference, r"\boxed{" + candidate + "}")


def prepare(source: Iterable[dict], held_out: Iterable[dict], seed: int) -> tuple[list, list]:
    excluded = {normalize(problem(row)) for row in held_out}
    kept: dict[str, str] = {}
    answers: dict[str, str] = {}
    for row in source:
        level = float(row.get("difficulty", row.get("level", -1)))
        if not 7 <= level <= 10:
            continue
        text = problem(row)
        key = normalize(text)
        if key in excluded:
            continue
        kept.setdefault(key, text)
        answer = row.get("final_answer", row.get("answer"))
        candidates = [str(answer)] if answer is not None and str(answer).strip() else []
        for name, solution in row.items():
            if (name == "solution" or name.startswith("r1_solution_")) and isinstance(
                solution, str
            ):
                boxed = last_box(solution)
                if boxed:
                    candidates.append(boxed)
        for candidate in candidates:
            candidate = last_box(candidate) or candidate
            if not _consistent(answers.setdefault(key, candidate), candidate):
                excluded.add(key)
                break

    ordered = [v for k, v in kept.items() if k not in excluded]
    if not ordered:
        raise ValueError(
            "No eligible examples. Check numeric difficulty/level and problem fields."
        )
    dev = set(random.Random(seed).sample(range(len(ordered)), round(0.05 * len(ordered))))
    return (
        [x for i, x in enumerate(ordered) if i not in dev],
        [x for i, x in enumerate(ordered) if i in dev],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--held-out",
        type=Path,
        nargs="+",
        required=True,
        help="Held-out math JSONL files with problem or question fields",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    held_out = (row for path in args.held_out for row in rows(path))
    train, dev = prepare(rows(args.source), held_out, args.seed)
    args.output.mkdir(exist_ok=True, parents=True)
    for name, split in (("train", train), ("dev", dev)):
        with (args.output / f"{name}.jsonl").open("x", encoding="utf-8") as out:
            for text in split:
                print(json.dumps({"problem": text}, ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
