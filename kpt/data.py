"""Deterministic, problem and reference pairs from local DeepMath JSONL."""

import argparse
import json
import random
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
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


@dataclass(frozen=True)
class Example:
    problem: str
    reference_solution: str

    def __post_init__(self):
        for name, text in asdict(self).items():
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing or blank {name}")


def training_stream(path: Path) -> list[Example]:
    stream = []
    seen = set()
    for index, row in enumerate(rows(path), 1):
        if row.keys() != {"problem", "reference_solution"}:
            raise ValueError(
                f"Row {index} requires only problem and reference_solution. Run kpt-prepare."
            )
        example = Example(**row)
        key = normalize(example.problem)
        if key in seen:
            raise ValueError(f"Duplicate training problem at row {index}")
        seen.add(key)
        stream.append(example)
    return stream


def solutions(row: dict) -> list[str]:
    fields = ["reference_solution", "solution"]
    fields.extend(sorted(k for k in row if k.startswith("r1_solution_")))
    return [row[f] for f in fields if isinstance(row.get(f), str) and row[f].strip()]


def _consistent(reference: str, candidate: str) -> bool:
    if normalize(reference) == normalize(candidate):
        return True
    return math_correct(reference, r"\boxed{" + candidate + "}")


def prepare(
    source: Iterable[dict], held_out: Iterable[dict], seed: int
) -> tuple[list[Example], list[Example]]:
    excluded = {normalize(problem(row)) for row in held_out}
    kept: dict[str, Example] = {}
    answers: dict[str, str] = {}
    for row in source:
        level = float(row.get("difficulty", row.get("level", -1)))
        if not 7 <= level <= 10:
            continue
        text = problem(row)
        key = normalize(text)
        if key in excluded:
            continue
        references = solutions(row)
        if references:
            kept.setdefault(key, Example(text, references[0]))
        answer = row.get("final_answer", row.get("answer"))
        candidates = [str(answer)] if answer is not None and str(answer).strip() else []
        for solution in references:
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
            "No eligible examples. Check difficulty, problem and worked solution fields."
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
            for example in split:
                print(json.dumps(asdict(example), ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
