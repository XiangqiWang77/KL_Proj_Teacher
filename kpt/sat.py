"""Adapter for SATQuest's binary assignment and decision interfaces."""

import re

from .answers import last_box


def _instance(row: dict):
    from satquest import CNF, create_problem

    kind = row["problem_type"]
    if kind not in {"SATSP", "SATDP"}:
        raise ValueError("Expected SATSP for an assignment or SATDP for a decision")
    return create_problem(kind, CNF(dimacs=row["dimacs"]))


def sat_messages(row: dict) -> list[dict]:
    from satquest import create_question

    request = _instance(row).accept(create_question(row.get("format", "math")))
    return [{"role": "user", "content": request}]


def verify_sat(row: dict, completion: str) -> bool:
    instance = _instance(row)
    text = completion.strip()
    if not text:
        return False
    answer = last_box(text) if r"\boxed" in text else text.splitlines()[-1].strip()
    if not answer or not re.fullmatch(r"[01]+", answer):
        return False
    return instance.check(answer) == 1
