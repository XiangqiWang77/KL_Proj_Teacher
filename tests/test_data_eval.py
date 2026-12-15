import json
import sys

import pytest
import torch

from kpt import data, evaluate, train
from kpt.answers import last_box, math_correct
from kpt.audit import (
    mean_sem,
    measure,
    policy_drift,
    prompt_variance,
    retention,
    select_radius,
    sequence_score,
    style_distance,
    trailing_style,
)
from kpt.prompts import PRIVILEGED, math_messages, training_messages


def test_data_filters_before_splitting(tmp_path):
    valid = [{"problem": f"task {i}", "difficulty": 7, "answer": "5"} for i in range(20)]
    extra = [
        {"question": "task   1", "level": 8, "final_answer": 5},
        {"question": "low", "difficulty": 6.9},
        {"question": "high", "difficulty": 11},
        {"question": "held  out", "difficulty": 9},
        {
            "question": "bad",
            "difficulty": 9,
            "final_answer": "1",
            "r1_solution_1": r"\boxed{2}",
        },
        {"question": "Conflict", "difficulty": 10, "answer": 2},
        {"question": "Conflict ", "difficulty": 10, "answer": 3},
    ]
    held = [{"problem": "held out"}]
    a, b = data.prepare(valid + extra, held, 123)
    assert (a, b) == data.prepare(valid + extra, held, 123)
    assert len(a) == 19 and len(b) == 1
    assert a == [f"task {i}" for i in range(20) if f"task {i}" not in b]
    p = tmp_path / "queries.jsonl"
    p.write_text(json.dumps(valid[0]))
    with pytest.raises(ValueError, match="only"):
        data.training_stream(p)


def test_roles_and_boxed_verification():
    student = training_messages("one")
    teacher = training_messages("one", PRIVILEGED)
    assert teacher[1:] == student
    assert student == [
        {
            "role": "user",
            "content": "one\nPlease reason step by step, and put your final answer within \\boxed{}.",
        }
    ]
    assert teacher[0]["role"] == "system"
    assert "10,240" in math_messages("one")[0]["content"]
    assert last_box(r"\boxed{2} changed to \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert math_correct("0.5", r"\boxed{\frac{1}{2}}")
    assert not math_correct("5", r"\boxed{5} actually \boxed{4}")
    assert not math_correct("5", r"\boxed{5} actually \boxed{")
    assert not math_correct("5", "answer is 5")


def test_audits():
    p, q = torch.randn(5, 23), torch.randn(5, 23)
    y = torch.tensor([4, 1, 9, 10, 0])
    expected = p.log_softmax(-1)[torch.arange(len(y)), y].mean()
    assert sequence_score(p, y, 2) == pytest.approx(expected.item())
    a = measure(p, q, reference=y, chunk_size=2)
    b = measure(p, q, chunk_size=5)
    assert a["projected"]["kl"] <= 0.004
    assert "gain" not in b["raw"]
    assert b["alpha"] == a["alpha"]
    assert a["raw"]["gain"] == pytest.approx(
        sequence_score(q, y) - sequence_score(p, y), abs=1e-6
    )
    assert 0 < retention([a])["tv_retained"] < 1
    assert prompt_variance([b, b])["raw"] == 0
    assert select_radius([0.01, 0.006, 0.008]) == 0.004
    assert policy_drift(p, p)["entropy_ratio"] == pytest.approx(1)
    assert style_distance(p, p) == pytest.approx(0, abs=1e-6)
    assert trailing_style(list(range(9))) == [3.5, 4.5]
    assert mean_sem([1.0, 3.0]) == {"pairs": 2, "mean": 2.0, "sem": pytest.approx(1.0)}


def test_formal_verification_only_sees_completion(monkeypatch, model, tokenizer):
    calls = []

    def fake_generate(model, prompt, budget, greedy):
        calls.append(greedy)
        return torch.tensor([5])

    monkeypatch.setattr(evaluate, "generate", fake_generate)
    out = evaluate.evaluate(
        model,
        tokenizer,
        [{"prompt": "one", "expected": "one"}],
        task="logic",
        seed=2,
        budget=10,
        verifier=lambda row, text: text == row["expected"],
    )
    assert calls == [True] and out["pass@1"] == 1


def test_cli_round_trip(tmp_path, monkeypatch, capsys, model, tokenizer):
    # Completely local HF snapshots exercise tokenization, serialization and inference.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    src, held = tmp_path / "src.jsonl", tmp_path / "held.jsonl"
    src.write_text(
        "".join(json.dumps({"question": str(i), "difficulty": 10}) + "\n" for i in range(20))
    )
    held.write_text(json.dumps({"problem": "one", "answer": "5"}))
    split, base, run = tmp_path / "split", tmp_path / "model", tmp_path / "run"
    monkeypatch.setattr(
        sys, "argv", ["kpt-prepare", str(src), "--held-out", str(held), "--output", str(split)]
    )
    data.main()
    tokenizer.save_pretrained(base)
    model.save_pretrained(base)
    common = ["--model", str(base), "--device", "cpu", "--dtype", "float32"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kpt-train",
            *common,
            "--train",
            str(split / "train.jsonl"),
            "--output",
            str(run),
            "--batch-size",
            "2",
            "--steps",
            "2",
            "--save-steps",
            "1",
            "--clip-kl",
            "1",
            "--max-new-tokens",
            "3",
        ],
    )
    train.main()
    assert (run / "step-1" / "adapter_model.safetensors").exists()
    capsys.readouterr()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kpt-eval",
            *common,
            "--task",
            "math",
            "--adapter",
            str(run / "step-2"),
            "--data",
            str(held),
            "--max-new-tokens",
            "3",
        ],
    )
    evaluate.main()
    assert json.loads(capsys.readouterr().out)["questions"] == 1
    margin = evaluate.preference_margin(
        model, tokenizer, {"prompt": "one", "preferred": "one two", "rejected": "two"}
    )
    inverse = evaluate.preference_margin(
        model, tokenizer, {"prompt": "one", "preferred": "two", "rejected": "one two"}
    )
    assert margin == -inverse


def test_satquest_assignment_and_decision():
    pytest.importorskip("satquest")
    from kpt.sat import sat_messages, verify_sat

    row = {"problem_type": "SATSP", "dimacs": "p cnf 2 2\n1 0\n-2 0\n"}
    assert "binary string" in sat_messages(row)[0]["content"]
    assert verify_sat(row, "10")
    assert not verify_sat(row, "01")
    assert not verify_sat(row, "10 and 01")
    assert not verify_sat(row, "1")
    row["problem_type"] = "SATDP"
    assert verify_sat(row, r"\boxed{1}")
    assert not verify_sat(row, "0")
    row["dimacs"] = "p cnf 1 2\n1 0\n-1 0\n"
    assert verify_sat(row, "0")


def test_sweep_keeps_one_response_and_separates_gold(monkeypatch, model, tokenizer):
    from kpt import sweep

    calls = []

    def sample(policy, ordinary, budget):
        calls.append(ordinary)
        return torch.tensor([5, 6])

    monkeypatch.setattr(sweep, "generate", sample)
    variants = [PRIVILEGED, "one", "two"]
    out = sweep.sweep(model, tokenizer, [{"problem": "two"}], variants, [0.0, 0.004], 2)
    assert len(calls) == 1
    assert "selected" in out
    assert "raw_gain" not in out["budgets"][0.0]["variants"][0]
    gold = [{"problem": "two", "response": "one two"}]
    with pytest.raises(ValueError, match="only problem text"):
        sweep.sweep(model, tokenizer, gold, variants, [0.004], 2)
    post = sweep.sweep(model, tokenizer, gold, variants, [0.004], 2, posthoc=True)
    assert len(calls) == 1
    assert "selected" not in post
    assert "raw_gain" in post["budgets"][0.004]["variants"][0]
