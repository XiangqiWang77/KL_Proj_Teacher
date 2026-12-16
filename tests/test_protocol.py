import json

import pytest
import torch

from kpt import evaluate, probe, train
from kpt.audit import paired_margins
from kpt.data import Example, prepare, training_stream
from kpt.model import SAMPLING, adapt, generate, prompt_ids
from kpt.prompts import student_messages, teacher_messages
from kpt.protocol import TRAINING_RULES, check_pair


def test_reference_precedence_and_isolation(tmp_path):
    inputs = [
        {"question": "a", "level": 10, "r1_solution_2": "second", "r1_solution_1": "first"},
        {"question": "b", "level": 8, "reference_solution": "explicit", "solution": "fallback"},
        {"question": "c", "level": 9, "answer": 1},
        {"question": "d", "level": 9, "solution": r"Solution \boxed{3}", "answer": 2},
        {"question": "e", "level": 8, "solution": "  "},
        {"question": "f", "level": 10, "solution": "held out"},
    ]
    stream, _ = prepare(inputs, [{"problem": "f"}], 0)
    assert stream == [Example("a", "first"), Example("b", "explicit")]
    file = tmp_path / "old.jsonl"
    for row in [{"problem": "a"}, {"problem": "a", "reference_solution": ""}]:
        file.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="reference_solution"):
            training_stream(file)


@pytest.mark.parametrize("method", ["kpt", "opsd"])
def test_actual_inputs_per_problem(model, tokenizer, monkeypatch, method):
    model = adapt(model)
    optimizer = torch.optim.AdamW(model.parameters())
    examples = [Example("one", "21"), Example("two", "22")]
    sampled, scores = [], []
    original = train.score

    def sample(policy, prompt, budget):
        sampled.append((prompt.tolist(), budget))
        return torch.tensor([8, 9])

    def capture(policy, prompt, response):
        scores.append((prompt.tolist(), response.tolist(), torch.is_grad_enabled()))
        return original(policy, prompt, response)

    monkeypatch.setattr(train, "generate", sample)
    monkeypatch.setattr(train, "score", capture)
    train.update(
        model, tokenizer, optimizer, examples, train.Target(method), clip_kl=1.0, budget=10240
    )
    for i, e in enumerate(examples):
        x = prompt_ids(tokenizer, student_messages(e.problem), "cpu").tolist()
        z = prompt_ids(
            tokenizer, teacher_messages(e.problem, e.reference_solution), "cpu"
        ).tolist()
        assert sampled[i] == (x, 10240)
        assert scores[2 * i : 2 * i + 2] == [(z, [8, 9], False), (x, [8, 9], True)]
        assert tokenizer.convert_tokens_to_ids(e.reference_solution) not in x
        assert tokenizer.convert_tokens_to_ids(e.reference_solution) in z


def test_cannot_mix_legacy_and_corrected_training(tmp_path):
    for method in ("kpt", "opsd"):
        folder = tmp_path / method
        folder.mkdir()
        config = {"method": method, "steps": 1, "batch_size": 1, "max_new_tokens": 4}
        if method == "opsd":
            config["training_rules"] = TRAINING_RULES
        (folder / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="training_rules"):
        check_pair(tmp_path / "kpt", tmp_path / "opsd")


def test_budget_verifier_fails_closed(tmp_path):
    dirs = [tmp_path / method for method in ["opsd", "kpt"]]
    for d in dirs:
        d.mkdir()
        (d / "config.json").write_text(
            json.dumps({"method": d.name, "steps": 1, "batch_size": 1, "max_new_tokens": 10240})
        )
        (d / "rollouts.jsonl").write_text(
            json.dumps(
                {"step": 1, "index": 0, "max_new_tokens": 10240, "length": 4096, "stop": "eos"}
            )
        )
    report = check_pair(*dirs)
    assert report["opsd"]["length_stops"] == 0
    assert report["opsd"]["training_rule"] == "legacy_unversioned"
    log = dirs[0] / "rollouts.jsonl"
    log.write_text(log.read_text().replace("eos", "length"))
    with pytest.raises(ValueError, match="unexplained stop"):
        check_pair(*dirs)
    log.write_text(log.read_text().replace("10240", "4096"))
    with pytest.raises(ValueError, match="budget mismatch"):
        check_pair(*dirs)
    cfg = dirs[0] / "config.json"
    cfg.write_text(cfg.read_text().replace("10240", "4096"))
    with pytest.raises(ValueError, match="max_new_tokens"):
        check_pair(*dirs)


def test_effective_generation_settings(model, tokenizer, monkeypatch):
    configs = []

    def fake(**kwargs):
        assert kwargs["use_model_defaults"] is False
        configs.append(kwargs["generation_config"])
        return torch.cat([kwargs["input_ids"], torch.tensor([[5]])], dim=1)

    model.config.max_position_embeddings = 32768
    monkeypatch.setattr(model, "generate", fake)
    generate(model, torch.tensor([2]), 10240)
    assert configs[0].do_sample and configs[0].max_new_tokens == 10240
    assert all(getattr(configs[0], k) == v for k, v in SAMPLING.items())
    rows = [{"problem": "one", "answer": "2"}]
    stats = evaluate.evaluate(model, tokenizer, rows, task="math")
    assert stats["protocol"]["seed"] == 100 and stats["protocol"]["temperature"] == 0
    assert not configs[1].do_sample and configs[1].max_new_tokens == 10240
    evaluate.evaluate(model, tokenizer, rows, task="math", samples=8)
    assert len(configs) == 10 and all(c.do_sample for c in configs[2:])
    with pytest.raises(ValueError):
        evaluate.evaluate(model, tokenizer, rows, task="math", samples=8, decoding="greedy")


def test_candidate_pool_and_control():
    a, b = torch.tensor([3.0, 2.0, 1.0]), torch.tensor([1.0, 3.0, 2.0])
    assert probe.pool(a, b, 2) == [0, 1, 2]
    report = probe.compare_candidates(
        {0: 0, 1: 0, 2: 7}, {0: 1.0, 1: 3.0, 2: 1.1}, {0: 0.2, 1: 0.5, 2: 0.55}
    )
    assert report["winner"] == 2 and report["zero_pass_control"] == 0
    assert report["retention"] == 0.5 and report["control_retention"] == 0.2
    assert probe.compare_candidates({0: 0}, {0: 1.0}, {0: 1.0})["retention"] is None


def test_probe_reuses_prefixes_across_radii(model, tokenizer, monkeypatch):
    calls = []

    def fake(policy, ids, budget):
        calls.append(ids.tolist())
        return torch.full((budget,), 5)

    monkeypatch.setattr(probe, "generate", fake)
    result = list(
        probe.probe(
            model,
            tokenizer,
            {"problem": "one", "reference_solution": "22", "answer": "4"},
            k=2,
            positions=2,
            trials=8,
            budget=2,
            radii=[0.001, 0.004],
            seed=0,
        )
    )
    assert len(result) == 4 and result[0]["position"] == 0
    assert len(calls) == 1 + len(result[0]["candidates"]) * 8
    assert all(tokenizer.convert_tokens_to_ids("22") not in ids for ids in calls)


def test_paired_uncertainty():
    values = [0.1, 0.2, 0.3]
    same = paired_margins(values, values, repeats=100)
    assert same["paired_bootstrap_95"] == [0.0, 0.0] and same["two_sided_sign_flip_p"] == 1
    greater = paired_margins([x + 1 for x in values], values, repeats=250)
    assert greater["paired_bootstrap_95"] == pytest.approx([1.0, 1.0])
    with pytest.raises(ValueError):
        paired_margins(values, values[:-1])


def test_blinding_and_agreement():
    from kpt.blind import packets, summarize

    items = [{"id": i, "prompt": "p", "kpt": "x", "opsd": "y", "base": "z"} for i in range(3)]
    key, sheets = packets(items, 101)
    for sheet in sheets:
        assert len(sheet) == 6
        for row in sheet:
            assert set(row) == {"id", "prompt", "A", "B", "vote"}
            row["vote"] = (
                "tie" if "z" in (row["A"], row["B"]) else ("A" if row["A"] == "x" else "B")
            )
    summary = summarize(key, sheets)
    assert summary["base"]["majority"] == {"tie": 3}
    assert summary["opsd"]["votes"] == {"win": 9}
    assert summary["opsd"]["fleiss_kappa"] is None
    with pytest.raises(ValueError):
        summarize(key, [sheets[0]] * 3)


def test_episode_windows_and_rewards(tmp_path):
    from kpt.protocol import digest, episode_metrics

    (tmp_path / "config.json").write_text(
        json.dumps({"steps": 9, "batch_size": 1, "record_diagnostics": True})
    )
    lines = [
        json.dumps(
            {
                "step": step,
                "length": step,
                "index": 0,
                "sampled_nll": 0.2,
                "problem_hash": digest("p"),
                "completion": r"\boxed{1}",
            }
        )
        for step in range(1, 10)
    ]
    (tmp_path / "rollouts.jsonl").write_text("\n".join(lines))
    metrics = episode_metrics(tmp_path, list(range(1, 10)), {digest("p"): "1"})
    assert "trailing_8" not in metrics[6]
    assert metrics[7]["trailing_8"]["mean_length"] == 4.5
    assert metrics[8]["trailing_8"]["reward"] == 1.0
    with pytest.raises(ValueError):
        episode_metrics(tmp_path, [3, 6, 8])


def test_paired_questions_and_seed_protocols():
    pytest.importorskip("scipy")
    from kpt.compare import compare

    def report(method, hits, train=1, seed=100, decoding="greedy"):
        return {
            "method": method,
            "training_seed": train,
            "checkpoint": method + str(train),
            "protocol": {"task": "math", "samples": 1, "seed": seed, "decoding": decoding},
            "train_protocol": "a",
            "step": "final",
            "backbone": "shared",
            "query_hashes": list(range(4)),
            "correct": [i < hits for i in range(4)],
        }

    a, b = report("kpt", 4), report("opsd", 1)
    assert compare([a], [b], "single")["exact_mcnemar_p"] == 0.25
    with pytest.raises(ValueError, match="ordered"):
        compare([a], [dict(b, query_hashes=[2, 1, 0, 3])], "single")
    with pytest.raises(ValueError, match="sampling"):
        compare([a, a], [b, b], "decoding")
    training = compare(
        [a, report("kpt", 2, train=3)], [b, report("opsd", 2, train=3)], "training"
    )
    assert training["kpt_mean_pct"] == 75.0
    first = [report("kpt", i, seed=i, decoding="sampled") for i in range(1, 4)]
    second = [report("opsd", i, seed=i, decoding="sampled") for i in range(1, 4)]
    assert compare(first, second, "decoding")["two_sided_welch_p"] == 1
    first[1]["checkpoint"] = "changed"
    with pytest.raises(ValueError, match="fixed"):
        compare(first, second, "decoding")
