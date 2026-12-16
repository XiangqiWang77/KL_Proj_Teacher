import copy

import pytest
import torch
from peft import PeftModel

from kpt.data import Example
from kpt.model import adapt, prompt_ids, score
from kpt.prompts import student_messages, teacher_messages
from kpt.train import Target, update

EXAMPLES = [Example("one", "first 7"), Example("two", "second 8")]


@pytest.mark.parametrize("method", ["opsd", "kpt"])
def test_teacher_policy_across_updates(monkeypatch, model, tokenizer, method):
    from kpt import train

    policy = adapt(model)
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.02)
    sample = torch.tensor([6, 2, 3, 1])
    # Hold the sampled prefix fixed to isolate changes in the scoring weights.
    monkeypatch.setattr(train, "generate", lambda *args: sample)
    views = []

    def capture(policy, prompt, response):
        logits = score(policy, prompt, response)
        views.append(logits.detach().clone())
        return logits

    monkeypatch.setattr(train, "score", capture)
    cap = 1e-4
    for step in range(2):
        # Start with a loose cap so both methods take a nonzero first step.
        stats = update(
            policy,
            tokenizer,
            opt,
            EXAMPLES[:1],
            Target(method),
            budget=4,
            clip_kl=1.0 if step == 0 else cap,
            chunk_size=2,
        )
    t0, s0, t1, s1 = views
    assert not torch.allclose(s0, s1)
    assert all(p.requires_grad for p in params)
    if method == "opsd":
        torch.testing.assert_close(t0, t1, rtol=0, atol=0)
        log_q = t0.log_softmax(-1)
        terms = log_q.exp() * (log_q - s1.log_softmax(-1))
        assert (terms.sum(-1) > cap).any()
        expected = terms.clamp_max(cap).sum(-1).mean()
        assert stats["loss"] == pytest.approx(expected.item(), abs=1e-7)
    else:
        assert not torch.allclose(t0, t1)
        assert stats["loss"] <= cap + 1e-7


def test_shift_matches_separate_next_token_forwards(model, tokenizer):
    response = torch.tensor([4, 2, 1, 7])
    for messages in (student_messages("one"), teacher_messages("one", "solution 7")):
        prompt = prompt_ids(tokenizer, messages, "cpu")
        actual = score(model, prompt, response)
        expected = torch.stack(
            [
                model(torch.cat([prompt, response[:i]])[None]).logits[0, -1]
                for i in range(len(response))
            ]
        )
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("method", ["kpt", "opsd"])
def test_online_lora_and_reload(model, tokenizer, method, tmp_path):
    base = copy.deepcopy(model)
    policy = adapt(model)
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=2e-5)
    for _ in range(2):
        before = {k: p.clone() for k, p in policy.named_parameters() if "lora_B" in k}
        stats = update(
            policy,
            tokenizer,
            opt,
            EXAMPLES,
            Target(method),
            budget=4,
            clip_kl=1,
            chunk_size=3,
        )
        assert stats["tokens"] == 8
        assert 0 < stats["alpha"] <= 1 and stats["loss"] > 0
        assert any(
            not torch.equal(before[k], p) for k, p in policy.named_parameters() if k in before
        )
        assert all(p.grad is None for p in policy.parameters() if not p.requires_grad)
    policy.save_pretrained(tmp_path, save_embedding_layers=False)
    loaded = PeftModel.from_pretrained(base, tmp_path).eval()
    ids = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(policy(ids).logits, loaded(ids).logits)


def test_equal_response_weights_and_shared_snapshot(monkeypatch, model, tokenizer):
    from kpt import train
    from kpt.projection import forward_kl

    policy = adapt(model)
    opt = torch.optim.SGD([p for p in policy.parameters() if p.requires_grad], lr=0.1)
    samples = [torch.tensor([7]), torch.tensor([6, 2, 3, 1])]
    expected = []
    for example, response in zip(EXAMPLES, samples):
        x = prompt_ids(tokenizer, student_messages(example.problem), "cpu")
        z = prompt_ids(
            tokenizer, teacher_messages(example.problem, example.reference_solution), "cpu"
        )
        expected.append(
            forward_kl(
                score(policy, x, response),
                score(policy, z, response),
                torch.tensor(1.0),
                clip_kl=1.0,
            )
        )
    expected_loss = torch.stack(expected).mean()
    expected_loss.backward()
    expected_grad = [p.grad.clone() for p in policy.parameters() if p.requires_grad]

    calls = []

    def sample(policy, prompt, budget):
        assert 4 not in prompt  # The synthetic tokenizer assigns ID 4 to the system role.
        response = samples[len(calls)]
        calls.append(prompt)
        return response

    monkeypatch.setattr(train, "generate", sample)
    stats = update(policy, tokenizer, opt, EXAMPLES, Target("opsd"), budget=4, clip_kl=1.0)
    assert len(calls) == 2
    assert stats["loss"] == pytest.approx(expected_loss.item())
    grads = [p.grad for p in policy.parameters() if p.requires_grad]
    for actual, reference in zip(grads, expected_grad, strict=True):
        torch.testing.assert_close(actual, reference)
