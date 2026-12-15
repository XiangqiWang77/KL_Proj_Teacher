import pytest
import torch

from kpt.projection import forward_kl, log_target, project
from kpt.train import Target


def test_shared_alpha_is_largest_feasible_six_step_grid_point():
    # Independent reference from probabilities, with a single large shift.
    x = torch.randn(7, 18, dtype=torch.double)
    z = x.clone()
    z[0, 2] += 5
    p, q = x.softmax(-1), z.softmax(-1)
    values = []
    for i in range(65):
        u = p ** (1 - i / 64) * q ** (i / 64)
        u /= u.sum(-1, keepdim=True)
        values.append((u * (u / p).log()).sum(-1))
    expected = max(i for i, v in enumerate(values) if v.mean() <= 0.004)
    assert 0 < expected < 64
    for chunk in [1, 3, 7, 128]:
        a = project(x, z, chunk_size=chunk)
        assert a.ndim == 0 and a.item() == expected / 64
        assert values[expected].max() > 0.004
    token = project(x, z, tokenwise=True, chunk_size=2)
    assert token[0] < a and (token[1:] == 1).all()


def test_endpoints_and_stability():
    x = torch.tensor([[900.0, 901.0, -500.0], [500, 500, 501]], dtype=torch.bfloat16)
    z = x.flip(-1)
    assert project(x, z, 0).item() == 0
    assert project(x, x).item() == 1
    assert project(x, z, 2000).item() == 1
    assert torch.equal(log_target(x, z, torch.tensor(0.0)), x.float().log_softmax(-1))
    assert torch.equal(log_target(x, z, torch.tensor(1.0)), z.float().log_softmax(-1))
    assert torch.isfinite(forward_kl(x, z, project(x, z)))
    with pytest.raises(ValueError):
        project(x, z, -1)
    with pytest.raises(ValueError):
        project(x, z[:1])


def test_forward_kl_detaches_both_target_views():
    x = torch.randn(5, 32, dtype=torch.double, requires_grad=True)
    z = torch.randn_like(x, requires_grad=True)
    a = torch.tensor(0.5, requires_grad=True)
    loss = forward_kl(x, z, a, chunk_size=2)
    loss.backward()
    q = (0.5 * (x + z)).softmax(-1)
    torch.testing.assert_close(x.grad, (x.softmax(-1) - q) / len(x))
    assert a.grad is None and z.grad is None
    torch.testing.assert_close(loss, (q * (q.log() - x.log_softmax(-1))).sum() / len(x))


def test_loss_clips_before_averaging():
    x = torch.zeros(2, 2, requires_grad=True)
    z = torch.tensor([[5.0, -5.0], [0.0, 0.1]])
    raw = forward_kl(x, z, torch.tensor(1.0), clip_kl=0.1)
    raw.backward()
    assert 0.05 < raw.item() < 0.1
    assert torch.equal(x.grad[0], torch.zeros(2))
    assert x.grad[1].abs().sum() > 0


def test_controls():
    x = torch.zeros(2, 3)
    z = torch.ones_like(x)
    assert Target("opsd").coefficient(x, z, 0.0, 1) == 1
    assert Target("linear", start=1.0, end=0.0).coefficient(x, z, 0.25, 1) == 0.75
    assert Target("fixed", start=0.5).coefficient(x, z, 1, 1) == 0.5
    with pytest.raises(ValueError):
        Target("linear")
