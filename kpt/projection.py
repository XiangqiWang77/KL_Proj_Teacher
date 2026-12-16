"""Full-vocabulary KL projection for one unpadded response."""

import math

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

RADIUS = 0.004
BISECTIONS = 6


def _check(student: Tensor, proposal: Tensor, chunk_size: int) -> None:
    if student.ndim != 2 or student.shape != proposal.shape or not student.numel():
        raise ValueError("Expected two nonempty [response tokens, vocabulary] tensors")
    if student.device != proposal.device or not all(
        x.is_floating_point() for x in (student, proposal)
    ):
        raise ValueError("Logits must be floating point on the same device")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")


def _precision(x: Tensor) -> Tensor:
    return x if x.dtype == torch.float64 else x.float()


@torch.no_grad()
def log_target(student: Tensor, proposal: Tensor, alpha: Tensor) -> Tensor:
    """A scalar alpha shares the budget. A length-T vector implements the token control."""
    # Each log partition function is constant in v, so it cancels on normalization.
    p = _precision(student)
    q = proposal.to(p.dtype)
    return torch.lerp(p, q, alpha.to(p).reshape(-1, 1)).log_softmax(-1)


def _kl(log_q: Tensor, log_p: Tensor) -> Tensor:
    return (log_q.exp() * (log_q - log_p)).sum(dim=-1)


@torch.no_grad()
def project(
    student: Tensor,
    proposal: Tensor,
    radius: float = RADIUS,
    *,
    tokenwise: bool = False,
    chunk_size: int = 128,
    iterations: int = BISECTIONS,
) -> Tensor:
    """Return the feasible lower endpoint, or exactly one for a feasible proposal."""
    _check(student, proposal, chunk_size)
    if radius < 0 or not math.isfinite(radius) or iterations < 1:
        raise ValueError("Use a finite nonnegative radius and at least one bisection")

    def divergence(a: Tensor) -> Tensor:
        # Chunk the vocabulary-sized work, never the response-level constraint.
        terms = []
        for start in range(0, len(student), chunk_size):
            sl = slice(start, start + chunk_size)
            x, y = student[sl], proposal[sl]
            log_q = log_target(x, y, a[sl] if tokenwise else a)
            terms.append(_kl(log_q, _precision(x).log_softmax(-1)))
        values = torch.cat(terms)
        return values if tokenwise else values.mean()

    shape = (len(student),) if tokenwise else ()
    hi = student.new_ones(shape, dtype=torch.float32)
    if radius == 0:
        return torch.zeros_like(hi)
    raw = divergence(hi)
    if not torch.isfinite(raw).all():
        raise ValueError("Projection requires finite logits with full vocabulary support")
    feasible = raw <= radius
    if feasible.all():
        return hi
    lo = feasible.to(hi.dtype)
    for _ in range(iterations):
        mid = (lo + hi) * 0.5
        fits = divergence(mid) <= radius
        lo = torch.where(fits, mid, lo)
        hi = torch.where(fits, hi, mid)
    return lo


def _pointwise(student: Tensor, proposal: Tensor, alpha: Tensor) -> Tensor:
    target = log_target(student, proposal, alpha)
    return _kl(target, _precision(student).log_softmax(-1))


def token_kl(
    student: Tensor,
    proposal: Tensor,
    alpha: Tensor,
    *,
    chunk_size: int = 128,
) -> Tensor:
    """Full-vocabulary KL per response position. Only the ordinary student receives gradients."""
    _check(student, proposal, chunk_size)
    if alpha.shape not in ((), (len(student),)) or not ((alpha >= 0) & (alpha <= 1)).all():
        raise ValueError("Expected a scalar or one coefficient per position in [0, 1]")
    losses = []
    # A single split joins gradients once, avoiding a full [T,V] scatter per slice.
    chunks = student.split(chunk_size)
    weights = alpha.detach().split(chunk_size) if alpha.ndim else [alpha.detach()] * len(chunks)
    for args in zip(chunks, proposal.detach().split(chunk_size), weights):
        if torch.is_grad_enabled() and student.requires_grad:
            # Rematerialize only the chunk's probability buffers during backward.
            values = checkpoint(
                _pointwise, *args, use_reentrant=False, preserve_rng_state=False
            )
        else:
            values = _pointwise(*args)
        losses.append(values)
    return torch.cat(losses)


def forward_kl(
    student: Tensor,
    proposal: Tensor,
    alpha: Tensor,
    *,
    clip_kl: float | None = None,
    chunk_size: int = 128,
    diagnostics: dict | None = None,
) -> Tensor:
    """Log achieved target KL before the pointwise cap, and fit the capped loss."""
    if clip_kl is not None and (clip_kl <= 0 or not math.isfinite(clip_kl)):
        raise ValueError("clip_kl must be finite and positive")
    values = token_kl(student, proposal, alpha, chunk_size=chunk_size)
    if diagnostics is not None:
        diagnostics["target_kl"] = values.detach().mean().item()
        diagnostics["alpha"] = alpha.detach().mean().item()
    return (values if clip_kl is None else values.clamp_max(clip_kl)).mean()
