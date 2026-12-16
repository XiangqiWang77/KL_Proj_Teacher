"""Fixed-prefix measurements. Reference tokens are used only for post-hoc audits."""

from collections.abc import Sequence
from statistics import fmean, stdev

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity

from .projection import RADIUS, log_target, project


def mean_sem(values: Sequence[float]) -> dict:
    """Compute the mean and standard error using the sample deviation across pairs."""
    if not values:
        raise ValueError("Expected at least one pair")
    return {
        "pairs": len(values),
        "mean": fmean(values),
        "sem": stdev(values) / len(values) ** 0.5 if len(values) > 1 else None,
    }


@torch.no_grad()
def sequence_score(logits: Tensor, ids: Tensor, chunk_size: int = 128) -> float:
    """Length-normalized log probability of the recorded response."""
    if logits.ndim != 2 or ids.shape != (len(logits),) or not len(ids):
        raise ValueError("Expected one next-token logit vector per response token")
    terms = []
    for x, y in zip(logits.split(chunk_size), ids.split(chunk_size)):
        terms.append(x.float().log_softmax(-1).gather(-1, y[:, None]))
    return torch.cat(terms).mean().item()


@torch.no_grad()
def measure(
    student: Tensor,
    proposal: Tensor,
    radius: float = RADIUS,
    *,
    reference: Tensor | None = None,
    chunk_size: int = 128,
) -> dict:
    """Compare movement and optional reference gains on a single fixed response."""
    a = project(student, proposal, radius, chunk_size=chunk_size)
    if reference is not None and reference.shape != (len(student),):
        raise ValueError("Expected one reference token per prefix")
    # Compare means before forming ratios, so low-movement positions do not dominate.
    stats = {}
    for name, alpha in (("raw", torch.ones_like(a)), ("projected", a)):
        terms = []
        for start in range(0, len(student), chunk_size):
            sl = slice(start, start + chunk_size)
            p = student[sl].float().log_softmax(-1)
            q = log_target(student[sl], proposal[sl], alpha)
            delta = q - p
            values = [(q.exp() * delta).sum(-1), (q.exp() - p.exp()).abs().sum(-1) / 2]
            if reference is not None:
                values.append(delta.gather(1, reference[sl, None]).squeeze(-1))
            terms.append(torch.stack(values, dim=-1))
        stats[name] = dict(zip(("kl", "tv", "gain"), torch.cat(terms).mean(0).tolist()))
    return {"tokens": len(student), "alpha": a.item(), **stats}


def retention(records: Sequence[dict]) -> dict:
    """Pool the audit over prefixes before dividing projected means by raw means."""
    if not records:
        raise ValueError("Empty audit")
    n = sum(r["tokens"] for r in records)
    output = {"alpha": sum(r["alpha"] * r["tokens"] for r in records) / n}
    for key in records[0]["raw"]:
        for view in ("projected", "raw"):
            output[f"{view}_{key}"] = sum(r[view][key] * r["tokens"] for r in records) / n
        den = output[f"raw_{key}"]
        output[f"{key}_retained"] = output[f"projected_{key}"] / den if den > 0 else None
    return output


def prompt_variance(records: Sequence[dict]) -> dict:
    """Population variance across equivalent instructions on the *same* prefixes."""
    if len(records) < 2 or len({r["tokens"] for r in records}) != 1:
        raise ValueError("Supply at least two matched prompt variants")
    return {
        view: torch.tensor([r[view]["kl"] for r in records], dtype=torch.double)
        .var(correction=0)
        .item()
        for view in ("raw", "projected")
    }


def select_radius(
    raw_kl_by_variant: Sequence[float], grid=(0.001, 0.002, 0.004, 0.008, 0.016, 0.040)
) -> float:
    """Largest candidate binding for every supplied variant. No gold-token input."""
    feasible = [
        e
        for e in grid
        if e >= 0 and raw_kl_by_variant and all(kl > e for kl in raw_kl_by_variant)
    ]
    if not feasible:
        raise ValueError("No radius binds for all variants")
    return max(feasible)


@torch.no_grad()
def style_distance(adapted: Tensor, base: Tensor) -> float:
    """One embedding from the same style encoder per matched prompt and policy."""
    if adapted.ndim != 2 or adapted.shape != base.shape or not len(base):
        raise ValueError("Expected paired [examples, features] embeddings")
    return (1 - cosine_similarity(adapted.float(), base.float(), dim=-1)).mean().item()


def trailing_style(episodes: Sequence[float], window: int = 8) -> list[float]:
    if window < 1:
        raise ValueError("Window must be positive")
    return [fmean(episodes[i - window : i]) for i in range(window, len(episodes) + 1)]


@torch.no_grad()
def policy_drift(current: Tensor, initial: Tensor, chunk_size: int = 128) -> dict:
    """KL(current || initial) and entropy retention on identical prefixes."""
    if current.shape != initial.shape or current.ndim != 2 or not len(current):
        raise ValueError("Expected aligned nonempty logits")
    terms = []
    for x, y in zip(current.split(chunk_size), initial.split(chunk_size)):
        p, q = x.float().log_softmax(-1), y.float().log_softmax(-1)
        terms.append(
            torch.stack(
                [(p.exp() * (p - q)).sum(-1), -(p.exp() * p).sum(-1), -(q.exp() * q).sum(-1)],
                -1,
            )
        )
    kl, entropy, start = torch.cat(terms).mean(0).tolist()
    return {"kl": kl, "entropy": entropy, "entropy_ratio": entropy / start if start else None}


def paired_margins(
    first: Sequence[float], second: Sequence[float], *, seed: int = 100, repeats: int = 10_000
) -> dict:
    """Resample aligned Arena pairs. The signed contrast is first minus second."""
    import numpy as np

    if len(first) != len(second) or len(first) < 2 or repeats < 1:
        raise ValueError("Expected at least two matched pairs and positive repeats")
    diff = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    if not np.isfinite(diff).all():
        raise ValueError("Nonfinite margins")
    observed = diff.mean()
    bootstrap, randomization = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    ]
    means = []
    extreme = 0
    # Bound memory even for very large collections of preference pairs.
    batch = max(1, min(256, 1_000_000 // len(diff)))
    for offset in range(0, repeats, batch):
        shape = min(batch, repeats - offset), len(diff)
        means.extend(bootstrap.choice(diff, size=shape).mean(axis=1))
        flipped = (randomization.choice([-1.0, 1.0], size=shape) * diff).mean(axis=1)
        extreme += int((np.abs(flipped) >= abs(observed)).sum())
    return {
        "first": mean_sem(first),
        "second": mean_sem(second),
        "pairs": len(diff),
        "mean_difference": float(observed),
        "paired_bootstrap_95": np.quantile(means, [0.025, 0.975]).tolist(),
        "two_sided_sign_flip_p": (extreme + 1) / (repeats + 1),
        "seed": seed,
        "replicates": repeats,
    }
