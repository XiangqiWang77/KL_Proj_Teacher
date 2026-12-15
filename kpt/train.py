"""On-policy training with matched KPT, OPSD and coefficient controls."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from transformers import set_seed

from .data import training_stream
from .model import (
    TARGET_MODULES,
    adapt,
    generate,
    load_model,
    model_arguments,
    prompt_ids,
    score,
)
from .projection import RADIUS, forward_kl, project
from .prompts import PRIVILEGED, training_messages


@dataclass(frozen=True)
class Target:
    method: str = "kpt"
    radius: float = RADIUS
    start: float | None = None
    end: float | None = None

    def __post_init__(self):
        if self.method not in {"kpt", "opsd", "tokenwise", "fixed", "linear"}:
            raise ValueError("Unknown method")
        if self.radius < 0 or not math.isfinite(self.radius):
            raise ValueError("Radius must be finite and nonnegative")
        for value, required in (
            (self.start, self.method in {"fixed", "linear"}),
            (self.end, self.method == "linear"),
        ):
            if (value is not None) != required or (required and not 0 <= value <= 1):
                raise ValueError(
                    "Use --alpha for fixed and --alpha plus --alpha-end for linear, in [0, 1]"
                )

    def coefficient(
        self, student: Tensor, proposal: Tensor, progress: float, chunk_size: int
    ) -> Tensor:
        if self.method in {"kpt", "tokenwise"}:
            return project(
                student,
                proposal,
                self.radius,
                tokenwise=self.method == "tokenwise",
                chunk_size=chunk_size,
            )
        value = 1.0
        if self.method == "fixed":
            value = self.start
        if self.method == "linear":
            value = (1 - progress) * self.start + progress * self.end
        return student.new_tensor(value, dtype=torch.float32)


def update(
    model,
    tokenizer,
    optimizer,
    problems: list[str],
    target: Target,
    *,
    clip_kl: float,
    budget: int,
    progress: float = 0.0,
    chunk_size: int = 128,
    grad_norm: float = 1.0,
    system: str = PRIVILEGED,
) -> dict:
    """One optimizer update. Weights stay fixed until all B responses contribute."""
    if not problems or not system.strip():
        raise ValueError("A nonempty batch and privileged instruction are required")
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=model.device)
    alpha_sum = torch.zeros_like(total_loss)
    tokens = 0
    for text in problems:
        ordinary = prompt_ids(tokenizer, training_messages(text), model.device)
        privileged = prompt_ids(tokenizer, training_messages(text, system), model.device)
        response = generate(model, ordinary, budget)
        with torch.no_grad():
            proposal = score(model, privileged, response)
        # These backbones have zero dropout. Training mode enables activation checkpointing.
        model.train()
        student = score(model, ordinary, response)
        alpha = target.coefficient(student, proposal, progress, chunk_size)
        loss = forward_kl(student, proposal, alpha, clip_kl=clip_kl, chunk_size=chunk_size)
        (loss / len(problems)).backward()
        total_loss += loss.detach() / len(problems)
        tokens += len(response)
        alpha_sum += alpha.expand(len(response)).sum()
        del proposal, student, loss

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_norm, error_if_nonfinite=True)
    optimizer.step()
    model.eval()
    return {"loss": total_loss.item(), "tokens": tokens, "alpha": alpha_sum.item() / tokens}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True, help="Number of optimizer updates")
    parser.add_argument("--batch-size", type=int, required=True, help="Responses per update")
    parser.add_argument(
        "--clip-kl", type=float, required=True, help="Per-token forward KL cap, nats"
    )
    parser.add_argument(
        "--save-steps", nargs="+", type=int, default=[], help="Additional checkpoint steps"
    )
    parser.add_argument(
        "--method", choices=["kpt", "opsd", "tokenwise", "fixed", "linear"], default="kpt"
    )
    parser.add_argument("--radius", type=float, default=RADIUS)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--alpha-end", type=float)
    parser.add_argument(
        "--system", default=PRIVILEGED, help="Scoring instruction for prompt controls"
    )
    parser.add_argument("--max-new-tokens", type=int, default=10240)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--scale", type=int, default=16)
    parser.add_argument("--modules", nargs="+", default=TARGET_MODULES)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--no-checkpointing", action="store_true", help="Disable activation checkpointing"
    )
    args = parser.parse_args()

    for value in (
        args.steps,
        args.batch_size,
        args.max_new_tokens,
        args.chunk_size,
        args.rank,
        args.scale,
        args.lr,
        args.grad_norm,
        args.clip_kl,
    ):
        if not math.isfinite(value) or value <= 0:
            parser.error(
                "Sizes, steps, optimization scales and KL cap must be finite and positive"
            )
    if any(not 1 <= i <= args.steps for i in args.save_steps):
        parser.error("Checkpoint steps must fall inside the training run")
    target = Target(args.method, args.radius, args.alpha, args.alpha_end)
    stream = training_stream(args.train)
    n = args.steps * args.batch_size
    if len(stream) < n:
        parser.error(f"Need {n} distinct problems, found {len(stream)}. No implicit repeats.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory to keep runs separate")

    set_seed(args.seed)
    base, tokenizer = load_model(args)
    if getattr(base.config, "attention_dropout", 0):
        parser.error("Matched scoring requires zero attention dropout")
    model = adapt(base, args.rank, args.scale, args.modules)
    if not args.no_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    for step in range(1, args.steps + 1):
        start = (step - 1) * args.batch_size
        stats = update(
            model,
            tokenizer,
            optimizer,
            stream[start : start + args.batch_size],
            target,
            clip_kl=args.clip_kl,
            budget=args.max_new_tokens,
            grad_norm=args.grad_norm,
            progress=(step - 1) / max(args.steps - 1, 1),
            chunk_size=args.chunk_size,
            system=args.system,
        )
        print(json.dumps({"step": step, **stats}), flush=True)
        if step == args.steps or step in args.save_steps:
            model.save_pretrained(args.output / f"step-{step}", safe_serialization=True)


if __name__ == "__main__":
    main()
