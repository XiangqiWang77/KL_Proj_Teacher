"""On-policy training with matched KPT, OPSD and coefficient controls."""

import argparse
import gc
import json
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from transformers import set_seed

from .audit import sequence_score
from .data import Example, training_stream
from .model import (
    TARGET_MODULES,
    TRAIN_BUDGET,
    adapt,
    generate,
    load_model,
    model_arguments,
    prompt_ids,
    score,
    stop_reason,
)
from .projection import RADIUS, forward_kl, project
from .prompts import student_messages, teacher_messages
from .protocol import TRAINING_RULES, check_pair, digest, protocol


@dataclass(frozen=True)
class Target:
    method: str = "kpt"
    radius: float = RADIUS
    start: float | None = None
    end: float | None = None

    def __post_init__(self):
        if self.method not in TRAINING_RULES:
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
    examples: list[Example],
    target: Target,
    *,
    clip_kl: float,
    budget: int,
    progress: float = 0.0,
    chunk_size: int = 128,
    grad_norm: float = 1.0,
    rollout_seed: int | None = None,
    diagnostics: bool = False,
) -> dict:
    """One optimizer update. Weights stay fixed until all B responses contribute."""
    if not examples:
        raise ValueError("Expected a nonempty batch")
    rule = TRAINING_RULES[target.method]
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=model.device)
    alpha_sum = torch.zeros_like(total_loss)
    tokens = 0
    rollouts = []
    for index, example in enumerate(examples):
        ordinary = prompt_ids(tokenizer, student_messages(example.problem), model.device)
        privileged = prompt_ids(
            tokenizer,
            teacher_messages(example.problem, example.reference_solution),
            model.device,
        )
        if rollout_seed is not None:
            set_seed((rollout_seed + index) % 2**32)
        response = generate(model, ordinary, budget)
        rollouts.append(
            {
                "index": index,
                "length": len(response),
                "max_new_tokens": budget,
                "stop": stop_reason(model, response, budget),
            }
        )
        # adapt() freezes the backbone and initializes bias-free LoRA to a no-op.
        # Disabling it recovers the initial policy even after many optimizer steps.
        model.eval()
        teacher = model.disable_adapter() if rule["teacher"] == "initial" else nullcontext()
        with torch.no_grad(), teacher:
            proposal = score(model, privileged, response)
        # These backbones have zero dropout. Training mode enables activation checkpointing.
        model.train()
        student = score(model, ordinary, response)
        alpha = target.coefficient(student, proposal, progress, chunk_size)
        loss = forward_kl(
            student,
            proposal,
            alpha,
            clip_kl=clip_kl,
            clip_scope=rule["clip_scope"],
            chunk_size=chunk_size,
            diagnostics=rollouts[-1],
        )
        if diagnostics:
            from .evaluate import final_text

            rollouts[-1].update(
                problem_hash=digest(example.problem),
                completion=final_text(tokenizer, response),
                sampled_nll=-sequence_score(student.detach(), response, chunk_size),
            )
        (loss / len(examples)).backward()
        total_loss += loss.detach() / len(examples)
        tokens += len(response)
        alpha_sum += alpha.expand(len(response)).sum()
        del proposal, student, loss

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_norm, error_if_nonfinite=True)
    optimizer.step()
    model.eval()
    return {
        "rollouts": rollouts,
        "loss": total_loss.item(),
        "tokens": tokens,
        "alpha": alpha_sum.item() / tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True, help="Number of optimizer updates")
    parser.add_argument("--batch-size", type=int, required=True, help="Responses per update")
    parser.add_argument(
        "--clip-kl",
        type=float,
        required=True,
        help="Forward KL cap in nats per vocabulary entry for OPSD, per position otherwise",
    )
    parser.add_argument(
        "--save-steps", nargs="+", type=int, default=[], help="Additional checkpoint steps"
    )
    parser.add_argument(
        "--method",
        choices=["matched", *TRAINING_RULES],
        default="kpt",
    )
    parser.add_argument("--radius", type=float, default=RADIUS)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--alpha-end", type=float)
    parser.add_argument("--max-new-tokens", type=int, default=TRAIN_BUDGET)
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
    parser.add_argument(
        "--record-diagnostics",
        action="store_true",
        help="Save local student completions and token NLL for offline verification",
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
    methods = ("kpt", "opsd") if args.method == "matched" else (args.method,)
    targets = [Target(m, args.radius, args.alpha, args.alpha_end) for m in methods]
    stream = training_stream(args.train)
    n = args.steps * args.batch_size
    if len(stream) < n:
        parser.error(f"Need {n} distinct problems, found {len(stream)}. No implicit repeats.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory to keep runs separate")

    for target in targets:
        output = args.output / target.method if args.method == "matched" else args.output
        run(args, target, stream[:n], output)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.method == "matched":
        print(json.dumps(check_pair(args.output / "kpt", args.output / "opsd")))


def run(args, target: Target, stream: list[Example], output: Path):
    set_seed(args.seed)
    base, tokenizer = load_model(args)
    if getattr(base.config, "attention_dropout", 0):
        raise ValueError("Matched scoring requires zero attention dropout")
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
    output.mkdir(parents=True, exist_ok=True)
    config = protocol(args, stream, model, tokenizer)
    config["method"] = target.method
    (output / "config.json").write_text(json.dumps(config, indent=2))
    with (output / "rollouts.jsonl").open("x") as log:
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
                rollout_seed=args.seed + start,
                diagnostics=args.record_diagnostics,
            )
            for record in stats.pop("rollouts"):
                print(json.dumps({"step": step, **record}), file=log)
            log.flush()
            print(json.dumps({"method": target.method, "step": step, **stats}), flush=True)
            if step == args.steps or step in args.save_steps:
                model.save_pretrained(output / f"step-{step}", safe_serialization=True)


if __name__ == "__main__":
    main()
