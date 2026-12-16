"""Held-out evaluation of a base model or a saved LoRA adapter."""

import argparse
import gc
import importlib
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import set_seed

from .answers import math_correct
from .audit import mean_sem, paired_margins, sequence_score
from .data import problem, rows
from .model import SAMPLING, generate, load_model, model_arguments, prompt_ids, score
from .prompts import MATH_BUDGET, math_messages
from .sat import sat_messages, verify_sat


def _messages(row: dict) -> list[dict]:
    if "messages" in row:
        return row["messages"]
    return [{"role": "user", "content": row["prompt"]}]


@torch.no_grad()
def preference_margin(model, tokenizer, row: dict) -> float:
    prompt = prompt_ids(tokenizer, _messages(row), model.device)

    def likelihood(text: str) -> float:
        ids = (
            tokenizer(text, add_special_tokens=False, return_tensors="pt")
            .input_ids[0]
            .to(model.device)
        )
        return sequence_score(score(model, prompt, ids), ids)

    return likelihood(row["preferred"]) - likelihood(row["rejected"])


def final_text(tokenizer, ids: torch.Tensor) -> str:
    """Keep a final channel if present. Never count an answer from unfinished reasoning."""
    raw = tokenizer.decode(ids, skip_special_tokens=False)
    if "<|channel|>" in raw:
        return (
            raw.rpartition("<|channel|>final<|message|>")[2].split("<|return|>")[0]
            if "<|channel|>final<|message|>" in raw
            else ""
        )
    if "<think>" in raw and "</think>" not in raw:
        return ""
    if "</think>" in raw:
        return raw.rsplit("</think>", 1)[1].split("<|im_end|>")[0].strip()
    return tokenizer.decode(ids, skip_special_tokens=True).strip()


def _verifier(spec: str):
    module, name = spec.split(":", 1)
    return getattr(importlib.import_module(module), name)


@torch.no_grad()
def evaluate(
    model,
    tokenizer,
    records,
    *,
    task: str,
    seed: int = 100,
    budget: int = MATH_BUDGET,
    decoding: str | None = None,
    samples: int = 1,
    verifier=None,
) -> dict:
    model.eval()
    if task == "preference":
        return mean_sem([preference_margin(model, tokenizer, row) for row in records])

    decoding = decoding or ("sampled" if samples == 8 else "greedy")
    if decoding not in {"greedy", "sampled"} or samples not in {1, 8}:
        raise ValueError("Unsupported generation protocol")
    greedy = decoding == "greedy"
    if (samples > 1 and greedy) or (task != "math" and not greedy):
        raise ValueError("Pass@8 requires sampling. Only math supports sampled audits.")
    set_seed(seed)
    solved = caps = tokens = n = 0
    for i, row in enumerate(records):
        if task == "math":
            messages = math_messages(problem(row), budget)
        elif task == "satquest":
            messages = sat_messages(row)
        else:
            messages = _messages(row)
        ids = prompt_ids(tokenizer, messages, model.device)
        passed = False
        for draw in range(samples):
            # Changing completion lengths does not change the next query's seed.
            if not greedy:
                set_seed((seed + i + draw * 1_000_003) % 2**32)
            response = generate(model, ids, budget, greedy=greedy)
            answer = final_text(tokenizer, response)
            caps += int(len(response) == budget)
            tokens += len(response)
            if task == "math":
                valid = math_correct(str(row["answer"]), answer)
            elif task == "satquest":
                valid = verify_sat(row, answer)
            else:
                valid = bool(answer) and verifier(row, answer)
            passed |= bool(valid)
        solved += int(passed)
        n += 1
    if not n:
        raise ValueError("Empty evaluation stream")
    return {
        "protocol": {
            "task": task,
            "decoding": decoding,
            "seed": seed,
            "samples": samples,
            "max_new_tokens": budget,
            "do_sample": not greedy,
            **({"temperature": 0.0} if greedy else SAMPLING),
        },
        "questions": n,
        f"pass@{samples}": solved / n,
        "cap_rate": caps / (n * samples),
        "mean_tokens": tokens / (n * samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser, default_seed=100)
    parser.add_argument(
        "--decoding",
        choices=("greedy", "sampled"),
        help="Greedy by default. Pass@8 uses sampling.",
    )
    parser.add_argument(
        "--compare-adapter",
        type=Path,
        help="For paired preference analysis, subtract this adapter's margins",
    )
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--adapter", type=Path, help="Omit for the unadapted model")
    parser.add_argument(
        "--task", required=True, choices=("math", "preference", "satquest", "logic", "code")
    )
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=MATH_BUDGET)
    parser.add_argument("--samples", choices=(1, 8), default=1, type=int)
    parser.add_argument(
        "--verifier", help="Trusted benchmark wrapper module:function(row, completion)"
    )
    args = parser.parse_args()
    if args.task in {"logic", "code"} and not args.verifier:
        parser.error("Supply the benchmark-specific --verifier")
    if args.task != "math" and args.samples != 1:
        parser.error("Multiple samples are supported for math only")
    if args.decoding == "greedy" and args.samples > 1:
        parser.error("Pass@8 requires sampled decoding")
    if args.decoding == "sampled" and args.task != "math":
        parser.error("Sampled decoding is a separate math audit")
    if args.compare_adapter and args.task != "preference":
        parser.error("--compare-adapter requires --task preference")
    verify = _verifier(args.verifier) if args.verifier else None
    if args.compare_adapter:
        pairs = list(rows(args.data))

        def score_all(adapter):
            model, tokenizer = load_model(args)
            if adapter:
                model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
            model.eval()
            return [preference_margin(model, tokenizer, row) for row in pairs]

        first = score_all(args.adapter)
        gc.collect()
        second = score_all(args.compare_adapter)
        print(
            json.dumps(paired_margins(first, second, seed=args.seed, repeats=args.replicates))
        )
        return
    set_seed(args.seed)
    model, tokenizer = load_model(args)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    result = evaluate(
        model,
        tokenizer,
        rows(args.data),
        task=args.task,
        seed=args.seed,
        samples=args.samples,
        decoding=args.decoding,
        budget=args.max_new_tokens,
        verifier=verify,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
