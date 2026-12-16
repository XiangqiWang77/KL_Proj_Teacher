"""Evaluate all budgets and all instructions on the same frozen response prefixes."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import torch
from transformers import set_seed

from .audit import measure, prompt_variance, retention, select_radius
from .data import rows, training_stream
from .model import generate, load_model, model_arguments, prompt_ids, score
from .prompts import TEACHER_INSTRUCTION, student_messages, teacher_messages


@torch.no_grad()
def sweep(model, tokenizer, examples, instructions, radii, budget, *, posthoc=False):
    """Use ordinary rollouts for selection. Score supplied response tokens separately."""
    if len(set(instructions)) != len(instructions) or len(instructions) < 2:
        raise ValueError("Supply distinct scoring instructions, including at least one variant")
    if not radii or len(set(radii)) != len(radii):
        raise ValueError("Supply one or more distinct radii")
    model.eval()
    measurements = defaultdict(list)
    variance = defaultdict(list)
    for row in examples:
        if not posthoc and row.keys() != {"problem", "reference_solution"}:
            raise ValueError("Selection requires only problem and reference_solution")
        text = row["problem"]
        reference = row["reference_solution"]
        prompt = prompt_ids(tokenizer, student_messages(text), model.device)
        if posthoc:
            response = (
                tokenizer(row["response"], add_special_tokens=False, return_tensors="pt")
                .input_ids[0]
                .to(model.device)
            )
        else:
            response = generate(model, prompt, budget)
        p = score(model, prompt, response)
        for i, instruction in enumerate(instructions):
            privileged = prompt_ids(
                tokenizer,
                teacher_messages(text, reference, instruction=instruction),
                model.device,
            )
            q = score(model, privileged, response)
            for radius in radii:
                record = measure(p, q, radius, reference=response if posthoc else None)
                measurements[radius, i].append(record)
            del q
        del p
        for radius in radii:
            matched = [measurements[radius, i][-1] for i in range(len(instructions))]
            variance[radius].append(prompt_variance(matched))

    summaries = {}
    for radius in radii:
        variants = [retention(measurements[radius, i]) for i in range(len(instructions))]
        raw_var = fmean(x["raw"] for x in variance[radius])
        projected_var = fmean(x["projected"] for x in variance[radius])
        summaries[radius] = {
            "variants": variants,
            "variance_retained": projected_var / raw_var if raw_var else None,
            "active": sum(v["raw_kl"] > radius for v in variants),
        }
    output = {"budgets": summaries}
    if not posthoc:
        raw = [v["raw_kl"] for v in summaries[radii[0]]["variants"]]
        output["selected"] = select_radius(raw, radii) if min(raw) > min(radii) else None
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--variants",
        type=Path,
        required=True,
        help="JSON list of alternative teacher instructions following the same solution",
    )
    parser.add_argument(
        "--radii", nargs="+", type=float, default=[0.001, 0.002, 0.004, 0.008, 0.016, 0.04]
    )
    parser.add_argument("--max-new-tokens", type=int, default=10240)
    parser.add_argument(
        "--posthoc",
        action="store_true",
        help="Score supplied reference responses and skip selection",
    )
    args = parser.parse_args()
    variants = json.loads(args.variants.read_text(encoding="utf-8"))
    if not isinstance(variants, list) or not all(
        isinstance(x, str) and x.strip() for x in variants
    ):
        parser.error("Expected a list of nonempty instruction strings")
    set_seed(args.seed)
    model, tokenizer = load_model(args)
    if args.posthoc:
        examples = rows(args.data)
    else:
        examples = (vars(example) for example in training_stream(args.data))
    result = sweep(
        model,
        tokenizer,
        examples,
        [TEACHER_INSTRUCTION, *variants],
        args.radii,
        args.max_new_tokens,
        posthoc=args.posthoc,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
