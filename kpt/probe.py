"""Estimate candidate utility on sampled student prefixes using verified continuations."""

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import set_seed

from .answers import math_correct
from .audit import measure
from .data import problem, rows
from .evaluate import final_text
from .model import TRAIN_BUDGET, generate, load_model, model_arguments, prompt_ids, score
from .projection import log_target
from .prompts import student_messages, teacher_messages


def pool(x, z, k):
    if not 1 <= k <= len(x):
        raise ValueError("Candidate k must be between 1 and vocabulary size")
    return sorted(set(x.topk(k).indices.tolist()) | set(z.topk(k).indices.tolist()))


def outcomes(model, tokenizer, prompt, prefix, token, answer, budget, trials):
    """Force a candidate, then sample only the remainder under the ordinary prompt."""
    forced = torch.cat([prefix, prefix.new_tensor([token])])
    remaining = budget - len(forced)
    eos = model.generation_config.eos_token_id
    terminators = [eos] if isinstance(eos, int) else (eos or [])
    if remaining <= 0 or token in terminators:
        return trials * int(math_correct(answer, final_text(tokenizer, forced)))
    context = torch.cat([prompt, forced])
    wins = 0
    for _ in range(trials):
        tail = generate(model, context, remaining)
        wins += int(math_correct(answer, final_text(tokenizer, torch.cat([forced, tail]))))
    return wins


def compare_candidates(counts, gains, projected):
    """Keep all candidates, including ties. Select the winner before inspecting gains."""
    winner = min(counts, key=lambda t: (-counts[t], t))
    controls = [t for t in counts if counts[t] == 0 < counts[winner] and gains[t] > 0]
    # Match on the proposal's log-probability increase within the same prefix.
    control = min(controls, key=lambda t: (abs(gains[t] - gains[winner]), t), default=None)
    valid = gains[winner] > 0 and counts[winner] > 0
    return {
        "winner": winner,
        "winner_ties": sum(s == counts[winner] for s in counts.values()),
        "retention": projected[winner] / gains[winner] if valid else None,
        "zero_pass_control": control if valid else None,
        "control_retention": projected[control] / gains[control]
        if valid and control is not None
        else None,
        "candidates": [
            {
                "token": t,
                "passes": counts[t],
                "raw_gain": gains[t],
                "projected_gain": projected[t],
            }
            for t in counts
        ],
    }


@torch.no_grad()
def probe(model, tokenizer, row, *, k, positions, trials, budget, radii, seed):
    """The candidate pool and verification outcomes stay fixed across radii."""
    if min(positions, trials, budget) < 1:
        raise ValueError("Expected positive positions, trials and budget")
    set_seed(seed)
    text = problem(row)
    ordinary = prompt_ids(tokenizer, student_messages(text), model.device)
    teacher = prompt_ids(
        tokenizer, teacher_messages(text, row["reference_solution"]), model.device
    )
    response = generate(model, ordinary, budget)
    student = score(model, ordinary, response)
    proposal = score(model, teacher, response)
    sites = sorted(
        random.Random(seed).sample(range(len(response)), min(positions, len(response)))
    )
    # Compute alpha and mean TV over the complete response before subsetting positions.
    shifts = {}
    for radius in radii:
        record = measure(student, proposal, radius)
        tv = record["raw"]["tv"]
        shifts[radius] = (record["alpha"], record["projected"]["tv"] / tv if tv > 0 else None)
    x, z = student[sites].float(), proposal[sites].float()
    del student, proposal
    log_p = x.log_softmax(-1)
    raw = z.log_softmax(-1) - log_p
    changes = {r: log_target(x, z, x.new_tensor(a)) - log_p for r, (a, _) in shifts.items()}
    for j, site in enumerate(sites):
        tokens = pool(x[j], z[j], k)
        counts = {
            t: outcomes(
                model,
                tokenizer,
                ordinary,
                response[:site],
                t,
                str(row["answer"]),
                budget,
                trials,
            )
            for t in tokens
        }
        gains = dict(zip(tokens, raw[j, tokens].tolist()))
        for radius, (alpha, movement) in shifts.items():
            projected = dict(zip(tokens, changes[radius][j, tokens].tolist()))
            yield {
                "position": site,
                "trials": trials,
                "radius": radius,
                "alpha": alpha,
                "movement_retained": movement,
                **compare_candidates(counts, gains, projected),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--candidate-k", type=int, required=True)
    parser.add_argument(
        "--positions", type=int, required=True, help="Sampled positions per response"
    )
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=TRAIN_BUDGET)
    parser.add_argument(
        "--radii", type=float, nargs="+", default=[0.001, 0.002, 0.004, 0.008, 0.016, 0.040]
    )
    args = parser.parse_args()
    model, tokenizer = load_model(args)
    for i, row in enumerate(rows(args.data)):
        for result in probe(
            model,
            tokenizer,
            row,
            k=args.candidate_k,
            positions=args.positions,
            trials=args.trials,
            budget=args.max_new_tokens,
            radii=args.radii,
            seed=(args.seed + i) % 2**32,
        ):
            print(json.dumps({"row": i, **result}), flush=True)


if __name__ == "__main__":
    main()
