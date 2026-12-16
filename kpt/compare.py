"""Question-level and run-level comparisons of matched math evaluation reports."""

import argparse
import json
from pathlib import Path
from statistics import fmean, stdev


def compare(first: list[dict], second: list[dict], axis: str) -> dict:
    from scipy.stats import binomtest, ttest_ind

    if not first or len(first) != len(second):
        raise ValueError("Supply matched lists of reports")
    if (axis == "single" and len(first) != 1) or (axis != "single" and len(first) < 2):
        raise ValueError("Use one pair for single or multiple run pairs for repeated tests")
    baseline = first[0]
    values = [[], []]
    for index, pair in enumerate(zip(first, second)):
        for side, report in enumerate(pair):
            protocol = report["protocol"]
            if protocol["task"] != "math" or protocol["samples"] != 1:
                raise ValueError("Expected math Acc@1 reports")
            if report["query_hashes"] != baseline["query_hashes"]:
                raise ValueError("Each run must use identical ordered questions and labels")
            if any(report[k] != baseline[k] for k in ("backbone", "step", "train_protocol")):
                raise ValueError("Different training settings, backbone or checkpoint step")
            settings = dict(protocol)
            other = dict(baseline["protocol"])
            if axis == "decoding":
                if settings["decoding"] != "sampled":
                    raise ValueError("Repeated decoding requires sampling")
                settings.pop("seed")
                other.pop("seed")
                if report["checkpoint"] != (first, second)[side][0]["checkpoint"]:
                    raise ValueError("Hold checkpoints fixed across decoding seeds")
            if settings != other or pair[0]["protocol"] != pair[1]["protocol"]:
                raise ValueError(f"Unmatched decoding settings at pair {index}")
            if report["method"] != ("kpt", "opsd")[side]:
                raise ValueError("Pass KPT reports first, OPSD second")
            decisions = report["correct"]
            if (
                not decisions
                or len(decisions) != len(report["query_hashes"])
                or not all(type(x) is bool for x in decisions)
            ):
                raise ValueError("Invalid per-question decisions")
            values[side].append(100 * fmean(decisions))
        if pair[0]["training_seed"] != pair[1]["training_seed"]:
            raise ValueError("Training seeds do not match across methods")

    if axis == "single":
        decisions = list(zip(first[0]["correct"], second[0]["correct"]))
        a = decisions.count((True, False))
        b = decisions.count((False, True))
        return {
            "questions": len(decisions),
            "kpt_only": a,
            "opsd_only": b,
            "exact_mcnemar_p": binomtest(a, a + b, p=0.5, alternative="two-sided").pvalue
            if a + b
            else 1.0,
        }
    seeds = [r["training_seed"] if axis == "training" else r["protocol"]["seed"] for r in first]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Each repeat requires a different seed on the selected axis")
    a, b = values
    pvalue = None
    if stdev(a) or stdev(b):
        pvalue = float(ttest_ind(a, b, equal_var=False, alternative="two-sided").pvalue)
    return {
        "axis": axis,
        "runs": len(seeds),
        "kpt_mean_pct": fmean(a),
        "opsd_mean_pct": fmean(b),
        "kpt_sd": stdev(a),
        "opsd_sd": stdev(b),
        "two_sided_welch_p": pvalue,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=["single", "training", "decoding"], required=True)
    parser.add_argument("--kpt", nargs="+", type=Path, required=True)
    parser.add_argument("--opsd", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    result = compare(
        [json.loads(p.read_text()) for p in args.kpt],
        [json.loads(p.read_text()) for p in args.opsd],
        args.axis,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
