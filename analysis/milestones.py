"""Audit paired EM at steps 335, 670 and 1005 and within-method changes.

Usage: python analysis/milestones.py [--check]. No generation or network I/O.
"""
import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import re

if __package__:
    from . import reproduce as rep
else:
    import reproduce as rep


STEPS = (335, 670, 1005)
METHODS = {"tips": "tips", "a1": "archived"}
OUT = Path(__file__).with_suffix(".json")


def retrieval(rows, method, metrics):
    """Counts of covered questions are available only in the evaluation summaries."""
    calls = [int(row[method + "_calls"]) for row in rows]
    n = sum(c > 0 for c in calls)
    source = metrics["retrieval"]
    result = dict(recorded_executed_query_count=sum(calls), searched_trajectory_count=n)
    for kind in ("full_top3", "visible"):
        field = kind + "_answer_string_coverage_"
        count = source[field + "count"]
        rep.require(type(count) is int and 0 <= count <= n, f"{method}: invalid {kind} count")
        result[field + "count"] = count
        result[field + "rate_search"] = count / n if n else None
    for key, value in result.items():
        rep.same(source[key], value, f"{method}: {key}")
    return result


def transition(before, after):
    """Paired change in EM for the same method. A gain means wrong then correct."""
    n = len(before)
    rep.require(n > 0 and n == len(after), "invalid transition lengths")
    counts = Counter(zip(before, after))
    rep.require(all(x in (0, 1) and y in (0, 1) for x, y in counts), "non-binary EM")
    gains, losses = counts[0, 1], counts[1, 0]
    return dict(n=n, retained_correct=counts[1, 1], retained_wrong=counts[0, 0],
                gained=gains, lost=losses, net_correct=gains - losses,
                delta_pp=100 * (gains - losses) / n,
                paired_bootstrap_percentile_95_pp=rep.bootstrap_95(gains, losses, n),
                mcnemar_exact_two_sided=rep.mcnemar(gains, losses))


def check_provenance(step, rows, report, run, ids, config):
    """Match reported trajectory fingerprints to the historical run register."""
    rep.require([row["source_id"] for row in rows] == ids, f"{step}: wrong question IDs or order")
    rep.same(report["tips"]["config"], config, f"{step}: different evaluation protocol")
    archived = report["archived"]
    series = [r for r in run["series"] if r["step"] == step]
    rep.same(len(series), 1, f"{step}: expected one historical A1 entry")
    record = series[0]
    rep.same(archived["run"], record["run"], f"{step}: historical A1 run")
    rep.same(archived["sha256"]["trajectories.jsonl"], record["sha256"],
             f"{step}: historical A1 trajectory hash")
    rep.same(len(rows), record["n"], f"{step}: historical A1 question count")
    rep.same(sum(float(r["a1"]) for r in rows), record["correct"], f"{step}: historical A1 hits")
    rep.same(sum(int(r["a1_calls"]) for r in rows), record["calls"], f"{step}: historical A1 calls")
    rep.require(report["tips"]["run"] != archived["run"], f"{step}: duplicate run names")
    for method, origin in METHODS.items():
        item = report[origin]
        rep.require(f"_step{step}_budget2_" in item["run"], f"{step}: wrong {method} run step")
        for name in ("trajectories.jsonl", "metrics.json", "manifest.json"):
            digest = item["sha256"][name]
            rep.require(re.fullmatch("[0-9a-f]{64}", digest), f"{step}: invalid {method} {name} hash")
            if step == STEPS[-1]:
                rep.same(digest, run["evaluation"][method][name], f"{step}: {method} {name} hash")


def generate():
    ids = rep.load_json("provenance/eval480.json")
    run = rep.load_json("provenance/run.json")
    final = rep.load_json("comparison.json")
    config = final["tips"]["config"]
    scores = {method: {} for method in METHODS}
    by_step = {}
    for step in STEPS:
        prefix = "" if step == STEPS[-1] else f"milestones/{step}/"
        report = rep.load_json(prefix + "comparison.json") if prefix else final
        rows = rep.table(prefix + "paired_480.csv")
        check_provenance(step, rows, report, run, ids, config)
        result = rep.paired(rows, report)
        for method, origin in METHODS.items():
            item = report[origin]
            scores[method][step] = [int(float(r[method])) for r in rows]
            result[method].update(run=item["run"], trajectory_sha256=item["sha256"]["trajectories.jsonl"],
                                  retrieval=retrieval(rows, method, item["metrics"]))
        by_step[str(step)] = result

    transitions, patterns = {}, {}
    for method, snapshots in scores.items():
        transitions[method] = {
            f"{a}_to_{b}": transition(snapshots[a], snapshots[b]) for a, b in combinations(STEPS, 2)
        }
        counts = Counter(zip(*(snapshots[s] for s in STEPS)))
        patterns[method] = {"".join(map(str, bits)): counts[bits]
                            for bits in product((0, 1), repeat=len(STEPS))}
    return {
        "steps": list(STEPS),
        "sample_hash": final["sample_hash"],
        "questions": len(ids),
        "notes": [
            "By step: TIPS minus historical A1 at the same step. Transitions: later minus earlier.",
            "Patterns use chronological EM bits (1 = correct). Each question appears at every step.",
            "EM and coverage are fractions. Coverage uses answer strings among searched questions "
            "from aggregate logs. Only search counts and EM can be reconstructed from these pairs.",
            "Hashes are compared as recorded. The original trajectories are not bundled.",
            "Exploratory comparisons. Intervals resample question pairs, not training seeds. "
            "P-values and intervals are unadjusted for multiple comparisons. No causal inference.",
        ],
        "by_step": by_step,
        "transitions": transitions,
        "patterns": patterns,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify existing output without writing")
    args = parser.parse_args(argv)
    try:
        text = json.dumps(generate(), indent=2, allow_nan=False) + "\n"
        if args.check:
            rep.require(OUT.read_text(encoding="utf-8") == text, "milestones.json differs")
        else:
            OUT.write_bytes(text.encode("utf-8"))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{OUT.name} {'verified' if args.check else 'written'} for steps {STEPS}.")


if __name__ == "__main__":
    main()
