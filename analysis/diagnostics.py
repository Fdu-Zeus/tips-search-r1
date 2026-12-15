"""Reconcile the 480 paired labels and tabulate retrieval diagnostics offline.

Each analysis uses the binary indicators exported by the evaluator. The release
does not contain the underlying texts, so we cannot recompute the indicators.
Run python analysis/diagnostics.py [--check] from the repository root.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from .reproduce import load_json, paired, require, same, table
else:
    from reproduce import load_json, paired, require, same, table


METHODS = {"tips": "tips", "a1": "archived"}
FLAGS = ("tips_em", "a1_em", "tips_visible", "a1_visible", "tips_full",
         "a1_full", "same_query", "same_top3_ordered")
OUT = Path(__file__).with_suffix(".json")


def validate(raw, pairs, report):
    """Check identities and per-question labels before aggregating any partitions."""
    same(len(raw), len(pairs), "diagnostic row count")
    rows = []
    for source, pair in zip(raw, pairs):
        qid = pair["source_id"]
        same(source["source_id"], qid, "diagnostic question ID or order")
        row = {k: int(source[k]) for k in FLAGS + ("tips_turns", "a1_turns", "shared_top3")}
        for flag in FLAGS:
            require(row[flag] in (0, 1), f"{qid}: invalid {flag}")
        for method in METHODS:
            same(row[method + "_em"], float(pair[method]), f"{qid}: {method} EM")
            same(int(pair[method + "_calls"]), 1, f"{qid}: {method} searches")
            require(row[method + "_turns"] > 0, f"{qid}: invalid {method} turns")
        require(row["shared_top3"] in range(4), f"{qid}: invalid shared_top3")
        if row["same_top3_ordered"]:
            same(row["shared_top3"], 3, f"{qid}: identical top 3")
        rows.append(row)

    # Reuse sample hash, score, search-count and comparison checks.
    paired(pairs, report)
    n = len(rows)
    for method, key in METHODS.items():
        metrics = report[key]["metrics"]
        retrieval = metrics["retrieval"]
        same(retrieval["searched_trajectory_count"], n, method + " searched")
        same(sum(r[method + "_turns"] for r in rows) / n, metrics["avg_turns"], method + " turns")
        for kind, prefix in [("full", "full_top3"), ("visible", "visible")]:
            hits = sum(r[f"{method}_{kind}"] for r in rows)
            field = prefix + "_answer_string_coverage_"
            same(hits, retrieval[field + "count"], f"{method} {kind} coverage")
            same(hits / n, retrieval[field + "rate_search"], f"{method} {kind} rate")
    return rows


def score(rows):
    """EM fractions use the same denominator on both sides of each pair."""
    counts = Counter((r["tips_em"], r["a1_em"]) for r in rows)
    wins, losses = counts[1, 0], counts[0, 1]
    n = sum(counts.values())
    tips, a1 = counts[1, 1] + wins, counts[1, 1] + losses
    return dict(n=n, tips_correct=tips, a1_correct=a1, tips_em=tips / n if n else None,
                a1_em=a1 / n if n else None, both=counts[1, 1], neither=counts[0, 0],
                tips_only=wins, a1_only=losses, net_correct=wins - losses,
                delta_pp=100 * (wins - losses) / n if n else None)


def conditional(rows, method):
    """Each method uses its own coverage labels, so its denominators may differ."""
    transitions = Counter((r[method + "_full"], r[method + "_visible"]) for r in rows)
    result = {
        "turns": dict(sorted(Counter(str(r[method + "_turns"]) for r in rows).items())),
        "full_to_visible": dict(retained=transitions[1, 1], lost=transitions[1, 0],
                                gained=transitions[0, 1], absent_in_both=transitions[0, 0]),
    }
    for kind in ("full", "visible"):
        result[kind] = {}
        for flag, label in [(1, "covered"), (0, "uncovered")]:
            scores = [r[method + "_em"] for r in rows if r[f"{method}_{kind}"] == flag]
            n, hits = len(scores), sum(scores)
            result[kind][label] = dict(n=n, fraction=n / len(rows), correct=hits,
                                      em=hits / n if n else None)
    return result


def summarize(rows):
    def by(field):
        return {label: score(r for r in rows if r[field] == value)
                for label, value in [("same", 1), ("different", 0)]}

    shared = sum(r["shared_top3"] for r in rows)
    return {
        "scope": "Paired question-level indicators, TIPS minus A1. EM is a fraction. "
                 "Coverage means an accepted answer string occurs. Evidence quality is unknown. "
                 "Subgroups are descriptive and overlap across partitions.",
        "all": score(rows),
        "visible": {
            label: score(r for r in rows if (r["tips_visible"], r["a1_visible"]) == bits)
            for label, bits in [("both", (1, 1)), ("tips_only", (1, 0)),
                                ("a1_only", (0, 1)), ("neither", (0, 0))]
        },
        "query": by("same_query"),
        "ordered_top3": by("same_top3_ordered"),
        "query_and_ordered_top3": {
            f"{q}_query_{t}_top3": score(r for r in rows if r["same_query"] == q_flag
                                         and r["same_top3_ordered"] == t_flag)
            for q, q_flag in [("same", 1), ("different", 0)]
            for t, t_flag in [("same", 1), ("different", 0)]
        },
        "shared_top3": {
            "total": shared,
            "mean_per_question": shared / len(rows),
            "by_count": {str(k): score(r for r in rows if r["shared_top3"] == k)
                         for k in range(4)},
            "order_only_changed": score(r for r in rows if r["shared_top3"] == 3
                                        and not r["same_top3_ordered"]),
        },
        "by_method": {m: conditional(rows, m) for m in METHODS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify diagnostics.json without writing")
    args = parser.parse_args()
    rows = validate(table("eval_diagnostics.csv"), table("paired_480.csv"),
                    load_json("comparison.json"))
    summary = summarize(rows)
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.check:
        require(OUT.read_text(encoding="utf-8") == text, "diagnostics.json differs")
    else:
        OUT.write_bytes(text.encode("utf-8"))
    print(f"{len(rows)} matched questions. {OUT.name} {'verified' if args.check else 'written'}.")


if __name__ == "__main__":
    main()
