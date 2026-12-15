"""Count groups with opposing retrieval credits in the committed 1,005 steps.

Use Python 3.9+ with three original run directories in chronological order,
or run from the final c600 directory with the original sibling layout. Only
turns/{step}.json is read. No parameters, generation or autograd are needed.

Grouping unit: (step, question). Each retrieval ordinal uses only trajectories
that executed that many searches. A group counts once if any one ordinal has
both signs beyond the same threshold. The recorded float32 process advantages
are checked against the logged deltas before use. No gradient or EM improvement
can be inferred from this statistic alone.
"""
import argparse
import json
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path

STAGES = ((1, 100), (101, 600), (601, 1005))
ALPHA = 0.015662371410197457
PRIMARY = 1e-6
SENSITIVITY = 1e-12


def directories(args):
    if args:
        if len(args) != 3:
            raise ValueError("Expected three run directories or none")
        return args
    last = Path.cwd()
    if last.name != "tips_grpo_b64_20261214_c600":
        raise ValueError("Supply three run directories or start in the final run")
    base = last.parents[2]
    return [
        base / "tips_search_r1/runs/tips_grpo_b64_20261212_v1",
        base / "tips_search_r1_perf/runs/tips_grpo_b64_20261213_c100",
        last,
    ]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def examine(group):
    """Return group-level counts and numeric examples, without identifiers."""
    require(len(group) == 5 and all(r["em"] in (0, 1) for r in group), "EM group")
    correct = sum(int(r["em"]) for r in group)
    category = {0: "all_wrong", 5: "all_correct"}.get(correct, "mixed")
    mean = correct / 5
    sd = math.sqrt(math.fsum((r["em"] - mean) ** 2 for r in group) / 4)
    require(len({r["phi"][0] for r in group}) == 1, "initial potential")
    counts = Counter(groups=1, correct_trajectories=correct)
    peers = [[], []]
    for row in group:
        z = (row["em"] - mean) / (sd + 1e-6)
        k = offset = 0
        for e in row["events"]:
            l, r, u = e["start"], e["end"], e["after"]
            require(l == offset and 0 <= l <= r <= u, "event span")
            offset = u
            counts["policy_tokens"] += r - l
            counts["observation_tokens"] += u - r
            if r == l:
                require(not e["http"], "empty retrieval action")
                continue
            b = e["process_advantage"]
            require(abs(e["outcome"] - z) < 1e-6, "EM advantage")
            require(e["advantage"] == f32(e["outcome"] + b), "combined advantage")
            if not sd:
                require(e["outcome"] == 0 and e["advantage"] == b, "uniform EM")
            if not e["http"]:
                require(b == 0, "credit outside an executed search")
                continue
            require(k < 2 and e["action"] == "search", "retrieval ordinal")
            delta = ALPHA * (row["phi"][k + 1] - row["phi"][k])
            require(math.isfinite(delta) and e["delta"] == delta, "scaled potential")
            peers[k].append(e)
            k += 1
            counts["queries"] += 1
            counts["nonzero_credit_tokens"] += (r - l) * (b != 0)
            counts["tokens_above_primary"] += (r - l) * (abs(b) > PRIMARY)
        require(len(row["phi"]) == k + 1, "state count")

    examples = {}
    for ordinal, events in enumerate(peers, 1):
        if not events:
            continue
        center = math.fsum(e["delta"] for e in events) / len(events)
        credit = [e["process_advantage"] for e in events]
        require(all(e["process_advantage"] == f32(e["delta"] - center)
                    for e in events), "centered credit")
        lo, hi = min(credit), max(credit)
        if lo < -SENSITIVITY and hi > SENSITIVITY:
            counts["opposing_sensitive"] = 1
        if lo < -PRIMARY and hi > PRIMARY:
            counts["opposing"] = 1
            counts[f"opposing_k{ordinal}"] = 1
            if not sd:
                examples[ordinal] = dict(em=int(mean), ordinal=ordinal,
                                         delta=[e["delta"] for e in events],
                                         credit=credit,
                                         advantage=[e["advantage"] for e in events])
    counts["with_search"] = int(bool(peers[0]))
    counts["with_peers"] = int(len(peers[0]) >= 2)
    counts["with_second_search"] = int(bool(peers[1]))
    counts["with_second_peers"] = int(len(peers[1]) >= 2)
    return category, counts, examples


def summarize(runs):
    totals = defaultdict(Counter)
    by_teacher = defaultdict(Counter)
    examples = {}
    for (first, last), run in zip(STAGES, runs):
        for step in range(first, last + 1):
            try:
                batch = json.loads((run / "turns" / f"{step}.json").read_bytes())
                grouped = defaultdict(list)
                for row in batch:
                    grouped[row["uid"]].append(row)
                require(len(grouped) == 64 and len(batch) == 320, "batch size")
                require(len({r["trajectory_id"] for r in batch}) == 320, "duplicate rollout")
                for group in grouped.values():
                    category, counts, candidates = examine(group)
                    totals["all"].update(counts)
                    totals[category].update(counts)
                    if category != "mixed":
                        totals["uniform"].update(counts)
                        version = (step - 1) // 200 * 200
                        by_teacher[version].update(counts)
                        # First qualifying group per outcome and ordinal in stored
                        # order, skipping only the zero-learning-rate first step.
                        if step > 1:
                            for ordinal, example in candidates.items():
                                key = (example["em"], ordinal)
                                examples.setdefault(key, {"step": step, **example})
            except (OSError, ValueError, IndexError, KeyError, TypeError, OverflowError) as exc:
                raise ValueError(f"Could not validate step {step} ({type(exc).__name__})") from None

    def complete(c):
        keys = ("groups", "correct_trajectories", "queries", "with_search", "with_peers",
                "with_second_search", "with_second_peers", "opposing", "opposing_sensitive",
                "opposing_k1", "opposing_k2", "policy_tokens", "observation_tokens",
                "nonzero_credit_tokens", "tokens_above_primary")
        require(c["opposing"] <= c["opposing_sensitive"] <= c["with_peers"] <= c["groups"],
                "group count mismatch")
        return {k: c[k] for k in keys}

    require(totals["all"]["groups"] == 1005 * 64, "incomplete run")
    return dict(steps=1005, trajectories=1005 * 64 * 5, alpha=ALPHA,
                primary_threshold=PRIMARY, sensitivity_threshold=SENSITIVITY,
                cohorts={k: complete(totals[k]) for k in
                         ("all", "uniform", "all_wrong", "all_correct", "mixed")},
                uniform_by_teacher={str(v): complete(c) for v, c in by_teacher.items()},
                examples=[examples[k] for k in sorted(examples)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*", help="v1, c100 and c600 run directories")
    result = summarize(directories(parser.parse_args().runs))
    print(json.dumps(result, indent=2, allow_nan=False))
