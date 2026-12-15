"""Recompute the published descriptive statistics. Python 3.9+, standard library only."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results"
ALPHA = 0.015662371410197457
STEPS = 1005
SIZE = 480


def require(test, message):
    # Keep integrity checks active even with python -O.
    if not test:
        raise ValueError(message)


def same(observed, expected, label):
    ok = (math.isclose(observed, expected, rel_tol=1e-10, abs_tol=1e-12)
          if isinstance(expected, float) else observed == expected)
    require(ok, f"{label}: {observed!r} != {expected!r}")


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def table(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def mcnemar(wins, losses):
    """Exact doubled smaller binomial tail under exchangeability of discordant pairs."""
    m = wins + losses
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, k) for k in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2**m)


def bootstrap_95(wins, losses, n):
    """Paired percentile interval, percentage points. Integrate the empirical law exactly.

    Each sampled question supplies one joint observation, with difference -1, 0, or +1.
    Coefficient j in (losses + ties*x + wins*x**2)**n counts samples with net j-n.
    Integer counts avoid both Monte Carlo noise and floating-point error in the CDF.
    """
    require(n > 0 and min(wins, losses, n - wins - losses) >= 0, "invalid pair counts")
    weights = (losses, n - wins - losses, wins)
    counts = [1]
    for _ in range(n):
        nxt = [0] * (len(counts) + 2)
        for j, count in enumerate(counts):
            for offset, weight in enumerate(weights):
                nxt[j + offset] += count * weight
        counts = nxt

    def percentile(numerator):  # first CDF value at or above numerator/40
        total = 0
        threshold = numerator * n**n
        for j, count in enumerate(counts):
            total += count
            if 40 * total >= threshold:
                return 100 * (j - n) / n
        raise ArithmeticError("bootstrap distribution lost mass")

    return [percentile(1), percentile(39)]


def paired(rows, report):
    ids = [r["source_id"] for r in rows]
    require(len(set(ids)) == len(ids) == SIZE and all(ids), "expected 480 unique question IDs")
    sample_hash = hashlib.sha256(json.dumps(ids, indent=2).encode("utf-8")).hexdigest()
    same(sample_hash, report["sample_hash"], "ordered question IDs")
    same(report["tips"]["config"], report["archived"]["config"], "recorded protocol fields")
    same(report["config_differences"], {}, "reported differences")
    config = report["tips"]["config"]
    require(config["budget"] == 2 and config["generation"]["do_sample"] is False
            and config["generation"]["n"] == 1, "expected greedy budget 2, one output")
    counts = Counter()
    for r in rows:
        x, y = float(r["tips"]), float(r["a1"])
        require(x in (0, 1) and y in (0, 1), f"non-binary score: {r['source_id']}")
        same(float(r["difference"]), x - y, r["source_id"])
        counts[int(x), int(y)] += 1
    wins, losses = counts[1, 0], counts[0, 1]
    result = dict(both=counts[1, 1], neither=counts[0, 0], tips_only=wins, a1_only=losses,
                  delta_pp=100 * (wins - losses) / SIZE)
    for k, v in result.items():
        same(report["paired"][k], v, k)
    for method, origin, only in [("tips", "tips", wins), ("a1", "archived", losses)]:
        metrics = report[origin]["metrics"]
        calls = Counter(int(r[method + "_calls"]) for r in rows)
        require(set(calls) <= {0, 1, 2}, f"{method}: invalid retrieval count")
        total = sum(i * c for i, c in calls.items())
        hits = result["both"] + only
        expected = dict(rows=SIZE, correct_count=hits, answer_em=hits / SIZE,
                        avg_search_calls=total / SIZE, zero_search_rate=calls[0] / SIZE,
                        one_search_rate=calls[1] / SIZE, two_or_more_search_rate=calls[2] / SIZE,
                        search_distribution={str(i): c for i, c in calls.items()})
        for k, v in expected.items():
            same(metrics[k], v, f"{method}.{k}")
        same(metrics["retrieval"]["recorded_executed_query_count"], total, method + ".queries")
        result[method] = expected
    result.update(net_correct=wins - losses, discordant=wins + losses,
                  mcnemar_exact_two_sided=mcnemar(wins, losses),
                  paired_bootstrap_percentile_95_pp=bootstrap_95(wins, losses, SIZE))
    return result


def validate_steps(raw):
    require(len(raw) == STEPS, "expected 1,005 updates")
    teachers = {}
    steps = []
    for i, raw_row in enumerate(raw, 1):
        row = {}
        for key, val in raw_row.items():
            if key in ("teacher_sha", "alerts", "stop_reason"):
                row[key] = val
            elif key in ("checkpoint_s", "checkpoint_bytes") and val == "":
                row[key] = 0
            else:
                x = float(val)
                require(math.isfinite(x), f"step {i}: non-finite {key}")
                row[key] = int(x) if x.is_integer() else x
        r = row
        n, q, tokens = r["trajectories"], r["queries"], r["policy_tokens"]
        require(not r["stop_reason"], f"step {i}: interrupted")
        for key in ("queries", "valid_queries", "search_0", "search_1", "search_2", "answer_count",
                    "policy_tokens", "affected_tokens", "credited_segments", "tool_failures"):
            require(isinstance(r[key], int) and r[key] >= 0, f"step {i}: invalid {key}")
        require(0 < q and r["valid_queries"] <= q and r["credited_segments"] <= q
                and r["answer_count"] <= n and 0 < tokens and r["affected_tokens"] <= tokens,
                f"step {i}: invalid denominator or count")
        teacher = ((i - 1) // 200) * 200
        same(r["teacher_sha"], teachers.setdefault(teacher, r["teacher_sha"]), f"step {i}: teacher SHA")
        expected = {
            "step": i, "prompts": 64, "trajectories": 320, "em_count": 320,
            "teacher": teacher, "next_teacher": (i // 200) * 200,
            "actor/adam_step": i, "actor/optimizer_steps_this_batch": 1,
            "raw_count": q, "delta_count": q, "bonus_count": tokens, "advantage_count": tokens,
            "answer_rate": r["answer_count"] / n, "valid_query_ratio": r["valid_queries"] / q,
            "queries": r["search_1"] + 2 * r["search_2"],
            "search_0": n - r["search_1"] - r["search_2"],
            "zero_search_fraction": r["search_0"] / n, "queries_per_trajectory": q / n,
            "em_variance": r["em_mean"] * (1 - r["em_mean"]),
        }
        for field, value in expected.items():
            same(r[field], value, f"step {i}: {field}")
        require(r["alpha"] == ALPHA, f"step {i}: alpha")
        for k in ("mean", "min", "max", "absolute_mean", "abs_max", "abs_p95", "variance"):
            scale = ALPHA**2 if k == "variance" else ALPHA
            same(r["delta_" + k], scale * r["raw_" + k], f"step {i}: delta_{k}")
        hits = n * r["em_mean"]
        require(0 <= hits <= n and math.isclose(hits, round(hits)), f"step {i}: EM count")
        r["correct"] = round(hits)
        require(r["actor/grad_norm"] > 0 and r["actor/lr_used"] >= 0 and
                (r["actor/lr_used"] == 0 or r["actor/param_probe_delta"] > 0),
                f"step {i}: optimizer probe")
        steps.append(r)
    require(len(set(teachers.values())) == 6 and all(teachers.values()), "expected six teacher sources")
    return steps


def aggregate(rows):
    def total(key):
        return sum(r[key] for r in rows)

    def weighted(field, count):
        return math.fsum(r[field] * r[count] for r in rows) / total(count)

    n, q = total("trajectories"), total("queries")
    flags = Counter(f for r in rows for f in r["alerts"].split("|") if f)
    return dict(
        first=rows[0]["step"], last=rows[-1]["step"], trajectories=n,
        em=total("correct") / n, answers=total("answer_count") / n,
        queries=q, calls=q / n, fraction_zero=total("search_0") / n, valid=total("valid_queries") / q,
        posts=total("posts"), delta_mean=weighted("delta_mean", "delta_count"),
        delta_abs_mean=weighted("delta_absolute_mean", "delta_count"),
        delta_max=max(r["delta_abs_max"] for r in rows),
        signal_fraction=total("affected_tokens") / total("policy_tokens"),
        bonus_abs_mean=weighted("bonus_absolute_mean", "bonus_count"),
        grad_mean=math.fsum(r["actor/grad_norm"] for r in rows) / len(rows),
        grad_max=max(r["actor/grad_norm"] for r in rows),
        flagged_steps=sum(bool(r["alerts"]) for r in rows), flags=dict(flags),
        teacher_versions=sorted({r["teacher"] for r in rows}),
        **{key: total(key) for key in ("prompts", "correct", "answer_count", "search_0", "search_1",
                                     "search_2", "valid_queries", "tool_failures", "affected_tokens",
                                     "policy_tokens", "credited_segments", "obs_clipped", "invalid_actions")}
    )


def verify_windows(steps, training, windows):
    same(training["through_step"], STEPS, "training end")
    n = math.ceil(STEPS / 50)
    require(len(windows) == len(training["blocks"]) == n, "expected 21 training windows")
    overall = aggregate(steps)
    require(set(training["all"]) == set(windows[0]), "summary fields differ from windows")
    for field, value in training["all"].items():
        same(value, overall[field], "training." + field)
    for i, row in enumerate(windows):
        stats = aggregate(steps[50 * i:50 * (i + 1)])
        block = training["blocks"][i]
        same(set(block), set(row), f"window {i}: fields")
        for key, csv_value in row.items():
            actual = stats[key]
            if isinstance(actual, (dict, list)):
                same(csv_value, str(actual), f"window {i}.{key}")
            else:
                same(float(csv_value), actual, f"window {i}.{key}")
            same(block[key], actual, f"block {i}.{key}")


def check_ranks(rows, reported, performance):
    """Timing records exist only for the continuation after step 600."""
    by_turn = defaultdict(dict)
    for row in rows:
        key = int(row["step"]), int(row["turn"])
        rank = int(row["rank"])
        require(rank not in by_turn[key] and row["last"] in ("True", "False"), f"invalid {key}")
        by_turn[key][rank] = row
    require({key[0] for key in by_turn} == set(range(601, STEPS + 1)), "missing rank data")
    for key, group in by_turn.items():
        same(set(group), set(range(8)), str(key))
        winners = [r for r in group.values() if r["last"] == "True"]
        require(len(winners) == 1 and float(winners[0]["lag_s"]) == 0, f"invalid last rank: {key}")
    for group, start in (("all", 601), ("recent", STEPS - 14)):
        counts = Counter(row["rank"] for row in rows if int(row["step"]) >= start and row["last"] == "True")
        same(reported[group]["steps"], list(range(start, STEPS + 1)), group + ".steps")
        same(reported[group]["turns"], sum(counts.values()), group + ".turns")
        same(reported[group]["last_counts"], dict(counts), group + ".last_counts")
    same(performance["through_step"], STEPS, "performance end")
    same(performance["last_rank_counts"], reported["recent"]["last_counts"], "performance rank counts")
    restored = performance["restored"]
    require(restored["step"] == restored["teacher"] == 600 and restored["next_offset"] == 600 * 64
            and restored["ranks"] == list(range(8)) and restored["alpha"] == ALPHA, "resume metadata")


def generate():
    steps = validate_steps(table("steps.csv"))
    verify_windows(steps, load_json("training.json"), table("windows.csv"))
    check_ranks(table("rank_times.csv"), load_json("rank_summary.json"), load_json("performance.json"))
    evaluation = paired(table("paired_480.csv"), load_json("comparison.json"))
    summary = {
        "evaluation": evaluation,
        "training": {name: aggregate(data) for name, data in (
            ("all", steps), ("last_100", steps[-100:]), ("last_50", steps[-50:]))},
        "diagnostics": {
            "alert_steps": {str(r["step"]): r["alerts"] for r in steps if r["alerts"]},
            "bonus_abs_max_le_1e-12_steps": [r["step"] for r in steps if r["bonus_abs_max"] <= 1e-12],
            "zero_learning_rate_steps": [r["step"] for r in steps if r["actor/lr_used"] == 0],
            "zero_probe_steps": [r["step"] for r in steps if r["actor/param_probe_delta"] == 0],
            "checkpoint_steps": [r["step"] for r in steps if r["checkpoint_bytes"]],
        },
    }
    buf = io.StringIO()
    for i in range(0, STEPS, 200):
        row = aggregate(steps[i:i + 200])
        row["teacher"] = row.pop("teacher_versions")[0]
        row.pop("flags")
        if i == 0:
            writer = csv.DictWriter(buf, fieldnames=row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
    return {"summary.json": json.dumps(summary, indent=2, allow_nan=False) + "\n",
            "teacher_blocks.csv": buf.getvalue()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify saved outputs without writing")
    args = parser.parse_args()
    outputs = generate()
    for name, data in outputs.items():
        path = HERE / name
        if args.check:
            same(path.read_text(encoding="utf-8") == data, True, "stale output: " + name)
        else:
            path.write_bytes(data.encode("utf-8"))
    stats = json.loads(outputs["summary.json"])["evaluation"]
    print(f"Verified {STEPS} steps, {SIZE} pairs. "
          f"TIPS {stats['tips']['correct_count']} vs A1 {stats['a1']['correct_count']}. "
          f"Delta {stats['delta_pp']:+.3f} pp, 95% CI {stats['paired_bootstrap_percentile_95_pp']} pp, "
          f"exact McNemar p={stats['mcnemar_exact_two_sided']:.6f}")


if __name__ == "__main__":
    main()
