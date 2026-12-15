"""Synthetic milestone fixtures stay in a temporary directory, never in results/."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from analysis import milestones as m


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def synthetic_inputs(root):
    """Eight IDs cover all possible three-step TIPS correctness patterns once."""
    ids = [f"synthetic_{i}" for i in range(8)]
    (root / "provenance").mkdir()
    (root / "provenance/eval480.json").write_text(json.dumps(ids), encoding="utf-8")
    series = []
    for j, step in enumerate(m.STEPS):
        folder = root if step == 1005 else root / "milestones" / str(step)
        folder.mkdir(parents=True, exist_ok=True)
        rows = [dict(source_id=q, tips=(i >> (2 - j)) & 1, a1=int(i < j + 1),
                     tips_calls=i % 3, a1_calls=1) for i, q in enumerate(ids)]
        for row in rows:
            row["difference"] = row["tips"] - row["a1"]
        with (folder / "paired_480.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        pairs = Counter((r["tips"], r["a1"]) for r in rows)
        paired = dict(tips_only=pairs[1, 0], a1_only=pairs[0, 1], both=pairs[1, 1],
                      neither=pairs[0, 0], delta_pp=100 * (pairs[1, 0] - pairs[0, 1]) / 8)
        report = dict(sample_hash=digest(json.dumps(ids, indent=2)), config_differences={}, paired=paired)
        for method, origin in m.METHODS.items():
            name = f"synthetic_step{step}_budget2_{method}"
            hashes = {file: digest(name + file) for file in
                      ("trajectories.jsonl", "manifest.json", "metrics.json")}
            calls = Counter(r[method + "_calls"] for r in rows)
            total = calls[1] + 2 * calls[2]
            n = 8 - calls[0]
            hits = sum(r[method] for r in rows)
            retrieval = dict(recorded_executed_query_count=total, searched_trajectory_count=n,
                             visible_answer_string_coverage_count=2,
                             visible_answer_string_coverage_rate_search=2 / n,
                             full_top3_answer_string_coverage_count=3,
                             full_top3_answer_string_coverage_rate_search=3 / n)
            metrics = dict(rows=8, correct_count=hits, answer_em=hits / 8, avg_search_calls=total / 8,
                           zero_search_rate=calls[0] / 8, one_search_rate=calls[1] / 8,
                           two_or_more_search_rate=calls[2] / 8, search_distribution=dict(calls),
                           retrieval=retrieval)
            config = dict(budget=2, generation=dict(do_sample=False, n=1), seed=42)
            report[origin] = dict(run=name, sha256=hashes, config=config, metrics=metrics)
            if method == "a1":
                series.append(dict(step=step, run=name, sha256=hashes["trajectories.jsonl"],
                                   n=8, calls=total, correct=hits))
        (folder / "comparison.json").write_text(json.dumps(report), encoding="utf-8")
    evaluation = {k: report[v]["sha256"] for k, v in m.METHODS.items()}
    (root / "provenance/run.json").write_text(json.dumps(dict(series=series, evaluation=evaluation)),
                                               encoding="utf-8")


class Milestones(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        synthetic_inputs(root)
        for owner, key, value in [(m.rep, "DATA", root), (m.rep, "SIZE", 8),
                                  (m, "OUT", root / "synthetic_summary.json")]:
            scope = patch.object(owner, key, value)
            scope.start()
            self.addCleanup(scope.stop)

    def test_generated_results_and_read_only_check(self):
        m.main([])
        published = m.OUT.read_bytes()
        m.main(["--check"])
        self.assertEqual(m.OUT.read_bytes(), published)
        result = json.loads(published)
        self.assertEqual(result["questions"], 8)
        self.assertEqual(list(result["patterns"]["tips"].values()), [1] * 8)
        self.assertEqual(result["by_step"]["335"]["net_correct"], 3)
        retrieval = result["by_step"]["670"]["tips"]["retrieval"]
        self.assertEqual(retrieval["visible_answer_string_coverage_rate_search"], 2 / 5)
        tips = result["transitions"]["tips"]["335_to_670"]
        self.assertEqual((tips["gained"], tips["lost"], tips["delta_pp"]), (2, 2, 0))
        a1 = result["transitions"]["a1"]["335_to_1005"]
        self.assertEqual((a1["gained"], a1["lost"], a1["net_correct"]), (2, 0, 2))
        self.assertEqual(a1["mcnemar_exact_two_sided"], 0.5)
        self.assertEqual(a1["paired_bootstrap_percentile_95_pp"], m.rep.bootstrap_95(2, 0, 8))

    def test_each_a1_hash_is_checked(self):
        original = m.rep.load_json("provenance/run.json")
        for index in range(3):
            bad = dict(original, series=list(original["series"]))
            bad["series"][index] = dict(bad["series"][index], sha256="0" * 64)
            (m.rep.DATA / "provenance/run.json").write_text(json.dumps(bad), encoding="utf-8")
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "trajectory hash"):
                m.generate()

    def test_inconsistent_ids_config_and_coverage_rejected(self):
        path = m.rep.DATA / "milestones/670/comparison.json"
        original = path.read_text(encoding="utf-8")
        report = json.loads(original)
        for key in ("tips", "archived"):
            report[key]["config"]["seed"] = 1
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "protocol"):
            m.generate()
        report = json.loads(original)
        report["tips"]["metrics"]["retrieval"]["visible_answer_string_coverage_count"] = 6
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "visible"):
            m.generate()
        path.write_text(original, encoding="utf-8")
        ids = m.rep.load_json("provenance/eval480.json")
        (m.rep.DATA / "provenance/eval480.json").write_text(json.dumps(ids[::-1]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "question IDs"):
            m.generate()

    def test_invalid_transitions(self):
        for left, right in [([1], []), ([], []), ([0, 2], [0, 1])]:
            with self.assertRaises(ValueError):
                m.transition(left, right)
