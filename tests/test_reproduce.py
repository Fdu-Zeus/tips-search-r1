"""Offline regression tests. Input corruptions are performed only in memory."""
from itertools import product
import json
import unittest

from analysis import reproduce as rep


class PairInference(unittest.TestCase):
    def test_exact_tail(self):
        self.assertEqual(rep.mcnemar(0, 0), 1.0)
        self.assertEqual(rep.mcnemar(9, 9), 1.0)
        self.assertEqual(rep.mcnemar(0, 5), 2 / 32)
        self.assertEqual(rep.mcnemar(3, 6), rep.mcnemar(6, 3))

    def test_bootstrap_matches_enumerated_pairs(self):
        population = [1, 1, 0, -1]
        n = len(population)
        draws = sorted(100 * sum(x) / n for x in product(population, repeat=n))
        # Nearest-rank quantile uses a one-based index ceil(p * number_of_draws).
        bounds = [draws[(k * len(draws) - 1) // 40] for k in (1, 39)]
        self.assertEqual(rep.bootstrap_95(2, 1, n), bounds)
        self.assertEqual(rep.bootstrap_95(0, 0, n), [0, 0])
        self.assertEqual(rep.bootstrap_95(n, 0, n), [100, 100])
        with self.assertRaises(ValueError):
            rep.bootstrap_95(n, 1, n)

    def test_wrong_order_duplicate_or_changed_pair(self):
        report = rep.load_json("comparison.json")
        pairs = rep.table("paired_480.csv")
        for wrong in (pairs[::-1], [pairs[1]] + pairs[1:],
                      [dict(pairs[0], difference="1")] + pairs[1:],
                      [dict(pairs[0], tips="1.5")] + pairs[1:]):
            with self.assertRaises(ValueError):
                rep.paired(wrong, report)

    def test_changed_generation(self):
        report = rep.load_json("comparison.json")
        report["archived"]["config"]["generation"]["do_sample"] = True
        with self.assertRaisesRegex(ValueError, "protocol"):
            rep.paired(rep.table("paired_480.csv"), report)


class TrainingAudit(unittest.TestCase):
    def test_invalid_step_values(self):
        raw = rep.table("steps.csv")
        for index, changes in [
            (0, {"step": "2"}),
            (0, {"zero_search_fraction": "0"}),
            (0, {"search_1": "100"}),
            (0, {"delta_mean": "0"}),
            (0, {"actor/grad_norm": "NaN"}),
            (0, {"actor/optimizer_steps_this_batch": "2"}),
            (1, {"actor/param_probe_delta": "0"}),
            (199, {"teacher": "200"}),
            (200, {"teacher": "0"}),
        ]:
            case = raw.copy()
            case[index] = dict(raw[index], **changes)
            with self.subTest(step=index + 1, changes=changes), self.assertRaises(ValueError):
                rep.validate_steps(case)

    def test_ranks_are_complete(self):
        rows = rep.table("rank_times.csv")
        with self.assertRaises(ValueError):
            rep.check_ranks(rows[1:], rep.load_json("rank_summary.json"), rep.load_json("performance.json"))

    def test_weighted_aggregation(self):
        raw = rep.validate_steps(rep.table("steps.csv"))
        pair = rep.aggregate(raw[:2])
        self.assertAlmostEqual(pair["valid"], (175 + 165) / (193 + 190))
        self.assertAlmostEqual(pair["signal_fraction"], (14718 + 13071) / (133321 + 144743))
        self.assertEqual(pair["queries"], 383)

    def test_published_result(self):
        outputs = rep.generate()
        data = json.loads(outputs["summary.json"])
        test = data["evaluation"]
        self.assertEqual((test["tips"]["correct_count"], test["a1"]["correct_count"]), (218, 215))
        self.assertEqual(test["discordant"], 39)
        self.assertEqual(test["delta_pp"], 0.625)
        self.assertAlmostEqual(test["mcnemar_exact_two_sided"], 0.7492586247608415)
        self.assertEqual(test["paired_bootstrap_percentile_95_pp"], [-1.875, 3.125])
        self.assertEqual(data["training"]["all"]["correct"], 113009)
        self.assertEqual(data["training"]["last_100"]["trajectories"], 32000)
        self.assertEqual(data["diagnostics"]["zero_probe_steps"], [1])
        self.assertEqual(len(data["diagnostics"]["alert_steps"]), 10)
        self.assertEqual(len(data["diagnostics"]["bonus_abs_max_le_1e-12_steps"]), 24)


if __name__ == "__main__":
    unittest.main()
