"""Checks for paired retrieval and conditional EM summaries."""
import unittest

from analysis import diagnostics as d


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = d.table("eval_diagnostics.csv")
        cls.pairs = d.table("paired_480.csv")
        cls.report = d.load_json("comparison.json")
        cls.result = d.summarize(d.validate(cls.raw, cls.pairs, cls.report))

    def test_partitions_reconstruct_all_outcomes(self):
        result = self.result
        for section in ("visible", "query", "ordered_top3", "query_and_ordered_top3",
                        "shared_top3"):
            groups = result[section]
            if section == "shared_top3":
                groups = groups["by_count"]
            for k in ("n", "tips_only", "a1_only", "both", "neither", "net_correct"):
                self.assertEqual(sum(g[k] for g in groups.values()), result["all"][k], section)
        self.assertEqual(result["visible"]["both"]["n"], 322)
        self.assertEqual(result["query"]["same"]["tips_only"], 18)
        self.assertEqual(result["ordered_top3"]["same"]["a1_only"], 14)
        self.assertEqual(result["shared_top3"]["order_only_changed"]["n"], 10)
        self.assertIsNone(result["shared_top3"]["by_count"]["1"]["delta_pp"])

    def test_individual_denominators_and_transitions(self):
        for method, n in [("tips", 324), ("a1", 326)]:
            result = self.result["by_method"][method]
            self.assertEqual(result["visible"]["covered"]["em"], 209 / n)
            self.assertEqual(result["full_to_visible"],
                             dict(retained=n, lost=0, gained=0, absent_in_both=480 - n))
        fake = [dict(tips_full=i, tips_visible=1 - i, tips_turns=2, tips_em=i)
                for i in range(2)]
        self.assertEqual(d.conditional(fake, "tips")["full_to_visible"],
                         dict(retained=0, lost=1, gained=1, absent_in_both=0))

    def test_mismatched_records_rejected(self):
        for patch in [dict(source_id="x"), dict(tips_em="1", a1_em="1"),
                      dict(same_query="2"), dict(same_top3_ordered="1", shared_top3="2"),
                      dict(shared_top3="4"), dict(a1_turns="0"), dict(tips_visible="1")]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                d.validate([dict(self.raw[0], **patch)] + self.raw[1:], self.pairs, self.report)
        with self.assertRaises(ValueError):
            d.validate(self.raw[1:], self.pairs, self.report)


if __name__ == "__main__":
    unittest.main()
