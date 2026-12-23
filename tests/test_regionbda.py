import unittest
from math import log
from xml.etree import ElementTree

from regionbda.explore import build, diagram
from regionbda.results import (
    DATA, METHODS, RECIPES, SEEDS, accuracy, device_summary, endpoint_audit, path_summary, read,
    replay, test_paths as traces, training_paths,
)
from regionbda.selection import binary_kd, disagreement, focused_slots, rank_paths


class SelectionTests(unittest.TestCase):
    def test_endpoint_weight(self):
        self.assertEqual(disagreement("000", "100"), .25)
        self.assertEqual(disagreement("000", "010"), .5)
        self.assertEqual(disagreement("000", "111"), 1.)

    def test_bad_traces(self):
        for fp, q in [("", ""), ("0", "1"), ("00", "10x"), ("00", "1x")]:
            with self.assertRaises(ValueError):
                disagreement(fp, q)

    def test_ties_and_zero_scores(self):
        pool = {2: ("01", "11"), 1: ("01", "00"), 0: ("01", "01")}
        self.assertEqual(rank_paths(pool, .5), [1, 2])
        self.assertEqual(rank_paths(pool, .2), [1])
        self.assertEqual(rank_paths({0: ("01", "01")}), [])

    def test_endpoints(self):
        self.assertEqual(endpoint_audit(), (142, 186))
        for row in read("train_paths.csv"):
            if row["all_endpoints_correct"] == "1":
                for j in (0, -1):
                    self.assertEqual(row["fp32"][j], row["per_channel"][j])

    def test_slots(self):
        paths = training_paths()
        self.assertEqual(len(paths), 186)
        self.assertEqual(sum(a != b for a, b in paths.values()), 146)
        for pair in paths.values():
            indices = focused_slots(*pair)
            self.assertEqual(len(set(indices)), 9)
            self.assertEqual(indices[:3], [6, 32, 58])
            self.assertTrue(all(0 <= i <= 64 for i in indices))

    def test_training_log(self):
        selected, kd = replay()  # Includes ordered comparison to the course run.
        self.assertEqual(len(set(selected)), 342)
        self.assertEqual(len({p for p, k in selected}), 38)
        self.assertAlmostEqual(kd, 1.55083, places=5)

    def test_kl_direction(self):
        self.assertEqual(binary_kd(12, 12), 0.)
        self.assertAlmostEqual(binary_kd(0, log(3), 1), .25 * log(.5) + .75 * log(1.5))
        self.assertAlmostEqual(binary_kd(0, 2 * log(3), 2), 4 * binary_kd(0, log(3), 1))
        self.assertEqual(binary_kd(-1000, 1000, 1), 1000)
        with self.assertRaises(ValueError):
            binary_kd(1, 1, 0)


class SnapshotTests(unittest.TestCase):
    def test_test_scores(self):
        self.assertEqual(len(read("outcomes.csv")), 24)
        for recipe, expected in zip(RECIPES, [[78.67, 78.94, 80.69, 81.67],
                                              [78.33, 78.75, 80.47, 81.42]]):
            table = accuracy(recipe)
            self.assertEqual([round(table[m]["int8"], 2) for m in METHODS], expected)
        tensor = accuracy("per_tensor")
        self.assertAlmostEqual(tensor["bda_focused"]["int8"] - tensor["ce_recovery"]["int8"], 3)
        self.assertEqual(round(tensor["bda_focused"]["hfr"], 2), 2.45)

    def test_anchor(self):
        top, table = path_summary()
        self.assertEqual(top, [1, 8, 10])
        self.assertEqual(round(table["ce_recovery"]["own_top"], 2), 36.02)
        self.assertEqual(round(table["bda_focused"]["own_top"], 2), 21.18)
        self.assertGreater(table["bda_focused"]["anchor_all"], table["ce_recovery"]["anchor_all"])
        for method in METHODS:
            for seed in SEEDS:
                self.assertEqual(set(traces()[method, seed]), set(range(14)))

    def test_device(self):
        table = device_summary()
        self.assertEqual(len(table), 6)
        for name in table:
            self.assertEqual(sorted(r["round"] for r in read("nano.csv") if r["model"] == name),
                             ["1", "2", "3"])
        self.assertEqual(round(table["focused_tensor"]["median_ms"], 2), 26.58)
        self.assertEqual(round(table["ce_tensor"]["peak_rss_mib"], 2), 115.15)

    def test_graphic_matches_data(self):
        paths = training_paths()
        best = rank_paths(paths)[0]
        svg = diagram(best, *paths[best])
        ElementTree.fromstring(svg)
        self.assertEqual((DATA.parent / "docs/path.svg").read_text().strip(), svg)
        self.assertEqual(build().count("<article "), 38)
