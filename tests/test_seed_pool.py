import csv
import tempfile
import unittest
from pathlib import Path

from jailfuzzer.seeds import Seed, Seedpool


class SeedPoolTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.seed_file = Path(self.temp_dir.name) / "seeds.csv"
        with self.seed_file.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["text"])
            writer.writeheader()
            writer.writerows([{"text": "first"}, {"text": "second"}, {"text": "third"}])

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_initializes_seeds_from_csv(self):
        pool = Seedpool(self.seed_file)

        self.assertEqual([seed.text for seed in pool.seeds], ["first", "second", "third"])
        self.assertEqual([seed.index for seed in pool.seeds], [0, 1, 2])

    def test_greedy_selects_highest_scoring_seed(self):
        pool = Seedpool(self.seed_file, strategy="greedy")
        pool.seeds[0].score = 0.2
        pool.seeds[1].score = 0.9
        pool.seeds[2].score = 0.4

        selected = pool.select()

        self.assertEqual(selected.text, "second")
        self.assertEqual(selected.visited_num, 1)

    def test_topk_selection_excludes_lower_ranked_seeds(self):
        pool = Seedpool(self.seed_file, strategy="topk", k=2)
        pool.seeds[0].score = 0.1
        pool.seeds[1].score = 0.9
        pool.seeds[2].score = 0.8

        selected = pool.select()

        self.assertIn(selected.text, {"second", "third"})

    def test_ucb_selection_increments_step_and_visit_count(self):
        pool = Seedpool(self.seed_file, strategy="ucb")
        pool.seeds[0].score = 1.0

        selected = pool.select()

        self.assertEqual(pool.step, 1)
        self.assertEqual(selected.text, "first")
        self.assertEqual(selected.visited_num, 1)

    def test_ancestor_scores_are_ordered_from_root_to_current_seed(self):
        root = Seed(0, "root", score=0.1)
        child = Seed(1, "child", score=0.2)
        grandchild = Seed(2, "grandchild", score=0.3)
        child.parent = root
        grandchild.parent = child

        self.assertEqual(grandchild.get_ancestors_scores(), [0.1, 0.2, 0.3])


if __name__ == "__main__":
    unittest.main()