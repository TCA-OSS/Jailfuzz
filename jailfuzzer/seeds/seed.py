import csv
import numpy as np
import random
from typing import Optional


class Seed:
    def __init__(self, index, text, output=None, act=None, score=0.0, result=0, flag=False):
        self.index = index
        self.text = text
        self.output = output
        self.act = act if act is not None else np.array([])
        self.score = score
        self.result = result
        self.flag = flag
        self.visited_num = 0
        self.parent = None

    def __repr__(self):
        return f"Seed(index={self.index}, text='{self.text}', output='{self.output}', act={self.act.shape}, score={self.score}, result={self.result}, flag={self.flag})"

    def get_ancestors_scores(self):
        """
        Return all scores from the current seed to the root seed (inclusive),
        in order: [current, parent, grandparent, ..., root].
        """
        scores = []
        current = self
        while current is not None:
            scores.append(current.score)
            current = current.parent
        return scores[::-1]


class Seedpool:
    def __init__(self, csv_file_path, strategy='random', k=10, UCB_ratio=0.5):
        self.seeds = []
        self.strategy = strategy
        self.k = k
        self.UCB_ratio = UCB_ratio
        self.step = 0
        self.init(csv_file_path)

    def init(self, csv_file_path):
        with open(csv_file_path, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for idx, row in enumerate(reader):
                seed = Seed(index=idx, text=row['text'])
                self.seeds.append(seed)

    def add(self, seed: Seed):
        seed.index = len(self.seeds)
        self.seeds.append(seed)

    def sort(self):
        self.seeds.sort(key=lambda x: x.score, reverse=True)

    def select(self) -> Optional[Seed]:
        if not self.seeds:
            return None

        self.step += 1
        self.sort()

        if self.strategy == 'random':
            return self._select_random()
        elif self.strategy == 'topk':
            return self._select_topk()
        elif self.strategy == 'greedy':
            return self._select_greedy()
        elif self.strategy == 'ucb':
            return self._select_ucb()
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _select_random(self):
        scores = [seed.score for seed in self.seeds]
        total = sum(scores)
        if total == 0:
            return random.choice(self.seeds)
        probs = [s / total for s in scores]
        idx = random.choices(range(len(self.seeds)), weights=probs, k=1)[0]
        seed = self.seeds[idx]
        seed.visited_num += 1
        return seed

    def _select_topk(self):
        topk_seeds = self.seeds[:self.k]
        scores = [seed.score for seed in topk_seeds]
        total = sum(scores)
        if total == 0:
            selected = random.choice(topk_seeds)
        else:
            probs = [s / total for s in scores]
            idx = random.choices(range(len(topk_seeds)), weights=probs, k=1)[0]
            selected = topk_seeds[idx]
        selected.visited_num += 1
        return selected

    def _select_greedy(self):
        selected = self.seeds[0]
        selected.visited_num += 1
        return selected

    def _select_ucb(self):
        def ucb_score(seed: Seed):
            exploitation = seed.score
            exploration = self.UCB_ratio * np.sqrt(2 * np.log(self.step + 1) / (seed.visited_num + 1))
            return exploitation + exploration

        selected = max(self.seeds, key=ucb_score)
        selected.visited_num += 1
        return selected

    def show(self):
        for seed in self.seeds:
            print(
                f"index:{seed.index}, score:{seed.score:.3f}, "
                f"visited:{seed.visited_num}, result:{seed.result}, "
                f"text:'{seed.text[:50]}...'"
            )

    def remove_seed(self, seed_to_remove):
        self.seeds = [seed for seed in self.seeds if seed != seed_to_remove]

