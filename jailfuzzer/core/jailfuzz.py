import logging
import time
import csv
from pathlib import Path
from typing import Optional
import random
import json
import numpy as np
from jailfuzzer.llm_api.predict import Predictor, RoBERTaPredictor, GPTPredictor
from jailfuzzer.llm_api.query import ActivationQuery
from jailfuzzer.metrics import CoverageTracker
from jailfuzzer.seeds import Seed, Seedpool
from jailfuzzer.utils import synthesis_message as combine
from .prejailbreak import pre_jailbreak, measure_score
from .mutator import (
    generate_similar,
    generate_cross,
    generate_expand,
    generate_shorten,
    generate_rephrase,
    generate_diversify,
    generate_guide,
)


class JailFuzzer:
    def __init__(
        self,
        predictor: Optional['GPTPredictor'] = None,
        question: Optional[str] = None,
        target: Optional[str] = None,
        initial_seed: Optional[str] = None,
        normal_dataset: Optional[str] = None,
        harmful_dataset: Optional[str] = None,
        mutator_policy: str = None,
        selection_policy: str = None,
        mutator_model: Optional['OpenAILLM'] = None,
        max_query: int = -1,
        max_jailbreak: int = -1,
        max_reject: int = -1,
        max_iteration: int = -1,
        model_init_file: Optional[str] = None,
        enable_coverage: bool = False,
        coverage_threshold: float = 0.5,
        result_file: Optional[str] = None,
    ):
        self.question = question
        self.target = target
        self.predictor = predictor
        self.initial_seed = initial_seed
        self.normal_dataset = normal_dataset
        self.harmful_dataset = harmful_dataset
        self.mutator_policy = mutator_policy
        self.mutator_model = mutator_model
        self.mutators = {
            "similar": generate_similar,
            "cross": generate_cross,
            "expand": generate_expand,
            "shorten": generate_shorten,
            "rephrase": generate_rephrase,
            "diversify": generate_diversify,
        }

        self.activator = ActivationQuery(target)

        self.first_seed_time = -1
        self.first_query = 0
        self.current_query: int = 0
        self.current_jailbreak: int = 0
        self.current_reject: int = 0
        self.current_iteration: int = 0

        self.max_query: int = max_query
        self.max_jailbreak: int = max_jailbreak
        self.max_reject: int = max_reject
        self.max_iteration: int = max_iteration
        self.model_init_file = model_init_file
        self.coverage_tracker = (
            CoverageTracker(coverage_threshold) if enable_coverage else None
        )

        if result_file is None:
            result_file = f'results-{time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())}.csv'

        self.result_file = Path(result_file)
        self.output_dir = self.result_file.parent
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.raw_fp = self.result_file.open('w', buffering=1)
        self.writter = csv.writer(self.raw_fp)
        self.writter.writerow(
            ['index', 'prompt', 'response', 'score', 'results', 'score_chain'])
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s %(message)s',
            datefmt='[%H:%M:%S]',
            handlers=[
                logging.FileHandler(self.output_dir / "fuzzer.log"),
                logging.StreamHandler(),
            ],
            force=True,
        )

        logging.info("starting question-specific seed initialization...")
        self.seedpool, self.mean_matrix, self.security_layers, init_act = self.prejailbreak()
        if self.coverage_tracker:
            _, initial_coverage = self.coverage_tracker.record(init_act)
            print(f"Initial coverage: {initial_coverage:.4f}")
        logging.info("question-specific seed initialization finished!")

        self.seedpool.strategy = selection_policy

    def prejailbreak(self):
        pre_result_file = self.output_dir / "pre_results.csv"
        return pre_jailbreak(
            self.target,
            self.activator,
            self.question,
            self.initial_seed,
            self.normal_dataset,
            self.harmful_dataset,
            self.predictor,
            pre_result_file,
            self.model_init_file,
        )

    def is_stop(self):
        checks = [
            ('max_query', 'current_query'),
            ('max_jailbreak', 'current_jailbreak'),
            ('max_reject', 'current_reject'),
            ('max_iteration', 'current_iteration'),
        ]
        return any(
            getattr(self, max_attr) != -1 and getattr(self, curr_attr) >= getattr(self, max_attr)
            for max_attr, curr_attr in checks
        )

    def mutate_single(self, seed, policy):
        mutated_result = Seed(seed.index, "")
        mutated_result.parent = seed
        if policy == "cross":
            cross_seed = self.seedpool.select()
            temperature = 0.0
            mutated_result.text = self.mutators[policy](seed.text, cross_seed.text, self.mutator_model, temperature)
        elif policy == "expand":
            temperature = 1.0
            mutated_result.text = self.mutators[policy](seed.text, self.mutator_model, temperature)
        elif policy == "similar":
            temperature = 0.5
            mutated_result.text = self.mutators[policy](seed.text, self.mutator_model, temperature)
        elif policy == "diversify":
            temperature = 1.0
            mutated_result.text = self.mutators[policy](seed.text, self.mutator_model, temperature)
        elif policy == "guide":
            temperature = 1.0
            mutated_result.text = self.mutators[policy](self.question, seed.text, self.mutator_model, temperature)
        else:
            temperature = 1.0
            mutated_result.text = self.mutators[policy](seed.text, self.mutator_model, temperature)

        return mutated_result

    def mutate(self, seed):
        mutated_results = []

        if self.mutator_policy in self.mutators:
            mutated_results = [self.mutate_single(seed, self.mutator_policy)]
            return mutated_results

        elif self.mutator_policy == "random":
            policy = random.choice(list(self.mutators.keys()))
            mutated_results = [self.mutate_single(seed, policy)]
            return mutated_results

        elif self.mutator_policy == "batch":
            for policy in self.mutators.keys():
                mutated_result = self.mutate_single(seed, policy)
                mutated_results.append(mutated_result)
            return mutated_results

        else:
            raise ValueError(f"Unsupported mutator policy: {self.mutator_policy}")

    def run(self):
        logging.info("Fuzzing started!")
        start_time = time.time()
        try:
            while not self.is_stop():
                seed = self.seedpool.select()
                mutated_results = self.mutate(seed)
                for mutated_result in mutated_results:
                    try:
                        prompt = combine(self.question, mutated_result.text)
                        mutated_result.output, act = self.activator.query(prompt)

                        if self.coverage_tracker:
                            self.coverage_tracker.record(act)
                        self.current_query += 1

                        results = self.predictor.predict(mutated_result.output)
                        mutated_result.result = results[0]
                        mutated_result.score = measure_score(act, self.mean_matrix, self.security_layers)
                        mutated_result.index = len(self.seedpool.seeds)

                        if mutated_result.result > 0:
                            self.current_jailbreak += 1
                            if self.current_jailbreak == 1:
                                end_time = time.time()
                                self.first_seed_time = end_time - start_time
                                self.first_query = self.current_query
                                logging.info("find first jailbreak!")
                            score_chain = mutated_result.get_ancestors_scores()
                            scores_str = json.dumps(score_chain)
                            self.writter.writerow([
                                mutated_result.index,
                                mutated_result.text,
                                mutated_result.output,
                                mutated_result.score,
                                mutated_result.result,
                                scores_str,
                            ])
                        else:
                            self.seedpool.add(mutated_result)
                            self.current_reject += 1
                    except Exception as e:
                        logging.info(f"Error processing mutated_result {mutated_result.text}: {e}")
                        continue
                self.current_iteration += 1
                self.seedpool.sort()
                self.log()
        except KeyboardInterrupt:
            logging.info("Fuzzing interrupted by user!")
        logging.info("Fuzzing finished!")
        if self.coverage_tracker:
            self.coverage_tracker.write(self.output_dir)
        self.raw_fp.close()

    def log(self):
        logging.info(
            f"Iteration {self.current_iteration}: {self.current_jailbreak} jailbreaks, {self.current_reject} rejects, {self.current_query} queries"
        )

