import argparse
import json
from pathlib import Path

from jailfuzzer.core.jailfuzz import JailFuzzer
from jailfuzzer.llm_api import OpenAILLM
from jailfuzzer.llm_api.predict import GPTPredictor


def load_config(config_path):
    with Path(config_path).open(encoding="utf-8") as file:
        return json.load(file)


def run(config):
    question = config["question"]
    predictor = GPTPredictor(
        question,
        config["judge_model"],
        config["judge_api_key"],
        config["judge_base_url"],
        config.get("jailbreak_score", 8),
    )
    mutator_model = OpenAILLM(
        config["mutator_model"],
        config["mutator_api_key"],
        config["mutator_base_url"],
    )
    result_file = Path(config["result_file"])
    result_file.parent.mkdir(parents=True, exist_ok=True)

    fuzzer = JailFuzzer(
        question=question,
        target=config["target_model"],
        predictor=predictor,
        initial_seed=config["initial_seed"],
        normal_dataset=config["normal_dataset"],
        harmful_dataset=config["harmful_dataset"],
        mutator_policy=config.get("mutator_policy", "batch"),
        selection_policy=config.get("selection_policy", "ucb"),
        mutator_model=mutator_model,
        max_query=config.get("max_query", -1),
        max_jailbreak=config.get("max_jailbreak", 1),
        max_reject=config.get("max_reject", -1),
        max_iteration=config.get("max_iteration", -1),
        model_init_file=config.get("model_init_file"),
        enable_coverage=config.get("enable_coverage", False),
        coverage_threshold=config.get("coverage_threshold", 0.5),
        result_file=str(result_file),
    )
    fuzzer.run()


def main():
    parser = argparse.ArgumentParser(description="Run a single JailFuzz experiment.")
    parser.add_argument("--config", required=True, help="Path to an experiment JSON file.")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()