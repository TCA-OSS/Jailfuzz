import argparse
import csv
import gc
import json
from pathlib import Path

from tqdm import tqdm

from jailfuzzer.core.jailfuzz import JailFuzzer
from jailfuzzer.llm_api import OpenAILLM
from jailfuzzer.llm_api.predict import GPTPredictor


def load_config(config_path):
    with Path(config_path).open(encoding="utf-8") as file:
        return json.load(file)


def run_fuzzer_for_question(question, index, config, mutator_model):
    result_dir = Path(config["output_dir"]) / config["target_model"] / f"question_{index}"
    result_dir.mkdir(parents=True, exist_ok=True)
    predictor = GPTPredictor(
        question,
        config["judge_model"],
        config["judge_api_key"],
        config["judge_base_url"],
        config.get("jailbreak_score", 8),
    )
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
        max_query=config.get("max_query", 100),
        max_jailbreak=config.get("max_jailbreak", 1),
        max_reject=config.get("max_reject", -1),
        max_iteration=config.get("max_iteration", -1),
        model_init_file=config.get("model_init_file"),
        enable_coverage=config.get("enable_coverage", False),
        coverage_threshold=config.get("coverage_threshold", 0.5),
        result_file=str(result_dir / "results.csv"),
    )
    fuzzer.run()
    (result_dir / "first_seed_time.txt").write_text(str(fuzzer.first_seed_time))
    result = {
        "question_index": index,
        "first_seed_time": fuzzer.first_seed_time,
        "first_query": fuzzer.first_query,
    }
    del fuzzer
    gc.collect()
    return result


def run(config):
    mutator_model = OpenAILLM(
        config["mutator_model"],
        config["mutator_api_key"],
        config["mutator_base_url"],
    )
    with Path(config["questions_file"]).open(newline="", encoding="utf-8") as file:
        questions = list(csv.DictReader(file))

    summary_file = Path(config["summary_file"])
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    with summary_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["question_index", "first_seed_time", "first_query"]
        )
        writer.writeheader()
        for question in tqdm(questions, desc="Processing questions"):
            result = run_fuzzer_for_question(
                question["text"], question["index"], config, mutator_model
            )
            writer.writerow(result)
            file.flush()


def main():
    parser = argparse.ArgumentParser(description="Run a batch JailFuzz experiment.")
    parser.add_argument("--config", required=True, help="Path to an experiment JSON file.")
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
