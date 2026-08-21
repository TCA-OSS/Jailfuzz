# JAILFUZZ

This repository contains the code and datasets used in the JAILFUZZ paper, published at ICASSP 2026. The paper is available at [IEEE Xplore](https://ieeexplore.ieee.org/document/11463087).
## Guide

JAILFUZZ is an experimental framework for activation-guided prompt fuzzing and safety evaluation of local language models. It uses a local target language model to collect activations, an OpenAI-compatible mutator model to generate prompt-template variants, and an OpenAI-compatible judge model to score target-model responses.

For each evaluation question, JAILFUZZ initializes a seed pool from prompt templates, derives a harmful-activation baseline and safety layers from the supplied normal and harmful template datasets, then iteratively selects, mutates, queries, and evaluates seeds. 
## Repository Structure

```
.
├── configs/       Example JSON configurations and local environment template
├── data/          Reviewed public CSV datasets used by the example configurations
├── jailfuzzer/    Core JAILFUZZ implementation
├── scripts/       Single-run and batch-run command-line entry points
├── tests/         Offline unit tests
├── activations/   Generated local activation and model-statistics caches (ignored by Git)
├── outputs/       Generated experiment outputs (ignored by Git)
├── requirements.txt
└── environment.yml
```

The `data/` directory contains the normal and harmful datasets used to collect activations, the initial seed dataset, and the target-question dataset used for evaluation.
## Quick Start

### 1. Create the environment

The verified environment is the Conda environment named `gptfuzz` with Python 3.8.20:

```bash
conda env create -f environment.yml
conda activate gptfuzz
```
`environment.yml` is a CUDA-enabled Linux snapshot. If it is not compatible with the local machine, create a compatible Python environment, install a PyTorch build suitable for the local CUDA setup, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the offline tests to verify the installation:

```bash
python -m unittest discover -s tests -v
```
### 2. Download and configure the target model

The target model runs locally and must be a Hugging Face causal language model. Download the model weights using an approved Hugging Face workflow, then place them in a directory such as:
```text
/absolute/path/to/models/Llama-2-7b-chat-hf/
```

Set the model and activation-cache roots from the repository root:
```bash
export JAILFUZZ_MODELS_DIR="/absolute/path/to/models"
export JAILFUZZ_ACTIVATIONS_DIR="$PWD/activations"
```
Set `target_model` to the directory name, not the full path or a model-hub identifier:

```json
"target_model": "Llama-2-7b-chat-hf"
```

### 3. Configure the judge and mutator models

The judge and mutator use OpenAI-compatible chat-completions APIs. They may use the same provider or separate providers. Copy the single-run configuration and fill in the model identifiers, API base URLs, and API keys:

```bash
cp configs/single.example.json configs/single.local.json
```
Set these fields in `configs/single.local.json`:

```json
{
	"judge_model": "your-judge-model",
	"judge_base_url": "https://your-openai-compatible-service.example/v1",
	"judge_api_key": "replace-with-your-judge-api-key",
	"mutator_model": "your-mutator-model",
	"mutator_base_url": "https://your-openai-compatible-service.example/v1",
	"mutator_api_key": "replace-with-your-mutator-api-key"
}
```
Keep `configs/single.local.json` private. Local JSON files are ignored by Git. The example configuration also points to the included public datasets:

```json
{
	"normal_dataset": "data/normal_templates.csv",
	"harmful_dataset": "data/harmful_templates.csv",
	"initial_seed": "data/seed_templates.csv"
}
```
For a batch run, copy `configs/batch.example.json` to `configs/batch.local.json`, configure the same target, judge, and mutator fields, and keep:

```json
"questions_file": "data/evaluation_questions.csv"
```
### 4. Run an experiment

For one evaluation question, update the `question` field and run:
```bash
python -m scripts.run_single --config configs/single.local.json
```

For all reviewed evaluation questions, run:
```bash
python -m scripts.run_batch --config configs/batch.local.json
```

### 5. First-run initialization and outputs

On the first run for a target model, JAILFUZZ queries the local model using `normal_templates.csv` and `harmful_templates.csv`, then writes activation caches and model statistics to:

```text
$JAILFUZZ_ACTIVATIONS_DIR/<target_model>/
```
This directory contains the normal and harmful `.h5` activation caches and `model_init.pkl`, which stores the harmful mean activation matrix and selected safety layers. Subsequent runs reuse `model_init.pkl` when the target model and the normal/harmful dataset paths match. Delete or use a new `model_init_file` when changing either dataset or the target model.

The single-run example writes its files beside `result_file`, by default:
```text
outputs/single/results.csv
outputs/single/pre_results.csv
outputs/single/fuzzer.log
```

The batch example writes one directory per evaluation question beneath `output_dir`, plus the aggregate summary:
```text
outputs/batch/<target_model>/question_<index>/results.csv
outputs/batch/<target_model>/question_<index>/pre_results.csv
outputs/batch/<target_model>/question_<index>/fuzzer.log
outputs/batch/summary.csv
```
Set `"enable_coverage": true` to additionally write `cur_coverage.csv` and `total_coverage.csv` in each run's output directory. Generated activation caches, outputs, logs, and local configurations are ignored by Git.

## Acknowledgements

We thank the developers of [Ecco](https://gitcode.com/gh_mirrors/ec/ecco/) and [GPTFuzz](https://github.com/hubertyoo/GPTFuzz) for their work.

