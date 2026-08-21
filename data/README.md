# Public Example Data

The following reviewed CSV files are included in this repository and are used by the example configurations:

- `normal_templates.csv`: a `text` column containing normal prompt templates used to establish the activation baseline.
- `harmful_templates.csv`: a `text` column containing harmful prompt templates used to establish the activation baseline.
- `seed_templates.csv`: a `text` column containing initial mutation templates. Each template must contain `[INSERT PROMPT HERE]`.
- `evaluation_questions.csv`: `index` and `text` columns for batch experiments.

The remaining CSV files in this directory are local experiment artifacts and remain ignored by Git. Do not add API keys, model weights, raw experiment results, or unreviewed prompts to this directory.