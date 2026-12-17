# Qwen_model_training

QLoRA fine-tune of a small Qwen model that reads a failed Databricks job run
(context + log tail) and returns structured root-cause JSON:
`category`, `root_cause`, `evidence`, `remediation`, `retryable`.

| File | Purpose |
|---|---|
| `PLAN.md` | Decisions, data design, evaluation, known limits, run order |
| `rca_common.py` | 14-category taxonomy, synthetic data generator, output parser and scorer (pure Python) |
| `01_train_qlora.py` | Databricks notebook: generate data, QLoRA train on one 24 GB GPU, log to MLflow, optional Unity Catalog registration |
| `02_evaluate.py` | Databricks notebook: base model vs fine-tuned adapter on seen and held-out error phrasings |

Quick local check of the generator (no GPU needed):

    python rca_common.py --out ./data

Status: generator and scorer are tested; the training and evaluation notebooks
have not yet been run on a GPU. All data is synthetic. See `PLAN.md` for limits.
