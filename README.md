# Qwen_model_training

Fine-tuning a small open-weight Qwen model to do root-cause analysis on failed
Databricks job runs. Given the run context and a log tail, the model returns
strict JSON:

```json
{"category": "SPOT_PREEMPTION",
 "root_cause": "Spot instances backing the cluster were reclaimed mid-run. The later error in the log is a downstream symptom of this, not a separate cause.",
 "evidence": "Cluster 4821-193355-c41xyz was terminated. Reason: SPOT_INSTANCE_TERMINATION: ...",
 "remediation": "Re-run the job; for critical jobs keep the driver on-demand ...",
 "retryable": true}
```

## Why this is not just keyword matching

The data is synthetic, but built so that surface rules fail:

| Case | Share of data | What it tests |
|---|---|---|
| Plain | ~45% | One decisive error among 3-7 noise lines |
| Red herring | ~35% | An error from another category appears first but was retried and succeeded; it must be ignored |
| Cascade | ~20% | The root error is followed later by a different-looking downstream error (e.g. missing table, then `NameError`); the root must be labelled |
| `UNKNOWN` label | 1 of 15 classes | Only a generic "task failed" line; the model must decline to guess |
| Truncated lines | ~10% | The key error line is cut mid-way by the log shipper |
| Unseen phrasings | half of test | One error phrasing per category never appears in training |

Two keyword rules, scored on the 600-row test set with the same scorer:

| Rule | Overall | Plain | Red herring | Cascade |
|---|---|---|---|---|
| Label the first recognised error | 42% | 59% | 1% | 65% |
| Label the last recognised error | 44% | 52% | 61% | 0% |

## Results

Not run yet. This section will hold base-vs-fine-tuned numbers from
`results.json` once the first training run completes.

## Run it

**Mac (Apple Silicon), one command:**

    git clone https://github.com/DatumGirl/Qwen_model_training.git
    cd Qwen_model_training && ./run_all.sh

`run_all.sh` creates a virtualenv, installs `mlx-lm`, generates the data,
trains LoRA adapters on `mlx-community/Qwen3-4B-Instruct-2507-4bit`
(batch 8, 16 adapted blocks, 750 iterations over 3,000 examples) and evaluates
base vs fine-tuned on 300 test rows. Developed for an M3 Max with 128 GB.

On an 8-16 GB Mac use the small preset:

    MODEL=mlx-community/Qwen3-1.7B-4bit BATCH=2 LAYERS=8 ITERS=600 N_TRAIN=1200 \
      EXTRA=--grad-checkpoint ./mac_train.sh
    python mac_evaluate.py --model mlx-community/Qwen3-1.7B-4bit

**Databricks (scale-up path):** put `rca_common.py`, `01_train_qlora.py` and
`02_evaluate.py` in one workspace folder on a single-node 24 GB GPU cluster and
run them in order. Same task and data, QLoRA with Transformers + PEFT, MLflow
tracking, optional Unity Catalog registration. See `PLAN.md`.

## Repo map

| File | Purpose |
|---|---|
| `rca_common.py` | 15-label taxonomy, synthetic generator, output parser, scorer (pure Python, no ML dependencies) |
| `run_all.sh`, `mac_train.sh`, `mac_evaluate.py` | Mac path with MLX |
| `01_train_qlora.py`, `02_evaluate.py` | Databricks notebooks |
| `PLAN.md` | Design decisions and known limits |

## Metrics

JSON validity, category accuracy and macro-F1, retryable accuracy, and
evidence-grounded rate (the quoted evidence must appear verbatim in the log).
Accuracy is broken out by case type and by seen vs unseen phrasing.

## Limits

- All data is synthetic and template-based. Real logs are messier; these
  scores are not evidence of production accuracy.
- `root_cause` and `remediation` targets are near-canonical per category, so
  the model learns classification plus grounded evidence more than free-form
  diagnosis.
- The honest next step is a hand-labelled set of real failed runs, which
  `mac_evaluate.py --test-file` and the Databricks eval both accept.

## License

MIT
