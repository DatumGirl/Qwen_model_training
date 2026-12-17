# Qwen_model_training

LoRA fine-tune of a small Qwen model that reads a failed Databricks job run
(context + log tail) and returns structured root-cause JSON:
`category`, `root_cause`, `evidence`, `remediation`, `retryable`.

Two ways to train the same task on the same synthetic data:

| Path | Hardware | Model | Files |
|---|---|---|---|
| Mac (main) | Apple Silicon, 8 GB RAM or more | `mlx-community/Qwen3-1.7B-4bit` | `mac_train.sh`, `mac_evaluate.py` |
| Databricks (scale-up) | One 24 GB NVIDIA GPU | `Qwen/Qwen3-4B-Instruct-2507` | `01_train_qlora.py`, `02_evaluate.py` |

`rca_common.py` is shared: 14-category failure taxonomy, synthetic data
generator, output parser and scorer (pure Python). `PLAN.md` has the design
decisions and known limits.

## Run on a Mac

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements-mac.txt
    ./mac_train.sh            # generates data/, downloads the model, trains, saves adapters/
    python mac_evaluate.py    # base vs fine-tuned, writes results.json

Close other apps on an 8 GB machine. If training runs out of memory:

    BATCH=1 ITERS=1200 ./mac_train.sh
    MODEL=mlx-community/Qwen3-0.6B-4bit ./mac_train.sh    # then pass the same --model to mac_evaluate.py

Try the tuned model on one example:

    mlx_lm.generate --model mlx-community/Qwen3-1.7B-4bit --adapter-path adapters \
      --max-tokens 300 --prompt "$(python -c "import rca_common as r; print(r.read_jsonl('data/test.jsonl')[0]['messages'][1]['content'])")"

## What the evaluation reports

Base model zero-shot vs fine-tuned on the same rows: JSON validity, category
accuracy and macro-F1, retryable accuracy, and evidence-grounded rate (the
quoted evidence must appear verbatim in the log). One error phrasing per
category is held out of training, so accuracy is reported separately for
`seen` and `unseen` phrasings.

## Status

The generator and scorer are tested. The Mac and Databricks training paths
have not yet been run end to end; results will be added here once they have.
All data is synthetic and template-based, so scores on it say little about
real logs. See `PLAN.md`.

## License

MIT
