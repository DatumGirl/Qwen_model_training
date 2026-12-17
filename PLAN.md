# Qwen fine-tune for Databricks job-failure RCA: plan

## Goal
A small Qwen model that reads a failed job run (context + log tail) and returns
structured JSON: `category`, `root_cause`, `evidence`, `remediation`, `retryable`.
Intended as the cheap, fast classify step of an RCA pipeline, not a replacement
for a full agent that gathers evidence.

## Decisions taken (change any of these)
| Decision | Choice | Why |
|---|---|---|
| Task shape | Generative, strict JSON, 15 fixed labels (14 causes + UNKNOWN) | One model gives label + explanation; every field is machine-checkable |
| Base model | `Qwen/Qwen3-4B-Instruct-2507` (widget) | Apache 2.0, fits a 24 GB GPU in 4-bit. Newer Qwen generations exist; swap the ID after checking license and size |
| Method | QLoRA (4-bit NF4, r=16, all attention + MLP projections) | Trains on one A10G; adapter is a few hundred MB |
| Loss | Assistant tokens only | Model is not trained to reproduce logs |
| Compute | Single node, 1x A10G (g5.xlarge), GPU ML runtime | 3,000 examples x 2 epochs is about 375 optimizer steps |
| Tracking | MLflow experiment; adapter on a UC Volume; optional merged model registered in UC | Fits the existing Databricks stack |

## Mac path (Apple Silicon)
Same task, data and base model family as the Databricks path:
`mlx-community/Qwen3-4B-Instruct-2507-4bit`, LoRA on 16 blocks via
`mlx_lm.lora --mask-prompt`, batch 8, 750 iterations (two passes over 3,000
examples). A small preset (Qwen3-1.7B, batch 2, 1,200 examples, gradient
checkpointing) covers 8-16 GB machines; see the README.

## Data
- Synthetic, template-based: 14 failure categories x 5-6 error phrasings plus an
  `UNKNOWN` label, random job/cluster context, 3-7 noise log lines.
- Three case types: plain; red herring (another category's error appears first
  but was retried successfully); cascade (root error followed by a
  different-looking downstream error; the root is the label).
- About 10% of examples have the key error line truncated.
- 3,000 train / 300 valid / 600 test, balanced by category.
- The last phrasing of every category is held out of train and valid. Half the
  test set uses only those, so the eval reports `seen` and `unseen` separately,
  alongside accuracy per case type.
- Keyword rules ("first error wins", "last error wins") score 42% and 44%.

## Evaluation
Base model zero-shot vs fine-tuned, same rows:
JSON validity, category accuracy and macro-F1, retryable accuracy,
evidence-grounded rate (quoted evidence must appear verbatim in the log).

## Known limits (read before trusting any number)
1. Synthetic test accuracy will be very high and says little about production.
   Templates are far more regular than real logs. The `unseen` slice is the only
   weak signal of generalisation.
2. The gate for real use is a gold set of real failed runs (50-100, hand-labelled).
   Save it as JSONL in the same format and point the `test_file` widget at it.
3. Cascades and red herrings follow a handful of scripted patterns. Real runs
   have messier, genuinely ambiguous multi-cause failures.
4. `root_cause` and `remediation` are near-canonical per category, so the model
   learns a lookup more than a diagnosis. Richer targets need real RCAs or
   LLM-written ones reviewed by a human.
5. Neither training path has been run end to end yet: the code was
   syntax-checked, and the generator and scorer were tested.

## Run order (Databricks; for the Mac see README)
1. Put `rca_common.py`, `01_train_qlora.py`, `02_evaluate.py` in one workspace folder.
2. Create the UC Volume used in the widgets (default `/Volumes/main/rca/qwen_rca`).
3. Run `01_train_qlora` (generates data on first run, trains, saves the adapter).
4. Run `02_evaluate`. Read the failures cell.
5. If it clears your bar on real data, set `uc_model_name` and run the last cell
   of `01` to merge and register.

## Prerequisites to confirm
- The cluster can reach huggingface.co, or the weights are mirrored to a Volume
  (then set `base_model` to that path).
- Qwen weights are approved for use under your model governance process.
