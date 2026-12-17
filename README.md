# Fine-tuning Qwen to diagnose failed data jobs

A complete, small, runnable example of fine-tuning an open-weight language
model (Qwen) on a laptop. The model learns to read the log of a failed
Databricks job and say what went wrong, as structured JSON.

It is written so that a student who has used Qwen through a chat window can
follow every step: what the data looks like, what "training" actually changes,
how to read the loss curve, and how to tell whether the result is any good.

**Contents:** [Big picture](#1-the-big-picture) ·
[Background](#2-background-in-plain-words) · [The task](#3-the-task) ·
[The dataset](#4-the-dataset) · [Training](#5-training) ·
[Evaluation](#6-evaluation) · [Run it](#7-run-it-yourself) ·
[Experiments](#8-experiments-to-try) · [Glossary](#9-glossary) ·
[Limits](#10-limits)

---

## 1. The big picture

```mermaid
flowchart LR
    A["Generate data<br/>3,900 examples"] --> B["Load Qwen3-4B<br/>(frozen)"]
    B --> C["Attach LoRA adapters<br/>0.18% of weights"]
    C --> D["Train<br/>200 iterations"]
    D --> E["Save adapters<br/>29 MB file"]
    E --> F["Evaluate<br/>base vs fine-tuned"]
```

| Step | What happens | File |
|---|---|---|
| 1 | Write synthetic training examples: a log plus the correct answer | `rca_common.py` |
| 2 | Download Qwen and freeze it; its 4 billion weights never change | `mac_train.sh` |
| 3 | Add small trainable "adapter" matrices beside 16 of its layers | `mac_train.sh` |
| 4 | Show the model examples and nudge the adapters towards the right answers | `mac_train.sh` |
| 5 | Save only the adapters | `adapters/` |
| 6 | Ask the original and the fine-tuned model the same unseen questions and score both | `mac_evaluate.py` |

`run_all.sh` runs all six.

---

## 2. Background in plain words

### What is Qwen?

Qwen is a family of language models from Alibaba whose weights are published
openly, so anyone can download and run them. This project uses
**Qwen3-4B-Instruct-2507**: about 4 billion parameters, small enough for a
laptop, released under the Apache 2.0 license. On a Mac we use a copy
converted for Apple's MLX framework and compressed to 4 bits per weight
(`mlx-community/Qwen3-4B-Instruct-2507-4bit`).

### What is a parameter (weight)?

A model is a very large pile of numbers. Text goes in, gets multiplied through
those numbers layer by layer, and a prediction for the next word comes out.
"Training" means changing the numbers so the predictions get better.

### Why fine-tune instead of just writing a good prompt?

A prompt tells a general model what you want each time. Fine-tuning changes
the model so that it already behaves that way. It helps when you need:

- a fixed output format every time (here, strict JSON);
- judgement the base model does not have by default (here, "ignore errors that
  were retried", "blame the root cause, not the symptom");
- a small, cheap model to do a narrow job that would otherwise need a large one.

### What is LoRA?

Changing all 4 billion numbers needs a lot of memory and time. **LoRA**
(Low-Rank Adaptation) freezes them and trains a small correction instead.

```mermaid
flowchart LR
    X["input x"] --> W["W<br/>original weights<br/>FROZEN"]
    X --> A["A<br/>small matrix<br/>trained"]
    A --> B["B<br/>small matrix<br/>trained"]
    W --> S(("+"))
    B --> S
    S --> Y["output"]
```

In one formula: `output = W·x + B·A·x`.

- `W` is a big square grid of numbers. Say it is 2,000 × 2,000: that is
  4,000,000 numbers.
- `A` and `B` are thin. With **rank 8**, `A` is 8 × 2,000 and `B` is
  2,000 × 8: together 32,000 numbers, under 1% of `W`.
- `B` starts as all zeros, so before training the model behaves exactly like
  the original. Training grows the correction.

In this run LoRA trained **7.34 million** parameters out of **4,022 million**
(0.182%), and the result is a 29 MB file instead of a multi-gigabyte model.

### What is 4-bit quantization?

Each weight is normally stored with 16 or 32 bits. Storing it with 4 bits
makes the model about four times smaller and lets it fit in laptop memory, at
a small cost in precision. Training LoRA adapters on top of a quantized model
is often called QLoRA.

### What are tokens and the chat template?

Models read numbers, not text. A tokenizer splits text into pieces (tokens)
and maps each to an integer. Chat models also expect role markers around each
message; the chat template adds them:

```
<|im_start|>system
You are a Databricks reliability engineer...<|im_end|>
<|im_start|>user
Job: orders_nightly | Task: build_gold ...
--- log tail ---
...<|im_end|>
<|im_start|>assistant
{"category": "DRIVER_OOM", ...}<|im_end|>
```

One example here is about 900 tokens, of which about 120 are the answer.

### What is loss?

For every position in the answer, the model predicts the next token. **Loss**
measures how surprised it was by the correct token: 0 means it was certain and
right; large means it was wrong. Training lowers the loss. Loss is not
accuracy, which is why there is a separate evaluation step.

---

## 3. The task

**Input:** context about a failed job run and the last lines of its log.

**Output:** one JSON object.

```json
{
  "category": "DRIVER_OOM",
  "root_cause": "The driver ran out of memory in task export_feed, most likely from pulling a large result set onto the driver.",
  "evidence": "java.lang.OutOfMemoryError: GC overhead limit exceeded",
  "remediation": "Stop collecting large data to the driver: write results to a table instead ...",
  "retryable": false
}
```

| Field | Meaning | How it is checked |
|---|---|---|
| `category` | One of 15 labels | Must equal the correct label |
| `evidence` | The log line that proves it | Must appear word for word in the log |
| `retryable` | Would simply re-running fix it? | Must equal the correct true/false |
| `root_cause`, `remediation` | Explanation and fix | Read by a person |

The 15 labels: `DRIVER_OOM`, `EXECUTOR_OOM`, `SCHEMA_MISMATCH`,
`MISSING_OBJECT`, `PERMISSION_DENIED`, `LIBRARY_ERROR`,
`CLUSTER_START_FAILURE`, `SPOT_PREEMPTION`, `TIMEOUT`,
`CONCURRENT_WRITE_CONFLICT`, `DATA_QUALITY`, `CODE_BUG`,
`EXTERNAL_DEPENDENCY`, `CREDENTIAL_EXPIRED`, `UNKNOWN`.

---

## 4. The dataset

There is no public dataset of labelled Databricks failures, so the data is
**synthetic**: `rca_common.py` builds each log from templates with random job
names, tables, timestamps and noise lines. The same seed always produces the
same data.

| Split | Rows | Used for |
|---|---|---|
| train | 3,000 | Updating the adapters |
| valid | 300 | Checking loss on unseen rows during training |
| test | 600 | Final scoring, never seen in training |

Every label has the same number of rows (200 in train), so the model cannot
score well by favouring a common label.

### Three kinds of case

![Case types in the training set](docs/img/dataset_mix.png)

**Plain.** One real error among harmless noise lines.

```
18:51:30 WARN SchemaUtils: column store_id is nullable in source ...
18:54:58 WARN GarbageCollectionMonitor: full GC took 2.1s on driver
18:55:43 ERROR ModuleNotFoundError: No module named 'pyarrow'
```
Answer: `LIBRARY_ERROR`.

**Red herring.** A scary error that was retried and recovered, then the real one.

```
06:14:39 WARN executor 24 was killed: exit code 137 (OOMKilled) (attempt 1/3), will retry
06:15:08 INFO Retry 2/3 succeeded for task merge_upsert
06:28:27 ERROR Login failed for user 'svc-analytics'. Reason: The password of the account has expired.
```
Answer: `CREDENTIAL_EXPIRED`, not `EXECUTOR_OOM`.

**Cascade.** The real error, then a different-looking error it caused later.

```
00:29:15 ERROR java.lang.OutOfMemoryError: GC overhead limit exceeded
01:00:49 ERROR NameError: name 'run_date' is not defined
```
Answer: `DRIVER_OOM`. The driver restarted and lost its variables; the
`NameError` is only a symptom.

Two more twists:

- **`UNKNOWN`:** some logs contain only "Task failed. See logs." The right
  answer is to say the cause is unknown rather than guess.
- **Truncated lines:** about 10% of examples have the key error line cut off.

### Why not just match keywords?

Red herrings and cascades pull in opposite directions: in one the *first*
error is wrong, in the other the *last* error is wrong. Two simple rules,
scored on the test set:

![Keyword rules](docs/img/baselines.png)

Neither rule gets above 44% overall. The model has to read what happened
between the errors.

### Testing on phrasings it has never seen

Each label has five or six ways its error can be worded. The last wording of
every label is **never used in training**; half of the test set uses only
those. If the model scores well on "seen" wordings but badly on "unseen" ones,
it memorised strings instead of learning the idea.

---

## 5. Training

Training is one command, `mlx_lm.lora`, called from `mac_train.sh`:

| Setting | Value in this run | Meaning |
|---|---|---|
| `--model` | Qwen3-4B-Instruct-2507, 4-bit | The frozen base model |
| `--num-layers` | 16 | How many layers get LoRA adapters |
| rank | 8 | Width of the `A` and `B` matrices |
| `--batch-size` | 8 | Examples per iteration |
| `--iters` | 200 | Iterations (200 × 8 = 1,600 examples seen) |
| `--learning-rate` | 1e-4 | Size of each update |
| `--mask-prompt` | on | Compute loss only on the answer, not on the log |
| `--max-seq-length` | 1,536 | Longer examples are cut off; the longest here is about 1,150 tokens |

Each iteration:

```mermaid
flowchart LR
    A["Take 8 examples"] --> B["Model predicts<br/>each answer token"]
    B --> C["Loss: how wrong<br/>were the predictions?"]
    C --> D["Gradients: which way<br/>to move A and B"]
    D --> E["Update the adapters"]
    E --> A
```

### What happened in this run

Apple M3 Max, 128 GB memory. Training took 61 minutes.

![Loss curve](docs/img/loss_curve.png)

How to read it:

- **Blue (training loss)** is the error on the examples just trained on. It
  drops from 0.69 to 0.05 within 40 iterations: the model quickly learns the
  JSON shape and the fixed wording of the answers.
- **Orange (validation loss)** is the error on 300 rows the model never trains
  on. It falls from 3.11 before training to 0.014.
- **The two lines end close together.** That is the sign you want. If training
  loss kept falling while validation loss rose, the model would be memorising
  (overfitting).
- **The curve is flat after about iteration 100.** More iterations would add
  little, which is why this run stops at 200.
- **Low loss is expected here** because the answers follow templates. It does
  not prove the model picks the right root cause. Section 6 measures that.

A lesson from an earlier attempt: with the limit at 1,024 tokens, a few
examples were cut off at the end, which is where the answer is. The limit was
raised to 1,536 before this run. Always check that your longest example fits.

The raw output of this run is in [`logs/train.log`](logs/train.log) and
[`logs/eval.log`](logs/eval.log) (colour codes and progress-bar redraws removed).

---

## 6. Evaluation

`mac_evaluate.py` takes 300 test rows, hides the answers, and asks two models
to respond: the original Qwen (no training) and Qwen with the adapters loaded.
The same scorer grades both.

| Metric | Question it answers |
|---|---|
| JSON validity | Did it output parseable JSON at all? |
| Category accuracy | Did it name the right root cause? |
| Macro-F1 | Same, averaged per label so no label dominates |
| Retryable accuracy | Did it get the true/false flag right? |
| Evidence grounded | Is the quoted evidence really in the log? (catches made-up evidence) |

Accuracy is also reported separately for plain, red herring, cascade, and
seen versus unseen phrasings.

### Results

Qwen3-4B-Instruct-2507 (4-bit), LoRA rank 8 on 16 layers, 200 iterations,
scored on 300 test rows. Numbers are from `results.json`.

![Before and after fine-tuning](docs/img/results.png)

| Metric | Base model | Fine-tuned |
|---|---|---|
| Valid JSON | 91.7% | 100% |
| Category accuracy | 66.3% | **94.7%** |
| Macro-F1 | 0.67 | 0.94 |
| Retryable flag correct | 66.3% | 99.0% |
| Evidence found in the log | 81.3% | 99.0% |

Category accuracy by slice:

| Slice | Rows | Base | Fine-tuned |
|---|---|---|---|
| Plain | 141 | 76.6% | 97.2% |
| Red herring | 97 | 58.8% | 89.7% |
| Cascade | 62 | 54.8% | 96.8% |
| Seen phrasing | 157 | 66.9% | 98.1% |
| Unseen phrasing | 143 | 65.7% | 90.9% |

What this shows:

- **Fine-tuning helped a lot,** on about an hour of laptop training and a
  29 MB adapter: 66% to 95% overall.
- **The base model was not useless.** With only the instructions in the
  prompt it got two thirds right, well above the keyword rules (42-44%).
- **Cascades were learned almost completely** (55% to 97%).
- **Red herrings remain the hardest case** (90%): the model still sometimes
  blames an error that had already recovered.
- **There is a real gap between seen and unseen phrasings** (98% vs 91%).
  Some of what the model learned is tied to exact wording.
- **`DATA_QUALITY` is the weakest label** (F1 0.67). Its held-out phrasing is a
  "cannot cast value" error, which the model files under `SCHEMA_MISMATCH`.
  That is partly a labelling ambiguity in the data, not only a model error.

Sixteen of the 300 answers were wrong. All 16 were valid JSON with a
confident-sounding explanation, which is the practical risk of a model like
this: wrong answers look exactly like right ones.

A side effect to know about: the fine-tuned model starts each answer with an
empty `<think></think>` block, because the chat template used during training
includes one. The parser strips it.

These are scores on synthetic data. See [Limits](#10-limits).

---

## 7. Run it yourself

**Use the trained adapter without training.** The adapter from the run above
is in this repo (`adapters/`, 29 MB). On an Apple Silicon Mac:

    git clone https://github.com/DatumGirl/Qwen_model_training.git
    cd Qwen_model_training
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements-mac.txt
    python rca_common.py --out data
    python mac_evaluate.py --limit 20

The base model (a few GB) downloads on first use; the adapter is loaded on top.

**Train it yourself on an Apple Silicon Mac** (developed on an M3 Max with 128 GB).
This overwrites `adapters/`:

    git clone https://github.com/DatumGirl/Qwen_model_training.git
    cd Qwen_model_training
    ITERS=200 ./run_all.sh

This creates a Python environment, installs `mlx-lm`, generates the data,
downloads the model, trains, and evaluates. Wait for "All done." Do not press
Ctrl+C before the adapters are saved, or the run is lost.

Smaller Macs (8-16 GB):

    MODEL=mlx-community/Qwen3-1.7B-4bit BATCH=2 LAYERS=8 ITERS=600 N_TRAIN=1200 \
      EXTRA=--grad-checkpoint ./mac_train.sh
    python mac_evaluate.py --model mlx-community/Qwen3-1.7B-4bit

Try the fine-tuned model on one test example:

    source .venv/bin/activate
    mlx_lm.generate --model mlx-community/Qwen3-4B-Instruct-2507-4bit --adapter-path adapters \
      --max-tokens 300 --prompt "$(python -c "import rca_common as r; print(r.read_jsonl('data/test.jsonl')[0]['messages'][1]['content'])")"

Look at the data without any ML libraries:

    python rca_common.py --out data
    head -n 1 data/train.jsonl | python -m json.tool

**NVIDIA GPU / Databricks:** `01_train_qlora.py` and `02_evaluate.py` do the
same thing with PyTorch, Transformers and PEFT, with the LoRA setup and loss
masking written out by hand. They are a good second read once the Mac path
makes sense. See `PLAN.md`.

---

## 8. Experiments to try

Change one thing, re-run, and compare `results.json`.

1. **Less data.** `N_TRAIN=300`. How few examples are enough?
2. **Smaller model.** `MODEL=mlx-community/Qwen3-1.7B-4bit`. Where does it
   start failing: red herrings, cascades, or unseen phrasings?
3. **Fewer adapted layers.** `LAYERS=4`. Does accuracy drop?
4. **No prompt masking.** Remove `--mask-prompt` in `mac_train.sh`. The loss
   will look very different. Why?
5. **Harder data.** Add a new failure category or a new cascade pair in
   `rca_common.py` and see whether the model learns it.
6. **Real logs.** Hand-label 20 real failures in the same JSONL format and run
   `python mac_evaluate.py --test-file your_file.jsonl`.

---

## 9. Glossary

| Term | Meaning |
|---|---|
| Base model | The original downloaded model, before any training here |
| Fine-tuning | Further training a model on your own examples |
| LoRA | Training small add-on matrices instead of the whole model |
| Adapter | The trained add-on; a small file loaded on top of the base model |
| Rank | The width of the adapter matrices; higher means more capacity |
| Quantization | Storing weights with fewer bits to save memory |
| Token | A piece of text the model reads as one unit |
| Chat template | The role markers wrapped around each message |
| Iteration | One update step on one batch of examples |
| Batch size | Examples per iteration |
| Learning rate | How big each update is |
| Loss | How wrong the predictions were; lower is better |
| Validation set | Rows held back to check for overfitting during training |
| Test set | Rows held back for the final score |
| Overfitting | Doing well on training rows but badly on new ones |
| Zero-shot | Asking a model to do a task with no training on it |
| MLX | Apple's machine-learning framework for Apple Silicon |

---

## 10. Limits

- **The data is synthetic.** Real logs are longer, messier and more
  ambiguous. Scores here show the method works; they are not evidence of
  accuracy on real failures.
- **The explanations are templated.** `root_cause` and `remediation` are
  nearly the same for every example of a label, so the model mostly learns
  classification with grounded evidence, not free-form diagnosis.
- **Cascades and red herrings follow a few scripted patterns.**
- **The next real step** is a hand-labelled set of real failed runs.

## Repo map

| File | Purpose |
|---|---|
| `rca_common.py` | Labels, data generator, output parser, scorer (plain Python) |
| `run_all.sh` | One command: set up, train, evaluate |
| `mac_train.sh` | The `mlx_lm.lora` training call |
| `mac_evaluate.py` | Base versus fine-tuned comparison |
| `01_train_qlora.py`, `02_evaluate.py` | The same pipeline for an NVIDIA GPU on Databricks |
| `docs/make_charts.py` | Regenerates the charts in this README |
| `adapters/` | Trained LoRA weights and their config from the logged run |
| `results.json`, `logs/` | Scores and raw output of the logged run |
| `PLAN.md` | Design decisions |

## License

MIT
