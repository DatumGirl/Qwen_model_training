# Databricks notebook source
# MAGIC %md
# MAGIC # Qwen job-failure RCA: evaluation
# MAGIC Scores the base model (zero-shot) and the fine-tuned adapter on the same test rows,
# MAGIC split into phrasings seen in training and phrasings held out of training.

# COMMAND ----------

# MAGIC %pip install -U "transformers>=4.51,<5" "peft>=0.14" "bitsandbytes>=0.45" "accelerate>=1.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("base_model", "Qwen/Qwen3-4B-Instruct-2507")
dbutils.widgets.text("data_dir", "/Volumes/main/rca/qwen_rca/data")
dbutils.widgets.text("adapter_dir", "/Volumes/main/rca/qwen_rca/adapter")
dbutils.widgets.text("experiment", "/Shared/qwen-rca-finetune")
dbutils.widgets.text("test_file", "test.jsonl")  # point this at your real gold set when you have one
dbutils.widgets.text("limit", "300")

BASE_MODEL = dbutils.widgets.get("base_model")
DATA_DIR = dbutils.widgets.get("data_dir")
ADAPTER_DIR = dbutils.widgets.get("adapter_dir")
LIMIT = int(dbutils.widgets.get("limit"))

# COMMAND ----------

import json
import random
import torch
import mlflow
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import rca_common as rc

rows = rc.read_jsonl(f"{DATA_DIR}/{dbutils.widgets.get('test_file')}")
random.Random(0).shuffle(rows)
rows = rows[:LIMIT]

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"  # required for batched generation

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map={"": 0})


@torch.inference_mode()
def predict(model, rows, batch_size=8):
    model.eval()
    outs = []
    for i in range(0, len(rows), batch_size):
        prompts = [
            tokenizer.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for r in rows[i:i + batch_size]
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=300, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        outs += tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs

# COMMAND ----------

# MAGIC %md ## Baseline first (base model, no adapter), then the fine-tuned adapter

# COMMAND ----------

base_out = predict(base, rows)
base_metrics, base_f1 = rc.score(rows, base_out)

tuned = PeftModel.from_pretrained(base, ADAPTER_DIR)
tuned_out = predict(tuned, rows)
tuned_metrics, tuned_f1 = rc.score(rows, tuned_out)

print(f"{'metric':34s} {'base':>8s} {'tuned':>8s}")
for k in tuned_metrics:
    if k != "n":
        print(f"{k:34s} {base_metrics.get(k, float('nan')):8.3f} {tuned_metrics[k]:8.3f}")
print("\nper-category F1 (base -> tuned)")
for c in rc.CATEGORIES:
    print(f"  {c:28s} {base_f1[c]:.2f} -> {tuned_f1[c]:.2f}")

# COMMAND ----------

mlflow.set_experiment(dbutils.widgets.get("experiment"))
with mlflow.start_run(run_name="qwen-rca-eval"):
    mlflow.log_params({"base_model": BASE_MODEL, "adapter_dir": ADAPTER_DIR, "n": len(rows),
                       "test_file": dbutils.widgets.get("test_file")})
    mlflow.log_metrics({f"base_{k}": v for k, v in base_metrics.items() if k != "n"})
    mlflow.log_metrics({f"tuned_{k}": v for k, v in tuned_metrics.items() if k != "n"})
    mlflow.log_metrics({f"tuned_f1_{c}": v for c, v in tuned_f1.items()})
    table = [{"slice": r.get("slice"), "gold": json.loads(r["messages"][-1]["content"])["category"],
              "base_output": b, "tuned_output": t, "log": r["messages"][1]["content"]}
             for r, b, t in zip(rows, base_out, tuned_out)]
    mlflow.log_table(data={k: [x[k] for x in table] for k in table[0]}, artifact_file="predictions.json")

# COMMAND ----------

# MAGIC %md ## Failures to read by hand

# COMMAND ----------

shown = 0
for r, t in zip(rows, tuned_out):
    gold = json.loads(r["messages"][-1]["content"])
    pred = rc.parse_prediction(t)
    if not pred or pred.get("category") != gold["category"]:
        print("GOLD:", gold["category"], "| PRED:", (pred or {}).get("category"), "| slice:", r.get("slice"))
        print(r["messages"][1]["content"][-400:], "\n", "-" * 80)
        shown += 1
        if shown == 10:
            break
