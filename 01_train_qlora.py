# Databricks notebook source
# MAGIC %md
# MAGIC # Qwen job-failure RCA: QLoRA fine-tune
# MAGIC Cluster: single node, one GPU with 24 GB (e.g. g5.xlarge / A10G), GPU ML runtime 15.4 LTS or later.
# MAGIC `rca_common.py` must sit in the same workspace folder as this notebook.

# COMMAND ----------

# MAGIC %pip install -U "transformers>=4.51,<5" "peft>=0.14" "bitsandbytes>=0.45" "accelerate>=1.0" "datasets>=3.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("base_model", "Qwen/Qwen3-4B-Instruct-2507")
dbutils.widgets.text("data_dir", "/Volumes/main/rca/qwen_rca/data")
dbutils.widgets.text("output_dir", "/Volumes/main/rca/qwen_rca/adapter")
dbutils.widgets.text("experiment", "/Shared/qwen-rca-finetune")
dbutils.widgets.text("uc_model_name", "")  # e.g. main.rca.qwen_rca ; empty = skip merge + registration
dbutils.widgets.text("epochs", "2")
dbutils.widgets.text("max_len", "1024")

BASE_MODEL = dbutils.widgets.get("base_model")
DATA_DIR = dbutils.widgets.get("data_dir")
OUTPUT_DIR = dbutils.widgets.get("output_dir")
UC_MODEL = dbutils.widgets.get("uc_model_name").strip()
EPOCHS = float(dbutils.widgets.get("epochs"))
MAX_LEN = int(dbutils.widgets.get("max_len"))

# COMMAND ----------

# MAGIC %md ## 1. Data: generate the synthetic set once, then reuse it

# COMMAND ----------

import os
import rca_common as rc

if not os.path.exists(f"{DATA_DIR}/train.jsonl"):
    rc.write_jsonl(rc.generate(n_train=3000, n_val=300, n_test=600, seed=7), DATA_DIR)
train_rows = rc.read_jsonl(f"{DATA_DIR}/train.jsonl")
val_rows = rc.read_jsonl(f"{DATA_DIR}/valid.jsonl")
print(len(train_rows), "train /", len(val_rows), "val")
print(train_rows[0]["messages"][1]["content"][-500:])

# COMMAND ----------

# MAGIC %md ## 2. Model in 4-bit + LoRA adapters

# COMMAND ----------

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map={"": 0})
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

# COMMAND ----------

# MAGIC %md ## 3. Tokenize. Loss is computed on the assistant JSON only; prompt tokens are masked.

# COMMAND ----------

from datasets import Dataset


def encode(row):
    msgs = row["messages"]
    # enable_thinking is ignored by templates that have no thinking mode
    prompt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tokenizer(msgs[-1]["content"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    # keep the answer intact; if too long, drop the oldest prompt tokens
    p_ids = p_ids[-(MAX_LEN - len(a_ids)):]
    return {"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids}


train_ds = Dataset.from_list([{"messages": r["messages"]} for r in train_rows]).map(encode, remove_columns=["messages"])
val_ds = Dataset.from_list([{"messages": r["messages"]} for r in val_rows]).map(encode, remove_columns=["messages"])
lens = [len(x) for x in train_ds["input_ids"]]
print("tokens per example: max", max(lens), "mean", sum(lens) // len(lens), "| truncated:", sum(l >= MAX_LEN for l in lens))


def collate(batch):
    width = max(len(b["input_ids"]) for b in batch)
    pad = tokenizer.pad_token_id
    return {
        "input_ids": torch.tensor([b["input_ids"] + [pad] * (width - len(b["input_ids"])) for b in batch]),
        "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (width - len(b["input_ids"])) for b in batch]),
        "labels": torch.tensor([b["labels"] + [-100] * (width - len(b["labels"])) for b in batch]),
    }

# COMMAND ----------

# MAGIC %md ## 4. Train (metrics stream to MLflow)

# COMMAND ----------

import mlflow
from transformers import Trainer, TrainingArguments

mlflow.set_experiment(dbutils.widgets.get("experiment"))
os.environ["HF_MLFLOW_LOG_ARTIFACTS"] = "FALSE"

args = TrainingArguments(
    output_dir="/local_disk0/qwen_rca_ckpt",  # fast local disk; final adapter goes to the Volume
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,  # effective batch 16
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.0,
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    group_by_length=True,
    report_to=["mlflow"],
    seed=7,
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collate)

with mlflow.start_run(run_name="qwen-rca-qlora") as run:
    mlflow.log_params({"base_model": BASE_MODEL, "lora_r": 16, "lora_alpha": 32, "max_len": MAX_LEN,
                       "n_train": len(train_rows), "data_dir": DATA_DIR})
    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    mlflow.log_artifacts(OUTPUT_DIR, artifact_path="adapter")
    RUN_ID = run.info.run_id
print("adapter saved to", OUTPUT_DIR, "| run", RUN_ID)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Optional: merge and register in Unity Catalog
# MAGIC Run `02_evaluate` first and register only a model that clears your bar.
# MAGIC Skipped when the `uc_model_name` widget is empty.

# COMMAND ----------

if UC_MODEL:
    import gc
    from peft import PeftModel

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map={"": 0})
    merged = PeftModel.from_pretrained(base, OUTPUT_DIR).merge_and_unload()

    mlflow.set_registry_uri("databricks-uc")
    with mlflow.start_run(run_id=RUN_ID):
        mlflow.transformers.log_model(
            transformers_model={"model": merged, "tokenizer": tokenizer},
            artifact_path="model",  # MLflow 3 prefers name="model"; artifact_path still works
            task="llm/v1/chat",
            input_example={"messages": train_rows[0]["messages"][:2], "max_tokens": 300, "temperature": 0.0},
            registered_model_name=UC_MODEL,
        )
    print("registered", UC_MODEL)
