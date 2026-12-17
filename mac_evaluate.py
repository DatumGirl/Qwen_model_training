"""Evaluate base vs LoRA-tuned Qwen on the Mac with MLX.

    python mac_evaluate.py                 # 300 test rows, both models
    python mac_evaluate.py --limit 40      # quicker
    python mac_evaluate.py --skip-base     # tuned model only

Writes results.json and prints a side-by-side table.
"""
import argparse
import gc
import json
import random

import mlx.core as mx
from mlx_lm import generate, load

import rca_common as rc


def predict(model, tokenizer, rows, thinking, max_tokens):
    outs = []
    for i, r in enumerate(rows, 1):
        prompt = tokenizer.apply_chat_template(
            r["messages"][:-1], add_generation_prompt=True, enable_thinking=thinking
        )
        outs.append(generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False))
        if i % 20 == 0:
            print(f"  {i}/{len(rows)}", flush=True)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    ap.add_argument("--adapter", default="adapters")
    ap.add_argument("--data", default="data")
    ap.add_argument("--test-file", default="test.jsonl", help="point at a real gold set when you have one")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--skip-base", action="store_true")
    a = ap.parse_args()

    rows = rc.read_jsonl(f"{a.data}/{a.test_file}")
    random.Random(0).shuffle(rows)
    rows = rows[: a.limit]
    results = {"model": a.model, "n": len(rows)}
    f1 = {}

    if not a.skip_base:
        print("base model (zero-shot)")
        model, tok = load(a.model)
        # Thinking-capable Qwen3 variants reason by default; switch that off so the base
        # model answers directly. Instruct-2507 models ignore the flag.
        base_out = predict(model, tok, rows, thinking=False, max_tokens=a.max_tokens)
        results["base"], f1["base"] = rc.score(rows, base_out)
        del model
        gc.collect()
        mx.clear_cache()

    print("fine-tuned model")
    model, tok = load(a.model, adapter_path=a.adapter)
    # mlx-lm trains on the default chat template, so generate with the same one.
    tuned_out = predict(model, tok, rows, thinking=True, max_tokens=a.max_tokens)
    results["tuned"], f1["tuned"] = rc.score(rows, tuned_out)
    results["per_category_f1"] = f1

    cols = [c for c in ("base", "tuned") if c in results]
    print(f"\n{'metric':34s}" + "".join(f"{c:>9s}" for c in cols))
    for k in results["tuned"]:
        if k != "n":
            print(f"{k:34s}" + "".join(f"{results[c].get(k, float('nan')):9.3f}" for c in cols))

    print("\nfirst failures of the tuned model:")
    shown = 0
    for r, t in zip(rows, tuned_out):
        gold = json.loads(r["messages"][-1]["content"])["category"]
        pred = (rc.parse_prediction(t) or {}).get("category")
        if pred != gold:
            print(f"  gold={gold} pred={pred} slice={r.get('slice')} | raw: {t[:120]!r}")
            shown += 1
            if shown == 8:
                break
    if not shown:
        print("  none")

    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nwrote results.json")


if __name__ == "__main__":
    main()
