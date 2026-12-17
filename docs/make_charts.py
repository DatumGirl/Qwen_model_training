"""Regenerate the README charts:  python docs/make_charts.py   (needs matplotlib)

Numbers are from the run logged in README.md (M3 Max, 200 iterations) and from
the generator with seed 7. If results.json exists, a results chart is drawn too.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "img")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 160, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def finish(ax, title, sub=None):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=22 if sub else 10)
    if sub:
        ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=10, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def loss_curve():
    it = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
    train = [0.694, 0.054, 0.031, 0.022, 0.020, 0.021, 0.019, 0.015, 0.018, 0.017]
    v_it, val = [1, 100, 200], [3.108, 0.023, 0.014]
    fig, ax = plt.subplots(figsize=(7.2, 4))
    ax.plot(it, train, color=BLUE, linewidth=2, marker="o", markersize=5, label="Training loss")
    ax.plot(v_it, val, color=ORANGE, linewidth=2, linestyle=(0, (4, 3)), marker="s", markersize=7, label="Validation loss (measured 3 times)")
    ax.set_yscale("log")
    ax.set_ylim(0.007, 5)
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 3])
    ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"])
    ax.set_xlabel("Iteration (8 examples each)")
    ax.set_ylabel("Loss (log scale)")
    ax.annotate("3.108 before training", (1, 3.108), xytext=(12, -2), textcoords="offset points", fontsize=10, color=INK)
    ax.annotate("val 0.014", (200, 0.014), xytext=(-4, -17), textcoords="offset points", fontsize=10, color=INK, ha="right")
    ax.annotate("train 0.017", (200, 0.017), xytext=(-4, 12), textcoords="offset points", fontsize=10, color=INK, ha="right")
    ax.legend(frameon=False, loc="upper right")
    finish(ax, "Loss during fine-tuning", "Most of the learning happens in the first 40 iterations")
    fig.savefig(os.path.join(OUT, "loss_curve.png")); plt.close(fig)


def dataset_mix():
    names, counts = ["Plain", "Red herring", "Cascade"], [1333, 1026, 641]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    bars = ax.barh(names[::-1], counts[::-1], color=BLUE, height=0.55)
    for b, c in zip(bars, counts[::-1]):
        ax.text(c + 20, b.get_y() + b.get_height() / 2, f"{c:,}  ({c / 30:.0f}%)", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, 1700)
    ax.set_xlabel("Training examples (of 3,000)")
    finish(ax, "Case types in the training set")
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.savefig(os.path.join(OUT, "dataset_mix.png")); plt.close(fig)


def grouped(groups, series, title, sub, fname, ylabel="Category accuracy (%)"):
    fig, ax = plt.subplots(figsize=(7.2, 4))
    n, w = len(series), 0.8 / len(series)
    for i, (name, vals, color) in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * w for g in range(len(groups))]
        ax.bar(xs, vals, width=w - 0.04, color=color, label=name)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups)
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel(ylabel)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=n)
    finish(ax, title, sub)
    fig.savefig(os.path.join(OUT, fname)); plt.close(fig)


def baselines():
    grouped(["Overall", "Plain", "Red herring", "Cascade"],
            [("Label the first error", [42, 59, 1, 65], BLUE), ("Label the last error", [44, 52, 61, 0], ORANGE)],
            "Simple keyword rules fail", "Each rule collapses on one case type (600 test rows)", "baselines.png")


def results():
    path = os.path.join(os.path.dirname(__file__), "..", "results.json")
    if not os.path.exists(path):
        return
    r = json.load(open(path))
    keys = [("category_accuracy", "Overall"), ("category_accuracy_plain", "Plain"),
            ("category_accuracy_red_herring", "Red herring"), ("category_accuracy_cascade", "Cascade"),
            ("category_accuracy_unseen", "Unseen\nphrasing")]
    series = []
    if "base" in r:
        series.append(("Base Qwen3-4B (no training)", [100 * r["base"].get(k, 0) for k, _ in keys], BLUE))
    series.append(("Fine-tuned (LoRA)", [100 * r["tuned"].get(k, 0) for k, _ in keys], ORANGE))
    grouped([lab for _, lab in keys], series, "Before and after fine-tuning",
            f"Same {r['n']} test rows, synthetic data", "results.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    loss_curve(); dataset_mix(); baselines(); results()
    print(sorted(os.listdir(OUT)))
