"""Result figures for the report and README."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import config as C

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 170})
SHORT = {"image": "Image", "clinical": "Clinical", "text": "Text"}


def _save(fig, name):
    folder = C.ROOT / "docs" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def modality_chart(res):
    rows = [(SHORT[m] + " only", res["single"][m]["test"]["macro_f1"]) for m in C.MODALITIES]
    for key, f in res["fusion"].items():
        if "+" in key:
            rows.append((" + ".join(SHORT[m] for m in key.split("+")), f[f["chosen"]]["test"]["macro_f1"]))
    names, vals = zip(*rows[::-1])
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(names, vals, height=0.6, color=[BLUE if i == 0 else "#b9d5f5" for i in range(len(vals))])
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center")
    ax.set(xlim=(0, 1), xlabel="Macro F1 on the held-out test set")
    ax.set_title("Performance by input", loc="left", fontweight="bold")
    ax.tick_params(length=0)
    _save(fig, "modalities.png")


def confusion_chart(res):
    M = np.array(res["confusion"])
    R = M / M.sum(1, keepdims=True)
    names = ["Melanoma", "Basal cell", "Squamous cell", "Nevus", "Actinic ker.", "Seborrheic ker."]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.imshow(R, cmap=LinearSegmentedColormap.from_list("b", ["#f7fafe", BLUE, "#0d3f7a"]), vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, M[i, j], ha="center", va="center", color="white" if R[i, j] > 0.45 else INK)
    ax.set_xticks(range(6), names, rotation=35, ha="right")
    ax.set_yticks(range(6), names)
    ax.set(xlabel="Predicted", ylabel="Actual")
    ax.set_title("Confusion matrix, test set (number of cases)", loc="left", fontweight="bold")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    _save(fig, "confusion_matrix.png")


def leakage_chart(profiles):
    full = "image+clinical+text"

    def values(p):
        r = profiles[p]
        return [r["single"]["clinical"]["test"]["macro_f1"], r["single"]["text"]["test"]["macro_f1"],
                r["fusion"][full][r["fusion"][full]["chosen"]]["test"]["macro_f1"]]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(3)
    for off, p, color, label in [(-0.2, "leak_free", BLUE, "Without post-diagnosis columns (used)"),
                                 (0.2, "all_columns", ORANGE, "With them (label leakage)")]:
        v = values(p)
        ax.bar(x + off, v, 0.37, color=color, label=label)
        for i, t in zip(x + off, v):
            ax.text(i, t + 0.015, f"{t:.2f}", ha="center")
    ax.set_xticks(x, ["Clinical branch", "Text branch", "Full fusion"])
    ax.set(ylim=(0, 1), ylabel="Macro F1 (test)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_title("Effect of columns written after the diagnosis", loc="left", fontweight="bold", pad=12)
    ax.tick_params(length=0)
    _save(fig, "leakage.png")


def more_data_chart(ext):
    a, b = ext["dermatonet_only"], ext["combined"]
    rows = [("DermatoNet test", *[e["dermatonet_test"]["image"]["accuracy"] for e in (a, b)]),
            ("PAD-UFES-20, held-out patients", *[e["pad_held_out"]["image"]["accuracy"] for e in (a, b)])]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(rows))
    for off, k, color, label in [(-0.2, 1, "#b9d5f5", "Trained on DermatoNet only"),
                                 (0.2, 2, BLUE, "Trained on both datasets")]:
        v = [r[k] for r in rows]
        ax.bar(x + off, v, 0.37, color=color, label=label)
        for i, t in zip(x + off, v):
            ax.text(i, t + 0.015, f"{t:.0%}", ha="center")
    ax.set_xticks(x, [r[0] for r in rows])
    ax.yaxis.set_major_formatter(lambda t, _: f"{t:.0%}")
    ax.set(ylim=(0, 1), ylabel="Accuracy")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_title("Effect of adding the second dataset, photo only", loc="left", fontweight="bold", pad=12)
    ax.tick_params(length=0)
    _save(fig, "more_data.png")


def short_form_chart(res):
    """Does a short form help or hurt, compared with leaving it out?"""
    fus, short = res["fusion"], res["short_form"]
    test = lambda k: fus[k][fus[k]["chosen"]]["test"]["accuracy"]
    groups = [("Photo", [test("image"), short["image+clinical"]["accuracy"], test("image+clinical")]),
              ("Photo + notes", [test("image+text"), short["image+clinical+text"]["accuracy"],
                                 test("image+clinical+text")])]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(groups))
    for k, (color, label) in enumerate([("#d9d9d9", "No clinical form"), ("#8fbdf0", "6 answers"), (BLUE, "Full form")]):
        v = [g[1][k] for g in groups]
        ax.bar(x + 0.27 * (k - 1), v, 0.25, color=color, label=label)
        for i, t in zip(x + 0.27 * (k - 1), v):
            ax.text(i, t + 0.015, f"{t:.0%}", ha="center")
    ax.set_xticks(x, [g[0] for g in groups])
    ax.yaxis.set_major_formatter(lambda t, _: f"{t:.0%}")
    ax.set(ylim=(0, 1), ylabel="Accuracy (test)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.set_title("How much of the clinical form is filled in", loc="left", fontweight="bold", pad=12)
    ax.tick_params(length=0)
    _save(fig, "short_form.png")


def run():
    r = json.loads((C.OUTPUTS / "metrics.json").read_text())["profiles"]
    modality_chart(r["leak_free"])
    confusion_chart(r["leak_free"])
    leakage_chart(r)
    short_form_chart(r["leak_free"])
    path = C.OUTPUTS / "external_test.json"
    ext = json.loads(path.read_text()) if path.exists() else {}
    if {"dermatonet_only", "combined"} <= set(ext):
        more_data_chart(ext)
