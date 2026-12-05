"""Put our partial-sketch accuracies next to Sketch-R2CNN Table 3.

Reads results/seed_17/metrics.csv (the bundled seed-17 run) and writes
results/paper_comparison/comparison.csv and comparison.png.

The paper numbers come from Li et al., Sketch-R2CNN (IEEE TVCG 2021):
Table 3 for the first 25%, 50% and 75% of strokes and Table 2 for complete
sketches, both on QuickDraw with 345 categories.
https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf

Run from the repository root:
    python code/compare_paper.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from main import LABELS, RESULTS

PERCENTS = [25, 50, 75, 100]

# QuickDraw, 345 classes. Table 3 (partial) and Table 2 (complete), in percent.
PAPER = {
    "Paper: ResNet50": [25.1, 47.5, 71.1, 82.5],
    "Paper: Sketch-R2CNN (ResNet50)": [24.8, 48.4, 73.1, 84.8],
}
OURS = {
    "Ours: trained on complete drawings": "Complete only",
    "Ours: trained on mixed stages": "Mixed prefixes",
}
PAPER_CLASSES = 345

# Categorical slots 1-4 in fixed order; text stays in neutral inks.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"


def build_table():
    metrics = pd.read_csv(RESULTS / "seed_17" / "metrics.csv")
    metrics = metrics[metrics["group"] == "all"]
    rows = []
    for name, values in PAPER.items():
        rows.append({"model": name, "classes": PAPER_CLASSES, "test_drawings": 2500 * PAPER_CLASSES,
                     **{f"{p}%": v for p, v in zip(PERCENTS, values)}})
    for name, key in OURS.items():
        part = metrics[metrics["model"] == key].set_index("percent")["accuracy"]
        rows.append({"model": name, "classes": len(LABELS), "test_drawings": int(
            metrics[metrics["model"] == key]["n"].iloc[0]),
            **{f"{p}%": round(100 * part[p], 1) for p in PERCENTS}})
    table = pd.DataFrame(rows)
    # Share of the model's own complete-sketch accuracy kept at each cutoff.
    for p in PERCENTS[:-1]:
        table[f"kept_at_{p}%"] = (table[f"{p}%"] / table["100%"]).round(3)
    table["chance_%"] = (100 / table["classes"]).round(1)
    return table


def plot(table, path):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    styles = [("--", "s"), ("--", "D"), ("-", "o"), ("-", "^")]
    for (i, row), color, (line, marker) in zip(table.iterrows(), COLORS, styles):
        ys = [row[f"{p}%"] for p in PERCENTS]
        ax.plot(PERCENTS, ys, line, color=color, linewidth=2, marker=marker,
                markersize=8, markeredgecolor="white", markeredgewidth=1.5,
                label=row["model"], zorder=3)
    # Direct labels at the 25% end, where the lines are furthest apart.
    offsets = {0: 6, 1: -7, 2: 0, 3: 0}
    for i, row in table.iterrows():
        ax.annotate(f"{row['25%']:.1f}%", (25, row["25%"]), xytext=(-12, offsets[i]),
                    textcoords="offset points", ha="right", va="center", fontsize=9, color=INK)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_xticks(PERCENTS, [f"First {p}%" if p < 100 else "Complete" for p in PERCENTS])
    ax.set_xlim(12, 106)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy (%)", color=MUTED)
    ax.set_xlabel("Share of the drawing's strokes shown", color=MUTED)
    ax.tick_params(colors=MUTED)
    ax.set_title("Partial sketches: Sketch-R2CNN Table 3 vs. our six-class CNNs",
                 loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK)
    fig.text(0.01, 0.01,
             "Paper: QuickDraw, 345 classes (chance 0.3%). Ours: 6 classes (chance 16.7%), "
             "900 test drawings, seed 17. Dashed = paper, solid = ours.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    out = RESULTS / "paper_comparison"
    out.mkdir(parents=True, exist_ok=True)
    table = build_table()
    table.to_csv(out / "comparison.csv", index=False)
    plot(table, out / "comparison.png")
    print(table[["model", "classes", "25%", "50%", "75%", "100%"]].to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
