"""Compare both CNNs on the same drawings at 50% and 100% of their strokes."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator


SEEDS = (17, 23, 29, 31, 37)
STAGES = (50, 100)
MODELS = {"Complete only": "complete_only", "Mixed prefixes": "mixed_prefixes"}


def read_pairs(folder, test_labels):
    predictions = pd.read_csv(folder / "predictions.csv", dtype={"id": str})
    predictions = predictions[predictions.percent.isin(STAGES)]
    pairs = predictions.pivot(index=["percent", "id"], columns="model", values="prediction")
    expected = pd.MultiIndex.from_product([STAGES, test_labels.index], names=["percent", "id"])
    if (
        set(pairs.columns) != set(MODELS)
        or not pairs.index.sort_values().equals(expected.sort_values())
        or not pairs.isin(test_labels.unique()).all().all()
    ):
        raise ValueError(f"Incomplete or unexpected model predictions in {folder}")
    return pairs.rename(columns=MODELS).join(test_labels, on="id").reset_index()


def collect(results):
    reference_dir = results / f"seed_{SEEDS[0]}"
    reference_split = (reference_dir / "split_manifest.csv").read_bytes()
    manifest = pd.read_csv(reference_dir / "split_manifest.csv", dtype={"id": str})
    if not manifest.id.is_unique:
        raise ValueError("A drawing appears more than once in the split manifest")
    test_labels = manifest[manifest.split == "test"].set_index("id").label
    reference_settings = json.loads((reference_dir / "settings.json").read_text())
    del reference_settings["seed"]
    frames = []
    for seed in SEEDS:
        folder = results / f"seed_{seed}"
        settings = json.loads((folder / "settings.json").read_text())
        if settings.pop("seed") != seed or settings != reference_settings:
            raise ValueError(f"Training settings or software versions differ in {folder}")
        if (folder / "split_manifest.csv").read_bytes() != reference_split:
            raise ValueError(f"The drawing split differs in {folder}")
        frames.append(read_pairs(folder, test_labels).assign(seed=seed))
    environment = dict(
        reference_settings, training_seeds=SEEDS,
        split_manifest_sha256=hashlib.sha256(reference_split).hexdigest(),
    )
    return pd.concat(frames, ignore_index=True), environment


def summarize(pairs):
    scores = pairs.assign(
        complete_correct=pairs.complete_only == pairs.label,
        mixed_correct=pairs.mixed_prefixes == pairs.label,
    )
    counts = scores.groupby(["seed", "percent"], as_index=False).agg(
        n=("id", "size"), complete_correct=("complete_correct", "sum"),
        mixed_correct=("mixed_correct", "sum"),
    )
    counts["complete_accuracy_pct"] = 100 * counts.complete_correct / counts.n
    counts["mixed_accuracy_pct"] = 100 * counts.mixed_correct / counts.n
    counts["difference_pp"] = 100 * (counts.mixed_correct - counts.complete_correct) / counts.n
    return counts


def plot(summary, path):
    effects = summary.pivot(index="seed", columns="percent", values="difference_pp")
    rows = range(len(effects))
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e4e7e6")
    ax.axvline(0, color="#58676b", lw=1)
    ax.hlines(rows, effects[50], effects[100], color="#b7c1c3", lw=2)
    for stage, color, marker in [(50, "#08796d", "o"), (100, "#77548d", "s")]:
        ax.scatter(
            effects[stage], rows, label=f"{stage}% of strokes",
            color=color, marker=marker, s=64, zorder=3, edgecolors="white",
        )
    ax.set_yticks(rows, [f"Seed {s}" for s in effects.index])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=8)
    ax.margins(x=0.12, y=0.19)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.set_xlabel("Mixed-prefix accuracy minus complete-only accuracy (percentage points)")
    ax.set_title("Effect by training seed", loc="left", fontweight="bold")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the five seed folders")
    parser.add_argument("output", type=Path, help="Directory for the comparison results")
    args = parser.parse_args()
    pairs, environment = collect(args.results)
    summary = summarize(pairs)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as temporary:
        staging = Path(temporary)
        pairs[["seed", "percent", "id", "label", *MODELS.values()]].to_csv(
            staging / "paired_predictions.csv", index=False)
        summary.to_csv(staging / "accuracy.csv", index=False, float_format="%.4f")
        (staging / "settings.json").write_text(json.dumps(environment, indent=2) + "\n")
        plot(summary, staging / "accuracy.png")
        for file in staging.iterdir():
            file.replace(args.output / file.name)


if __name__ == "__main__":
    main()
