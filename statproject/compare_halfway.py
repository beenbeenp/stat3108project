"""Evaluate the bundled seed-17 CNNs at two definitions of halfway."""

import math

import numpy as np
import pandas as pd
import torch

from live_draw import load_models
from main import BATCH, LABELS, PER_CLASS, ROOT, input_tensor, load_drawings, n_visible, render
from matplotlib import pyplot as plt


def stroke_length(stroke):
    xs, ys = stroke
    return sum(
        math.hypot(x1 - x0, y1 - y0)
        for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:])
    )


def cut_at_distance(strokes, distance):
    """Keep the path through the cut point, skipping travel between strokes."""
    visible = []
    for xs, ys in strokes:
        cut_x, cut_y = [xs[0]], [ys[0]]
        visible.append((cut_x, cut_y))
        for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            if length and distance <= length:
                fraction = distance / length
                cut_x.append(x0 + fraction * (x1 - x0))
                cut_y.append(y0 + fraction * (y1 - y0))
                return visible
            cut_x.append(x1)
            cut_y.append(y1)
            distance -= length
    return visible


def halfway_views(strokes):
    lengths = [stroke_length(stroke) for stroke in strokes]
    total = sum(lengths)
    if total == 0:
        raise ValueError("Half of pen-down distance is undefined for a point-only sketch.")
    count = n_visible(strokes, 50)
    half_line = cut_at_distance(strokes, total / 2)
    pixels = [render(half_line, len(half_line)), render(strokes, count), render(strokes, len(strokes))]
    return pixels, count, sum(lengths[:count]) / total


@torch.inference_mode()
def evaluate():
    manifest = pd.read_csv(ROOT / "results/seed_17/split_manifest.csv", dtype={"id": str})
    test = manifest.loc[manifest["split"] == "test", ["id", "label", "strokes"]].copy()
    drawings = {r["id"]: r for label in LABELS for r in load_drawings(label, PER_CLASS)}
    images, counts, fractions = [], [], []
    for row in test.itertuples(index=False):
        drawing = drawings[row.id]
        if drawing["label"] != row.label or len(drawing["strokes"]) != row.strokes:
            raise ValueError(f"Cached drawing differs from the manifest for {row.id}")
        views, count, fraction = halfway_views(drawing["strokes"])
        images.append(views)
        counts.append(count)
        fractions.append(fraction)
    test["visible_strokes_at_half_count"] = counts
    test["line_fraction_at_half_count"] = fractions

    images = np.asarray(images)
    stages = ("half_length", "half_strokes", "complete")
    for name, model in load_models().items():
        guesses = []
        for start in range(0, len(images), BATCH):
            batch = torch.from_numpy(images[start:start + BATCH].reshape(-1, 32, 32))
            guess = model(input_tensor(batch)).argmax(1).cpu().numpy()
            guesses.append(guess.reshape(-1, len(stages)))
        labels = np.asarray(LABELS)[np.concatenate(guesses)]
        for i, stage in enumerate(stages):
            test[f"{stage}_{name.lower().replace(' ', '_')}"] = labels[:, i]
    return test.reset_index(drop=True), images


def save_example(test, images, path):
    # The README follows this four-stroke bicycle through both cuts.
    index, = test.index[test["id"] == "6345539878649856"]
    row = test.loc[index]
    panels = [
        ("Half the line length", 0.5, row.half_length_mixed_prefixes),
        (f"{row.visible_strokes_at_half_count} of {row.strokes} strokes",
         row.line_fraction_at_half_count, row.half_strokes_mixed_prefixes),
        ("Finished drawing", 1.0, row.complete_mixed_prefixes),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.2))
    for ax, pixels, (title, fraction, guess) in zip(axes, images[index], panels):
        ax.imshow(pixels, cmap="gray_r", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=13, fontweight="bold", pad=7)
        ax.set_xlabel(f"{fraction:.0%} of line length\nMixed model guessed {guess}",
                      fontsize=10, linespacing=1.4, labelpad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#cfd4d7")
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.24, top=0.85, wspace=0.12)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    test, images = evaluate()
    out = ROOT / "results/halfway_seed_17"
    out.mkdir(exist_ok=True)
    test.to_csv(out / "predictions.csv", index=False, float_format="%.8f")
    save_example(test, images, out / "bicycle.png")
    for stage in ("half_length", "half_strokes", "complete"):
        complete = test[f"{stage}_complete_only"] == test["label"]
        mixed = test[f"{stage}_mixed_prefixes"] == test["label"]
        print(f"{stage:12s}  complete-only {complete.sum()}/{len(test)}"
              f"  mixed {mixed.sum()}/{len(test)}")


if __name__ == "__main__":
    main()
