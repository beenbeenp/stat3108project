"""Rebuild the README training diagrams from the split, sketches and seed-17 weights."""

from io import StringIO

import matplotlib as mpl
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle

from live_draw import load_models
from main import BATCH, LABELS, MODEL_NAMES, PERCENT, PER_CLASS, ROOT
from main import four_views, input_tensor, load_drawings, n_visible, plt


TRAIN_BIKE = "6412254817812480"
TEST_BIKE = "6345539878649856"
SEED = 17
INK, MUTED, RULE = "#192d39", "#495e69", "#c5d0d3"
BLUE, RUST = "#365e84", "#a54928"
LANES = [(BLUE, "#edf3f8"), (RUST, "#fcf1eb")]
WIDTH = 1080


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 100, height / 100))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, value, size=17, *, bold=False, color=INK, align="left"):
    ax.text(x, y, value, fontsize=size * 0.72, color=color, ha=align, va="center",
            fontweight="bold" if bold else "normal", zorder=5)


def box(ax, x, y, width, height, fill, edge="none"):
    ax.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor=edge, lw=0.8))


def arrow(ax, x1, x2, y, color=MUTED):
    ax.annotate("", (x2, y), (x1, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))


def tile(ax, pixels, x, y, size, vmax=255):
    box(ax, x - 1, y - 1, size + 2, size + 2, "white", RULE)
    ax.imshow(pixels, extent=(x, x + size, y + size, y), cmap="gray_r",
              vmin=0, vmax=vmax, origin="upper", interpolation="none", zorder=3)


def replay_stages(manifest):
    """Replay train_model's two NumPy generators up to the fourth visit."""
    ids = manifest.index[manifest["split"] == "train"].to_numpy()
    index = manifest.index[manifest["id"] == TRAIN_BIKE].item()
    order_rng = np.random.default_rng(SEED)
    stage_rng = np.random.default_rng(SEED + 1)
    visits = []
    for _ in range(4):
        order = order_rng.permutation(ids)
        for start in range(0, len(order), BATCH):
            batch = order[start:start + BATCH]
            stages = stage_rng.integers(0, len(PERCENT), size=len(batch))
            visits.extend(stages[batch == index])
    return visits


def training_figure(strokes, visits):
    fig, ax = canvas(565)
    label(ax, 28, 39, "What each model sees during training", 32, bold=True)
    label(ax, 28, 76, "One four-stroke bicycle from the training split, shown on its first four visits.", 20)
    centers = [290, 410, 530, 650]
    for epoch, x in enumerate(centers, 1):
        label(ax, x, 116, f"Epoch {epoch}", bold=True, align="center")
    label(ax, 796, 116, "Parameter update", bold=True)
    pixels = four_views(strokes)
    policies = [
        ("A   Complete only", "Always select", "the 100% view.", [3] * len(visits)),
        ("B   Mixed prefixes", "Sample one stage.", "Each has a ¼ chance.", visits),
    ]
    for row, (name, line1, line2, stages) in enumerate(policies):
        y = 136 + 134 * row
        color, tint = LANES[row]
        box(ax, 28, y, 1024, 120, tint)
        box(ax, 28, y, 5, 120, color)
        label(ax, 46, y + 30, name, 19, bold=True, color=color)
        label(ax, 46, y + 65, line1)
        label(ax, 46, y + 89, line2)
        for x, stage in zip(centers, stages):
            tile(ax, pixels[stage], x - 34, y + 10, 68)
            count = n_visible(strokes, PERCENT[stage])
            label(ax, x, y + 98, f"{PERCENT[stage]}% · {count}/4", 16, align="center")
        arrow(ax, 711, 778, y + 58, color)
        label(ax, 796, y + 32, f"CNN {name[0]}", 21, bold=True, color=color)
        label(ax, 796, y + 62, "Target = bicycle", 17)
        label(ax, 796, y + 89, f"Update {name[0]}’s own weights.", 17)
    label(ax, 28, 429, "How a training run becomes a test score", 22, bold=True)
    for x, title, one, two in [
        (28, "Fit on 4,200 drawings", "Same initialization and ID order.", "Cross-entropy · Adam · 8 epochs"),
        (395, "Select on 900 drawings", "Keep each model’s best epoch by", "mean accuracy over all four stages."),
        (769, "Test on 900 drawings", "Both saved models see the same", "held-out image at each cut."),
    ]:
        label(ax, x, 471, title, 18, bold=True)
        label(ax, x, 503, one, 16, color=MUTED)
        label(ax, x, 528, two, 16, color=MUTED)
    arrow(ax, 348, 381, 471)
    arrow(ax, 719, 752, 471)
    return fig


@torch.inference_mode()
def forward_trace(model, batch):
    # Capture the two pooled feature maps and the hidden dense activations.
    maps = []
    x = batch
    for layer in model:
        x = layer(x)
        if isinstance(layer, torch.nn.MaxPool2d):
            maps.append(x[0].mean(dim=0).cpu().numpy())
        if isinstance(layer, torch.nn.ReLU) and x.ndim == 2:
            hidden = x[0].cpu().numpy()
    return maps, hidden, x.softmax(dim=1)[0].cpu().numpy()


def network_figure(pixels, models):
    fig, ax = canvas(648)
    label(ax, 28, 39, "Inside the two CNNs at the second stroke", 32, bold=True)
    label(ax, 28, 75, "Both seed-17 checkpoints see the same two wheels from the held-out bicycle.", 20)
    columns = [
        (43, "Input", "One channel", "1 × 32 × 32"),
        (235, "Conv block 1", "3 × 3 conv · ReLU", "2 × 2 max pool"),
        (418, "Conv block 2", "3 × 3 conv · ReLU", "2 × 2 max pool"),
        (594, "Dense layer", "Flatten 2,048", "64 units · ReLU"),
        (785, "Class scores", "6 logits → softmax", "Class probability"),
    ]
    for x, title, line1, line2 in columns:
        label(ax, x, 121, title, 19, bold=True)
        label(ax, x, 152, line1, 16, color=MUTED)
        label(ax, x, 176, line2, 16, color=MUTED)
    for start, end in [(190, 219), (384, 407), (563, 583), (741, 770)]:
        arrow(ax, start, end, 121)
    batch = input_tensor(torch.from_numpy(pixels.copy())[None])
    traces = [forward_trace(models[name], batch) for name in MODEL_NAMES]
    peaks = [max(t[0][i].max() for t in traces) for i in range(2)]
    dense_peak = max(t[1].max() for t in traces)
    for row, (maps, hidden, scores) in enumerate(traces):
        color, tint = LANES[row]
        y = 199 + row * 181
        box(ax, 28, y, 1024, 167, tint)
        box(ax, 28, y, 5, 167, color)
        name = ("A   Complete only", "B   Mixed prefixes")[row]
        label(ax, 45, y + 22, name, 17, bold=True, color=color)
        tile(ax, pixels, 79, y + 43, 88)
        for i, (feature, x) in enumerate(zip(maps, [249, 434])):
            tile(ax, feature, x, y + 38, 96, peaks[i])
        label(ax, 123, y + 149, "32 × 32", 15, align="center")
        label(ax, 297, y + 149, "16 × 16 × 16", 15, align="center")
        label(ax, 482, y + 149, "32 × 8 × 8", 15, align="center")
        baseline = y + 128
        ax.hlines(baseline, 594, 730, color=MUTED, lw=0.6)
        ax.bar(595 + np.arange(len(hidden)) * 2.1, -hidden / dense_peak * 85,
               bottom=baseline, width=1.7, color=color, zorder=3)
        label(ax, 661, y + 149, "64 activations", 15, align="center")
        winner = int(np.argmax(scores))
        for i, (category, score) in enumerate(zip(LABELS, scores)):
            yy = y + 21 + i * 25
            label(ax, 778, yy, category, 15, bold=i == winner)
            box(ax, 854, yy - 4, 111, 8, "white")
            box(ax, 854, yy - 4, 111 * score, 8, color)
            label(ax, 1033, yy, f"{100 * score:.1f}%", 15, bold=i == winner, align="right")
    label(ax, 28, 584, "Reading the hidden layers", 18, bold=True)
    label(ax, 28, 613, "Each map averages the channels after pooling. Darker pixels mean larger activations.", 17, color=MUTED)
    label(ax, 28, 637, "Each column uses one scale for both models. Dense bars follow the order of the 64 units.", 17, color=MUTED)
    return fig


def main():
    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "stat3108-training",
                         "image.composite_image": False})
    manifest = pd.read_csv(ROOT / "results/seed_17/split_manifest.csv", dtype={"id": str})
    records = {r["id"]: r["strokes"] for r in load_drawings("bicycle", PER_CLASS)}
    splits = manifest.set_index("id")["split"]
    if splits[TRAIN_BIKE] != "train" or splits[TEST_BIKE] != "test":
        raise ValueError("The illustrated drawings must belong to their specified splits.")
    out = ROOT.parent / "docs/images"
    out.mkdir(parents=True, exist_ok=True)
    training = training_figure(records[TRAIN_BIKE], replay_stages(manifest))
    test_pixels = four_views(records[TEST_BIKE])[1]
    network = network_figure(test_pixels, load_models())
    for fig, stem in [(training, "training-views"), (network, "cnn-forward-pass")]:
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={"Date": None})
        lines = (line.rstrip() for line in svg.getvalue().splitlines())
        (out / f"{stem}.svg").write_text("\n".join(lines) + "\n", encoding="utf-8")
        plt.close(fig)


if __name__ == "__main__":
    main()
