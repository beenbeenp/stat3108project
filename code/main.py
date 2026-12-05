"""When does a sketch become recognizable? | STAT UN3108

From the repository root, run python code/main.py to train and evaluate both CNNs.
To use a different training seed with the same data split, run
    python code/main.py --seed 23
To predict from the first two strokes using saved weights, run
    python code/main.py --drawing 4831695691841536 --strokes 2

Both models can run on a CPU and require torch, numpy, pandas, matplotlib, and Pillow.
The project uses the first 1,000 unique drawings per class from the Quick, Draw!
simplified dataset by Google, Inc. (CC BY 4.0). Each image shows the first strokes
of a drawing in their original order.
https://github.com/googlecreativelab/quickdraw-dataset
https://creativecommons.org/licenses/by/4.0/
The experiment draws on Table 3 of Sketch-R2CNN by Li et al.
https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf
"""

import argparse
import base64
import copy
import json
import math
import platform
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import PIL
from PIL import Image, ImageDraw
import torch
from torch import nn

# Repository layout: code/ (this file), data/quickdraw_cache/, results/
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
CACHE = REPO / "data" / "quickdraw_cache"
RESULTS = REPO / "results"
LABELS = ["cat", "dog", "rabbit", "car", "bicycle", "airplane"]
PERCENT = np.array([25, 50, 75, 100])
PER_CLASS, EPOCHS, BATCH = 1000, 8, 96
SPLIT_SEED = 2026
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAMES = ("Complete only", "Mixed prefixes")


def load_drawings(label, limit):
    """Cache the first valid unique records in the official file, in source order."""
    cache = CACHE / f"{label}-{limit}.ndjson"
    if cache.exists():
        records = [json.loads(line) for line in cache.read_text().splitlines()]
        if len(records) == limit:
            return records
    url = (
        "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
        + quote(label)
        + ".ndjson"
    )
    records, seen = [], set()
    # Expand the prefix if unusually detailed drawings occupy more bytes.
    byte_limit = max(1024 * 1024, limit * 1500)
    while len(records) < limit:
        request = Request(url, headers={"Range": f"bytes=0-{byte_limit - 1}"})
        records, seen = [], set()
        with urlopen(request, timeout=90) as response:
            partial_response = response.status == 206
            for raw in response:
                if partial_response and not raw.endswith(b"\n"):
                    break
                row = json.loads(raw)
                key = str(row["key_id"])
                strokes = [
                    s
                    for s in row["drawing"]
                    if len(s) == 2 and len(s[0]) == len(s[1]) and len(s[0]) > 0
                ]
                if key in seen or not strokes or row["word"] != label:
                    continue
                records.append({"id": key, "label": label, "strokes": strokes})
                seen.add(key)
                if len(records) == limit:
                    break
            if len(records) < limit:
                if not partial_response or byte_limit >= int(
                    response.headers["Content-Range"].split("/")[-1]
                ):
                    raise ValueError(f"Only {len(records)} drawings available for {label}")
                byte_limit *= 2
    with NamedTemporaryFile(dir=CACHE, mode="w", encoding="utf-8", delete=False) as pending:
        for record in records:
            pending.write(json.dumps(record, separators=(",", ":")) + "\n")
    Path(pending.name).replace(cache)
    return records


def split_drawings(rows):
    manifest = pd.DataFrame(
        [{"id": r["id"], "label": r["label"], "strokes": len(r["strokes"])} for r in rows]
    )
    assert manifest.id.is_unique
    split_rng = np.random.default_rng(SPLIT_SEED)
    manifest["split"] = ""
    for name in LABELS:
        index = split_rng.permutation(manifest.index[manifest.label == name])
        end_train = int(0.70 * len(index))
        end_val = int(0.85 * len(index))
        for part, ids in [
            ("train", index[:end_train]),
            ("validation", index[end_train:end_val]),
            ("test", index[end_val:]),
        ]:
            manifest.loc[ids, "split"] = part
    return manifest


def n_visible(strokes, percent):
    return max(1, math.ceil(len(strokes) * percent / 100))


def render(strokes, count):
    visible = strokes[:count]
    xs = [x for xlist, _ in visible for x in xlist]
    ys = [y for _, ylist in visible for y in ylist]
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    scale = 27 / max(width, height, 1)
    xmin, ymin = min(xs), min(ys)
    left = (31 - scale * width) / 2
    top = (31 - scale * height) / 2
    canvas = Image.new("L", (32, 32), color=0)
    pen = ImageDraw.Draw(canvas)
    for xlist, ylist in visible:
        points = [
            (left + (x - xmin) * scale, top + (y - ymin) * scale) for x, y in zip(xlist, ylist)
        ]
        if len(points) == 1:
            pen.point(points, fill=255)
        else:
            pen.line(points, fill=255, width=2)
    return np.asarray(canvas)


def four_views(strokes):
    return np.stack([render(strokes, n_visible(strokes, p)) for p in PERCENT])


def save_preview(manifest, rows, out):
    example = manifest.query("split == 'train' and label == 'cat' and strokes >= 4").index[0]
    strokes = rows[example]["strokes"]
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.5))
    for ax, p, img in zip(axes, PERCENT, four_views(strokes)):
        ax.imshow(img, cmap="gray_r", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"{p}% · {n_visible(strokes, p)}/{len(strokes)} strokes", fontsize=10)
        ax.axis("off")
    fig.suptitle("One Quick, Draw! cat in the original stroke order")
    fig.tight_layout()
    fig.savefig(out / "cat_preview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 64),
        nn.ReLU(),
        nn.Linear(64, len(LABELS)),
    ).to(DEVICE)


def input_tensor(images):
    return images.to(DEVICE, dtype=torch.float32).unsqueeze(1) / 255


@torch.inference_mode()
def predict_stages(model, indices, views):
    model.eval()
    predictions = []
    for chunk in np.array_split(indices, math.ceil(len(indices) / BATCH)):
        images = views[chunk].reshape(-1, 32, 32)
        logits = model(input_tensor(images))
        predictions.append(logits.argmax(1).cpu().numpy().reshape(-1, len(PERCENT)))
    return np.concatenate(predictions)


def train_model(name, seed, views, targets, train_ids, val_ids):
    torch.manual_seed(seed)
    order_rng = np.random.default_rng(seed)
    stage_rng = np.random.default_rng(seed + 1)
    model = make_cnn()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best_score, best_state = -1, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        ids = order_rng.permutation(train_ids)
        for start in range(0, len(ids), BATCH):
            batch_ids = ids[start : start + BATCH]
            if name == "Complete only":
                stage = np.full(len(batch_ids), 3)
            else:
                stage = stage_rng.integers(0, 4, size=len(batch_ids))
            logits = model(input_tensor(views[batch_ids, stage]))
            loss = loss_fn(logits, targets[batch_ids].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
        pred = predict_stages(model, val_ids, views)
        score = np.mean(pred == targets[val_ids].numpy()[:, None])
        history.append({"model": name, "epoch": epoch, "validation_accuracy": score})
        print(f"  {name} · epoch {epoch}/{EPOCHS} · validation {score:.1%}", flush=True)
        if score > best_score:
            best_score, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def train_both(seed, views, targets, train_ids, val_ids, out):
    models, logs = {}, []
    for name in MODEL_NAMES:
        models[name], history = train_model(name, seed, views, targets, train_ids, val_ids)
        logs.extend(history)
        torch.save(
            {k: v.detach().cpu() for k, v in models[name].state_dict().items()},
            out / (name.replace(" ", "_") + ".pt"),
        )
    training = pd.DataFrame(logs)
    training.to_csv(out / "training_history.csv", index=False)
    return models


def summarize(frame):
    return frame.groupby(["model", "percent"], as_index=False).agg(
        n=("id", "size"), accuracy=("correct", "mean"), stable_rate=("stable", "mean")
    )


def evaluate(models, test_ids, manifest, rows, views, targets, out):
    tables = []
    for name, model in models.items():
        pred = predict_stages(model, test_ids, views)
        correct = pred == targets[test_ids].numpy()[:, None]
        stable = np.logical_and.accumulate(correct[:, ::-1], axis=1)[:, ::-1]
        for j, p in enumerate(PERCENT):
            frame = manifest.iloc[test_ids][["id", "label", "strokes"]].copy()
            frame["model"], frame["percent"] = name, int(p)
            frame["n_visible"] = [n_visible(rows[i]["strokes"], p) for i in test_ids]
            frame["prediction"] = [LABELS[k] for k in pred[:, j]]
            frame["correct"], frame["stable"] = correct[:, j], stable[:, j]
            tables.append(frame)
    details = pd.concat(tables, ignore_index=True)
    assert len(details) == len(test_ids) * 4 * len(models)
    assert (details.stable <= details.correct).all()
    details.to_csv(out / "predictions.csv", index=False)
    all_scores = summarize(details).assign(group="all")
    cat_scores = summarize(details.query("label == 'cat'")).assign(group="cat")
    summary = pd.concat([all_scores, cat_scores], ignore_index=True)
    summary.to_csv(out / "metrics.csv", index=False)
    return all_scores, cat_scores, details


def plot_results(all_scores, cat_scores, test_ids, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, data, metric, title in [
        (axes[0], all_scores, "accuracy", f"All classes · {len(test_ids)} test drawings"),
        (axes[1], cat_scores, "stable_rate", f"Cats · {int(cat_scores.n.iloc[0])} test drawings"),
    ]:
        for (name, part), style, color in zip(
            data.groupby("model", sort=True), ["o--", "s-"], ["#436486", "#ae542e"]
        ):
            ax.plot(part.percent, part[metric] * 100, style, color=color, lw=2.2, label=name)
        ax.set(
            title=title,
            xlabel="Strokes shown (%)",
            xticks=PERCENT,
            ylim=(0, 102),
            yticks=range(0, 101, 20),
        )
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Correct at this stage (%)")
    axes[1].set_ylabel("Correct now and at every later check (%)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "early_recognition.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def print_results(all_scores, details):
    for pct in [50, 100]:
        a, b = [
            all_scores.loc[
                (all_scores.model == name) & (all_scores.percent == pct), "accuracy"
            ].item()
            for name in ["Complete only", "Mixed prefixes"]
        ]
        print(
            f"{pct}% strokes · complete {a:.1%} · mixed {b:.1%} · difference {(b - a) * 100:+.1f} percentage points"
        )
    for name in MODEL_NAMES:
        subset = details.query("model == @name and percent == 50 and label == 'cat'")
        print(f"Cats, correct from 50% through 100% · {name}: {subset.stable.sum()}/{len(subset)}")


DEMO_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>When does a sketch become recognizable?</title>
<style>
*{box-sizing:border-box} body{font:17px/1.5 system-ui,sans-serif;background:#f4f3ee;color:#203744;margin:0}
main{max-width:820px;margin:5vh auto;padding:20px} h1{line-height:1.08;font-size:clamp(29px,5vw,48px);letter-spacing:-.045em}
article{padding:24px;background:white;border:1px solid #d5d9d8;border-radius:14px}
select,button{font:inherit;border:1px solid #9ca9ac;background:white;border-radius:7px;padding:5px 10px;color:#203744}
img{width:210px;max-width:80%;image-rendering:pixelated;display:block;margin:10px auto}
.range{display:flex;align-items:center;gap:15px;margin:20px 0} input{flex:1;min-width:60px;accent-color:#35687b}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px} .model{border-top:3px solid #436486;padding:10px 0}
.model:last-child{border-color:#ae542e} strong{display:block;font-size:1.5em} footer{margin-top:14px;font-size:.84em}
</style><main><h1>When does a sketch become recognizable?</h1><article>
<label>Test drawing <select id="pick"></select></label>
<img id="sketch" alt="Progressive hand-drawn sketch">
<label class="range">Strokes <input id="step" type="range" min="1" value="1"><output id="count"></output></label>
<div class="grid"><div class="model">Complete-only CNN<strong id="a"></strong></div><div class="model">Mixed-prefix CNN<strong id="b"></strong></div></div>
<button id="reveal" type="button">Show drawing prompt</button> <span id="truth" aria-live="polite"></span>
</article><footer>Held-out drawings from Google Quick, Draw! (CC BY 4.0). Model predictions were computed before playback. Each frame shows the pixels seen by both classifiers.</footer></main>
<script>
const examples=PAYLOAD;
const byId=id=>document.getElementById(id);
const picker=byId("pick"), slider=byId("step");
examples.forEach((d,i)=>picker.add(new Option(String(i+1).padStart(2,"0"),i)));
function renderFrame(){
 const d=examples[Number(picker.value)], f=d.frames[Number(slider.value)-1];
 byId("sketch").src="data:image/png;base64,"+f.png;
 byId("a").textContent=f.a;byId("b").textContent=f.b;
 byId("count").textContent=slider.value+" / "+d.frames.length;
}
function selectDrawing(){
 const d=examples[Number(picker.value)];slider.max=d.frames.length;slider.value=1;
 byId("truth").textContent="";byId("reveal").textContent="Show drawing prompt";renderFrame();
}
picker.onchange=selectDrawing;slider.oninput=renderFrame;
byId("reveal").onclick=()=>{
 const field=byId("truth");field.textContent=field.textContent?"":examples[Number(picker.value)].label;
 byId("reveal").textContent=field.textContent?"Hide drawing prompt":"Show drawing prompt";
};selectDrawing();
</script></html>"""


def save_demo(rows, manifest, models, out):
    replay = []
    demo_rng = np.random.default_rng(SPLIT_SEED + 1)
    for label in LABELS:
        eligible = manifest.index[
            (manifest.split == "test") & (manifest.label == label) & (manifest.strokes >= 4)
        ]
        for i in demo_rng.choice(eligible, min(2, len(eligible)), replace=False):
            row = rows[i]
            states = [render(row["strokes"], k) for k in range(1, len(row["strokes"]) + 1)]
            batch = input_tensor(torch.from_numpy(np.stack(states)))
            with torch.inference_mode():
                guessed = {
                    name: model(batch).argmax(1).cpu().tolist() for name, model in models.items()
                }
            frames = []
            for k, pix in enumerate(states):
                buf = BytesIO()
                Image.fromarray(255 - pix).save(buf, format="PNG")
                frames.append(
                    {
                        "png": base64.b64encode(buf.getvalue()).decode(),
                        "a": LABELS[guessed["Complete only"][k]],
                        "b": LABELS[guessed["Mixed prefixes"][k]],
                    }
                )
            replay.append({"label": label, "id": row["id"], "frames": frames})
    demo_rng.shuffle(replay)
    (out / "demo.html").write_text(
        DEMO_PAGE.replace("PAYLOAD", json.dumps(replay)), encoding="utf-8"
    )


def write_settings(seed, out):
    settings = {
        "classes": LABELS,
        "per_class": PER_CLASS,
        "epochs": EPOCHS,
        "batch": BATCH,
        "seed": seed,
        "split_seed": SPLIT_SEED,
        "percent": PERCENT.tolist(),
        "device": str(DEVICE),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "Pillow": PIL.__version__,
        "matplotlib": plt.matplotlib.__version__,
        "data": "Google Quick, Draw! simplified NDJSON, CC BY 4.0; first valid unique records per class",
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2))


def predict_drawing(drawing_id, strokes, rows, manifest, out):
    test_rows = manifest[(manifest["id"] == drawing_id) & (manifest["split"] == "test")]
    if test_rows.empty:
        raise SystemExit("Choose a held-out ID from results/seed_*/split_manifest.csv.")
    drawing = rows[test_rows.index[0]]
    if not 1 <= strokes <= len(drawing["strokes"]):
        raise SystemExit(f"Choose a stroke count from 1 to {len(drawing['strokes'])}.")
    pixels = render(drawing["strokes"], strokes)
    images = input_tensor(torch.from_numpy(pixels.copy())[None])
    with torch.inference_mode():
        for name in MODEL_NAMES:
            checkpoint = out / (name.replace(" ", "_") + ".pt")
            if not checkpoint.exists():
                raise SystemExit(f"No weights for this seed. Train the model first: {out}")
            model = make_cnn()
            model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
            model.eval()
            probs = model(images).softmax(1)[0]
            k = probs.argmax().item()
            print(f"{name}: {LABELS[k]} (score {probs[k].item():.1%})")
    print(f"Drawing prompt: {drawing['label']} · shown {strokes}/{len(drawing['strokes'])} strokes")


def run():
    parser = argparse.ArgumentParser(description="Early recognition of Quick, Draw! sketches")
    parser.add_argument(
        "--seed", type=int, default=17, help="Training seed; the split stays fixed."
    )
    parser.add_argument("--drawing", help="Predict a held-out drawing ID using saved weights.")
    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS,
        help="Folder for the seed_* outputs (default: results/ in the repository).",
    )
    parser.add_argument(
        "--strokes", type=int, default=2, help="How many strokes to show for --drawing."
    )
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be between 0 and 4294967295")

    torch.set_num_threads(min(3, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    CACHE.mkdir(parents=True, exist_ok=True)
    out = args.results / f"seed_{args.seed}"
    print(f"Loading {len(LABELS)} classes · {PER_CLASS} drawings per class · {DEVICE}", flush=True)
    rows = [r for label in LABELS for r in load_drawings(label, PER_CLASS)]
    manifest = split_drawings(rows)
    if args.drawing is not None:
        predict_drawing(args.drawing, args.strokes, rows, manifest, out)
        return

    indices = {s: np.flatnonzero(manifest.split.eq(s)) for s in ["train", "validation", "test"]}
    print(pd.crosstab(manifest.label, manifest.split).to_string(), flush=True)
    views = torch.from_numpy(np.stack([four_views(r["strokes"]) for r in rows]))
    targets = torch.tensor([LABELS.index(r["label"]) for r in rows])
    out.parent.mkdir(parents=True, exist_ok=True)
    # Stage all files first, so a failed training run preserves the previous results.
    with TemporaryDirectory(dir=out.parent) as temp:
        staging = Path(temp)
        manifest.to_csv(staging / "split_manifest.csv", index=False)
        save_preview(manifest, rows, staging)
        models = train_both(
            args.seed, views, targets, indices["train"], indices["validation"], staging
        )
        all_scores, cat_scores, details = evaluate(
            models, indices["test"], manifest, rows, views, targets, staging
        )
        plot_results(all_scores, cat_scores, indices["test"], staging)
        save_demo(rows, manifest, models, staging)
        write_settings(args.seed, staging)
        out.mkdir(exist_ok=True)
        for path in staging.iterdir():
            path.replace(out / path.name)
    print_results(all_scores, details)
    print(f"Results: {out}\nOpen the replay: {out / 'demo.html'}")


if __name__ == "__main__":
    run()
