# When does a sketch become recognizable?

Can a classifier recognize an unfinished sketch more accurately if it sees partial drawings during training?

## Draw your own sketch

On a Mac, download and extract this repository, then double-click `Draw_Statproject.command`. The first launch sets up Python dependencies if needed. The drawing pad opens in your browser and runs both bundled seed-17 models on your computer. From another Python 3.10+ environment, install `torch numpy pandas matplotlib pillow` with pip and run `python statproject/live_draw.py` from the repository root.

Draw a cat, dog, rabbit, car, bicycle, or airplane. Each time you lift the pen, both models see the same centered 32 × 32 image. Try adding a distinctive detail, then click **Undo stroke** to see whether the guesses change back. Each score is the model's softmax estimate among the six categories. Close the server with Ctrl+C in the launcher terminal.

<img src="docs/images/live-drawing.png" alt="Live drawing pad with a seven-stroke bicycle. Both models predict bicycle after the final stroke." width="720">

## What the original paper tested

Li et al. ask what drawing order adds to the final shape in *Sketch-R2CNN*. A bitmap can show two crossing lines even after their order has been lost. The authors keep each pen movement and stroke boundary. A two-layer bidirectional LSTM learns a feature vector for each observed point. A neural line rasterizer interpolates those vectors along each segment to form feature maps for the CNN. Because this step is differentiable, the classification error also trains the point encoder. [Architecture and rasterization, Figures 1–2](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=3)

**Chosen result.** Table 3 reports top-1 accuracy when the first 25%, 50%, or 75% of strokes are visible in drawing order. The following rows use the same ResNet50 backbone on QuickDraw. [Original Table 3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=6)

| Model | First 25% | First 50% | First 75% |
| --- | ---: | ---: | ---: |
| ResNet50 | 25.1% | 47.5% | 71.1% |
| Sketch-R2CNN with ResNet50 | 24.8% | 48.4% | 73.1% |
| Difference (percentage points) | −0.3 | +0.9 | +2.0 |

For this pair, the sequence-aware model's largest gain comes at 75%. At the earliest checkpoint the plain CNN scores slightly higher. QuickDraw sketches have a median of four strokes, so a quarter of a drawing can be a single ambiguous mark. [Stroke counts, Table 1](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=5)

**How our test relates.** We reuse those three checkpoints and add the completed drawing. Our question is whether exposure to unfinished drawings during training helps a small CNN recognize them sooner. Both models receive ordinary raster images. Stroke order determines which marks are visible at a checkpoint. The six-category task and smaller test set support a comparison of trends across stages. The paper's 345-category accuracy measures a different task.

Lei Li, Changqing Zou, Youyi Zheng, Qingkun Su, Hongbo Fu, and Chiew-Lan Tai (2021). *Sketch-R2CNN: An RNN-Rasterization-CNN Architecture for Vector Sketch Recognition*. IEEE Transactions on Visualization and Computer Graphics, 27(9), 3745–3754. [Published article](https://doi.org/10.1109/TVCG.2020.2987626)

## Our experiment

We split 6,000 drawings by ID before making partial images, keeping all stages of one drawing in the same split. The two CNNs share their architecture, starting weights, batch order, and number of updates within each seed. One learns from complete drawings. The other samples a stage uniformly from 25%, 50%, 75%, and 100% on each training visit. We test both on the same 900 held-out sketches. The live pad shows what happens on a new drawing of your choice. Only the held-out sketches contribute to the accuracy numbers below.

![Seed-17 results across four drawing stages. The accuracy gap narrows as drawings approach completion. The second panel tracks correct predictions that persist for cat drawings.](statproject/results/seed_17/early_recognition.png)

The left panel shows accuracy across 900 test sketches. At the halfway point, the model trained on mixed stages reached 71.6%, compared with 66.2% for the model trained on complete sketches. At completion, they scored 77.0% and 76.9%, respectively. The right panel follows 150 cat drawings and counts a prediction as correct only if it stays correct at every later checkpoint. [Results by drawing stage](statproject/results/seed_17/metrics.csv)

A one-stroke drawing is already complete at the first checkpoint. Among the 734 test drawings with at least four strokes in the seed-17 run, the mixed-stage model recognized 512 at halfway. The complete-only model recognized 480, a difference of 4.4 percentage points. [Per-drawing predictions](statproject/results/seed_17/predictions.csv)

### How the result changes across training seeds

The primary comparison is the difference in accuracy at 50% of strokes (mixed-prefix minus complete-only). The same difference at 100% measures the effect on finished drawings. Seeds 17, 23, 29, 31, and 37 vary the training randomness while reusing the same 900 test drawings. Variation across runs describes sensitivity to training randomness on this split.

![Five paired runs. Mixed-prefix training gains 3.1 to 5.2 percentage points at halfway and loses 0.2 to 4.2 points at completion.](statproject/results/seed_comparison/accuracy.png)

At halfway, mixed-prefix training recognized **28 to 47 more drawings out of 900** in each run (mean gain **4.6 percentage points**). On completed sketches it recognized **2 to 38 fewer** (mean difference **−2.7 points**). All five pairs were trained afresh in one Mac CPU environment. The seed-17 replay uses the bundled reference weights from the original environment. [Counts by seed](statproject/results/seed_comparison/accuracy.csv) · [Paired guesses by drawing](statproject/results/seed_comparison/paired_predictions.csv) · [Run settings](statproject/results/seed_comparison/settings.json)

<details>
<summary>Reproduce the five runs and the figure</summary>

From the repository root, use one Python environment for all five runs. A fresh working directory keeps the bundled demo weights available.

```sh
work=$(mktemp -d)
cp -R statproject/main.py statproject/quickdraw_cache "$work/"
for seed in 17 23 29 31 37; do
    python "$work/main.py" --seed "$seed" || break
done
python statproject/compare_seeds.py "$work/results" "$work/comparison"
```

The comparison checks the split manifest and run settings, then pairs both predictions by drawing ID at each stage. The output includes the two guesses per drawing, counts and accuracy differences by seed, software versions, and the figure.

</details>

## Two sketches to try

<img src="docs/images/airplane-replay.png" alt="Replay of drawing 02 at two of four strokes. The complete-only CNN predicts rabbit, the mixed-prefix CNN predicts airplane, and the drawing prompt is airplane." width="640">

Open the [seed-17 replay](statproject/results/seed_17/demo.html) in a browser from your local copy. Select a drawing and move the slider one stroke at a time.

- **Drawing 02 (airplane).** The mixed-stage model recognizes the airplane on the first stroke and keeps that prediction through all four. The model trained on complete sketches guesses car, then rabbit, then airplane on stroke three.
- **Drawing 04 (dog).** Both models correctly guess dog on the first stroke. Both switch to rabbit on the second and finish with airplane on the sixth. Here, seeing more of the drawing overturns a correct early guess.

## Run on macOS

Download and extract the repository (or clone it), then double-click `Open_Statproject.command` next to the `statproject/` folder. The launcher copies missing project files into `~/Desktop/statproject` and uses Python 3.10 or later to set up the training environment.
