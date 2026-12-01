# When does a sketch become recognizable?

Can a classifier recognize an unfinished sketch more accurately if it sees partial drawings during training?

## Draw your own sketch

On a Mac, download and extract this repository, then double-click `Draw_Statproject.command`. The first launch sets up Python dependencies if needed. The drawing pad opens in your browser and runs both bundled seed-17 models on your computer. From another Python 3.10+ environment, install `torch numpy pandas matplotlib pillow` with pip and run `python statproject/live_draw.py` from the repository root.

Draw a cat, dog, rabbit, car, bicycle, or airplane. Each time you lift the pen, both models see the same centered 32 × 32 image. Try adding a distinctive detail, then click **Undo stroke** to see whether the guesses change back. Each score is the model's softmax estimate among the six categories. Close the server with Ctrl+C in the launcher terminal.

<img src="docs/images/live-drawing.png" alt="Live drawing pad with a seven-stroke bicycle. Both models predict bicycle after the final stroke." width="720">

## What the original paper tested

Li et al. ask whether the path of the pen helps identify a sketch. Two people can produce the same crossing lines in opposite orders. Sketch-R2CNN gives a two-layer bidirectional LSTM the point-to-point movements and pen states. A differentiable rasterizer paints the learned point features along the visible lines, producing eight channels for the CNN. The classification error can then train the point encoder to emphasize marks that help distinguish categories. [Architecture and rasterization, Figures 1–2 and §3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=3)

**When does the architecture help?** The authors evaluated about 862,000 QuickDraw test sketches across 345 categories. Table 3 measures top-1 accuracy after the first 25%, 50%, and 75% of strokes in drawing order, with at least one stroke visible. Table 2 supplies the completed-sketch scores for the same ResNet50 comparison. [Evaluation protocol, §4.1](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=5) · [Tables 2–3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=6)

| QuickDraw model | First 25% | First 50% | First 75% | Complete |
| --- | ---: | ---: | ---: | ---: |
| ResNet50 | 25.1% | 47.5% | 71.1% | 82.5% |
| Sketch-R2CNN with ResNet50 | 24.8% | 48.4% | 73.1% | 84.8% |
| Sketch-R2CNN gain (percentage points) | −0.3 | +0.9 | +2.0 | +2.3 |

On QuickDraw the models are nearly tied at the first checkpoint and the advantage grows as more strokes appear. A quarter of a sketch can be a single mark (median four strokes). On TU-Berlin, the same model pair already favors Sketch-R2CNN at 25% (42.5% versus 40.1%). How early the sequence helps depends on the benchmark. Table 3 gives no uncertainty intervals for the small early gaps. [Stroke counts, Table 1](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=5) · [Partial-sketch scores, Table 3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=6)

**What evidence points to drawing order?** Table 6 keeps the finished outline visually identical and shuffles the short line segments between consecutive points. Retraining with that perturbation lowers ResNet50-based Sketch-R2CNN accuracy from 84.8% to 83.2%. Omitting the pen-state input alone gives 84.6%. The larger loss after shuffling supports a role for sequence information on finished sketches. Shuffling disrupts both order within a stroke and order across strokes, so the experiment leaves their individual contributions unresolved. [Ablation procedure and Table 6, §4.3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=8)

**What we reproduce and what we change.** We reuse the paper’s stroke-prefix evaluation on six categories. Both of our CNNs see the same 32 × 32 bitmap at test time. Drawing order controls which marks are visible, and the bitmap discards their order once they are drawn. Our experiment changes which stages the CNN sees during training. Across five seeds that change helps at halfway (+4.6 percentage points on average) and costs accuracy at completion (−2.7 points). The paper’s +0.9 and +2.3 points at the same checkpoints measure the effect of changing the architecture. These comparisons answer complementary questions about early recognition. [Our paired results](statproject/results/seed_comparison/accuracy.csv) · [Paper, Tables 2–3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=6)

Lei Li, Changqing Zou, Youyi Zheng, Qingkun Su, Hongbo Fu, and Chiew-Lan Tai (2021). *Sketch-R2CNN: An RNN-Rasterization-CNN Architecture for Vector Sketch Recognition*. IEEE Transactions on Visualization and Computer Graphics, 27(9), 3745–3754. [Published article](https://doi.org/10.1109/TVCG.2020.2987626)

## Our experiment

We split 6,000 drawings by ID before making partial images, keeping all stages of one drawing in the same split. The two CNNs share their architecture, starting weights, batch order, and number of updates within each seed. One learns from complete drawings. The other samples a stage uniformly from 25%, 50%, 75%, and 100% on each training visit. We test both on the same 900 held-out sketches. The live pad shows what happens on a new drawing of your choice. Only the held-out sketches contribute to the accuracy numbers below.

![Seed-17 results across four drawing stages. The accuracy gap narrows as drawings approach completion. The second panel tracks correct predictions that persist for cat drawings.](statproject/results/seed_17/early_recognition.png)

The left panel shows accuracy across 900 test sketches. At the halfway point, the model trained on mixed stages reached 71.6%, compared with 66.2% for the model trained on complete sketches. At completion, they scored 77.0% and 76.9%, respectively. The right panel follows 150 cat drawings and counts a prediction as correct only if it stays correct at every later checkpoint. [Results by drawing stage](statproject/results/seed_17/metrics.csv)

A one-stroke drawing is already complete at the first checkpoint. Among the 734 test drawings with at least four strokes in the seed-17 run, the mixed-stage model recognized 512 at halfway. The complete-only model recognized 480, a difference of 4.4 percentage points. [Per-drawing predictions](statproject/results/seed_17/predictions.csv)

**What counts as halfway?** Our code rounds half the stroke count up to a whole stroke. Across the 900 test drawings, the median fraction of total line length already visible at that checkpoint was **73.9%**. For each drawing we summed distances between consecutive points within each visible stroke and divided by the same sum for the complete sketch. A follow-up would score the same saved models at exactly 50% of line length, cutting the crossing segment at the boundary. That comparison would show whether the early gain persists when both models see exactly half the pen-down distance. [Prefix calculation](statproject/main.py) · [Test IDs](statproject/results/seed_17/split_manifest.csv) · [Stroke coordinates](statproject/quickdraw_cache)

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
