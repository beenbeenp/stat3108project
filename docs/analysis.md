# When does a sketch become recognizable?

*This is the full write-up of the experiments. The [README](../README.md) gives the short overview.*

This bicycle took four strokes. At half the total line length, one wheel was still open and both of our models guessed **dog**. By the end of the second stroke, the two wheels were visible. The model that had practiced on unfinished drawings switched to **bicycle**. The one trained only on finished drawings stuck with **dog**. Both got the finished sketch right.

![Three inputs from one test bicycle. At half the line length the second wheel is open. After two of four strokes both wheels are closed. The finished drawing adds the handlebars.](../results/halfway_seed_17/bicycle.png)

That middle picture is what our original experiment called “halfway.” The artist had already drawn **76% of the total line length**. We picked this example because you can see exactly what changes between the two cuts. Then we checked how much the definition mattered across all 900 test drawings.

## We stopped 900 drawings in two different places

We took the same two saved CNNs (training seed 17) and showed each one three versions of every drawing. For **half the strokes**, we stopped when the pen lifted, rounding up for odd stroke counts. For **half the line length**, we stopped the pen exactly halfway along its path, even in the middle of a stroke. We excluded travel while the pen was up and centered each visible sketch the same way the live demo does. Across the test set, the median drawing had used **73.9%** of its line length by the stroke-count cutoff.

| What the model saw | Trained on finished drawings | Trained on mixed stages | Extra correct with mixed training |
| --- | ---: | ---: | ---: |
| Half the line length | 491 / 900 (54.6%) | 544 / 900 (60.4%) | +53 |
| Half the strokes | 596 / 900 (66.2%) | 644 / 900 (71.6%) | +48 |
| Finished drawing | 692 / 900 (76.9%) | 693 / 900 (77.0%) | +1 |

The mixed-stage model got **100 fewer drawings right** when we stopped it at half the line length instead of half the strokes. Its advantage over the other model survived that change. At half the line length, 97 drawings were right only with mixed training and 44 were right only with finished-drawing training. That gives the 53-drawing gain in the table. This length experiment uses one pair of trained models. [Predictions for all 900 drawings](../results/halfway_seed_17/predictions.csv) · [Experiment code](../code/compare_halfway.py)

## What changed during training?

Follow one training bicycle through four epochs. **A** sees the finished bicycle on every visit. **B** draws one of four stages independently for this drawing on each visit. Replaying the seed-17 sampler gives 75%, 100%, 25%, then 50% for this example. Even when B sees only the first wheel, its target is still *bicycle*.

![The first four training visits for one bicycle. Model A receives all four strokes each time. Model B receives three, four, one and two strokes. Each model updates its own weights against the bicycle label.](images/training-views.svg)

We took 1,000 sketches from each of six categories and split by drawing ID before rendering any partial images. A and B start with identical weights and see the same IDs in the same batches. Each model then learns its own weights. After each epoch we score all four stages on the validation set and save the best epoch for each model. [Training code](../code/main.py) · [Drawing split](../results/seed_17/split_manifest.csv)

### Follow the two wheels through the CNN

Back to the **held-out** bicycle at the top of the page. Give both saved models the identical two-stroke image. A assigns **54.3% to dog** and 17.3% to bicycle. B assigns **87.1% to bicycle** and 7.0% to dog. The middle columns show the activations computed during those two forward passes. Each square averages the channels after a pooling layer. Each bar in the dense layer is one hidden unit.

![Two forward passes on the same two wheels, showing the input, both pooled feature maps, 64 dense activations and all six class probabilities. The complete-only model chooses dog and the mixed-prefix model chooses bicycle.](images/cnn-forward-pass.svg)

<details>
<summary>Layer dimensions, parameter counts and update rule</summary>

Each prefix is centered and scaled using only its visible strokes. Pixel intensities are divided by 255. The dimensions below describe a single example in channels × height × width order.

| Layer | Output | Trainable parameters |
| --- | --- | ---: |
| Grayscale input | 1 × 32 × 32 | 0 |
| 3 × 3 convolution, 1 → 16 channels, then ReLU | 16 × 32 × 32 | 160 |
| 2 × 2 max pooling | 16 × 16 × 16 | 0 |
| 3 × 3 convolution, 16 → 32 channels, then ReLU | 32 × 16 × 16 | 4,640 |
| 2 × 2 max pooling | 32 × 8 × 8 | 0 |
| Flatten | 2,048 | 0 |
| Fully connected, then ReLU | 64 | 131,136 |
| Fully connected classifier | 6 logits | 390 |
| **Total per model** | | **136,326** |

Both convolutions use stride 1 and one pixel of padding. Pooling uses stride 2. During training, cross-entropy compares the six logits with the original category. Adam updates the model at a learning rate of 0.001 for 8 epochs, with batches of up to 96 drawings. At inference, the highest logit gives the prediction. The figure applies softmax to display all six scores as percentages. [CNN and training loop](../code/main.py)

To regenerate both figures from the repository root, run `python code/draw_training_figures.py` in the project environment. The first figure replays batch order and stage selection for training ID `6412254817812480`. The second uses the bundled seed-17 weights and test ID `6345539878649856`. [Figure source](../code/draw_training_figures.py) · [Saved checkpoints](../results/seed_17)

</details>

**Did the result depend on the training run?** In a separate set of five paired runs on the same 900 drawings, mixed training got **28 to 47 more right at half the strokes** and **2 to 38 fewer right at completion**. Practicing on unfinished drawings helped early in every run, but it cost some accuracy on finished drawings. Those five runs used the stroke-count cutoff. The table above uses the original seed-17 weights bundled with the demo. [Five-run figure](../results/seed_comparison/accuracy.png) · [Counts by seed](../results/seed_comparison/accuracy.csv)

## Try it with your own drawing

On a Mac, extract the repository and double-click `Draw_Statproject.command`. The first launch sets up the Python environment. Draw two wheels, lift the pen after each one, and watch the guesses. Try **Undo stroke** to see what each model guessed before the second wheel. The drawing pad runs both models locally. For a replay with a different outcome, open the saved demo and choose **Drawing 04**. Both models start by correctly guessing dog and finish by guessing airplane. [Saved replay to open locally](../results/seed_17/demo.html)

## Why we started with strokes

Li et al. evaluated *Sketch-R2CNN* on the first 25%, 50% and 75% of strokes. Their question was whether a classifier benefits from knowing how the pen reached each point. We borrowed their evaluation cutoffs and asked what a small image classifier could learn by *practicing on partial drawings*. At test time our models receive a bitmap of the visible marks. [Original evaluation, Table 3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=6)

<details>
<summary>What the paper found about stroke order</summary>

Two people can draw the same crossing lines in opposite orders. Sketch-R2CNN feeds point movements and pen states to a bidirectional LSTM, then paints its learned features back along the lines. This gives the CNN eight channels of information. Because the rasterizer is differentiable with respect to those features, the classifier can train the point encoder. [Architecture, §3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=3)

| QuickDraw model | First 25% | First 50% | First 75% | Complete |
| --- | ---: | ---: | ---: | ---: |
| ResNet50 | 25.1% | 47.5% | 71.1% | 82.5% |
| Sketch-R2CNN with ResNet50 | 24.8% | 48.4% | 73.1% | 84.8% |

Across 345 QuickDraw categories the models were nearly tied at the first checkpoint, where a sketch with the median four strokes has only one stroke visible. On TU-Berlin, Sketch-R2CNN already led at 25% (42.5% versus 40.1%). Table 3 gives no uncertainty intervals for those early differences. The paper’s comparison changes the architecture. Our six-category comparison changes the training images. [Stroke counts, Table 1](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=5) · [Accuracy, Tables 2–3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=6)

The most direct test of order is in Table 6. Shuffling tiny line segments keeps the finished outline intact. After retraining on those sequences, accuracy falls from 84.8% to 83.2%. Removing only the pen-state input gives 84.6%. The shuffle disrupts order both within and between strokes, so the contribution of each remains open. [Ablation procedure and Table 6](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=8)

</details>

## How our numbers line up with the paper

We cut every test drawing at the same stroke fractions as Table 3 of the paper. The shape reproduces: every model gets less accurate as strokes are removed, and the first strokes cost the most. The absolute numbers are not comparable. The paper sorts drawings into 345 categories (chance 0.3%) with a ResNet50 trained on 70,000 drawings per category. We sort six categories (chance 16.7%) with a 136,326-parameter CNN trained on 700 drawings per category.

![Accuracy at the first 25%, 50% and 75% of strokes and on complete drawings. The paper's two ResNet50 models rise from about 25% to 83-85%. Our two six-class CNNs start higher, at 56% and 62%, and both finish at 77%.](../results/paper_comparison/comparison.png)

| QuickDraw test accuracy | Classes | First 25% | First 50% | First 75% | Complete |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper: ResNet50 | 345 | 25.1% | 47.5% | 71.1% | 82.5% |
| Paper: Sketch-R2CNN (ResNet50) | 345 | 24.8% | 48.4% | 73.1% | 84.8% |
| Ours: trained on finished drawings (A) | 6 | 56.4% | 66.2% | 74.9% | 76.9% |
| Ours: trained on mixed stages (B) | 6 | 62.2% | 71.6% | 77.0% | 77.0% |

Measured against each model's own complete-sketch accuracy, the paper's ResNet50 keeps 30% of it at the first 25% of strokes, model A keeps 73% and model B keeps 81%. Both ways of helping early recognition are small next to the effect of the cutoff itself. Sketch-R2CNN changes the architecture and adds 0.9 points at 50% of strokes. Mixed training changes the training images and adds 5.33 percentage points for the bundled model pair on our easier task. Because the tasks differ, these two gains cannot be ranked against each other. Our numbers come from the bundled seed-17 run on 900 test drawings. [Comparison code](../code/compare_paper.py) · [Table as CSV](../results/paper_comparison/comparison.csv)

## Run the experiments

With Python 3.10 or later, run these commands from the extracted repository. The halfway comparison uses the bundled weights and cached drawings. It writes the per-drawing predictions and bicycle figure to `results/halfway_seed_17/`. The paper comparison writes its table and figure to `results/paper_comparison/`. No GPU is needed.

```sh
python -m pip install -r requirements.txt
python code/compare_halfway.py
python code/compare_paper.py
```

To open the drawing pad from the same environment, run `python code/live_draw.py`. On macOS, `Open_Statproject.command` also sets up a copy of the training project in `~/Desktop/statproject`.

<details>
<summary>Retrain the five pairs and reproduce the stroke-count figure</summary>

Use one Python environment for all five seeds. Writing to a separate results folder keeps the bundled demo weights in `results/seed_17` untouched. Training one pair took about 20 seconds on a CPU in our check.

```sh
work=$(mktemp -d)
for seed in 17 23 29 31 37; do
    python code/main.py --seed "$seed" --results "$work/results" || break
done
python code/compare_seeds.py "$work/results" "$work/comparison"
```

CPU training is not bit-for-bit identical across machines and library versions, so retrained counts can differ from the bundled files by up to a few dozen drawings per seed. When we reran all five pairs on Linux with a newer PyTorch, the direction held in every run: mixed training got 25 to 51 more right at half the strokes and 2 to 44 fewer right at completion.

The comparison checks that all five runs used the same drawing split and settings, then pairs the predictions by drawing ID. [Run settings](../results/seed_comparison/settings.json) · [Five-run predictions](../results/seed_comparison/paired_predictions.csv)

</details>

<details>
<summary>Does the stroke-count gain survive if we leave out very short drawings?</summary>

A one-stroke drawing is already finished at the first checkpoint. Among the 734 seed-17 test drawings with at least four strokes, the mixed-stage model got 512 right at half the strokes, compared with 480 for the finished-only model. The four-stage figure also follows 150 cats and counts which guesses stayed correct through every later checkpoint. [Four-stage figure](../results/seed_17/early_recognition.png) · [Per-drawing results](../results/seed_17/predictions.csv)

</details>

Sketches are from Google, Inc.’s Quick, Draw! dataset (CC BY 4.0). We rendered the bicycle panels from successive portions of drawing `6345539878649856`. The paper is *Sketch-R2CNN* by Lei Li, Changqing Zou, Youyi Zheng, Qingkun Su, Hongbo Fu and Chiew-Lan Tai (IEEE TVCG, 2021). [Dataset and license](https://github.com/googlecreativelab/quickdraw-dataset#license) · [Published article](https://doi.org/10.1109/TVCG.2020.2987626)
