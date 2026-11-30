# When does a sketch become recognizable?

Can a classifier recognize an unfinished sketch more accurately if it sees partial drawings during training?

<img src="docs/images/airplane-replay.png" alt="Replay of drawing 02 at two of four strokes. The complete-only CNN predicts rabbit, the mixed-prefix CNN predicts airplane, and the drawing prompt is airplane." width="640">

*Drawing 02 in the seed-17 replay. With two of four strokes visible, only the model trained on partial sketches recognizes the airplane.*

## Starting point

Figure 1 of *Sketch-R2CNN* shows how Li et al. use drawing order. An RNN learns a feature vector for each point along the pen's path. A differentiable rasterizer draws those features onto a grid that a CNN can classify. [Model diagram, Figure 1](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=3)

Table 3 tests how accurately the models recognize a sketch after its first 25%, 50%, or 75% of strokes. At 50% on QuickDraw, ResNet50 scores 47.5% and Sketch-R2CNN with the same backbone scores 48.4%. We borrow the stroke checkpoints for a six-category experiment. Our comparison keeps the CNN architecture fixed and changes which stages it sees during training. The difference in category counts (345 versus six) limits comparisons of absolute accuracy. [Partial sketch results, Table 3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=6)

## Our experiment

We use the same small CNN architecture for two models trained on six Quick, Draw! categories. One learns from complete drawings. The other sees a randomly chosen stage of each drawing. We test both on the same 900 sketches at 25%, 50%, 75%, and 100% of their strokes.

![Seed-17 results across four drawing stages. The accuracy gap narrows as drawings approach completion. The second panel tracks correct predictions that persist for cat drawings.](statproject/results/seed_17/early_recognition.png)

The left panel shows accuracy across 900 test sketches. At the halfway point, the model trained on mixed stages reached 71.6%, compared with 66.2% for the model trained on complete sketches. At completion, they scored 77.0% and 76.9%, respectively. The right panel follows 150 cat drawings and counts a prediction as correct only if it stays correct at every later checkpoint. [Results by drawing stage](statproject/results/seed_17/metrics.csv)

A one-stroke drawing is already complete at the first checkpoint. Among the 734 test drawings with at least four strokes in the seed-17 run, the mixed-stage model recognized 512 at halfway. The complete-only model recognized 480, a difference of 4.4 percentage points. [Per-drawing predictions](statproject/results/seed_17/predictions.csv)

## Two sketches to try

Open the [seed-17 replay](statproject/results/seed_17/demo.html) in a browser from your local copy. Select a drawing and move the slider one stroke at a time.

- **Drawing 02 (airplane).** The mixed-stage model recognizes the airplane on the first stroke and keeps that prediction through all four. The model trained on complete sketches guesses car, then rabbit, then airplane on stroke three.
- **Drawing 04 (dog).** Both models correctly guess dog on the first stroke. Both switch to rabbit on the second and finish with airplane on the sixth. Here, seeing more of the drawing overturns a correct early guess.

## Run on macOS

Download and extract the repository (or clone it), then double-click `Open_Statproject.command` next to the `statproject/` folder. The launcher copies missing project files into `~/Desktop/statproject` and uses Python 3.10 or later to set up the training environment.
