# When does a sketch become recognizable?

Can a classifier recognize an unfinished sketch more accurately if it sees partial drawings during training?

## Starting point

In *Sketch-R2CNN*, Li et al. combine a stroke-sequence model with a CNN. Table 3 tests how accurately the models recognize a sketch after its first 25%, 50%, or 75% of strokes. [Original paper, Table 3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=6)

## Our experiment

We use the same small CNN architecture for two models trained on six Quick, Draw! categories. One learns from complete drawings. The other sees a randomly chosen stage of each drawing. We test both on the same 900 sketches at 25%, 50%, 75%, and 100% of their strokes.

At the halfway point, the model trained on mixed stages reached 71.6% accuracy in the seed-17 run, compared with 66.2% for the model trained on complete sketches. [Results by drawing stage](statproject/results/seed_17/metrics.csv)

## Two sketches to try

Open the [seed-17 replay](statproject/results/seed_17/demo.html) in a browser from your local copy. Select a drawing and move the slider one stroke at a time.

- **Drawing 02 (airplane).** The mixed-stage model recognizes the airplane on the first stroke and keeps that prediction through all four. The model trained on complete sketches guesses car, then rabbit, then airplane on stroke three.
- **Drawing 04 (dog).** Both models correctly guess dog on the first stroke. Both switch to rabbit on the second and finish with airplane on the sixth. Here, seeing more of the drawing overturns a correct early guess.
