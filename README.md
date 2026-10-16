# When does a sketch become recognizable?

Can a classifier recognize an unfinished sketch more accurately if it sees partial drawings during training?

## Starting point

In *Sketch-R2CNN*, Li et al. combine a stroke-sequence model with a CNN. Table 3 tests how accurately the models recognize a sketch after its first 25%, 50%, or 75% of strokes. [Original paper, Table 3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=6)

## Our experiment

We use the same small CNN architecture for two models trained on six Quick, Draw! categories. One learns from complete drawings. The other sees a randomly chosen stage of each drawing. We test both on the same 900 sketches at 25%, 50%, 75%, and 100% of their strokes.

At the halfway point, the model trained on mixed stages reached 71.6% accuracy in the seed-17 run, compared with 66.2% for the model trained on complete sketches. Next, we'll look at individual drawings to see which early guesses change as more strokes appear. [Results by drawing stage](statproject/results/seed_17/metrics.csv)
