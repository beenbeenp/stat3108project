# When does a sketch become recognizable?

## 1. Introduction

This repository investigates early sketch recognition, building on *Sketch-R2CNN* (Li et al., IEEE TVCG 2021). The paper's main contribution is an RNN-rasterization-CNN architecture that reads the order of a sketch's strokes and paints the learned stroke features onto the image before a CNN classifies it. The paper also shows that accuracy drops sharply when only the first strokes of a sketch are visible.

We re-implement that partial-sketch evaluation at a small scale and test a different fix. Instead of changing the architecture, we train the same small CNN on unfinished drawings and ask whether it recognizes sketches earlier, and what that costs on finished ones.

![Three versions of one test bicycle. At half the line length both models guess dog. After two of four strokes the mixed-stage model switches to bicycle while the finished-drawing model still says dog. Both get the finished drawing right.](results/halfway_seed_17/bicycle.png)

## 2. Live Demo

A drawing pad runs both CNNs locally. After every stroke, both models guess. Draw two wheels and see which model says *bicycle* first.

```sh
python -m pip install -r requirements.txt
python code/live_draw.py
```

On a Mac you can instead double-click `Draw_Statproject.command`; the first launch sets up the Python environment. A saved replay that needs no Python is at [`results/seed_17/demo.html`](results/seed_17/demo.html) (download and open it in a browser).

<img src="docs/images/live-drawing.png" alt="The drawing pad with a seven-stroke bicycle. Both CNNs guess bicycle." width="480">

## 3. Chosen Result

We target **Table 3** of Sketch-R2CNN: test accuracy when only the first 25%, 50% or 75% of a sketch's strokes are shown. On QuickDraw (345 categories), a ResNet50 falls from 82.5% on complete sketches to 25.1% at 25% of strokes. This result measures how early a sketch can be recognized, and it shows that the paper's stroke-order architecture barely helps at the earliest cut (24.8% versus 25.1%). [Paper, Tables 2–3](https://hongbofu.people.ust.hk/doc/Sketch_R2CNN_preprint.pdf#page=6)

## 4. GitHub Contents

```
code/      training, evaluation, figures and the drawing pad
  main.py                   data, partial-sketch rendering, CNN, training of models A and B
  compare_halfway.py        two definitions of "halfway" on the 900 test drawings
  compare_seeds.py          paired comparison across five training seeds
  compare_paper.py          our accuracies next to Sketch-R2CNN Table 3
  draw_training_figures.py  figures in docs/images
  live_draw.py, live_draw.html  the drawing pad
data/      6 x 1,000 Quick, Draw! drawings and how to download them again
results/   seed-17 weights and metrics, halfway, five-seed and paper comparisons
docs/      figures and the full write-up of the experiments (docs/analysis.md)
poster/    PDF of the slides presented in class
report/    PDF of the two-page report
```

## 5. Re-implementation Details

- **Data:** 1,000 drawings from each of six Quick, Draw! categories (cat, dog, rabbit, car, bicycle, airplane), split by drawing ID into 700 train, 150 validation and 150 test per category.
- **Partial sketches:** as in Table 3, each drawing is cut to its first 25%, 50%, 75% or 100% of strokes (rounded up, at least one stroke), re-centered and drawn as a 32 x 32 grayscale image.
- **Model:** two 3 x 3 convolution blocks (16 and 32 channels, ReLU, max pooling), a 64-unit dense layer and 6 outputs; 136,326 parameters. Cross-entropy, Adam (learning rate 0.001), 8 epochs, batches of up to 96, implemented in PyTorch.
- **Two training policies:** model **A** always sees the finished drawing; model **B** sees a random stage (25/50/75/100%) on each visit. Both start from identical weights and see the same drawings in the same batches. Each keeps its best epoch by mean validation accuracy over the four stages.
- **Evaluation:** top-1 accuracy on the same 900 test drawings at every cut, compared drawing by drawing.
- **Changes from the paper:** 6 instead of 345 categories, a small CNN instead of ResNet50, no stroke-order RNN, and 700 instead of 70,000 training drawings per category. We also add a second definition of halfway: stopping at half the line length instead of half the strokes.

## 6. Reproduction Steps

Requirements: Python 3.10 or later and the packages in `requirements.txt` (PyTorch, NumPy, pandas, Pillow, Matplotlib). **No GPU is needed.** The drawings and the seed-17 weights are included, so everything runs offline.

```sh
git clone https://github.com/beenbeenp/stat3108project.git
cd stat3108project
python -m pip install -r requirements.txt
python code/compare_halfway.py   # halfway table and bicycle figure, from the bundled weights
python code/compare_paper.py     # comparison with Table 3
```

To retrain, `python code/main.py --seed 17 --results <folder>` trains and evaluates one pair in about 20 seconds on a CPU. Writing to a separate folder keeps the bundled weights untouched. The five-seed loop is in [docs/analysis.md](docs/analysis.md#run-the-experiments).

## 7. Results / Insights

**Comparison with the paper.** The shape of Table 3 reproduces: every model loses accuracy as strokes are removed, and the first strokes cost the most. The absolute numbers are not comparable, because our task has 6 classes (chance 16.7%) and the paper's has 345 (chance 0.3%).

![Accuracy at the first 25%, 50%, 75% of strokes and on complete drawings for the paper's two models and our models A and B.](results/paper_comparison/comparison.png)

| QuickDraw test accuracy | Classes | First 25% | First 50% | First 75% | Complete |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper: ResNet50 | 345 | 25.1% | 47.5% | 71.1% | 82.5% |
| Paper: Sketch-R2CNN (ResNet50) | 345 | 24.8% | 48.4% | 73.1% | 84.8% |
| Ours: A, finished drawings | 6 | 56.4% | 66.2% | 74.9% | 76.9% |
| Ours: B, mixed stages | 6 | 62.2% | 71.6% | 77.0% | 77.0% |

**Training on unfinished drawings is a trade-off.** Across five paired training runs, B got **28 to 47 more** of the 900 test drawings right at half the strokes, and **2 to 38 fewer** right on finished drawings. The gain also holds when halfway means half the line length (491 versus 544 correct for seed 17), although that cut lowers both models' accuracy by about 100 drawings.

**What to expect.** `compare_halfway.py` reproduces the bundled seed-17 numbers exactly: 491/544 at half the line length, 596/644 at half the strokes and 692/693 on finished drawings. Retraining is not bit-for-bit identical across machines, so counts can shift by up to a few dozen drawings per seed, but in our reruns the direction held for every seed. Full details: [docs/analysis.md](docs/analysis.md).

## 8. Conclusion

- A plain CNN that practices on unfinished drawings recognizes sketches earlier, in every run we tried.
- The gain costs some accuracy on finished drawings, so it is a trade-off rather than a free improvement.
- How a sketch is cut matters: the definition of "halfway" moved accuracy more than the training change did, so partial-sketch results should state their cutoff.

## 9. References

1. L. Li, C. Zou, Y. Zheng, Q. Su, H. Fu and C.-L. Tai, "Sketch-R2CNN: An RNN-Rasterization-CNN Architecture for Vector Sketch Recognition," *IEEE Transactions on Visualization and Computer Graphics*, 2021. [doi:10.1109/TVCG.2020.2987626](https://doi.org/10.1109/TVCG.2020.2987626)
2. Google Creative Lab, *The Quick, Draw! Dataset*, CC BY 4.0. [github.com/googlecreativelab/quickdraw-dataset](https://github.com/googlecreativelab/quickdraw-dataset)
3. D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," *ICLR*, 2015.
4. A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," *NeurIPS*, 2019.

## 10. Acknowledgements

This project was completed as the final project for STAT UN3108 Applied Deep Learning and AI at Columbia University, Fall 2026. Been Park designed the experiments and wrote the training, evaluation and drawing-pad code. Zirou Liang reorganized the repository, added the comparison with Sketch-R2CNN and prepared the presentation and report. The sketches are from Google's Quick, Draw! dataset.
