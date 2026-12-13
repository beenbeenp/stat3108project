# When does a sketch become recognizable?

## 1. Introduction

This repository investigates early sketch recognition, building on *Sketch-R2CNN* (Li et al., IEEE TVCG 2021). The paper's main contribution is an RNN-rasterization-CNN architecture that reads the order of a sketch's strokes and paints the learned stroke features onto the image before a CNN classifies it. The paper also shows that accuracy drops sharply when only the first strokes of a sketch are visible.

We reproduce the qualitative partial-sketch evaluation trend at a smaller scale rather than re-implementing the full Sketch-R2CNN architecture. We keep the CNN architecture fixed and compare complete-only training with mixed-prefix training to investigate earlier recognition and the cost on finished drawings.

**Main finding:** Across five paired training runs on the same split, mixed-prefix training improved accuracy at half the strokes by **4.64 percentage points** on average, while reducing complete-sketch accuracy by **2.67 percentage points**.

**Course deliverables:** [Presentation PDF](poster/Early_Sketch_Recognition_Presentation.pdf) · [Two-page report](report/LiangPark_EarlySketchRecognition_2page_report.pdf) · [Detailed experiment notes](docs/analysis.md).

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
  compare_paper.py          our accuracies next to Sketch-R2CNN Tables 2–3
  draw_training_figures.py  figures in docs/images
  live_draw.py, live_draw.html  the drawing pad
data/      6 x 1,000 Quick, Draw! drawings and how to download them again
results/   seed-17 weights and metrics, halfway, five-seed and paper comparisons
docs/      figures and the full write-up of the experiments (docs/analysis.md)
poster/    PDF of the slides presented in class
report/    PDF of the two-page report
requirements.txt  Python dependencies
LICENSE           code license
.gitignore        local files excluded from version control
```

## 5. Re-implementation Details

- **Data:** 1,000 drawings from each of six Quick, Draw! categories (cat, dog, rabbit, car, bicycle, airplane), split by drawing ID into 700 train, 150 validation and 150 test per category.
- **Partial sketches:** using the stroke-count stages from Table 3, each drawing is cut to its first 25%, 50%, 75% or 100% of strokes (rounded up, at least one stroke). Each visible prefix is independently centered and scaled, rasterized to a 32 x 32 grayscale image, and normalized to [0, 1].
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

To retrain one pair without overwriting the bundled results, run `python code/main.py --seed 17 --results /tmp/sketch-results`. A pair took about 20 seconds on our CPU. To reproduce the repeated-training comparison in a Unix shell:

```sh
work=$(mktemp -d)
for seed in 17 23 29 31 37; do
    python code/main.py --seed "$seed" --results "$work/results" || break
done
python code/compare_seeds.py "$work/results" "$work/comparison"
```

To regenerate the training-policy and CNN activation illustrations, run `python code/draw_training_figures.py`. See [full reproduction instructions](docs/analysis.md#reproducibility-notes) for details.

## 7. Results / Insights

**Comparison with the paper.** Our models reproduce the qualitative trend reported in the paper: early sketches are harder to recognize. Neither absolute accuracy nor normalized accuracy retention is a fair ranking across the different tasks (6 versus 345 classes, as well as different models and training set sizes). The table and figure below report the bundled model pair; the original paper's complete-sketch results are from Table 2.

![Accuracy at the first 25%, 50%, 75% of strokes and on complete drawings for the paper's two models and our models A and B.](results/paper_comparison/comparison.png)

| QuickDraw test accuracy | Classes | First 25% | First 50% | First 75% | Complete |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper: ResNet50 | 345 | 25.1% | 47.5% | 71.1% | 82.5% |
| Paper: Sketch-R2CNN (ResNet50) | 345 | 24.8% | 48.4% | 73.1% | 84.8% |
| Ours: A, finished drawings | 6 | 56.4% | 66.2% | 74.9% | 76.9% |
| Ours: B, mixed stages | 6 | 62.2% | 71.6% | 77.0% | 77.0% |

**Training on unfinished drawings is a trade-off.** Across five separately trained pairs, B got 28–47 more of 900 test drawings right at half the strokes (mean **+4.64 pp**) and 2–38 fewer right at completion (mean **−2.67 pp**). See [five-run results](results/seed_comparison/accuracy.csv) and the [comparison figure](results/seed_comparison/accuracy.png).

**Two definitions of halfway.** The saved model pair also favors B when halfway is defined by line length instead of stroke count. At half the strokes, the median drawing already contains 73.9% of its total line length.

| Cutoff (900 drawings) | A correct | B correct | B − A (pp) |
| --- | ---: | ---: | ---: |
| Half the line length | 491 | 544 | +5.89 |
| Half the strokes | 596 | 644 | +5.33 |
| Complete drawing | 692 | 693 | +0.11 |

[Paired predictions](results/halfway_seed_17/predictions.csv) · [Full analysis and qualitative examples](docs/analysis.md).

**What to expect.** The included checkpoints, cached drawings, split manifest, and predictions support evaluation of the saved model pair. Retraining can produce different counts across machines and library versions; the trade-off was consistent across our repeated runs on the same split. Full details: [docs/analysis.md](docs/analysis.md).

## 8. Conclusion

- Mixed-prefix training improves aggregate early recognition in our repeated runs, though not every individual class benefits.
- The early gain is accompanied by a decrease in complete-sketch accuracy across the repeated runs.
- How a partial sketch is defined matters. Future work should vary the training-stage mixture, evaluate additional splits and categories, and test this approach with Sketch-R2CNN itself.

## 9. References

1. L. Li, C. Zou, Y. Zheng, Q. Su, H. Fu and C.-L. Tai, "Sketch-R2CNN: An RNN-Rasterization-CNN Architecture for Vector Sketch Recognition," *IEEE Transactions on Visualization and Computer Graphics*, 2021. [doi:10.1109/TVCG.2020.2987626](https://doi.org/10.1109/TVCG.2020.2987626)
2. Google Creative Lab, *The Quick, Draw! Dataset*, CC BY 4.0. [github.com/googlecreativelab/quickdraw-dataset](https://github.com/googlecreativelab/quickdraw-dataset)
3. D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," *ICLR*, 2015.
4. A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," *NeurIPS*, 2019.

## 10. Acknowledgements

This project was completed as the final project for STAT UN3108 Applied Deep Learning and AI at Columbia University, Fall 2026. Been Park designed the experiments and wrote the training, evaluation and drawing-pad code. Zirou Liang reorganized the repository, added the comparison with Sketch-R2CNN and prepared the presentation and report. The sketches are from Google's Quick, Draw! dataset.
