# Project 2: Visualizing Iris Classifiers

[简体中文](README.zh.md) · [Detailed results (Chinese)](SUMMARY.md)

This project uses Matplotlib to compare logistic regression and random forest on the Iris dataset. It also shows how a binary classifier's decision plane moves during training and when that movement changes a prediction.

![The decision plane and predicted probabilities for virginica](outputs/report/spatial_pair.png)

## What the project does

1. **Task 1 — Compare two classifiers.** Use petal length and width to plot predicted classes and class probabilities for three species.
2. **Tasks 2–3 — Plot a decision plane and a 3D probability field.** Fit a binary logistic regression model with sepal width as a third feature. Solve for the $P(\mathrm{virginica})=0.5$ plane directly from the model. Evaluate probabilities on a grid to show how they change on either side.
3. **Task 4 — Track the plane during training.** Train a separate binary model for 200 epochs. Track the plane's orientation, its signed offset from the sample mean, and the samples whose predicted class changes.

## Implementation and course materials

The course supplied [`main.py`](main.py), which loads the data, splits the samples, fits the base models, and calls the plotting functions. The project adds the four plotting functions in [`tasks.py`](tasks.py), the sampling comparisons and report panels, and the training extension. The extension trains its own model instead of replaying the course's saved states.

## Run locally

The project was tested with Python 3.12. From the repository root, preferably in a virtual environment:

```bash
python -m pip install -r requirements.txt
python main.py --completed --out check-outputs
python report_figures.py
python task4_kinematics.py
```

`main.py` generates six PNGs in `check-outputs/`. With `--completed`, it exits with an error if any required plotting call is unimplemented. The other two commands regenerate the report figures and numerical results under `outputs/`. Use `--out PATH` to choose a different directory. The scripts load [Iris from scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html), so there are no separate data files to download.

## Results

Both classifiers use the same stratified split: 105 samples for training and 45 for validation, with seed 42.

| Model | Correct on validation set | Accuracy |
| --- | ---: | ---: |
| Logistic regression | 41/45 | 91.1% |
| Random forest | 43/45 | 95.6% |

The 3D model and the training extension both fit all 100 samples from the two selected species. Neither reports a validation accuracy. In Task 4, four samples change predicted class, each once. By epoch 50, 97.9% of the loss decrease from epoch 1 to 200 has already occurred. The last prediction change comes at epoch 121.

## Repository guide

| Files | Contents |
| --- | --- |
| [`report_figures.py`](report_figures.py), [`report_panels.py`](report_panels.py) | Regenerate the core figures, the report panels, and the sampling comparisons. |
| [`task4_kinematics.py`](task4_kinematics.py), [`task4_story.py`](task4_story.py) | Train the binary model and plot changes in the plane and its predictions. |
| [`outputs/vector/`](outputs/vector/) · [`outputs/report/`](outputs/report/) · [`outputs/comparisons/`](outputs/comparisons/) | Core PDFs, combined panels for the report, and sampling comparisons. |
| [`outputs/task4/`](outputs/task4/) | Training plots in PNG and PDF. |
| [`figure_data.json`](outputs/figure_data.json) · [`plane_trace.csv`](outputs/task4/plane_trace.csv) · [`prediction_switches.csv`](outputs/task4/prediction_switches.csv) | Validation results, per-epoch measurements, and the four prediction changes. |
| [`SUMMARY.md`](SUMMARY.md) | Figure guide, sampling checks, and experimental details. |

The course slides, optional saved training states, and the report itself are not included. Related course project: [Project 1 — NumPy image encoder](https://github.com/SwordClanXiaoYu/-Python-Project1-numpy-image-encoder).

## AI assistance

Codex helped write and check the plotting and reproduction code, and edit the documentation. Gemini helped edit the report text. The numerical results come from running the project scripts.
