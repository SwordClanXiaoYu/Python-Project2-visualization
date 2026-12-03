# Project 2 · Iris Classifier Visualization

[简体中文](README.zh.md) · [Detailed results (中文)](SUMMARY.md)

A completed Python course project comparing Logistic Regression and Random Forest on Iris, visualizing a three-feature decision plane, and tracking how that plane moves during training.

![A decision plane and the predicted probability of virginica in three-feature space](outputs/report/spatial_pair.png)

## Results at a glance

| Analysis | Result |
| --- | --- |
| Two-feature, three-class comparison | Logistic Regression: 41/45 (91.1%); Random Forest: 43/45 (95.6%) on the same held-out split. |
| Three-feature binary model | The decision plane is computed analytically at `P(virginica) = 0.5`; a regular 3D grid shows probabilities away from the plane. |
| Training extension | Four training samples changed prediction. The last switch was at epoch 121, after 97.9% of the net training loss decrease had already occurred by epoch 50. |

The two-feature comparison is a held-out evaluation. The 3D binary fit uses all 100 selected samples, and the extension tracks a separate training run on those samples; neither provides an additional validation score.

[Decision regions](outputs/report/regions_by_model.png) · [Class probabilities](outputs/report/probabilities_by_model.png) · [Boundary in motion](outputs/task4/boundary_in_motion.png) · [Plane kinematics](outputs/task4/plane_kinematics.png)

## Run locally

Use Python 3.12 (tested). From the repository root, preferably in a virtual environment:

```bash
python -m pip install -r requirements.txt
python main.py --completed --out check-outputs
python report_figures.py
python task4_kinematics.py
```

- `main.py` checks the four required plotting functions and writes six PNGs. With `--completed`, any unfinished required call makes the check fail.
- `report_figures.py` regenerates the main plots, report panels, sampling comparisons (PNG/PDF), and `outputs/figure_data.json`.
- `task4_kinematics.py` regenerates the training-extension plots and the two CSVs in `outputs/task4/`.

The repository includes generated results for browsing. Each script accepts `--out PATH` to write elsewhere. The data are loaded from [scikit-learn's bundled Iris dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html); no separate data download or course files are required to run the project.

## Source and contributions

The course supplied [`main.py`](main.py), which sets up the data and models. The project implementation consists of the four plotting functions in [`tasks.py`](tasks.py), the comparisons and report panels in [`report_figures.py`](report_figures.py) and [`report_panels.py`](report_panels.py), and the independently trained extension in [`task4_kinematics.py`](task4_kinematics.py) and [`task4_story.py`](task4_story.py). The extension does not replay course-provided training states. Course handouts and optional replay files are not distributed here.
