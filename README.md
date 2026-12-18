# decision-tree-from-scratch

A decision tree classifier and regressor written from scratch in Python with NumPy and pandas, with no ML library used for the tree itself.

## What it does

- Handles all four input/output cases: discrete or real features, with discrete or real targets. Discrete features are one-hot encoded.
- Splits on **information gain** using **entropy** or the **Gini index** for classification, and on **MSE reduction** for regression.
- Real-valued features are split at the best threshold; depth is capped by `max_depth`.
- The fitted tree can be printed.
- `metrics.py` implements accuracy, per-class precision and recall, RMSE and MAE from scratch.

## Layout

| Path | Contents |
|---|---|
| `tree/base.py` | `DecisionTree` class: `fit`, `predict`, `plot` |
| `tree/utils.py` | Entropy, Gini index, MSE, information gain, best-split search, one-hot encoding |
| `metrics.py` | Evaluation metrics |
| `usage.py` | Runs the tree on all four input/output cases |
| `classification-exp.ipynb` | 70/30 train/test on a synthetic dataset, then 5-fold nested cross-validation to choose the tree depth |
| `auto-efficiency.ipynb` | Predicting fuel efficiency on the UCI Auto MPG dataset, compared with scikit-learn's `DecisionTreeRegressor` |
| `experiments.ipynb` | Training and prediction time as the number of samples and features grows, for all four cases, against the theoretical complexity |

## Run it

```bash
pip install numpy pandas matplotlib scikit-learn
python usage.py
```

scikit-learn is used only to generate data and as a baseline in the experiments.
