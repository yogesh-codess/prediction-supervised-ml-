# Study Hours and Score Prediction

A small supervised-learning exercise by Yogesh Andhare, demonstrating simple linear regression and comparison against a mean-score baseline.

## Data and limitations

The original repository includes ten observations in data.csv (study hours 1–10, scores 45–95). The original source is undocumented; treat this as teaching data, not a representative student population. No claim of causal effects or real-world predictive validity is made.

## Run

Python 3.11 recommended.

```bash
python -m pip install -r requirements.txt
python regression.py --hours 5
python -m pytest -q
```

The script evaluates linear regression and a mean baseline with leave-one-out cross-validation, reporting pooled out-of-fold MAE, RMSE and R². Each prediction is generated without its corresponding observation in training. The optional example prediction fits all ten rows and rejects extrapolation outside observed hours. The tiny sample makes all estimates uncertain.

The original notebook and plots are preserved as historical exploratory work; its random split is not the reproducible evaluation used here. GitHub Actions executes the tests and prints actual metrics.

## Verified results

Measured on 16 December 2026 using Python 3.11 and the original 10-row dataset, with pooled leave-one-out predictions.

| Model | MAE (score points) | RMSE (score points) | R² |
| --- | ---: | ---: | ---: |
| Linear regression | 1.0953 | 1.3465 | 0.9932 |
| Mean baseline | 15.8889 | 18.2036 | -0.2346 |

Example prediction at five study hours: 66.45 score points (model fitted on all rows; not an independent test). Three automated tests passed, covering baseline comparison, prediction bounds and invalid input. [Verification run](https://github.com/yogesh-codess/prediction-supervised-ml-/actions/runs/49839731305).

These results are educational, not evidence of generalization to new students. Python 3.14 has not been verified. The interface is a CLI, not a deployed web service.
