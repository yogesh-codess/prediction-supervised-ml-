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
