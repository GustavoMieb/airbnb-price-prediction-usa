# Airbnb Price Prediction (USA)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline%20%2B%20GridSearchCV-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-best%20model-017CEE)
![License](https://img.shields.io/badge/License-MIT-green)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GustavoMieb/airbnb-price-prediction-usa/blob/main/notebooks/airbnb_price_prediction.ipynb)
[![nbviewer](https://img.shields.io/badge/render-nbviewer-F37726?logo=jupyter&logoColor=white)](https://nbviewer.org/github/GustavoMieb/airbnb-price-prediction-usa/blob/main/notebooks/airbnb_price_prediction.ipynb)

End-to-end regression project to predict Airbnb listing prices across the USA (232k listings, 2023) from
structured features (location, room type, availability, reviews) **and** listing-title text via TF-IDF.
Español: [README.es.md](README.es.md).

![Model comparison](assets/model_comparison.png)

Because prices are strongly right-skewed, the target is modeled as `log(price)` and evaluated back in USD.

## Results (test set)

| Model | RMSE (USD) | MAE (USD) | MAPE | R² (log) |
|---|---|---|---|---|
| **XGBoost** ⭐ | **85.2** | **58.5** | **32.7%** | **0.547** |
| Ridge (GridSearchCV) | 85.9 | 59.5 | 33.6% | 0.525 |
| Gradient Boosting | 91.0 | 63.1 | 35.6% | 0.479 |
| Lasso (GridSearchCV) | 96.0 | 67.5 | 38.8% | 0.400 |
| Decision Tree (GridSearchCV) | 97.2 | 68.3 | 39.1% | 0.384 |

The best model (**XGBoost**) is off by **~58 USD on average** per listing. Ridge lands within a dollar of it,
which suggests that after the preprocessing (TF-IDF text + scaled numerics + one-hot categoricals) the
price relationship is largely quasi-linear. These are honest, realistic figures — Airbnb price is noisy and
an R² around 0.55 is roughly the ceiling for this feature set.

## Methodology

- **Target**: `log(price)`, trained in log-space and evaluated in USD (RMSE, MAE, MAPE).
- **Features**: title text (`name`), location (`city`, `state`, `neighbourhood`, lat/long), `room_type`,
  and operational attributes (`minimum_nights`, `availability_365`, review counts, host listing count).
- **Preprocessing** in a single `ColumnTransformer`: `TfidfVectorizer` (1–2 grams, 1000 terms, English
  stopwords) for text, `StandardScaler` for numerics, `OneHotEncoder` for categoricals.
- **Models**: Ridge, Lasso, Decision Tree (each tuned with `GridSearchCV`, 5-fold), Gradient Boosting, XGBoost.

### Rigor — no data leakage
The preprocessor lives **inside** the `Pipeline`, so it is fit **only on training data** (`pipeline.fit(X_train)`),
and `GridSearchCV` refits it on each CV fold. No scaler, vocabulary or encoding ever sees the test set, and
the target (`price`) is never among the predictors.

### Honest limitations
- Outlier trimming (price 5th–95th percentile, plus caps on reviews/nights/host-count) is applied to the
  **whole** sample before the split. With ~180k rows the percentile bounds barely move, but a stricter
  protocol would compute them on the training split only.
- The model predicts the **central 90%** of the price range (extremes were trimmed), so it should not be
  used to price luxury or ultra-cheap outliers.
- "Price" is the host's listed nightly price, not transacted revenue.

## Dataset

`AB_US_2023` (232,147 listings; shipped zipped as `data/AB_US_2023.zip`): city, neighbourhood, room type,
coordinates, availability, reviews and price. After cleaning and outlier trimming, ~80k listings enter the
models.

## Project structure

```
airbnb-price-prediction-usa/
├── README.md / README.es.md
├── requirements.txt
├── assets/
│   └── model_comparison.png
├── data/
│   ├── AB_US_2023.zip        # unzip to AB_US_2023.csv before running
│   └── README.md
└── notebooks/
    └── airbnb_price_prediction.ipynb
```

## How to run

Open it directly in [Google Colab](https://colab.research.google.com/github/GustavoMieb/airbnb-price-prediction-usa/blob/main/notebooks/airbnb_price_prediction.ipynb),
or locally:

```bash
pip install -r requirements.txt
unzip data/AB_US_2023.zip -d data/
jupyter notebook notebooks/airbnb_price_prediction.ipynb
```

Tools: Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib/seaborn, Jupyter/Colab.
