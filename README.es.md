# Predicción de precios de Airbnb (EE. UU.)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline%20%2B%20GridSearchCV-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-mejor%20modelo-017CEE)
![License](https://img.shields.io/badge/License-MIT-green)
[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GustavoMieb/airbnb-price-prediction-usa/blob/main/notebooks/airbnb_price_prediction.ipynb)
[![nbviewer](https://img.shields.io/badge/ver-nbviewer-F37726?logo=jupyter&logoColor=white)](https://nbviewer.org/github/GustavoMieb/airbnb-price-prediction-usa/blob/main/notebooks/airbnb_price_prediction.ipynb)

Proyecto de regresión de extremo a extremo para predecir el precio de anuncios de Airbnb en EE. UU. (232k
anuncios, 2023) a partir de variables estructuradas (ubicación, tipo de habitación, disponibilidad, reseñas)
**y** del texto del título mediante TF-IDF. English: [README.md](README.md).

![Comparación de modelos](assets/model_comparison.png)

Como los precios tienen una fuerte asimetría a la derecha, el objetivo se modela como `log(price)` y se
evalúa de vuelta en dólares.

## Resultados (conjunto de prueba)

| Modelo | RMSE (USD) | MAE (USD) | MAPE | R² (log) |
|---|---|---|---|---|
| **XGBoost** ⭐ | **85.2** | **58.5** | **32.7%** | **0.547** |
| Ridge (GridSearchCV) | 85.9 | 59.5 | 33.6% | 0.525 |
| Gradient Boosting | 91.0 | 63.1 | 35.6% | 0.479 |
| Lasso (GridSearchCV) | 96.0 | 67.5 | 38.8% | 0.400 |
| Árbol de decisión (GridSearchCV) | 97.2 | 68.3 | 39.1% | 0.384 |

El mejor modelo (**XGBoost**) se equivoca en promedio **~58 USD** por anuncio. Ridge queda a un dólar de él,
lo que sugiere que tras el preprocesamiento (texto TF-IDF + numéricas escaladas + categóricas one-hot) la
relación con el precio es en gran parte cuasi-lineal. Son cifras honestas y realistas: el precio de Airbnb es
ruidoso y un R² cercano a 0.55 es aproximadamente el techo con este conjunto de variables.

## Metodología

- **Objetivo**: `log(price)`, entrenado en escala logarítmica y evaluado en USD (RMSE, MAE, MAPE).
- **Variables**: texto del título (`name`), ubicación (`city`, `state`, `neighbourhood`, lat/long),
  `room_type` y atributos de operación (`minimum_nights`, `availability_365`, conteos de reseñas, anuncios
  por host).
- **Preprocesamiento** en un solo `ColumnTransformer`: `TfidfVectorizer` (1–2 gramas, 1000 términos,
  stopwords en inglés) para texto, `StandardScaler` para numéricas, `OneHotEncoder` para categóricas.
- **Modelos**: Ridge, Lasso, Árbol de decisión (ajustados con `GridSearchCV`, 5 folds), Gradient Boosting y XGBoost.

### Rigor — sin fuga de datos
El preprocesador vive **dentro** del `Pipeline`, así que se ajusta **solo con datos de entrenamiento**
(`pipeline.fit(X_train)`) y `GridSearchCV` lo reajusta en cada fold. Ningún escalador, vocabulario o
codificación ve el conjunto de prueba, y el objetivo (`price`) nunca está entre los predictores.

### Límites honestos
- El recorte de outliers (percentiles 5–95 de `price`, más topes en reseñas/noches/anuncios por host) se
  aplica sobre **todo** el conjunto antes del split. Con ~180k filas los límites de percentil casi no se
  mueven, pero un protocolo más estricto los calcularía solo sobre el entrenamiento.
- El modelo predice el **90% central** del rango de precios (los extremos se recortaron), así que no debe
  usarse para tasar anuncios de lujo ni ultrabaratos.
- "Precio" es el precio por noche publicado por el host, no ingreso transaccionado.

## Datos

`AB_US_2023` (232,147 anuncios; comprimido como `data/AB_US_2023.zip`): ciudad, barrio, tipo de habitación,
coordenadas, disponibilidad, reseñas y precio. Tras limpieza y recorte de outliers, ~80k anuncios entran a
los modelos.

## Estructura del proyecto

```
airbnb-price-prediction-usa/
├── README.md / README.es.md
├── requirements.txt
├── assets/
│   └── model_comparison.png
├── data/
│   ├── AB_US_2023.zip        # descomprimir a AB_US_2023.csv antes de ejecutar
│   └── README.md
└── notebooks/
    └── airbnb_price_prediction.ipynb
```

## Cómo ejecutarlo

Ábrelo directamente en [Google Colab](https://colab.research.google.com/github/GustavoMieb/airbnb-price-prediction-usa/blob/main/notebooks/airbnb_price_prediction.ipynb),
o en local:

```bash
pip install -r requirements.txt
unzip data/AB_US_2023.zip -d data/
jupyter notebook notebooks/airbnb_price_prediction.ipynb
```

Herramientas: Python, pandas, NumPy, scikit-learn, XGBoost, matplotlib/seaborn, Jupyter/Colab.
