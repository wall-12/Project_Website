# AgriAnalytics Website

A Flask web app built around `Classification_Evaluation.ipynb`: upload a
cleaned agriculture dataset, explore analytics, train the five classifiers and
predict Gourd consumption classes interactively.

## Features

- **Upload** any cleaned CSV (or load the bundled
  `AnualPerCapitalConsumptionOfAgriculture.csv` sample).
- **Analytics** – dataset overview, column profile, numeric summary,
  consumption-class distribution, correlation with `Gourd`, interactive
  histogram and scatter explorers.
- **Prediction** – trains the same five algorithms as the notebook
  (GaussianNB, k-NN, Decision Tree/C4.5, Random Forest, Random Tree) on the
  features you choose, shows weighted precision/recall/F1, accuracy, micro AUC
  and confusion matrices, then lets you enter feature values and see each
  model's predicted class with confidence.

## Run it

```bash
cd website
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>.

Set `FLASK_DEBUG=1` before starting to enable the debug reloader.

## How it maps to the notebook

| Notebook | Website (`app.py`) |
| --- | --- |
| `pd.cut` bins for `Gourd_Class` | `GOURD_BINS` / `GOURD_LABELS` |
| Features `Banana except saba`, `Saba`, `Pechay` | Default selection, any numeric column can be chosen |
| `StandardScaler` + 80/20 split (`random_state=42`) | Same |
| 5 classifiers | Same five, same settings |
| Weka-style per-class metrics, confusion matrices, ROC/AUC | Model comparison table, interactive confusion matrices |

## Project structure

```
website/
├── app.py              # Flask app: routes, training, prediction API
├── requirements.txt
├── templates/
│   ├── base.html
│   ├── index.html      # upload page
│   ├── analytics.html  # charts + tables
│   └── predict.html    # training, metrics, prediction
├── static/
│   └── style.css
└── uploads/            # uploaded datasets (gitignored, created at runtime)
```

## Notes

- Uploaded datasets are stored in `website/uploads/` and are gitignored.
- The Flask session key is random per server start, so restarts require
  re-uploading the dataset.
- Charts are drawn with Chart.js (CDN), so an internet connection is needed
  for the chart library.
- This is a Flask app, so it needs a Python host to run online (Render,
  Railway, PythonAnywhere…). GitHub Pages only serves static files.
