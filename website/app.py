"""AgriAnalytics web app.

Companion website for the Data Analytics project: upload a cleaned agriculture
dataset, explore analytics, train the five classifiers from
Classification_Evaluation.ipynb and predict Gourd consumption classes.
"""

from __future__ import annotations

import io
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
SAMPLE_CSV = BASE_DIR.parent / "AnualPerCapitalConsumptionOfAgriculture.csv"

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(24).hex())
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

TARGET_COLUMN = "Gourd"
DEFAULT_FEATURES = ["Banana except saba", "Saba", "Pechay"]

# Same binning as Classification_Evaluation.ipynb
GOURD_BINS = [
    -float("inf"), 2025.4, 4048.8, 6072.2, 8095.6, 10119.0,
    12142.4, 14165.8, 16189.2, 18212.6, float("inf"),
]
GOURD_LABELS = [
    "'(-inf-2025.4]'",
    "'(2025.4-4048.8]'",
    "'(4048.8-6072.2]'",
    "'(6072.2-8095.6]'",
    "'(8095.6-10119]'",
    "'(10119-12142.4]'",
    "'(12142.4-14165.8]'",
    "'(14165.8-16189.2]'",
    "'(16189.2-18212.6]'",
    "'(18212.6-inf)'",
]
HUMAN_LABELS = {
    "'(-inf-2025.4]'": "Very Low (<2.0k)",
    "'(2025.4-4048.8]'": "Low (2.0k-4.0k)",
    "'(4048.8-6072.2]'": "Low-Mid (4.0k-6.1k)",
    "'(6072.2-8095.6]'": "Medium (6.1k-8.1k)",
    "'(8095.6-10119]'": "Mid-High (8.1k-10.1k)",
    "'(10119-12142.4]'": "High (10.1k-12.1k)",
    "'(12142.4-14165.8]'": "Very High (12.1k-14.2k)",
    "'(14165.8-16189.2]'": "Extremely High (14.2k-16.2k)",
    "'(16189.2-18212.6]'": "Elite High (16.2k-18.2k)",
    "'(18212.6-inf)'": "Maximum (>18.2k)",
}


def human(label: str) -> str:
    return HUMAN_LABELS.get(str(label), str(label))


# ---------------------------------------------------------------------------
# Dataset storage
# ---------------------------------------------------------------------------

def current_dataset_id() -> str | None:
    return session.get("dataset_id")


def dataset_path(dataset_id: str) -> Path:
    return UPLOAD_DIR / f"{dataset_id}.csv"


def load_dataset(dataset_id: str | None) -> pd.DataFrame | None:
    if not dataset_id:
        return None
    path = dataset_path(dataset_id)
    if not path.exists():
        return None
    return pd.read_csv(path)


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


# ---------------------------------------------------------------------------
# Model training (mirrors Classification_Evaluation.ipynb)
# ---------------------------------------------------------------------------

_TRAINED: dict = {}


def model_factory() -> dict:
    return {
        "NaiveBayes (GaussianNB)": GaussianNB(),
        "IBk (KNeighborsClassifier)": KNeighborsClassifier(n_neighbors=1),
        "J48 (DecisionTree - C4.5)": DecisionTreeClassifier(
            criterion="entropy", random_state=42
        ),
        "RandomForest": RandomForestClassifier(random_state=42),
        "RandomTree": DecisionTreeClassifier(splitter="random", random_state=42),
    }


def train_models(dataset_id: str, df: pd.DataFrame, features: list[str]) -> dict:
    key = (dataset_id, tuple(features))
    if key in _TRAINED:
        return _TRAINED[key]

    missing = [c for c in [TARGET_COLUMN, *features] if c not in df.columns]
    if missing:
        raise ValueError("Dataset is missing columns: " + ", ".join(missing))

    data = df[[TARGET_COLUMN, *features]].copy()
    for col in [TARGET_COLUMN, *features]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna()
    data["Gourd_Class"] = pd.cut(
        data[TARGET_COLUMN], bins=GOURD_BINS, labels=GOURD_LABELS
    )
    data = data.dropna(subset=["Gourd_Class"])
    if len(data) < 20:
        raise ValueError("Not enough rows with valid values to train on.")

    X = data[features].astype(float)
    y = data["Gourd_Class"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    present = [label for label in GOURD_LABELS if label in set(y)]
    y_test_bin = np.column_stack(
        [(y_test == label).to_numpy() for label in present]
    )

    results = []
    matrices: dict[str, list] = {}
    models = model_factory()
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)

        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, preds, labels=present, zero_division=0
        )
        total = int(support.sum())
        entry = {
            "name": name,
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "precision": round(float(np.sum(precision * support) / total), 4) if total else 0.0,
            "recall": round(float(np.sum(recall * support) / total), 4) if total else 0.0,
            "f1": round(float(np.sum(f1 * support) / total), 4) if total else 0.0,
            "auc": None,
        }

        if hasattr(model, "predict_proba") and len(present) > 1:
            proba = model.predict_proba(X_test_scaled)
            model_classes = list(model.classes_)
            aligned = np.zeros((len(X_test), len(present)))
            for idx, cls in enumerate(present):
                if cls in model_classes:
                    aligned[:, idx] = proba[:, model_classes.index(cls)]
            if len(np.unique(y_test_bin)) > 1:
                fpr, tpr, _ = roc_curve(y_test_bin.ravel(), aligned.ravel())
                entry["auc"] = round(float(auc(fpr, tpr)), 4)

        results.append(entry)
        matrices[name] = confusion_matrix(y_test, preds, labels=present).tolist()

    results.sort(key=lambda r: r["accuracy"], reverse=True)
    trained = {
        "models": models,
        "scaler": scaler,
        "features": features,
        "classes": present,
        "results": results,
        "matrices": matrices,
        "test_size": int(len(y_test)),
        "train_size": int(len(y_train)),
    }
    _TRAINED[key] = trained
    return trained


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return render_template("index.html")


@app.post("/upload")
def upload():
    use_sample = request.form.get("use_sample") == "1"
    try:
        if use_sample:
            if not SAMPLE_CSV.exists():
                flash("Sample dataset not found next to the website folder.", "error")
                return redirect(url_for("index"))
            raw = SAMPLE_CSV.read_bytes()
            filename = SAMPLE_CSV.name
        else:
            file = request.files.get("file")
            if file is None or file.filename == "":
                flash("Please choose a CSV file to upload.", "error")
                return redirect(url_for("index"))
            if not file.filename.lower().endswith(".csv"):
                flash("Only CSV files are supported.", "error")
                return redirect(url_for("index"))
            raw = file.read()
            filename = file.filename

        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001 - surface the parse error to the user
        flash(f"Could not read that CSV: {exc}", "error")
        return redirect(url_for("index"))

    dataset_id = uuid.uuid4().hex
    dataset_path(dataset_id).write_bytes(raw)
    session["dataset_id"] = dataset_id
    session["dataset_name"] = filename
    _TRAINED.clear()
    flash(f"Loaded {filename} ({len(df):,} rows x {df.shape[1]} columns).", "success")
    return redirect(url_for("analytics"))


@app.get("/analytics")
def analytics():
    df = load_dataset(current_dataset_id())
    if df is None:
        flash("Upload a dataset first.", "error")
        return redirect(url_for("index"))

    numeric = numeric_columns(df)
    overview = {
        "rows": len(df),
        "columns": int(df.shape[1]),
        "numeric": len(numeric),
        "missing": int(df.isna().sum().sum()),
    }

    column_info = []
    for col in df.columns:
        series = df[col]
        example = series.dropna().iloc[0] if series.notna().any() else ""
        column_info.append(
            {
                "name": col,
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "unique": int(series.nunique(dropna=True)),
                "example": str(example)[:40],
            }
        )

    summary = []
    if numeric:
        desc = df[numeric].describe().transpose().round(3)
        for col, row in desc.iterrows():
            summary.append(
                {
                    "column": col,
                    "count": int(row["count"]),
                    "mean": row["mean"],
                    "std": row["std"],
                    "min": row["min"],
                    "q25": row["25%"],
                    "median": row["50%"],
                    "q75": row["75%"],
                    "max": row["max"],
                }
            )

    class_dist = None
    if TARGET_COLUMN in df.columns:
        classes = pd.cut(
            pd.to_numeric(df[TARGET_COLUMN], errors="coerce"),
            bins=GOURD_BINS,
            labels=GOURD_LABELS,
        )
        class_dist = {
            "labels": [human(label) for label in GOURD_LABELS],
            "counts": [int((classes == label).sum()) for label in GOURD_LABELS],
        }

    correlations = None
    if TARGET_COLUMN in numeric:
        corr = df[numeric].corr()[TARGET_COLUMN].drop(TARGET_COLUMN).dropna()
        corr = corr.reindex(corr.abs().sort_values(ascending=False).index).head(20)
        correlations = {
            "labels": [str(k) for k in corr.index],
            "values": [round(float(v), 3) for v in corr.values],
        }

    return render_template(
        "analytics.html",
        overview=overview,
        column_info=column_info,
        summary=summary,
        numeric=numeric,
        class_dist=class_dist,
        correlations=correlations,
        dataset_name=session.get("dataset_name"),
    )


@app.get("/api/chart/histogram")
def api_histogram():
    df = load_dataset(current_dataset_id())
    if df is None:
        return jsonify({"error": "No dataset loaded."}), 404
    column = request.args.get("column", TARGET_COLUMN)
    if column not in df.columns:
        return jsonify({"error": "Unknown column."}), 400
    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if values.empty:
        return jsonify({"error": "That column has no numeric values."}), 400
    counts, edges = np.histogram(values, bins=20)
    return jsonify(
        {
            "column": column,
            "labels": [
                f"{edges[i]:,.0f} - {edges[i + 1]:,.0f}" for i in range(len(counts))
            ],
            "counts": [int(c) for c in counts],
        }
    )


@app.get("/api/chart/scatter")
def api_scatter():
    df = load_dataset(current_dataset_id())
    if df is None:
        return jsonify({"error": "No dataset loaded."}), 404
    x_col = request.args.get("x", DEFAULT_FEATURES[0])
    y_col = request.args.get("y", TARGET_COLUMN)
    for col in (x_col, y_col):
        if col not in df.columns:
            return jsonify({"error": f"Unknown column: {col}"}), 400

    sub = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) > 1500:
        sub = sub.sample(1500, random_state=42)
    return jsonify(
        {
            "x": x_col,
            "y": y_col,
            "points": [
                {"x": float(a), "y": float(b)} for a, b in sub.itertuples(index=False)
            ],
        }
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    df = load_dataset(current_dataset_id())
    if df is None:
        flash("Upload a dataset first.", "error")
        return redirect(url_for("index"))

    numeric = numeric_columns(df)
    feature_options = [c for c in numeric if c != TARGET_COLUMN]
    options = [c for c in DEFAULT_FEATURES if c in feature_options] + [
        c for c in feature_options if c not in DEFAULT_FEATURES
    ]

    selected = [c for c in DEFAULT_FEATURES if c in feature_options]
    trained = None
    error = None

    if request.method == "POST":
        chosen = [f for f in request.form.getlist("features") if f in feature_options]
        selected = chosen or selected
        if not selected:
            error = "Select at least one feature column."
        else:
            try:
                trained = train_models(current_dataset_id(), df, selected)
            except ValueError as exc:
                error = str(exc)

    defaults = {}
    matrices = None
    if trained:
        for col in trained["features"]:
            values = pd.to_numeric(df[col], errors="coerce").dropna()
            defaults[col] = float(values.median()) if not values.empty else 0.0
        classes = [{"label": c, "human": human(c)} for c in trained["classes"]]
        matrices = {
            name: {"classes": classes, "matrix": m}
            for name, m in trained["matrices"].items()
        }

    return render_template(
        "predict.html",
        dataset_name=session.get("dataset_name"),
        options=options,
        selected_features=selected,
        trained=trained,
        matrices=matrices,
        defaults=defaults,
        error=error,
        target=TARGET_COLUMN,
    )


@app.post("/api/predict")
def api_predict():
    df = load_dataset(current_dataset_id())
    if df is None:
        return jsonify({"error": "No dataset loaded."}), 400

    payload = request.get_json(silent=True) or {}
    features = payload.get("features") or []
    values = payload.get("values") or {}
    trained = _TRAINED.get((current_dataset_id(), tuple(features)))
    if trained is None:
        return jsonify({"error": "Train the models first."}), 400

    try:
        row = [float(values[f]) for f in features]
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "All feature values must be numbers."}), 400

    scaled = trained["scaler"].transform(pd.DataFrame([row], columns=features))
    predictions = []
    for name, model in trained["models"].items():
        pred = str(model.predict(scaled)[0])
        top = []
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(scaled)[0]
            pairs = sorted(
                zip((str(c) for c in model.classes_), proba),
                key=lambda pair: pair[1],
                reverse=True,
            )
            top = [
                {"label": c, "human": human(c), "prob": round(float(p), 4)}
                for c, p in pairs[:3]
            ]
        predictions.append(
            {"name": name, "prediction": pred, "human": human(pred), "top": top}
        )

    return jsonify({"predictions": predictions})


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )
