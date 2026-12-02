"""Offline ticket classification service.

Trains a local TF-IDF + Logistic Regression classifier from the supplied CSV.
The evaluation rows are measured before the final model is refitted on all 100 rows.
No cloud API or internet connection is used at runtime.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import FeatureUnion, Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "support_tickets_100.csv"
MODEL_DIR = BASE_DIR / "model" / "trained_model"
MODEL_PATH = MODEL_DIR / "ticket_classifier.joblib"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"

REQUIRED_COLUMNS = {"ticket", "expected_category", "split"}
CATEGORY_NAMES = {
    "billing_payments": "Billing & Payments",
    "order_tracking": "Order Tracking",
    "returns_refunds": "Returns & Refunds",
    "account_access": "Account Access",
    "product_inquiries": "Product Inquiries",
    "damaged_defective": "Damaged / Defective Items",
    "order_modification": "Order Modification",
    "website_app_bugs": "Website / App Bugs",
    "loyalty_rewards": "Loyalty & Rewards",
    "policy_general": "Policies & General Questions",
}


def _load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Put support_tickets_100.csv beside main.py."
        )
    df = pd.read_csv(DATA_PATH)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")
    df = df.dropna(subset=["ticket", "expected_category"]).copy()
    df["ticket"] = df["ticket"].astype(str).str.strip()
    df["expected_category"] = df["expected_category"].astype(str).str.strip()
    df["split"] = df["split"].astype(str).str.strip().str.lower()
    df = df[df["ticket"].ne("")]
    if df.empty:
        raise ValueError("The CSV does not contain any usable ticket rows.")
    return df


def _make_pipeline() -> Pipeline:
    # Word and character features help recognize both phrases and spelling variations.
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True,
                                 strip_accents="unicode", min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                 lowercase=True, sublinear_tf=True, min_df=1)),
    ])
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])


def train_and_save_model(force: bool = False) -> dict[str, Any]:
    """Train/evaluate using CSV split labels, then save a final local model."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and not force:
        return {"status": "loaded_existing", "model_path": str(MODEL_PATH)}

    df = _load_dataset()
    dev = df[df["split"].isin(["dev", "train", "training"])].copy()
    evaluation = df[df["split"].isin(["eval", "evaluation", "test"])].copy()

    if dev.empty:
        # If a CSV has no designated training split, use all rows for training.
        dev = df.copy()

    metrics: dict[str, Any] = {
        "dataset_rows": int(len(df)),
        "training_rows": int(len(dev)),
        "evaluation_rows": int(len(evaluation)),
        "categories": sorted(df["expected_category"].unique().tolist()),
    }

    # Evaluate on the provided eval rows without training on them first.
    if not evaluation.empty:
        evaluator = _make_pipeline()
        evaluator.fit(dev["ticket"], dev["expected_category"])
        predictions = evaluator.predict(evaluation["ticket"])
        metrics["evaluation_accuracy"] = round(
            float(accuracy_score(evaluation["expected_category"], predictions)), 4
        )
        metrics["evaluation_report"] = classification_report(
            evaluation["expected_category"], predictions, output_dict=True,
            zero_division=0
        )
    else:
        metrics["evaluation_accuracy"] = None
        metrics["note"] = "No evaluation rows were marked in the CSV."

    # Final classifier uses all supplied labeled tickets (dev + eval).
    final_model = _make_pipeline()
    final_model.fit(df["ticket"], df["expected_category"])
    joblib.dump(final_model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"status": "trained", "model_path": str(MODEL_PATH), **metrics}


_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            train_and_save_model()
        _model = joblib.load(MODEL_PATH)
    return _model


def _make_summary(ticket: str) -> str:
    """Create a short extractive summary using only the customer's ticket text."""
    cleaned = re.sub(r"\s+", " ", ticket).strip()
    first_sentence = re.split(r"(?<=[.!?])\s+", cleaned, maxsplit=1)[0]
    words = first_sentence.split()
    if len(words) > 28:
        first_sentence = " ".join(words[:28]) + "…"
    if first_sentence and first_sentence[-1] not in ".!?…":
        first_sentence += "."
    return first_sentence[:240]


def analyze_ticket(ticket: str) -> dict[str, Any]:
    ticket = str(ticket).strip()
    if not ticket:
        raise ValueError("Please enter a customer support ticket.")
    if len(ticket) > 2000:
        raise ValueError("Ticket text must be 2,000 characters or fewer.")

    model = get_model()
    category = str(model.predict([ticket])[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([ticket])[0]
        confidence = round(float(max(probabilities)) * 100, 1)

    return {
        "category": category,
        "category_name": CATEGORY_NAMES.get(category, category.replace("_", " ").title()),
        "summary": _make_summary(ticket),
        "confidence": confidence,
    }


def get_model_status() -> dict[str, Any]:
    metrics = {}
    if METRICS_PATH.exists():
        try:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metrics = {}
    return {
        "ready": MODEL_PATH.exists(),
        "dataset": DATA_PATH.name,
        "model_file": str(MODEL_PATH.relative_to(BASE_DIR)) if MODEL_PATH.exists() else None,
        "metrics": metrics,
    }
