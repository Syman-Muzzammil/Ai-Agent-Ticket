import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from config import DATA_PATH, MODEL_PATH, ARTIFACTS_DIR, CATEGORIES

def read_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    required = {"id", "split", "ticket", "expected_category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")
    if df[list(required)].isnull().any().any():
        raise ValueError("Dataset has missing required values.")
    if not set(df["expected_category"]).issubset(set(CATEGORIES)):
        raise ValueError("Dataset contains unsupported category labels.")
    return df

def train_model(force=False):
    if MODEL_PATH.exists() and not force:
        return joblib.load(MODEL_PATH)

    df = read_dataset()
    train = df[df["split"].str.lower() == "dev"].copy()
    if train.empty:
        raise ValueError("No development rows found (split must be 'dev').")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42
        ))
    ])
    pipeline.fit(train["ticket"].astype(str), train["expected_category"])
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline

def predict_local(ticket: str):
    model = train_model()
    probabilities = model.predict_proba([ticket])[0]
    best_index = int(probabilities.argmax())
    category = str(model.classes_[best_index])
    confidence = float(probabilities[best_index])
    return category, confidence
