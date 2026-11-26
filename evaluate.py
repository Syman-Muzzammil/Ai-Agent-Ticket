import json
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
from config import DATA_PATH, CATEGORIES, ARTIFACTS_DIR
from ml_model import read_dataset, train_model

def run_evaluation(save_files=False):
    df = read_dataset()
    train = df[df["split"].str.lower() == "dev"].copy()
    test = df[df["split"].str.lower() == "eval"].copy()
    if train.empty or test.empty:
        raise ValueError("Dataset must contain dev and eval rows.")

    model = train_model(force=True)
    predictions = model.predict(test["ticket"].astype(str))
    accuracy = float(accuracy_score(test["expected_category"], predictions))
    report = classification_report(
        test["expected_category"],
        predictions,
        labels=CATEGORIES,
        output_dict=True,
        zero_division=0
    )
    matrix = confusion_matrix(
        test["expected_category"], predictions, labels=CATEGORIES
    )

    output = {
        "training_rows": len(train),
        "evaluation_rows": len(test),
        "category_count": len(CATEGORIES),
        "accuracy": accuracy,
        "classification_report": report,
        "labels": CATEGORIES,
        "confusion_matrix": matrix.tolist()
    }

    if save_files:
        ARTIFACTS_DIR.mkdir(exist_ok=True)
        (ARTIFACTS_DIR / "evaluation_results.json").write_text(
            json.dumps(output, indent=2), encoding="utf-8"
        )
        pd.DataFrame({
            "ticket": test["ticket"].values,
            "actual": test["expected_category"].values,
            "predicted": predictions,
            "correct": test["expected_category"].values == predictions
        }).to_csv(ARTIFACTS_DIR / "evaluation_predictions.csv", index=False)

    return output

if __name__ == "__main__":
    result = run_evaluation(save_files=True)
    print(f"Training records: {result['training_rows']}")
    print(f"Evaluation records: {result['evaluation_rows']}")
    print(f"Accuracy: {result['accuracy']:.2%}")
    print("\nClassification report:")
    print(pd.DataFrame(result["classification_report"]).T.round(3))
    print("\nSaved evaluation files in artifacts/")
