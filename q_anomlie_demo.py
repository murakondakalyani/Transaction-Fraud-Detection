# q_secure_demo.py
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# 1. Data Preparation Function
# -----------------------------
def prepare_data():
    """
    Generates a synthetic dataset for demo purposes.
    In real Q-Secure, this would be replaced with transaction data.
    """
    np.random.seed(42)
    n_samples = 500

    # Features: amount, time, and random purpose encoding
    amounts = np.random.exponential(scale=200, size=n_samples)
    times = np.random.randint(0, 24, size=n_samples)   # hour of transaction
    purposes = np.random.choice(["shopping", "transfer", "bill", "other"], size=n_samples)

    # Encode 'purpose' as numbers
    purpose_map = {"shopping": 0, "transfer": 1, "bill": 2, "other": 3}
    purposes_encoded = [purpose_map[p] for p in purposes]

    X = pd.DataFrame({
        "amount": amounts,
        "time": times,
        "purpose": purposes_encoded
    })

    # Label: 0 = normal, 1 = anomaly
    # simple rule: very high amounts late at night are suspicious
    y = ((amounts > 400) & (times > 22)).astype(int)

    return X, y

# -----------------------------
# 2. Baseline Model
# -----------------------------
def baseline_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="mean")),
        ("clf", LogisticRegression(max_iter=3000))
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print("\n✅ Baseline Model Results")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

# -----------------------------
# 3. Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="baseline", help="Which model to run (baseline, etc.)")
    args = parser.parse_args()

    X, y = prepare_data()

    if args.model == "baseline":
        baseline_model(X, y)
    else:
        print(f"❌ Model '{args.model}' not implemented yet")

if __name__ == "__main__":
    main()
