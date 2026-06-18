import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib
import os

os.makedirs("models/team1/saved", exist_ok=True)
os.makedirs("reports", exist_ok=True)


# ── 1. TRAIN MODEL FOR ONE STOCK ─────────────────────────────
def train_one_stock(name):
    print(f"\n{'='*45}")
    print(f"  Training RandomForest for {name}")
    print(f"{'='*45}")

    # Load features
    df = pd.read_csv(f"features/final/{name}_features.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)

    # Split features and labels
    X = df.drop(columns=['date', 'risk_label'])
    y = df['risk_label']

    # ── Time Series Split (80% train, 20% test) ──
    split_idx = int(len(df) * 0.8)
    X_train = X.iloc[:split_idx]
    X_test  = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test  = y.iloc[split_idx:]

    print(f"  Train size : {len(X_train)} rows")
    print(f"  Test size  : {len(X_test)} rows")

    # ── Train RandomForest ───────────────────────
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print(f"  ✅ Model trained!")

    # ── Evaluate ─────────────────────────────────
    preds = model.predict(X_test)

    acc        = round((preds == y_test).mean() * 100, 2)
    f1_weighted = round(f1_score(y_test, preds, average='weighted'), 3)
    f1_macro    = round(f1_score(y_test, preds, average='macro'), 3)

    print(f"\n  📊 RESULTS FOR {name}:")
    print(f"  Accuracy         : {acc}%")
    print(f"  F1 (weighted)    : {f1_weighted}")
    print(f"  F1 (macro)       : {f1_macro}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, preds,
          target_names=['High', 'Low', 'Medium']))

    # ── Save Report ──────────────────────────────
    report = classification_report(y_test, preds,
             target_names=['High', 'Low', 'Medium'])
    with open(f"reports/{name}_report.txt", "w") as f:
        f.write(f"Stock: {name}\n")
        f.write(f"Accuracy: {acc}%\n")
        f.write(f"F1 Weighted: {f1_weighted}\n")
        f.write(f"F1 Macro: {f1_macro}\n\n")
        f.write(report)

    # ── Save Model ───────────────────────────────
    joblib.dump(model, f"models/team1/saved/{name}_model.pkl")

    # Save feature column names for Flask app later
    import json
    json.dump(
        list(X.columns),
        open(f"models/team1/saved/{name}_features.json", "w")
    )

    print(f"  ✅ Model saved!")
    return acc, f1_weighted, f1_macro


# ── 2. RUN ALL STOCKS ────────────────────────────────────────
if __name__ == "__main__":

    stocks = ["TCS", "Infosys", "Reliance", "HDFC", "ICICI"]
    summary = []

    for name in stocks:
        acc, f1w, f1m = train_one_stock(name)
        summary.append({
            "Stock":       name,
            "Accuracy":    acc,
            "F1_Weighted": f1w,
            "F1_Macro":    f1m
        })

    # ── Print Final Summary ──────────────────────
    print(f"\n{'='*45}")
    print("  FINAL SUMMARY — ALL STOCKS")
    print(f"{'='*45}")
    df_summary = pd.DataFrame(summary)
    print(df_summary.to_string(index=False))

    # Save summary
    df_summary.to_csv("reports/model_summary.csv", index=False)
    print(f"\n✅ Summary saved to reports/model_summary.csv")
    print("\n🎉 All models trained and saved!")