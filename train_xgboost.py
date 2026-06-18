import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, f1_score
import joblib
import json
import os

os.makedirs("models/team2/saved", exist_ok=True)
os.makedirs("reports", exist_ok=True)


def train_one_stock(name):
    print(f"\n{'='*45}")
    print(f"  XGBoost Training for {name}")
    print(f"{'='*45}")

    # Load features
    df = pd.read_csv(f"features/final/{name}_features.csv")
    df = df.sort_values('date').reset_index(drop=True)

    X = df.drop(columns=['date', 'risk_label'])
    y = df['risk_label']

    # Label encoding for XGBoost
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # 80/20 time split
    split_idx = int(len(df) * 0.8)
    X_train = X.iloc[:split_idx]
    X_test  = X.iloc[split_idx:]
    y_train = y_encoded[:split_idx]
    y_test  = y_encoded[split_idx:]

    print(f"  Train size : {len(X_train)} rows")
    print(f"  Test size  : {len(X_test)} rows")
    print(f"  Classes    : {list(le.classes_)}")

    # Train XGBoost
    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    print(f"  ✅ Model trained!")

    # Evaluate
    preds = model.predict(X_test)
    preds_labels = le.inverse_transform(preds)
    y_test_labels = le.inverse_transform(y_test)

    acc = round((preds == y_test).mean() * 100, 2)
    f1w = round(f1_score(y_test, preds, average='weighted'), 3)
    f1m = round(f1_score(y_test, preds, average='macro'), 3)

    print(f"\n  📊 RESULTS FOR {name}:")
    print(f"  Accuracy      : {acc}%")
    print(f"  F1 Weighted   : {f1w}")
    print(f"  F1 Macro      : {f1m}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test_labels, preds_labels))

    # Save report
    report = classification_report(y_test_labels, preds_labels)
    with open(f"reports/{name}_xgb_report.txt", "w") as f:
        f.write(f"Stock: {name}\n")
        f.write(f"Model: XGBoost\n")
        f.write(f"Accuracy: {acc}%\n")
        f.write(f"F1 Weighted: {f1w}\n")
        f.write(f"F1 Macro: {f1m}\n\n")
        f.write(report)

    # Save model and encoder
    joblib.dump(model, f"models/team2/saved/{name}_xgb_model.pkl")
    joblib.dump(le, f"models/team2/saved/{name}_label_encoder.pkl")
    json.dump(list(X.columns),
              open(f"models/team2/saved/{name}_features.json", "w"))

    print(f"  ✅ Model saved!")
    return acc, f1w, f1m


if __name__ == "__main__":
    stocks = ["TCS", "Infosys", "Reliance", "HDFC", "ICICI"]
    summary = []

    for name in stocks:
        acc, f1w, f1m = train_one_stock(name)
        summary.append({
            "Stock": name,
            "Accuracy": acc,
            "F1_Weighted": f1w,
            "F1_Macro": f1m
        })

    print(f"\n{'='*45}")
    print("  FINAL SUMMARY — XGBoost ALL STOCKS")
    print(f"{'='*45}")
    df_summary = pd.DataFrame(summary)
    print(df_summary.to_string(index=False))

    df_summary.to_csv("reports/xgb_summary.csv", index=False)
    print(f"\n✅ Summary saved!")
    print("\n🎉 XGBoost training done!")