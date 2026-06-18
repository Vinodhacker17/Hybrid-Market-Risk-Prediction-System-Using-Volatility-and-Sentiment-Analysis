import pandas as pd
import numpy as np
import shap
import joblib
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.makedirs("reports/shap", exist_ok=True)

def run_shap(name):
    print(f"\n{'='*45}")
    print(f"  SHAP Analysis for {name}")
    print(f"{'='*45}")

    model = joblib.load(f"models/team1/saved/{name}_model.pkl")
    df    = pd.read_csv(f"features/final/{name}_features.csv")
    df    = df.sort_values('date').reset_index(drop=True)
    X     = df.drop(columns=['date', 'risk_label'])
    y     = df['risk_label']

    split_idx = int(len(df) * 0.8)
    X_test    = X.iloc[split_idx:].reset_index(drop=True)
    y_test    = y.iloc[split_idx:].reset_index(drop=True)

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    classes   = list(model.classes_)
    n_shap    = len(shap_values[0])

    print(f"  Classes     : {classes}")
    print(f"  SHAP rows   : {n_shap}")

    # Only pick index within shap bounds
    high_idx = [i for i, l in enumerate(y_test)
                if l == 'High' and i < n_shap]
    idx = high_idx[0] if high_idx else 0
    idx = min(idx, n_shap - 1)

    prediction = model.predict(X_test.iloc[[idx]])[0]
    actual     = y_test.iloc[idx]
    class_idx  = classes.index(prediction)

    print(f"  Sample      : {idx}")
    print(f"  Actual      : {actual}")
    print(f"  Predicted   : {prediction}")

    sv         = np.array(shap_values[class_idx][idx]).flatten()
    feat_names = list(X_test.columns)
    min_len    = min(len(sv), len(feat_names))
    sv         = sv[:min_len]
    feat_names = feat_names[:min_len]

    sorted_idx   = np.argsort(np.abs(sv))[::-1][:5]
    top_features = [(feat_names[i], round(float(sv[i]), 4))
                    for i in sorted_idx]

    print(f"\n  Top 5 Features:")
    for feat, val in top_features:
        arrow = "↑" if val > 0 else "↓"
        print(f"    {feat:25s} SHAP: {val:+.4f} {arrow}")

    parts = []
    for feat, val in top_features[:3]:
        readable  = feat.replace('_', ' ')
        direction = "increased" if val > 0 else "decreased"
        parts.append(f"{readable} {direction}")
    print(f"\n  📝 {prediction} Risk: {', '.join(parts)}.")

    sv_all    = np.array(shap_values[class_idx])
    mean_shap = np.abs(sv_all).mean(axis=0).flatten()[:min_len]

    top10_idx  = np.argsort(mean_shap)[::-1][:10]
    top10_feat = [feat_names[i] for i in top10_idx]
    top10_vals = [float(mean_shap[i]) for i in top10_idx]

    plt.figure(figsize=(10, 6))
    plt.barh(top10_feat[::-1], top10_vals[::-1], color='steelblue')
    plt.xlabel('Mean |SHAP Value|')
    plt.title(f'Top 10 Features — {name} ({prediction} Risk)')
    plt.tight_layout()
    plt.savefig(f"reports/shap/{name}_shap.png", dpi=100)
    plt.close()
    print(f"  ✅ Chart saved: reports/shap/{name}_shap.png")

if __name__ == "__main__":
    for name in ["TCS", "Infosys", "Reliance", "HDFC", "ICICI"]:
        run_shap(name)
    print("\n🎉 SHAP analysis done!")
