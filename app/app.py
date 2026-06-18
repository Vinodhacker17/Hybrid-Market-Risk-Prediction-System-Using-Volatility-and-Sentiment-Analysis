from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib
import shap
import os

app = Flask(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

STOCKS = ["TCS", "Infosys", "Reliance", "HDFC", "ICICI"]


def load_features(name):
    path = os.path.join(PARENT_DIR, f"features/final/{name}_features.csv")
    df   = pd.read_csv(path)
    df['date'] = pd.to_datetime(df['date'])
    df   = df.sort_values('date').reset_index(drop=True)
    return df


def fetch_historical_news(stock_name, selected_date):
    """
    Fetch news from our Kaggle dataset
    for the selected date (±3 days window)
    """
    try:
        news_path = os.path.join(PARENT_DIR, "data/raw/news/IndianFinancialNews.csv")
        news_df   = pd.read_csv(news_path)
        news_df['date'] = pd.to_datetime(news_df['Date'], errors='coerce')
        news_df = news_df.dropna(subset=['date'])

        target_date = pd.to_datetime(selected_date)

        # Get news within ±3 days of selected date
        start = target_date - pd.Timedelta(days=3)
        end   = target_date + pd.Timedelta(days=1)

        mask     = (news_df['date'] >= start) & (news_df['date'] <= end)
        filtered = news_df[mask].copy()
        filtered = filtered.sort_values('date', ascending=False)

        news_list = []
        for _, row in filtered.head(5).iterrows():
            title = str(row.get('Title', '')).strip()
            desc  = str(row.get('Description', '')).strip()

            if title and title != 'nan':
                news_list.append({
                    'title':   title,
                    'summary': desc[:150] + '...' if len(desc) > 150 else desc,
                    'date':    row['date'].strftime('%d %b %Y'),
                    'source':  'Indian Financial News',
                    'url':     '#'
                })

        return news_list

    except Exception as e:
        print(f"News fetch error: {e}")
        return []


def get_prediction(name, model_type, selected_date):

    df = load_features(name)
    X  = df.drop(columns=['date', 'risk_label'])
    y  = df['risk_label']

    # Find closest date
    target_date  = pd.to_datetime(selected_date)
    date_diffs   = abs(df['date'] - target_date)
    closest_idx  = date_diffs.idxmin()
    actual_date  = df['date'].iloc[closest_idx].strftime('%d %b %Y')
    actual_label = y.iloc[closest_idx]

    X_row = X.iloc[[closest_idx]]

    # ── GET BOTH MODELS' PREDICTIONS ──────────────
    
    # Model 1 - RandomForest
    model1_path = os.path.join(PARENT_DIR, f"models/team1/saved/{name}_model.pkl")
    model1 = joblib.load(model1_path)
    pred1 = model1.predict(X_row)[0]
    proba1 = model1.predict_proba(X_row)[0]
    classes1 = list(model1.classes_)
    conf1 = round(max(proba1) * 100, 1)

    # Model 2 - XGBoost
    model2_path = os.path.join(PARENT_DIR, f"models/team2/saved/{name}_xgb_model.pkl")
    le_path = os.path.join(PARENT_DIR, f"models/team2/saved/{name}_label_encoder.pkl")
    model2 = joblib.load(model2_path)
    le = joblib.load(le_path)
    pred2_encoded = model2.predict(X_row)[0]
    pred2 = le.inverse_transform([pred2_encoded])[0]
    proba2 = model2.predict_proba(X_row)[0]
    classes2 = list(le.classes_)
    conf2 = round(max(proba2) * 100, 1)

    # Use selected model for main display
    if model_type == "team1":
        model = model1
        prediction = pred1
        proba = proba1
        classes = classes1
        confidence = conf1
    else:
        model = model2
        prediction = pred2
        proba = proba2
        classes = classes2
        confidence = conf2

    # ── SHAP for selected model ──────────────
    X_sample = X.iloc[max(0, closest_idx-50):closest_idx+1]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    class_idx = classes.index(prediction)

    if isinstance(shap_values, list):
        sv_all = np.array(shap_values[class_idx])
    else:
        sv_all = np.array(shap_values)

    sv = sv_all[-1].flatten()
    feat_names = list(X.columns)
    min_len = min(len(sv), len(feat_names))
    sv = sv[:min_len]
    feat_names = feat_names[:min_len]

    sorted_idx = np.argsort(np.abs(sv))[::-1][:3]
    top_features = [(feat_names[i], round(float(sv[i]), 4)) for i in sorted_idx]

    parts = []
    for feat, val in top_features:
        readable = feat.replace('_', ' ')
        direction = "increased" if val > 0 else "decreased"
        parts.append(f"{readable} {direction}")
    explanation = f"{prediction} Risk on {actual_date} because: {', '.join(parts)}."

    # History
    start_idx = max(0, closest_idx - 30)
    history = df[['date', 'risk_label']].iloc[start_idx:closest_idx+1].copy()
    history['date'] = history['date'].dt.strftime('%Y-%m-%d')
    history = history.to_dict('records')

    return {
        "stock": name,
        "model_type": "RandomForest" if model_type == "team1" else "XGBoost",
        "prediction": prediction,
        "actual_label": actual_label,
        "actual_date": actual_date,
        "confidence": confidence,
        "explanation": explanation,
        "top_features": top_features,
        "classes": classes,
        "proba": [round(p * 100, 1) for p in proba],
        "history": history,
        # Both models comparison
        "model1_prediction": pred1,
        "model1_confidence": conf1,
        "model2_prediction": pred2,
        "model2_confidence": conf2
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", stocks=STOCKS)


@app.route("/predict", methods=["POST"])
def predict():
    name          = request.form.get("stock", "TCS")
    model_type    = request.form.get("model_type", "team1")
    selected_date = request.form.get("selected_date", "2019-01-15")

    result = get_prediction(name, model_type, selected_date)
    news   = fetch_historical_news(name, selected_date)

    return render_template("result.html",
                          result=result,
                          news=news,
                          selected_date=selected_date)


if __name__ == "__main__":
    app.run(debug=True, port=8080, host='0.0.0.0')