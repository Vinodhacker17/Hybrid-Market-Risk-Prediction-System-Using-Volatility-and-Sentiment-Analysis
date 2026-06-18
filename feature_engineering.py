import pandas as pd
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

# Initialize VADER sentiment analyzer
sid = SentimentIntensityAnalyzer()

os.makedirs("features/final", exist_ok=True)
os.makedirs("models/team1/saved", exist_ok=True)


# ── 1. VOLATILITY FEATURES ───────────────────────────────────
def add_volatility_features(df):
    df = df.copy()
    
    df['vol_7d']          = df['daily_return'].rolling(7).std()
    df['vol_14d']         = df['daily_return'].rolling(14).std()
    df['vol_21d']         = df['daily_return'].rolling(21).std()
    
    df['return_lag1']     = df['daily_return'].shift(1)
    df['return_lag3']     = df['daily_return'].shift(3)
    df['return_lag7']     = df['daily_return'].shift(7)
    
    df['volume_change']   = df['volume'].pct_change()
    df['ma_7d']           = df['close'].rolling(7).mean()
    df['ma_14d']          = df['close'].rolling(14).mean()
    df['price_momentum']  = df['close'] - df['close'].shift(7)
    
    print(f"   ✅ Volatility features added")
    return df


# ── 2. SENTIMENT FEATURES ────────────────────────────────────
def add_sentiment_features(df):
    df = df.copy()
    
    def get_sentiment(text):
        if pd.isna(text) or text == 'no news':
            return 0.0, 0.0
        scores = sid.polarity_scores(str(text))
        compound    = scores['compound']
        neg_ratio   = scores['neg']
        return compound, neg_ratio
    
    results = df['combined_headlines'].apply(
        lambda x: pd.Series(get_sentiment(x))
    )
    df['sentiment_score']    = results[0]
    df['neg_sentiment_ratio'] = results[1]
    
    print(f"   ✅ Sentiment features added")
    return df


# ── 3. TFIDF FEATURES ────────────────────────────────────────
def add_tfidf_features(df, name, max_features=30):
    df = df.copy()
    
    texts = df['combined_headlines'].fillna('no news')
    
    tfidf = TfidfVectorizer(
        max_features=max_features,
        stop_words='english'
    )
    tfidf_matrix = tfidf.fit_transform(texts)
    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=[f"tfidf_{i}" for i in range(max_features)],
        index=df.index
    )
    
    # Save the vectorizer for later use in Flask app
    joblib.dump(tfidf, f"models/team1/saved/{name}_tfidf.pkl")
    
    df = pd.concat([df, tfidf_df], axis=1)
    print(f"   ✅ TF-IDF features added ({max_features} features)")
    return df


# ── 4. FINAL CLEANUP ─────────────────────────────────────────
def final_cleanup(df):
    # Drop columns not needed for training
    drop_cols = [
        'open', 'high', 'low', 'volume',
        'combined_headlines', 'description',
        'stock', 'close'
    ]
    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=drop_cols)
    
    # ── KEY FIX: shift features by 1 day ──
    # We predict TOMORROW's risk using TODAY's features
    feature_cols = [c for c in df.columns 
                   if c not in ['date', 'risk_label', 'daily_return']]
    df[feature_cols] = df[feature_cols].shift(1)
    
    df = df.dropna()
    df = df.reset_index(drop=True)
    return df

# ── 5. RUN EVERYTHING ────────────────────────────────────────
if __name__ == "__main__":
    
    stocks = ["TCS", "Infosys", "Reliance", "HDFC", "ICICI"]
    
    for name in stocks:
        print(f"\nProcessing features for {name}...")
        
        # Load processed data
        df = pd.read_csv(f"data/processed/{name}_processed.csv")
        df['date'] = pd.to_datetime(df['date'])
        
        # Add all features
        df = add_volatility_features(df)
        df = add_sentiment_features(df)
        df = add_tfidf_features(df, name)
        df = final_cleanup(df)
        
        # Save final features
        out_path = f"features/final/{name}_features.csv"
        df.to_csv(out_path, index=False)
        
        print(f"   ✅ Saved: {out_path}")
        print(f"   Shape: {df.shape}")
        print(f"   Risk labels: {df['risk_label'].value_counts().to_dict()}")
    
    print("\n🎉 Feature engineering done!")