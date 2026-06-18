import pandas as pd
import numpy as np
import os

# ── 1. CLEAN STOCK DATA ──────────────────────────────────────
def clean_stock(filepath, name):
    df = pd.read_csv(filepath, header=[0,1])
    
    # Flatten multi-level columns
    df.columns = ['_'.join(col).strip() if isinstance(col, tuple) 
                  else col for col in df.columns]
    df = df.iloc[1:].reset_index(drop=True)
    
    # Rename columns
    df.columns = ['date', 'close', 'high', 'low', 'open', 'volume']
    df['date']   = pd.to_datetime(df['date'], errors='coerce')
    df['close']  = pd.to_numeric(df['close'],  errors='coerce')
    df['open']   = pd.to_numeric(df['open'],   errors='coerce')
    df['high']   = pd.to_numeric(df['high'],   errors='coerce')
    df['low']    = pd.to_numeric(df['low'],    errors='coerce')
    df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
    
    df = df.dropna(subset=['date', 'close'])
    df = df.sort_values('date').reset_index(drop=True)
    df['close']  = df['close'].ffill()
    df['daily_return'] = df['close'].pct_change()
    df['stock'] = name
    
    print(f"✅ {name}: {len(df)} rows cleaned")
    return df


# ── 2. CLEAN NEWS DATA ───────────────────────────────────────
def clean_news(filepath):
    df = pd.read_csv(filepath)
    print(f"News columns: {list(df.columns)}")
    
    # Rename to standard names
    df = df.rename(columns={
        'Date':        'date',
        'Title':       'headline',
        'Description': 'description'
    })
    
    df['date']     = pd.to_datetime(df['date'], errors='coerce')
    df['headline'] = df['headline'].astype(str).str.lower().str.strip()
    df = df.dropna(subset=['date', 'headline'])
    df = df[df['headline'].str.len() > 10]
    df = df.drop_duplicates(subset=['date', 'headline'])
    df = df.sort_values('date').reset_index(drop=True)
    
    print(f"✅ News: {len(df)} rows cleaned")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    return df


# ── 3. ADD RISK LABELS ───────────────────────────────────────
def add_risk_label(df):
    df = df.copy()
    df['volatility_7d'] = df['daily_return'].rolling(window=7).std()
    
    def label(v):
        if pd.isna(v):
            return None
        elif v < 0.01:
            return 'Low'
        elif v <= 0.02:
            return 'Medium'
        else:
            return 'High'
    
    df['risk_label'] = df['volatility_7d'].apply(label)
    df = df.dropna(subset=['risk_label'])
    return df


# ── 4. MERGE STOCK + NEWS ────────────────────────────────────
def merge_stock_news(stock_df, news_df):
    # Normalize dates (remove time part)
    stock_df['date'] = pd.to_datetime(stock_df['date']).dt.normalize()
    news_df['date']  = pd.to_datetime(news_df['date']).dt.normalize()
    
    # Aggregate headlines per day
    news_daily = news_df.groupby('date')['headline'].apply(
        lambda x: ' '.join(x)
    ).reset_index()
    news_daily.columns = ['date', 'combined_headlines']
    
    merged = pd.merge(stock_df, news_daily, on='date', how='left')
    merged['combined_headlines'] = merged['combined_headlines'].fillna('no news')
    
    return merged


# ── 5. RUN EVERYTHING ────────────────────────────────────────
if __name__ == "__main__":
    
    os.makedirs("data/processed", exist_ok=True)
    
    stocks = {
        "TCS":      "data/raw/stock/TCS_stock.csv",
        "Infosys":  "data/raw/stock/Infosys_stock.csv",
        "Reliance": "data/raw/stock/Reliance_stock.csv",
        "HDFC":     "data/raw/stock/HDFC_stock.csv",
        "ICICI":    "data/raw/stock/ICICI_stock.csv"
    }
    
    # Clean news once
    news_df = clean_news("data/raw/news/IndianFinancialNews.csv")
    
    # Process each stock
    for name, path in stocks.items():
        print(f"\nProcessing {name}...")
        stock_df = clean_stock(path, name)
        stock_df = add_risk_label(stock_df)
        merged   = merge_stock_news(stock_df, news_df)
        
        # Save
        out_path = f"data/processed/{name}_processed.csv"
        merged.to_csv(out_path, index=False)
        print(f"   Saved: {out_path}")
        print(f"   Risk labels: {merged['risk_label'].value_counts().to_dict()}")
    
    print("\n🎉 All preprocessing done!")