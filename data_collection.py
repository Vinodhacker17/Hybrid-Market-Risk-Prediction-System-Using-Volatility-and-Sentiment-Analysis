import yfinance as yf
import os

os.makedirs("data/raw/stock", exist_ok=True)

stocks = {
    "TCS": "TCS.NS",
    "Infosys": "INFY.NS",
    "Reliance": "RELIANCE.NS",
    "HDFC": "HDFCBANK.NS",
    "ICICI": "ICICIBANK.NS"
}

for name, ticker in stocks.items():
    print(f"Downloading {name}...")
    df = yf.download(ticker, start="2015-01-01", end="2024-12-31")
    df.to_csv(f"data/raw/stock/{name}_stock.csv")
    print(f"Saved {name}: {len(df)} rows")

print("All stock data downloaded!")