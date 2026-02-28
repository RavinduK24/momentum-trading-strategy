import yfinance as yf
import pandas as pd

def download_prices(tickers, start, end):
    """
    Downloads historical stock prices from Yahoo Finance.
    
    tickers: list of stock symbols (e.g., ["AAPL", "MSFT"])
    start: start date (e.g., "2015-01-01")
    end: end date (e.g., "2024-01-01")
    """
    data = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True  # Adjusts for stock splits and dividends
    )
    prices = data["Close"]  # We only need closing prices
    return prices

if __name__ == "__main__":
    # These are 5 big tech stocks
    tickers = ["AAPL", "MSFT", "AMZN", "GOOGL", "META"]
    
    # Download 9 years of data
    prices = download_prices(tickers, "2015-01-01", "2024-01-01")
    
    # Save to a CSV file
    prices.to_csv("prices.csv")
    
    print("✅ Downloaded data successfully!")
    print(f"Shape: {prices.shape}")  # Shows rows x columns
    print(f"\nFirst few rows:\n{prices.head()}")