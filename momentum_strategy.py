import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load_prices(path="prices.csv"):
    """Load the price data we downloaded earlier."""
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    return prices

def compute_returns(prices):
    """Calculate daily returns (percent change from day to day)."""
    returns = prices.pct_change()
    return returns

def compute_momentum(prices, window=126):
    """Calculate 6-month momentum (126 trading days)."""
    momentum = prices / prices.shift(window) - 1
    return momentum

def run_momentum_strategy(prices, quantile=0.8, lookback_months=6):
    """Run the momentum strategy using integer indexing."""
    returns = compute_returns(prices)
    
    # Resample to month-end
    prices_monthly = prices.resample("ME").last()
    returns_monthly = returns.resample("ME").last()
    momentum = compute_momentum(prices)
    momentum_monthly = momentum.resample("ME").last()
    
    port_returns = []
    
    # Loop using integer positions
    for i in range(lookback_months, len(prices_monthly) - 1):
        # Get momentum at month i using integer position
        mom_today = momentum_monthly.iloc[i].dropna()
        
        if mom_today.empty:
            port_returns.append(0.0)
            continue
        
        # Find top quantile stocks
        threshold = mom_today.quantile(quantile)
        long_stocks = mom_today[mom_today >= threshold].index
        
        if len(long_stocks) == 0:
            port_returns.append(0.0)
            continue
        
        # Get returns for next month using integer position
        rets_next = returns_monthly.iloc[i + 1][long_stocks].dropna()
        
        if rets_next.empty:
            port_returns.append(0.0)
            continue
        
        port_ret = rets_next.mean()
        port_returns.append(port_ret)
    
    # Create series with correct dates
    strategy_dates = prices_monthly.index[lookback_months + 1:]
    strategy_series = pd.Series(port_returns, index=strategy_dates)
    
    return strategy_series

def evaluate_performance(strategy_series):
    """Calculate performance metrics."""
    cumulative = (1 + strategy_series).cumprod()
    
    avg_monthly_ret = strategy_series.mean()
    std_monthly_ret = strategy_series.std()
    
    annual_ret = (1 + avg_monthly_ret) ** 12 - 1
    annual_vol = std_monthly_ret * np.sqrt(12)
    sharpe = annual_ret / annual_vol if annual_vol != 0 else 0
    
    return cumulative, annual_ret, annual_vol, sharpe

# ===== MAIN CODE =====
print("Starting momentum strategy backtest...")
print("=" * 60)

# Step 1: Load data
print("\n📂 Loading price data from prices.csv...")
prices = load_prices("prices.csv")
print(f"✅ Loaded {prices.shape[0]} days of data for {prices.shape[1]} stocks")
print(f"   Date range: {prices.index[0].date()} to {prices.index[-1].date()}")

# Step 2: Run strategy
print("\n📊 Running momentum strategy (this may take a moment)...")
strategy = run_momentum_strategy(prices, quantile=0.8, lookback_months=6)
print(f"✅ Strategy calculated for {len(strategy)} months")

# Step 3: Evaluate performance
print("\n📈 Evaluating performance...")
cumulative, annual_ret, annual_vol, sharpe = evaluate_performance(strategy)

# Step 4: Print results
print("\n" + "=" * 60)
print("         MOMENTUM STRATEGY BACKTEST RESULTS")
print("=" * 60)
print(f"Annual Return:        {annual_ret:>10.2%}")
print(f"Annual Volatility:    {annual_vol:>10.2%}")
print(f"Sharpe Ratio:         {sharpe:>10.2f}")
print(f"Total Return:         {(cumulative.iloc[-1] - 1):>10.2%}")
print(f"Final Portfolio Value: ${cumulative.iloc[-1]:>9.2f} (from $1.00)")
print("=" * 60)

# Step 5: Create and save chart
print("\n📊 Creating equity curve chart...")
plt.figure(figsize=(12, 6))
cumulative.plot(linewidth=2, color='darkblue')
plt.title("Momentum Strategy: Equity Curve", fontsize=14, fontweight='bold')
plt.xlabel("Date", fontsize=12)
plt.ylabel("Portfolio Value ($1 initial investment)", fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("equity_curve.png", dpi=300)
print("✅ Chart saved as 'equity_curve.png'")

print("\n📊 Opening chart window (close it to finish)...")
plt.show()

print("\n✅ All done! Check 'equity_curve.png' for the results.")