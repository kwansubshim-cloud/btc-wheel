import yfinance as yf
import numpy as np
import pandas as pd
from scipy.stats import norm
from datetime import datetime, timedelta

def fetch_btc_data(start_date="2020-01-01"):
    """
    Fetches BTC-USD daily data from yfinance.
    """
    print(f"Fetching BTC-USD data from {start_date}...")
    btc = yf.download("BTC-USD", start=start_date, progress=False)
    # yfinance might return MultiIndex columns if multiple tickers, but for one it's usually fine.
    # Ensure we access 'Close' properly.
    if isinstance(btc.columns, pd.MultiIndex):
        btc = btc.xs('Close', axis=1, level=0) # Or just handle the structure
    
    # If it's a simple dataframe with 'Close' column or just the series
    if 'Close' in btc.columns:
        prices = btc['Close']
    else:
        prices = btc # Assuming it returned a Series or single-column DF if structure varies
        
    return prices

def calculate_volatility(prices, window=30):
    """
    Calculates annualized historical volatility based on log returns.
    """
    log_returns = np.log(prices / prices.shift(1))
    # Rolling standard deviation of log returns
    rolling_std = log_returns.rolling(window=window).std()
    # Annualize: * sqrt(365) for crypto (trading 365 days)
    annualized_vol = rolling_std * np.sqrt(365)
    return annualized_vol

def black_scholes(S, K, T, r, sigma, option_type='call'):
    """
    Black-Scholes pricing model.
    
    S: Current asset price
    K: Strike price
    T: Time to maturity (in years)
    r: Risk-free interest rate (decimal)
    sigma: Volatility (decimal)
    option_type: 'call' or 'put'
    """
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("Option type must be 'call' or 'put'")
        
    return price

def main():
    # 1. Fetch Data
    try:
        prices = fetch_btc_data()
    except Exception as e:
        print(f"Error fetching data: {e}")
        return

    if prices.empty:
        print("No data fetched.")
        return

    # 2. Calculate Volatility
    volatility_series = calculate_volatility(prices)
    
    # Get latest available data
    current_price = float(prices.iloc[-1])
    current_vol = float(volatility_series.iloc[-1])
    
    print(f"\n--- Bitcoin Market Data ---")
    print(f"Current Price (BTC): ${current_price:,.2f}")
    print(f"30-Day Historical Volatility: {current_vol:.2%}")
    
    # 3. Option Pricing Example
    # Scenario: Selling a Put option (Wheel Strategy Step 1)
    # Strike: 5% below current price
    # Maturity: 30 days
    
    strike_price = current_price * 0.95
    days_to_maturity = 30
    T = days_to_maturity / 365.0
    risk_free_rate = 0.04 # Assumption: 4% risk-free rate
    
    put_premium = black_scholes(current_price, strike_price, T, risk_free_rate, current_vol, option_type='put')
    call_premium = black_scholes(current_price, current_price * 1.05, T, risk_free_rate, current_vol, option_type='call')

    print(f"\n--- Option Pricing (Black-Scholes) ---")
    print(f"Assumptions:")
    print(f"  Risk-free Rate: {risk_free_rate:.1%}")
    print(f"  Time to Maturity: {days_to_maturity} days")
    print(f"\n1. PUT Option (Strike: ${strike_price:,.2f} - 5% OTM)")
    print(f"  Theoretical Premium: ${put_premium:,.2f}")
    
    print(f"\n2. CALL Option (Strike: ${current_price * 1.05:,.2f} - 5% OTM)")
    print(f"  Theoretical Premium: ${call_premium:,.2f}")

if __name__ == "__main__":
    main()
