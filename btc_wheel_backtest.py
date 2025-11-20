import yfinance as yf
import numpy as np
import pandas as pd
from scipy.stats import norm
from datetime import timedelta

# --- Helper Functions (Copied for standalone execution) ---
def fetch_btc_data(start_date="2020-01-01"):
    print(f"Fetching BTC-USD data from {start_date}...")
    btc = yf.download("BTC-USD", start=start_date, progress=False)
    if isinstance(btc.columns, pd.MultiIndex):
        btc = btc.xs('Close', axis=1, level=0)
    if 'Close' in btc.columns:
        prices = btc['Close']
    else:
        prices = btc
    return prices

def calculate_volatility(prices, window=30):
    log_returns = np.log(prices / prices.shift(1))
    rolling_std = log_returns.rolling(window=window).std()
    annualized_vol = rolling_std * np.sqrt(365)
    return annualized_vol

def black_scholes(S, K, T, r, sigma, option_type='call'):
    if T <= 0: return 0.0 # Expired
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return price

# --- Backtest Logic ---
def run_backtest():
    # 1. Data Prep
    prices = fetch_btc_data("2020-01-01")
    if prices.empty:
        print("No data.")
        return
    
    volatility = calculate_volatility(prices)
    
    # Align data
    df = pd.DataFrame({'Price': prices, 'Vol': volatility}).dropna()
    
    # 2. Initialization
    cash = 100000.0
    btc_balance = 0.0
    state = 'CASH' # 'CASH' or 'BTC'
    
    # Position tracking
    # position = {'type': 'put'/'call', 'strike': K, 'units': N, 'expiry': Date}
    position = None
    
    history = []
    
    risk_free_rate = 0.04
    
    print("Starting Backtest...")
    
    for date, row in df.iterrows():
        price = row['Price']
        vol = row['Vol']
        
        # A. Handle Expiry (if today is expiry date or later)
        # We assume expiry is at the OPEN/CLOSE of the expiry day. 
        # Let's assume we settle at the Close price of the expiry day.
        # If today is the expiry day, we settle it using today's price.
        
        if position and date >= position['expiry']:
            strike = position['strike']
            units = position['units']
            p_type = position['type']
            
            # Settlement
            if p_type == 'put':
                # Cash Secured Put
                if price < strike:
                    # Assigned: Buy BTC at Strike
                    cost = strike * units
                    cash -= cost
                    btc_balance += units
                    state = 'BTC'
                    # print(f"{date.date()} [Assigned Put] Bought {units:.4f} BTC @ {strike:.2f}. Price: {price:.2f}")
                else:
                    # Expired Worthless: Keep Premium (already in cash), State remains CASH
                    # print(f"{date.date()} [Expired Put] Price {price:.2f} >= Strike {strike:.2f}. Keep Cash.")
                    pass
                    
            elif p_type == 'call':
                # Covered Call
                if price > strike:
                    # Assigned: Sell BTC at Strike
                    revenue = strike * units
                    cash += revenue
                    btc_balance -= units
                    state = 'CASH'
                    # print(f"{date.date()} [Assigned Call] Sold {units:.4f} BTC @ {strike:.2f}. Price: {price:.2f}")
                else:
                    # Expired Worthless: Keep BTC, State remains BTC
                    # print(f"{date.date()} [Expired Call] Price {price:.2f} <= Strike {strike:.2f}. Keep BTC.")
                    pass
            
            position = None # Clear position

        # B. Open New Position (Every Monday, if no position)
        # Monday is weekday 0
        if date.weekday() == 0 and position is None:
            expiry_date = date + timedelta(days=7)
            T = 7 / 365.0
            
            if state == 'CASH':
                # Sell Put 5% OTM
                strike = price * 0.95
                # Contracts = Cash / Strike (Secure with full cash)
                units = cash / strike
                premium_per_unit = black_scholes(price, strike, T, risk_free_rate, vol, 'put')
                total_premium = premium_per_unit * units
                
                cash += total_premium # Collect premium immediately
                position = {
                    'type': 'put',
                    'strike': strike,
                    'units': units,
                    'expiry': expiry_date
                }
                # print(f"{date.date()} [Sell Put] Strike: {strike:.2f}, Units: {units:.4f}, Prem: {total_premium:.2f}")
                
            elif state == 'BTC':
                # Sell Call 10% OTM
                strike = price * 1.10
                units = btc_balance
                premium_per_unit = black_scholes(price, strike, T, risk_free_rate, vol, 'call')
                total_premium = premium_per_unit * units
                
                cash += total_premium
                position = {
                    'type': 'call',
                    'strike': strike,
                    'units': units,
                    'expiry': expiry_date
                }
                # print(f"{date.date()} [Sell Call] Strike: {strike:.2f}, Units: {units:.4f}, Prem: {total_premium:.2f}")

        # C. Mark to Market (Daily Equity)
        option_liability = 0.0
        if position:
            days_left = (position['expiry'] - date).days
            T_left = max(days_left / 365.0, 0.0001) # Avoid div by zero
            
            # Current value of the option we sold (Liability)
            # We sold it, so if we bought it back now, it would cost this much.
            # Equity = Assets - Liabilities
            opt_val = black_scholes(price, position['strike'], T_left, risk_free_rate, vol, position['type'])
            option_liability = opt_val * position['units']
            
        equity = cash + (btc_balance * price) - option_liability
        
        history.append({
            'Date': date,
            'Price': price,
            'State': state,
            'Cash': cash,
            'BTC': btc_balance,
            'Equity': equity,
            'Option_Liability': option_liability
        })

    # 3. Results
    results_df = pd.DataFrame(history).set_index('Date')
    
    print("\n--- Backtest Complete ---")
    print(results_df[['Price', 'State', 'Equity']].tail(10))
    
    final_equity = results_df['Equity'].iloc[-1]
    roi = (final_equity - 100000) / 100000 * 100
    print(f"\nFinal Equity: ${final_equity:,.2f}")
    print(f"Total Return: {roi:.2f}%")
    
    # Optional: Save to CSV
    # results_df.to_csv("wheel_strategy_results.csv")

if __name__ == "__main__":
    run_backtest()
