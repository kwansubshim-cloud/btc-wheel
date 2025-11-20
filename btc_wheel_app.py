import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
from scipy.stats import norm
from datetime import datetime, timedelta
import plotly.graph_objects as go

# --- Helper Functions ---
@st.cache_data
def fetch_btc_data(start_date="2020-01-01"):
    btc = yf.download("BTC-USD", start=start_date, progress=False)
    
    # Handle MultiIndex columns (yfinance v0.2+)
    if isinstance(btc.columns, pd.MultiIndex):
        # If columns are (Price, Ticker), get 'Close'
        try:
            prices = btc.xs('Close', axis=1, level=0, drop_level=True)
        except KeyError:
            # Fallback or if structure is different
            if 'Close' in btc.columns:
                prices = btc['Close']
            else:
                prices = btc.iloc[:, 0] # Last resort
    elif 'Close' in btc.columns:
        prices = btc['Close']
    else:
        prices = btc

    # Ensure it's a Series (1D) not a DataFrame (2D)
    if isinstance(prices, pd.DataFrame):
        prices = prices.squeeze()
        
    return prices

def calculate_volatility(prices, window=30):
    log_returns = np.log(prices / prices.shift(1))
    rolling_std = log_returns.rolling(window=window).std()
    annualized_vol = rolling_std * np.sqrt(365)
    return annualized_vol

def black_scholes(S, K, T, r, sigma, option_type='call'):
    if T <= 0: return 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return price

# --- Backtest Logic (Refactored) ---
def run_backtest(prices, volatility, initial_capital, put_otm_pct, call_otm_pct, expiry_days):
    # Filter data is handled outside or we assume prices is already filtered
    df = pd.DataFrame({'Price': prices, 'Vol': volatility}).dropna()
    
    cash = initial_capital
    btc_balance = 0.0
    state = 'CASH'
    position = None
    history = []
    transactions = []
    risk_free_rate = 0.04
    
    # Buy & Hold Benchmark: Buy BTC at the very first available price
    initial_price = df['Price'].iloc[0]
    initial_btc_hold = initial_capital / initial_price
    
    for date, row in df.iterrows():
        price = row['Price']
        vol = row['Vol']
        
        # A. Expiry
        if position and date >= position['expiry']:
            strike = position['strike']
            units = position['units']
            p_type = position['type']
            
            if p_type == 'put':
                if price < strike: # Assigned
                    cost = strike * units
                    cash -= cost
                    btc_balance += units
                    state = 'BTC'
                    transactions.append({
                        'Date': date, 'Type': 'Assignment (Put)', 
                        'Price': price, 'Strike': strike, 'Amount': units, 'State': 'BTC',
                        'Value': cost
                    })
                else: # Expired
                    pass
                    
            elif p_type == 'call':
                if price > strike: # Assigned
                    revenue = strike * units
                    cash += revenue
                    btc_balance -= units
                    state = 'CASH'
                    transactions.append({
                        'Date': date, 'Type': 'Assignment (Call)', 
                        'Price': price, 'Strike': strike, 'Amount': units, 'State': 'CASH',
                        'Value': revenue
                    })
                else: # Expired
                    pass
            
            position = None

        # B. New Position (Monday)
        if date.weekday() == 0 and position is None:
            expiry_date = date + timedelta(days=expiry_days)
            T = expiry_days / 365.0
            
            if state == 'CASH':
                strike = price * (1 - put_otm_pct)
                # Ensure we don't sell more puts than we have cash for
                units = cash / strike
                premium = black_scholes(price, strike, T, risk_free_rate, vol, 'put') * units
                cash += premium
                position = {'type': 'put', 'strike': strike, 'units': units, 'expiry': expiry_date}
                
            elif state == 'BTC':
                strike = price * (1 + call_otm_pct)
                units = btc_balance
                premium = black_scholes(price, strike, T, risk_free_rate, vol, 'call') * units
                cash += premium
                position = {'type': 'call', 'strike': strike, 'units': units, 'expiry': expiry_date}

        # C. Mark to Market
        option_liability = 0.0
        if position:
            days_left = (position['expiry'] - date).days
            T_left = max(days_left / 365.0, 0.0001)
            opt_val = black_scholes(price, position['strike'], T_left, risk_free_rate, vol, position['type'])
            option_liability = opt_val * position['units']
            
        equity_usd = cash + (btc_balance * price) - option_liability
        equity_btc = equity_usd / price
        
        bnh_equity_usd = initial_btc_hold * price
        bnh_equity_btc = initial_btc_hold # Constant BTC amount
        
        history.append({
            'Date': date,
            'Price': price,
            'Wheel Equity (USD)': equity_usd,
            'Wheel Equity (BTC)': equity_btc,
            'Buy & Hold (USD)': bnh_equity_usd,
            'Buy & Hold (BTC)': bnh_equity_btc,
            'State': state,
            'Cash': cash,
            'BTC Balance': btc_balance
        })

    return pd.DataFrame(history).set_index('Date'), pd.DataFrame(transactions)

# --- Streamlit App ---
st.set_page_config(page_title="Bitcoin Wheel Strategy Simulator", layout="wide")
st.title("Bitcoin Wheel Strategy Simulator 🎡")

# Sidebar
st.sidebar.header("Strategy Parameters")

# Date Range
min_date = datetime(2020, 1, 1)
max_date = datetime.now()
start_date = st.sidebar.date_input("Start Date", min_date, min_value=min_date, max_value=max_date)
end_date = st.sidebar.date_input("End Date", max_date, min_value=min_date, max_value=max_date)

initial_capital = st.sidebar.number_input("Initial Capital ($)", value=100000, step=10000)
put_otm = st.sidebar.slider("Put Option OTM % (Strike Distance)", 0.01, 0.20, 0.05, 0.01)
call_otm = st.sidebar.slider("Call Option OTM % (Strike Distance)", 0.01, 0.20, 0.10, 0.01)
expiry_choice = st.sidebar.selectbox("Option Expiry", ["Weekly (7 Days)", "Monthly (30 Days)"])
expiry_days = 7 if "Weekly" in expiry_choice else 30

# View Toggle
view_currency = st.sidebar.radio("View Equity In:", ["USD ($)", "BTC (₿)"])

# Run Simulation
with st.spinner("Fetching Data & Running Simulation..."):
    # Fetch all data first
    full_prices = fetch_btc_data()
    
    if full_prices.empty:
        st.error("Failed to fetch data.")
    else:
        # Filter by Date Range
        mask = (full_prices.index >= pd.to_datetime(start_date)) & (full_prices.index <= pd.to_datetime(end_date))
        prices = full_prices.loc[mask]
        
        if prices.empty:
            st.error("No data found for the selected date range.")
        else:
            volatility = calculate_volatility(full_prices).loc[mask] # Calc vol on full data then slice to avoid warmup issues
            
            results, transactions = run_backtest(prices, volatility, initial_capital, put_otm, call_otm, expiry_days)

            # Metrics
            if view_currency == "USD ($)":
                col_wheel = 'Wheel Equity (USD)'
                col_bnh = 'Buy & Hold (USD)'
                fmt = "${:,.0f}"
                initial_val = initial_capital
            else:
                col_wheel = 'Wheel Equity (BTC)'
                col_bnh = 'Buy & Hold (BTC)'
                fmt = "{:,.4f} BTC"
                initial_val = initial_capital / prices.iloc[0]

            final_wheel = results[col_wheel].iloc[-1]
            final_bnh = results[col_bnh].iloc[-1]
            wheel_ret = (final_wheel - initial_val) / initial_val
            bnh_ret = (final_bnh - initial_val) / initial_val
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Final Wheel Equity", fmt.format(final_wheel), f"{wheel_ret:.1%}")
            col2.metric("Final Buy & Hold Equity", fmt.format(final_bnh), f"{bnh_ret:.1%}")
            col3.metric("Outperformance", fmt.format(final_wheel - final_bnh), f"{(wheel_ret - bnh_ret):.1%}")

            # Chart
            st.subheader(f"Equity Curve ({view_currency})")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=results.index, y=results[col_wheel], name='Wheel Strategy', line=dict(color='green')))
            fig.add_trace(go.Scatter(x=results.index, y=results[col_bnh], name='Buy & Hold', line=dict(color='gray', dash='dot')))
            
            # Add Price on secondary axis for context
            fig.add_trace(go.Scatter(x=results.index, y=results['Price'], name='BTC Price', line=dict(color='orange', width=1), yaxis='y2', opacity=0.3))
            
            fig.update_layout(
                title="Portfolio Value Over Time",
                xaxis_title="Date",
                yaxis_title=f"Value ({view_currency})",
                yaxis2=dict(title="BTC Price ($)", overlaying='y', side='right', showgrid=False),
                hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True)

            # Transaction Log
            st.subheader("Assignment Log (State Changes)")
            if not transactions.empty:
                transactions['Date'] = transactions['Date'].dt.date
                st.dataframe(transactions)
            else:
                st.info("No assignments occurred (Strategy remained in initial state).")
