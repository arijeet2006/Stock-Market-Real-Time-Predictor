import streamlit as st
import yfinance as yf
import pandas as pd
import joblib

# --- 1. Page Configuration ---
st.set_page_config(page_title="AI Stock Predictor", layout="wide")
st.title("📈 Indian Markets: ML Buy/Sell Signals")

# --- 2. Load the ML Pipeline ---
# Use @st.cache_resource so the models are only loaded once, not on every click
@st.cache_resource
def load_models():
    try:
        model = joblib.load('reliance_rf_model.pkl')
        pca = joblib.load('reliance_pca.pkl')
        scaler = joblib.load('reliance_scaler.pkl')
        return model, pca, scaler
    except FileNotFoundError:
        st.error("Model files not found! Please ensure your .pkl files are in the same folder.")
        st.stop()

rf_model, pca, scaler = load_models()

# --- 3. Data Processing Functions ---
def add_technical_indicators(df):
    df = df.copy()
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema_12 - ema_26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
    rs = avg_gain / avg_loss
    df['RSI_14'] = 100 - (100 / (1 + rs))
    
    df.dropna(inplace=True)
    return df

def get_prediction(ticker):
    # Use yf.Ticker().history() to prevent MultiIndex column errors
    stock = yf.Ticker(ticker)
    df = stock.history(period="6mo")
    
    if df.empty:
        return None, None, None
        
    df = add_technical_indicators(df)
    
    # Get the very last row (today's data) to make the prediction
    latest_data = df.iloc[-1:]
    feature_cols = ['Volume', 'SMA_10', 'SMA_50', 'MACD', 'MACD_Signal', 'RSI_14']
    
    # Add .values to strip column names and prevent the StandardScaler warning
    X_raw = latest_data[feature_cols]
    X_scaled = scaler.transform(X_raw.values)
    X_pca = pca.transform(X_scaled)
    
    # Predict (-1, 0, or 1)
    prediction = rf_model.predict(X_pca)[0]
    return df, latest_data, prediction

# --- 4. Dashboard UI ---
# Sidebar for inputs
st.sidebar.header("Select Stocks to Compare")
stock_1 = st.sidebar.text_input("Stock 1 Ticker", value="RELIANCE.NS").upper()
stock_2 = st.sidebar.text_input("Stock 2 Ticker", value="TCS.NS").upper()

# Create two columns for the side-by-side view
col1, col2 = st.columns(2)

def render_stock_column(col, ticker):
    with col:
        st.subheader(ticker)
        with st.spinner(f"Fetching data for {ticker}..."):
            df, latest_data, signal = get_prediction(ticker)
            
            if df is None:
                st.error("Invalid Ticker or No Data")
                return

            # Display the Signal visually
            if signal == 1:
                st.success("🟢 AI Signal: **BUY**")
            elif signal == -1:
                st.error("🔴 AI Signal: **SELL**")
            else:
                st.info("⚪ AI Signal: **HOLD**")
                
            # Force the price to be a standard float to prevent formatting errors
            current_price = float(latest_data['Close'].iloc[0])
            st.metric(label="Latest Close", value=f"₹{current_price:.2f}")
            
            # Interactive Chart
            # 1. Strip the timezone from the dates so Streamlit can read them
            df.index = pd.to_datetime(df.index).tz_localize(None)
            # 2. Draw the chart using double brackets for a clean table structure
            st.line_chart(df[['Close']])

# Render both columns
render_stock_column(col1, stock_1)
render_stock_column(col2, stock_2)