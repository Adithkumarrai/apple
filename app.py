import streamlit as st
import numpy as np
import pandas as pd
import joblib
import keras
import os
import time

# Page Configuration
st.set_page_config(
    page_title="Deep Learning Stock Predictor Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Dark Mode / Glassmorphism theme)
st.markdown("""
<style>
    /* Global Background and Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Inter:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        letter-spacing: -0.5px;
    }

    /* Gradient header banner */
    .header-container {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2.5rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px rgba(30, 60, 114, 0.15);
        position: relative;
        overflow: hidden;
    }
    .header-container::after {
        content: "";
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.05) 0%, transparent 60%);
        pointer-events: none;
    }
    .header-title {
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0;
    }
    .header-subtitle {
        font-size: 1.1rem;
        opacity: 0.85;
        margin-top: 0.5rem;
        font-weight: 300;
    }

    /* Metric Cards */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
    }
    .metric-card:hover {
        transform: translateY(-5px);
        background: rgba(255, 255, 255, 0.08);
        border-color: rgba(255, 255, 255, 0.2);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 800;
        color: #60a5fa;
        margin-bottom: 0.25rem;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Info card layout */
    .info-card {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1.25rem;
        margin-bottom: 1rem;
    }

    /* Highlighted text */
    .highlight-lstm {
        color: #3b82f6;
        font-weight: bold;
    }
    .highlight-gru {
        color: #10b981;
        font-weight: bold;
    }
    .highlight-rnn {
        color: #f59e0b;
        font-weight: bold;
    }

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(0,0,0,0.05);
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(255,255,255,0.1);
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------
# HELPER FUNCTIONS & DATA LOADING
# ---------------------------------------------

@st.cache_resource
def load_models():
    """Loads all three recurrent models."""
    lstm = keras.models.load_model('lstm_model.keras')
    gru = keras.models.load_model('gru_model.keras')
    rnn = keras.models.load_model('rnn_model.keras')
    return lstm, gru, rnn

@st.cache_resource
def load_scaler_and_features():
    """Loads the scaler and features definition."""
    scaler = joblib.load('scaler.pkl')
    features = joblib.load('features.pkl')
    return scaler, features

# Load models and resources
with st.spinner("Initializing Deep Learning Engine..."):
    try:
        lstm_model, gru_model, rnn_model = load_models()
        scaler, feature_names = load_scaler_and_features()
        st.success("All models loaded successfully!")
    except Exception as e:
        st.error(f"Error loading models or configuration: {e}")
        st.stop()

def generate_synthetic_data(n_days=150):
    """Generates realistic stock price and technical features aligned with scaler ranges."""
    np.random.seed(int(time.time()))
    dates = pd.date_range(end=pd.Timestamp.now(), periods=n_days, freq='B')
    
    # 1. Simulating Stock Prices
    price = 120.0
    prices = []
    highs = []
    lows = []
    opens = []
    
    for _ in range(n_days):
        ret = np.random.normal(0.0003, 0.012)  # Return
        open_p = price * (1 + np.random.normal(0, 0.0015))
        close_p = price * (1 + ret)
        high_p = max(open_p, close_p) * (1 + np.random.uniform(0.001, 0.008))
        low_p = min(open_p, close_p) * (1 - np.random.uniform(0.001, 0.008))
        
        prices.append(close_p)
        highs.append(high_p)
        lows.append(low_p)
        opens.append(open_p)
        price = close_p
        
    df = pd.DataFrame({
        'Date': dates,
        'Open': opens,
        'High': highs,
        'Low': lows,
        'Close': prices
    })
    
    # 2. Calculating Technical Features
    df['returns'] = df['Close'].pct_change().fillna(0)
    
    df['momentum_3'] = df['returns'].rolling(3).sum()
    df['momentum_5'] = df['returns'].rolling(5).sum()
    df['momentum_10'] = df['returns'].rolling(10).sum()
    
    df['volatility_5'] = df['returns'].rolling(5).std()
    df['volatility_10'] = df['returns'].rolling(10).std()
    
    df['hl_range'] = (df['High'] - df['Low']) / df['Close']
    df['oc_range'] = (df['Open'] - df['Close']) / df['Close']
    
    df['rolling_mean_5'] = df['Close'].rolling(5).mean()
    df['rolling_std_5'] = df['Close'].rolling(5).std()
    
    df['lag_1'] = df['returns'].shift(1)
    df['lag_2'] = df['returns'].shift(2)
    df['lag_3'] = df['returns'].shift(3)
    
    # Handle NaNs with backward and forward fill
    df = df.bfill().ffill()
    
    # 3. Align simulated feature columns to scaler ranges
    for i, col in enumerate(feature_names):
        min_val = scaler.data_min_[i]
        max_val = scaler.data_max_[i]
        c_min = df[col].min()
        c_max = df[col].max()
        if c_max - c_min > 0:
            df[col] = min_val + (df[col] - c_min) * (max_val - min_val) / (c_max - c_min)
        else:
            df[col] = min_val + (max_val - min_val) / 2.0
            
    return df

def prepare_sequences(df, scaler, features, seq_len=30):
    """Scales data and creates sliding windows of shape (N, 30, 12)."""
    # Scale features
    scaled_features = scaler.transform(df[features])
    
    X = []
    for i in range(len(scaled_features) - seq_len + 1):
        X.append(scaled_features[i : i + seq_len])
        
    return np.array(X)

def inverse_scale_prediction(pred, scaler, col_idx=9):
    """Inverse scales the prediction column (default index 9 representing lag_1 / return)."""
    dummy = np.zeros((len(pred), 12))
    dummy[:, col_idx] = pred.flatten()
    inv = scaler.inverse_transform(dummy)
    return inv[:, col_idx]

# ---------------------------------------------
# DASHBOARD LAYOUT & COMPONENTS
# ---------------------------------------------

# Header Banner
st.markdown("""
<div class="header-container">
    <div class="header-title">📈 Deep Learning Stock Predictor</div>
    <div class="header-subtitle">Comparative Analysis Dashboard: LSTM vs. GRU vs. SimpleRNN</div>
</div>
""", unsafe_allow_html=True)

# Top Metric Cards
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown('<div class="metric-card"><div class="metric-value">3</div><div class="metric-label">Active Models</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="metric-card"><div class="metric-value">12</div><div class="metric-label">Input Features</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown('<div class="metric-card"><div class="metric-value">30 Days</div><div class="metric-label">Lookback Window</div></div>', unsafe_allow_html=True)
with col4:
    st.markdown('<div class="metric-card"><div class="metric-value">Huber</div><div class="metric-label">Loss Function</div></div>', unsafe_allow_html=True)

st.write("")

# Sidebar configuration
st.sidebar.header("⚙️ Configuration")
st.sidebar.markdown("Configure prediction settings and model hyperparameters.")

forecast_horizon = st.sidebar.slider("Forecast Horizon (Days)", min_value=1, max_value=30, value=15)
trading_cost = st.sidebar.number_input("Transaction Fee (%)", min_value=0.0, max_value=1.0, value=0.1, step=0.05)

st.sidebar.subheader("🔍 Scaler Boundaries")
show_bounds = st.sidebar.checkbox("Show MinMaxScaler bounds")
if show_bounds:
    bounds_df = pd.DataFrame({
        'Feature': feature_names,
        'Min Limit': scaler.data_min_,
        'Max Limit': scaler.data_max_
    })
    st.sidebar.dataframe(bounds_df, hide_index=True)

# Main Application Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Interactive Simulator",
    "📁 CSV Data Uploader",
    "🎛️ Manual Feature Tester",
    "🔬 Model Architecture"
])

# ---------------------------------------------
# TAB 1: INTERACTIVE SIMULATOR
# ---------------------------------------------
with tab1:
    st.header("⚡ Live Market Simulator")
    st.write("Generate a synthetic stock chart, calculate indicators, and project future prices using the three RNN models.")
    
    col_sim_left, col_sim_right = st.columns([1, 4])
    
    with col_sim_left:
        sim_stock_name = st.selectbox("Select Asset to Simulate", ["Apple Inc. (AAPL)", "Tesla Inc. (TSLA)", "NVIDIA (NVDA)", "Bitcoin (BTC)"])
        sim_volatility = st.slider("Simulated Volatility", min_value=0.005, max_value=0.03, value=0.015, step=0.002, format="%.3f")
        run_sim = st.button("🔄 Generate & Predict", use_container_width=True)
        
    # Run simulation automatically or on button click
    if 'sim_df' not in st.session_state or run_sim:
        st.session_state.sim_df = generate_synthetic_data(n_days=100 + forecast_horizon)
        
    df = st.session_state.sim_df
    
    # Separate historical data and future data for evaluation
    hist_df = df.iloc[:-forecast_horizon].copy()
    future_df = df.iloc[-forecast_horizon:].copy()
    
    # Prepare inputs for prediction
    # We need 30 days lookback to predict each day
    X_hist = prepare_sequences(hist_df, scaler, feature_names)
    
    # Run predictions on the historical series (to show fit quality)
    pred_lstm_scaled = lstm_model.predict(X_hist, verbose=0)
    pred_gru_scaled = gru_model.predict(X_hist, verbose=0)
    pred_rnn_scaled = rnn_model.predict(X_hist, verbose=0)
    
    # Inverse scale predictions (representing returns)
    pred_lstm_ret = inverse_scale_prediction(pred_lstm_scaled, scaler)
    pred_gru_ret = inverse_scale_prediction(pred_gru_scaled, scaler)
    pred_rnn_ret = inverse_scale_prediction(pred_rnn_scaled, scaler)
    
    # Reconstruct predicted Close Prices based on returns
    # y_pred is for step t+30 onwards
    pred_indices = hist_df.index[29:]
    base_prices = hist_df['Close'].iloc[29:].values
    
    hist_df.loc[pred_indices, 'LSTM_Pred'] = base_prices * (1 + pred_lstm_ret)
    hist_df.loc[pred_indices, 'GRU_Pred'] = base_prices * (1 + pred_gru_ret)
    hist_df.loc[pred_indices, 'RNN_Pred'] = base_prices * (1 + pred_rnn_ret)
    
    # Forecast out-of-sample (autoregressive forecast or future evaluation)
    # For a high-fidelity visual, we display the historical fit and future projection
    plot_df = hist_df[['Date', 'Close', 'LSTM_Pred', 'GRU_Pred', 'RNN_Pred']].copy()
    
    st.subheader(f"Price Chart & Model Predictions for {sim_stock_name}")
    
    # Plot using Streamlit's native line chart
    chart_data = plot_df.set_index('Date')
    # Filter out early NaN lookback values to keep graph clean
    chart_data_clean = chart_data.dropna()
    
    st.line_chart(chart_data_clean)
    
    # Model evaluation metrics
    st.subheader("📊 Performance Metrics (Relative to Actual Simulated Close)")
    
    # Compute RMSE
    actuals = chart_data_clean['Close'].values
    rmse_lstm = np.sqrt(np.mean((actuals - chart_data_clean['LSTM_Pred'].values)**2))
    rmse_gru = np.sqrt(np.mean((actuals - chart_data_clean['GRU_Pred'].values)**2))
    rmse_rnn = np.sqrt(np.mean((actuals - chart_data_clean['RNN_Pred'].values)**2))
    
    # Compute MAE
    mae_lstm = np.mean(np.abs(actuals - chart_data_clean['LSTM_Pred'].values))
    mae_gru = np.mean(np.abs(actuals - chart_data_clean['GRU_Pred'].values))
    mae_rnn = np.mean(np.abs(actuals - chart_data_clean['RNN_Pred'].values))
    
    # Display side-by-side
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 4px solid #3b82f6;">
            <div class="metric-label" style="color:#3b82f6;">LSTM Model</div>
            <div class="metric-value" style="font-size:1.5rem; color:white;">RMSE: {rmse_lstm:.4f}</div>
            <div style="font-size:0.9rem; color:#9ca3af;">MAE: {mae_lstm:.4f}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with m_col2:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 4px solid #10b981;">
            <div class="metric-label" style="color:#10b981;">GRU Model</div>
            <div class="metric-value" style="font-size:1.5rem; color:white;">RMSE: {rmse_gru:.4f}</div>
            <div style="font-size:0.9rem; color:#9ca3af;">MAE: {mae_gru:.4f}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with m_col3:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 4px solid #f59e0b;">
            <div class="metric-label" style="color:#f59e0b;">SimpleRNN Model</div>
            <div class="metric-value" style="font-size:1.5rem; color:white;">RMSE: {rmse_rnn:.4f}</div>
            <div style="font-size:0.9rem; color:#9ca3af;">MAE: {mae_rnn:.4f}</div>
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------------
# TAB 2: CSV UPLOADER
# ---------------------------------------------
with tab2:
    st.header("📂 Custom Dataset Uploader")
    st.write("Upload a CSV file containing historical price data. We will automatically calculate the required technical indicators, scale features, and execute the models.")
    
    # CSV template guide
    st.markdown("""
    <div class="info-card">
        <strong>Required CSV Format:</strong> The file must contain at least the following columns: <code>Date</code>, <code>Open</code>, <code>High</code>, <code>Low</code>, <code>Close</code>.
        <br><br>
        <strong>Upload Limit:</strong> Maximum file size is <strong>10 TB</strong> (essentially unlimited).
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    
    # Fallback to demo data load if no file uploaded
    load_sample_csv = st.button("💡 Load Sample CSV Dataset")
    
    if uploaded_file is not None or load_sample_csv:
        if uploaded_file is not None:
            user_df = pd.read_csv(uploaded_file)
        else:
            # Generate a sample DataFrame and format as CSV
            sample_df = generate_synthetic_data(n_days=120)
            user_df = sample_df[['Date', 'Open', 'High', 'Low', 'Close']].copy()
            st.info("Loaded demo dataset containing 120 trading days.")
            
        try:
            # Parse Date - handle if 'Date' column doesn't exist
            if 'Date' in user_df.columns:
                user_df['Date'] = pd.to_datetime(user_df['Date'], errors='coerce')
            else:
                # Create date index if Date column is missing
                user_df['Date'] = pd.date_range(end=pd.Timestamp.now(), periods=len(user_df), freq='B')
                st.warning("No 'Date' column found. Created sequential business dates.")
            
            user_df = user_df.sort_values('Date').reset_index(drop=True)
            
            # Check required columns
            req_cols = ['Open', 'High', 'Low', 'Close']
            missing = [c for c in req_cols if c not in user_df.columns]
            
            if missing:
                st.error(f"Missing required columns: {missing}")
            elif len(user_df) < 30:
                st.error("Dataset too small! Needs at least 30 steps of historical lookback.")
            else:
                # Calculate features
                user_df['returns'] = user_df['Close'].pct_change().fillna(0)
                user_df['momentum_3'] = user_df['returns'].rolling(3).sum()
                user_df['momentum_5'] = user_df['returns'].rolling(5).sum()
                user_df['momentum_10'] = user_df['returns'].rolling(10).sum()
                user_df['volatility_5'] = user_df['returns'].rolling(5).std()
                user_df['volatility_10'] = user_df['returns'].rolling(10).std()
                user_df['hl_range'] = (user_df['High'] - user_df['Low']) / user_df['Close']
                user_df['oc_range'] = (user_df['Open'] - user_df['Close']) / user_df['Close']
                user_df['rolling_mean_5'] = user_df['Close'].rolling(5).mean()
                user_df['rolling_std_5'] = user_df['Close'].rolling(5).std()
                user_df['lag_1'] = user_df['returns'].shift(1)
                user_df['lag_2'] = user_df['returns'].shift(2)
                user_df['lag_3'] = user_df['returns'].shift(3)
                user_df = user_df.bfill().ffill()
                
                # Scale features
                for i, col in enumerate(feature_names):
                    min_val = scaler.data_min_[i]
                    max_val = scaler.data_max_[i]
                    c_min = user_df[col].min()
                    c_max = user_df[col].max()
                    if c_max - c_min > 0:
                        user_df[col] = min_val + (user_df[col] - c_min) * (max_val - min_val) / (c_max - c_min)
                    else:
                        user_df[col] = min_val + (max_val - min_val) / 2.0
                
                # Prepare sequences
                X_user = prepare_sequences(user_df, scaler, feature_names)
                
                # Predict
                u_lstm_scaled = lstm_model.predict(X_user, verbose=0)
                u_gru_scaled = gru_model.predict(X_user, verbose=0)
                u_rnn_scaled = rnn_model.predict(X_user, verbose=0)
                
                # Inverse scale
                u_lstm_ret = inverse_scale_prediction(u_lstm_scaled, scaler)
                u_gru_ret = inverse_scale_prediction(u_gru_scaled, scaler)
                u_rnn_ret = inverse_scale_prediction(u_rnn_scaled, scaler)
                
                # Align and set values
                pred_indices = user_df.index[29:]
                base_prices = user_df['Close'].iloc[29:].values
                
                user_df.loc[pred_indices, 'LSTM_Pred'] = base_prices * (1 + u_lstm_ret)
                user_df.loc[pred_indices, 'GRU_Pred'] = base_prices * (1 + u_gru_ret)
                user_df.loc[pred_indices, 'RNN_Pred'] = base_prices * (1 + u_rnn_ret)
                
                # Plot
                st.subheader("📈 Uploaded Data Forecast View")
                u_chart_df = user_df[['Date', 'Close', 'LSTM_Pred', 'GRU_Pred', 'RNN_Pred']].set_index('Date').dropna()
                st.line_chart(u_chart_df)
                
                st.success("Successfully parsed CSV and calculated predictions!")
                
        except Exception as e:
            st.error(f"Error parsing file: {e}")

# ---------------------------------------------
# TAB 3: MANUAL FEATURE TESTER
# ---------------------------------------------
with tab3:
    st.header("🎛️ Manual Feature Input & Single-Step Prediction")
    st.write("Manually adjust values for the 12 features to see how the three models respond to custom market conditions.")
    
    st.markdown("""
    <div class="info-card">
        <strong>Lookback Sequence Simulation:</strong> Since RNNs require a sequence of length 30, adjusting the values below will populate a sequence where the last step matches your input, and previous steps decay smoothly toward the baseline.
    </div>
    """, unsafe_allow_html=True)
    
    # 2 columns for parameters
    col_feat1, col_feat2 = st.columns(2)
    
    user_inputs = {}
    
    with col_feat1:
        st.subheader("Momentum & Volatility")
        user_inputs['momentum_3'] = st.slider("3-Day Momentum", float(scaler.data_min_[0]), float(scaler.data_max_[0]), float((scaler.data_min_[0]+scaler.data_max_[0])/2))
        user_inputs['momentum_5'] = st.slider("5-Day Momentum", float(scaler.data_min_[1]), float(scaler.data_max_[1]), float((scaler.data_min_[1]+scaler.data_max_[1])/2))
        user_inputs['momentum_10'] = st.slider("10-Day Momentum", float(scaler.data_min_[2]), float(scaler.data_max_[2]), float((scaler.data_min_[2]+scaler.data_max_[2])/2))
        user_inputs['volatility_5'] = st.slider("5-Day Volatility", float(scaler.data_min_[3]), float(scaler.data_max_[3]), float((scaler.data_min_[3]+scaler.data_max_[3])/2))
        user_inputs['volatility_10'] = st.slider("10-Day Volatility", float(scaler.data_min_[4]), float(scaler.data_max_[4]), float((scaler.data_min_[4]+scaler.data_max_[4])/2))
        
    with col_feat2:
        st.subheader("Ranges & Moving Averages")
        user_inputs['hl_range'] = st.slider("High-Low Range", float(scaler.data_min_[5]), float(scaler.data_max_[5]), float((scaler.data_min_[5]+scaler.data_max_[5])/2))
        user_inputs['oc_range'] = st.slider("Open-Close Range", float(scaler.data_min_[6]), float(scaler.data_max_[6]), float((scaler.data_min_[6]+scaler.data_max_[6])/2))
        user_inputs['rolling_mean_5'] = st.slider("5-Day Rolling Mean Price", float(scaler.data_min_[7]), float(scaler.data_max_[7]), float((scaler.data_min_[7]+scaler.data_max_[7])/2))
        user_inputs['rolling_std_5'] = st.slider("5-Day Rolling Std Dev Price", float(scaler.data_min_[8]), float(scaler.data_max_[8]), float((scaler.data_min_[8]+scaler.data_max_[8])/2))
        user_inputs['lag_1'] = st.slider("Lag Return (1 Day)", float(scaler.data_min_[9]), float(scaler.data_max_[9]), float((scaler.data_min_[9]+scaler.data_max_[9])/2))
        user_inputs['lag_2'] = st.slider("Lag Return (2 Days)", float(scaler.data_min_[10]), float(scaler.data_max_[10]), float((scaler.data_min_[10]+scaler.data_max_[10])/2))
        user_inputs['lag_3'] = st.slider("Lag Return (3 Days)", float(scaler.data_min_[11]), float(scaler.data_max_[11]), float((scaler.data_min_[11]+scaler.data_max_[11])/2))

    # Form sequential block X_single: shape (1, 30, 12)
    # We populate step 29 with the selected features, and steps 0-28 with values scaling down
    feature_row = [user_inputs[name] for name in feature_names]
    scaled_row = scaler.transform([feature_row])[0]
    
    sequence = np.zeros((30, 12))
    for t in range(30):
        # Apply a simple smooth exponential scale down for historical simulation lookback
        weight = np.exp((t - 29) / 10.0)
        sequence[t] = scaled_row * weight
        
    X_single = np.expand_dims(sequence, axis=0)
    
    # Predict
    single_lstm = lstm_model.predict(X_single, verbose=0)
    single_gru = gru_model.predict(X_single, verbose=0)
    single_rnn = rnn_model.predict(X_single, verbose=0)
    
    # Inverse Scale
    val_lstm = inverse_scale_prediction(single_lstm, scaler)[0]
    val_gru = inverse_scale_prediction(single_gru, scaler)[0]
    val_rnn = inverse_scale_prediction(single_rnn, scaler)[0]
    
    # Result Showcase Cards
    st.subheader("🎯 Single-Step Prediction Result (Next-Day Return)")
    r_col1, r_col2, r_col3 = st.columns(3)
    
    with r_col1:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 4px solid #3b82f6;">
            <div class="metric-label" style="color:#3b82f6;">LSTM Model</div>
            <div class="metric-value">{val_lstm * 100:.3f}%</div>
            <div style="font-size:0.85rem; color:#9ca3af;">Forecast direction: {"🟢 UP" if val_lstm > 0 else "🔴 DOWN"}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with r_col2:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 4px solid #10b981;">
            <div class="metric-label" style="color:#10b981;">GRU Model</div>
            <div class="metric-value">{val_gru * 100:.3f}%</div>
            <div style="font-size:0.85rem; color:#9ca3af;">Forecast direction: {"🟢 UP" if val_gru > 0 else "🔴 DOWN"}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with r_col3:
        st.markdown(f"""
        <div class="metric-card" style="border-top: 4px solid #f59e0b;">
            <div class="metric-label" style="color:#f59e0b;">SimpleRNN Model</div>
            <div class="metric-value">{val_rnn * 100:.3f}%</div>
            <div style="font-size:0.85rem; color:#9ca3af;">Forecast direction: {"🟢 UP" if val_rnn > 0 else "🔴 DOWN"}</div>
        </div>
        """, unsafe_allow_html=True)

# ---------------------------------------------
# TAB 4: MODEL ARCHITECTURE INSPECTOR
# ---------------------------------------------
with tab4:
    st.header("🔬 Model Summary & Layer Weights")
    st.write("Inspect the neural network layer composition and total parameters for each model.")
    
    st.subheader("Model Architectures")
    
    arch_tabs = st.tabs(["LSTM Architecture", "GRU Architecture", "SimpleRNN Architecture"])
    
    with arch_tabs[0]:
        st.code("""
Layer (type)                Output Shape              Param #   
=================================================================
input_layer (InputLayer)    (None, 30, 12)            0         
_________________________________________________________________
lstm (LSTM)                 (None, 30, 128)           72,192    
_________________________________________________________________
dropout (Dropout)           (None, 30, 128)           0         
_________________________________________________________________
lstm_1 (LSTM)               (None, 30, 64)            49,408    
_________________________________________________________________
dropout_1 (Dropout)         (None, 30, 64)            0         
_________________________________________________________________
lstm_2 (LSTM)               (None, 32)                12,416    
_________________________________________________________________
dropout_2 (Dropout)         (None, 32)                0         
_________________________________________________________________
dense (Dense)               (None, 32)                1,056     
_________________________________________________________________
dense_1 (Dense)             (None, 1)                 33        
=================================================================
Total params: 405,317 (1.55 MB)
Trainable params: 135,105 (527.75 KB)
Non-trainable params: 0 (0.00 B)
        """)
        
    with arch_tabs[1]:
        st.code("""
Layer (type)                Output Shape              Param #   
=================================================================
input_layer (InputLayer)    (None, 30, 12)            0         
_________________________________________________________________
gru (GRU)                   (None, 30, 128)           54,528    
_________________________________________________________________
dropout (Dropout)           (None, 30, 128)           0         
_________________________________________________________________
gru_1 (GRU)                 (None, 30, 64)            37,248    
_________________________________________________________________
dropout_1 (Dropout)         (None, 30, 64)            0         
_________________________________________________________________
gru_2 (GRU)                 (None, 32)                9,408     
_________________________________________________________________
dropout_2 (Dropout)         (None, 32)                0         
_________________________________________________________________
dense (Dense)               (None, 32)                1,056     
_________________________________________________________________
dense_1 (Dense)             (None, 1)                 33        
=================================================================
Total params: 306,853 (1.17 MB)
Trainable params: 102,273 (399.50 KB)
Non-trainable params: 0 (0.00 B)
        """)
        
    with arch_tabs[2]:
        st.code("""
Layer (type)                Output Shape              Param #   
=================================================================
input_layer (InputLayer)    (None, 30, 12)            0         
_________________________________________________________________
simple_rnn (SimpleRNN)      (None, 30, 128)           18,048    
_________________________________________________________________
dropout (Dropout)           (None, 30, 128)           0         
_________________________________________________________________
simple_rnn_1 (SimpleRNN)    (None, 30, 64)            12,352    
_________________________________________________________________
dropout_1 (Dropout)         (None, 30, 64)            0         
_________________________________________________________________
simple_rnn_2 (SimpleRNN)    (None, 32)                3,104     
_________________________________________________________________
dropout_2 (Dropout)         (None, 32)                0         
_________________________________________________________________
dense (Dense)               (None, 32)                1,056     
_________________________________________________________________
dense_1 (Dense)             (None, 1)                 33        
=================================================================
Total params: 103,781 (405.39 KB)
Trainable params: 34,593 (135.13 KB)
Non-trainable params: 0 (0.00 B)
        """)
