import streamlit as st
import base64
import os
import yfinance as yf
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Load background image
with open('bg.jpg', 'rb') as f:
    bg_image = base64.b64encode(f.read()).decode()

# --- Style ---
st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-image: url('data:image/jpeg;base64,{bg_image}');
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
}}
h1 {{
    color: #ffffff;
    font-family: 'Helvetica Neue', Arial, sans-serif;
    font-weight: 300;
}}
h2, h3 {{
    color: #cccccc;
    font-family: 'Helvetica Neue', Arial, sans-serif;
    font-weight: 400;
}}
p, div {{
    color: #e0e0e0;
}}
</style>
""", unsafe_allow_html=True)


# --- Main Logic ---
def main():
    st.title("Stock Forecast")

    with st.sidebar:
        st.subheader("Settings")
        symbol = st.text_input("Stock Symbol", "AAPL")
        days = st.slider("Forecast Days Ahead", 30, 90, 60)

    st.subheader(f"{symbol} Price History")

    with st.spinner('Fetching data...'):
        try:
            data = yf.download(symbol, period="1y", progress=False)
            if data.empty:
                st.error("No data found for the given symbol. Please check and try again.")
                return
        except Exception as e:
            st.error(f"Error fetching data: {str(e)}")
            return

    # Plot historical data
    chart_data = data['Close'].reset_index()
    chart_data.columns = ['Date', 'Close']
    st.line_chart(chart_data.set_index('Date'))

    if len(data) < 60:
        st.warning("At least 60 days of historical data is required for forecasting.")
        return

    # --- Data Prep ---
    close_prices = data['Close'].values
    normalized = (close_prices - np.min(close_prices)) / (np.max(close_prices) - np.min(close_prices) + 1e-8)

    X, y = [], []
    for i in range(len(normalized) - 60):
        X.append(normalized[i:i+60])
        y.append(normalized[i+60])

    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # --- Train/Test Split ---
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # --- Build LSTM ---
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)),
        LSTM(50),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)

    # --- Evaluate ---
    test_predictions = model.predict(X_test)
    test_mae = np.mean(np.abs(test_predictions - y_test))

    # --- Final Prediction ---
    last_sequence = normalized[-60:].reshape(1, 60, 1)
    prediction = model.predict(last_sequence)
    predicted_price = prediction[0][0] * (np.max(close_prices) - np.min(close_prices)) + np.min(close_prices)

    # Layout forecast and metrics
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Model Performance")
        st.write(f"Test MAE: {test_mae:.4f}")

    with col2:
        st.subheader("Forecast")
        st.success(f"Predicted price in {days} days: ${predicted_price:.2f}")

# --- Run ---
if __name__ == "__main__":
    main()
