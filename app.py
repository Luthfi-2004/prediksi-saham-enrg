import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
import xgboost as xgb
from pandas.tseries.offsets import BDay

# Konfigurasi Halaman Web
st.set_page_config(page_title="Prediksi Saham ENRG", layout="wide")
st.title("Aplikasi Prediksi Saham PT Energi Mega Persada (ENRG)")
st.write("Menggunakan Model Machine Learning: Hybrid LSTM-XGBoost")

# 1. Load Data Otomatis dari Yahoo Finance
@st.cache_data
def load_data():
    # Mengambil data 60 hari bursa terakhir untuk kebutuhan look_back window
    df = yf.download("ENRG.JK", period="60d", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    return df[['Open', 'High', 'Low', 'Close', 'Volume']].ffill()

df_latest = load_data()

# Menampilkan grafik data terkini di UI
st.subheader("Tren Data Saham Terakhir (60 Hari)")
st.line_chart(df_latest['Close'])

# 2. Tombol Eksekusi Prediksi
if st.button("Prediksi Harga Esok Hari"):
    with st.spinner("Mengekstrak fitur dan memproses prediksi..."):
        try:
            # A. Load Scaler
            scaler = joblib.load("scaler.pkl")
            
            # B. Bangun Ulang Arsitektur LSTM & Suntikkan Bobot
            model_lstm = Sequential([
                Input(shape=(30, 5)), # 30 hari (look_back), 5 fitur
                LSTM(units=64, return_sequences=True),
                Dropout(0.2),
                LSTM(units=32, return_sequences=False, name='lstm_extractor'),
                Dropout(0.2),
                Dense(units=1)
            ])
            model_lstm.load_weights("lstm.weights.h5")
            feature_extractor = Model(inputs=model_lstm.inputs, outputs=model_lstm.get_layer('lstm_extractor').output)
            
            # C. Load Model XGBoost
            model_xgb = xgb.XGBRegressor()
            model_xgb.load_model("hybrid_xgb_model.json")
            
            # D. Pre-processing Data Terkini
            df_smoothed = df_latest.ewm(alpha=0.8, adjust=False).mean()
            df_diff = df_smoothed.diff().dropna()
            
            # Mengambil 30 hari terakhir untuk diprediksi
            window_data = df_diff.iloc[-30:]
            window_scaled = scaler.transform(window_data)
            X_besok = window_scaled.reshape(1, 30, 5)
            
            # E. Proses Prediksi Hybrid
            lstm_feat = feature_extractor.predict(X_besok, verbose=0)
            tabular_feat = X_besok[:, -1, :]
            hybrid_X = np.concatenate((lstm_feat, tabular_feat), axis=1)
            pred_diff_scaled = model_xgb.predict(hybrid_X)
            
            # F. Rekonstruksi Harga ke Nilai Rupiah
            dummy = np.zeros((1, 5))
            target_idx = df_diff.columns.get_loc('Close')
            dummy[0, target_idx] = pred_diff_scaled[0]
            pred_diff_asli = scaler.inverse_transform(dummy)[0, target_idx]
            
            harga_terakhir = df_latest['Close'].iloc[-1]
            prediksi_besok = harga_terakhir + pred_diff_asli
            
            # Menentukan tanggal esok (Hari Bursa)
            tanggal_target = (df_latest.index[-1] + BDay(1)).strftime('%d %B %Y')
            
            # G. Tampilkan Hasil di Layar
            st.success("Prediksi Berhasil Diselesaikan!")
            st.markdown("### Hasil Prediksi Jaringan Hybrid")
            
            col1, col2 = st.columns(2)
            col1.metric("Harga Penutupan Terakhir", f"Rp {harga_terakhir:,.2f}")
            col2.metric(f"Prediksi ({tanggal_target})", f"Rp {prediksi_besok:,.2f}", f"{pred_diff_asli:+.2f}")
            
        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses model: {e}")