"""
Stock Prediction Pipeline — extracted from Stock_prediction__2_.ipynb
ARIMA(auto) + GARCH(1,1) + RandomForest + LSTM ensemble
"""
import os, warnings, logging
import numpy as np
import pandas as pd
from itertools import product
from statsmodels.tsa.arima.model import ARIMA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import yfinance as yf
import joblib
import mlflow
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)
np.random.seed(42)
tf.random.set_seed(42)

# ── Config (matches your notebook variables) ─────────────────────
class Config:
    TICKER    = os.getenv("TICKER",    "TCS.NS")
    PERIOD    = os.getenv("PERIOD",    "2y")
    TEST_SIZE = int(os.getenv("TEST_SIZE", 60))
    SEQ_LEN   = int(os.getenv("SEQ_LEN",  20))
    MODEL_DIR = os.getenv("MODEL_DIR", "models")

FEAT_COLS = ['Return_1d','Return_3d','Return_5d','Return_10d',
             'Vol_Ratio','RSI','BB_Pos','MA_Cross']

# ── Data (Cell 4) ────────────────────────────────────────────────
def fetch_data(ticker, period):
    raw = yf.download(ticker, period=period, interval="1d",
                      auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Close"]].dropna().copy()
    assert len(df) > 100
    return df

# ── Feature engineering (Cell 6) ────────────────────────────────
def engineer_features(data):
    df = data.copy()
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    df['Direction']  = (df['Log_Return'] > 0).astype(int)
    df['MA5']        = df['Close'].rolling(5).mean()
    df['MA21']       = df['Close'].rolling(21).mean()
    df['MA_Cross']   = (df['MA5'] - df['MA21']) / df['MA21']
    df['Vol_5d']     = df['Log_Return'].rolling(5).std()
    df['Vol_21d']    = df['Log_Return'].rolling(21).std()
    df['Vol_Ratio']  = df['Vol_5d'] / (df['Vol_21d'] + 1e-9)
    df['Return_1d']  = df['Log_Return'].shift(1)
    df['Return_3d']  = df['Log_Return'].rolling(3).sum().shift(1)
    df['Return_5d']  = df['Log_Return'].rolling(5).sum().shift(1)
    df['Return_10d'] = df['Log_Return'].rolling(10).sum().shift(1)
    delta = df['Close'].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df['RSI']    = 100 - (100 / (1 + gain / (loss + 1e-9)))
    bb_mid       = df['Close'].rolling(20).mean()
    bb_std       = df['Close'].rolling(20).std()
    df['BB_Pos'] = (df['Close'] - bb_mid) / (2 * bb_std + 1e-9)
    df.dropna(inplace=True)
    return df

# ── ARIMA with AIC grid search (Cell 12) ────────────────────────
def fit_arima(returns):
    best_aic, best_order = np.inf, (1, 0, 0)
    for p, q in product(range(4), range(3)):
        try:
            m = ARIMA(returns, order=(p, 0, q)).fit()
            if m.aic < best_aic:
                best_aic, best_order = m.aic, (p, 0, q)
        except Exception:
            pass
    model = ARIMA(returns, order=best_order).fit()
    log.info(f"ARIMA{best_order} AIC={best_aic:.2f}")
    return model, best_order

# ── GARCH(1,1) manual (Cell 14) ─────────────────────────────────
def garch_volatility(returns, omega=1e-6, alpha=0.09, beta=0.90):
    h = np.zeros(len(returns))
    h[0] = returns.var()
    for t in range(1, len(returns)):
        h[t] = omega + alpha * returns.iloc[t-1]**2 + beta * h[t-1]
    next_vol = np.sqrt(omega + alpha * returns.iloc[-1]**2 + beta * h[-1])
    return np.sqrt(h), next_vol

# ── Random Forest (Cell 18) ──────────────────────────────────────
def fit_rf(df, test_size):
    X = df[FEAT_COLS].values
    y = df['Direction'].values
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X[:-test_size])
    X_te_sc = scaler.transform(X[-test_size:])
    rf = RandomForestClassifier(n_estimators=200, max_depth=6,
                                min_samples_leaf=10, random_state=42, n_jobs=-1)
    rf.fit(X_tr_sc, y[:-test_size])
    acc = accuracy_score(y[-test_size:], rf.predict(X_te_sc))
    log.info(f"RF accuracy={acc:.3f}")
    return rf, scaler, acc

# ── LSTM (Cell 20) ───────────────────────────────────────────────
def make_sequences(X_sc, y, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X_sc)):
        Xs.append(X_sc[i-seq_len:i]); ys.append(y[i])
    return np.array(Xs), np.array(ys)

def fit_lstm(df, seq_len, test_size):
    X_all = df[FEAT_COLS].values
    y_ret = df['Log_Return'].values
    sc    = StandardScaler()
    X_sc  = sc.fit_transform(X_all)
    Xs, ys = make_sequences(X_sc, y_ret, seq_len)
    split  = len(Xs) - test_size
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(seq_len, len(FEAT_COLS))),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        BatchNormalization(),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(5e-4), loss='mse')
    es = EarlyStopping(patience=10, restore_best_weights=True)
    model.fit(Xs[:split], ys[:split], epochs=100, batch_size=32,
              validation_split=0.15, callbacks=[es], verbose=0)
    dir_acc = np.mean(np.sign(model.predict(Xs[split:], verbose=0).flatten())
                      == np.sign(ys[split:])) * 100
    log.info(f"LSTM direction accuracy={dir_acc:.1f}%")
    return model, sc, X_sc, dir_acc

# ── Ensemble prediction ──────────────────────────────────────────
def predict_next_day(df, arima_model, garch_next_vol, rf, rf_scaler,
                     lstm_model, X_all_sc, seq_len):
    last_price = float(df['Close'].iloc[-1])
    fc         = arima_model.get_forecast(steps=1)
    pred_ret   = float(fc.predicted_mean.iloc[0])
    pred_price = last_price * np.exp(pred_ret)

    rf_prob   = float(rf.predict_proba(
        rf_scaler.transform(df[FEAT_COLS].iloc[[-1]]))[0, 1])
    lstm_pred = float(lstm_model.predict(
        X_all_sc[-seq_len:].reshape(1, seq_len, -1), verbose=0)[0][0])

    votes     = int(pred_ret > 0) + int(rf_prob > 0.5) + int(lstm_pred > 0)
    direction = "UP" if votes >= 2 else "DOWN"
    return {
        "date":               df.index[-1].strftime("%Y-%m-%d"),
        "ticker":             df.attrs.get("ticker", ""),
        "last_price":         round(last_price, 2),
        "arima_pred_price":   round(pred_price, 2),
        "garch_lower":        round(last_price * np.exp(pred_ret - 1.96*garch_next_vol), 2),
        "garch_upper":        round(last_price * np.exp(pred_ret + 1.96*garch_next_vol), 2),
        "rf_prob_up":         round(rf_prob, 4),
        "lstm_pred_return":   round(lstm_pred, 6),
        "votes":              votes,
        "ensemble_direction": direction,
    }

# ── Save / Load ───────────────────────────────────────────────────
def save_models(arima, rf, rf_scaler, lstm, model_dir):
    os.makedirs(model_dir, exist_ok=True)
    arima.save(os.path.join(model_dir, "arima.pkl"))
    joblib.dump(rf,        os.path.join(model_dir, "rf.joblib"))
    joblib.dump(rf_scaler, os.path.join(model_dir, "rf_scaler.joblib"))
    lstm.save(os.path.join(model_dir, "lstm.keras"))
    log.info(f"Models saved → {model_dir}/")

# ── Full run with MLflow tracking ────────────────────────────────
def run(cfg: Config = None):
    cfg = cfg or Config()
    mlflow.set_experiment("stock-prediction")

    with mlflow.start_run(run_name=f"{cfg.TICKER}_{cfg.PERIOD}"):
        mlflow.log_params({"ticker": cfg.TICKER, "period": cfg.PERIOD,
                           "test_size": cfg.TEST_SIZE, "seq_len": cfg.SEQ_LEN})

        df = engineer_features(fetch_data(cfg.TICKER, cfg.PERIOD))
        df.attrs["ticker"] = cfg.TICKER
        ret = df['Log_Return']

        arima_model, best_order = fit_arima(ret)
        mlflow.log_param("arima_order", str(best_order))

        _, garch_next_vol = garch_volatility(ret)

        rf, rf_scaler, rf_acc = fit_rf(df, cfg.TEST_SIZE)
        mlflow.log_metric("rf_accuracy", rf_acc)

        lstm, lstm_scaler, X_sc, lstm_dir_acc = fit_lstm(df, cfg.SEQ_LEN, cfg.TEST_SIZE)
        mlflow.log_metric("lstm_dir_accuracy", lstm_dir_acc)

        forecast = predict_next_day(df, arima_model, garch_next_vol,
                                    rf, rf_scaler, lstm, X_sc, cfg.SEQ_LEN)
        mlflow.log_metrics({"rf_prob_up": forecast["rf_prob_up"],
                            "votes": float(forecast["votes"])})

        save_models(arima_model, rf, rf_scaler, lstm, cfg.MODEL_DIR)
        mlflow.log_artifacts(cfg.MODEL_DIR)

    return forecast

if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2))
