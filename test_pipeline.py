import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd
import pytest
from src.pipeline import engineer_features, garch_volatility, FEAT_COLS

def dummy_df(n=200):
    idx = pd.date_range("2022-01-01", periods=n, freq="B")
    return pd.DataFrame({"Close": 1000 + np.cumsum(np.random.randn(n)*10)}, index=idx)

def test_features_exist():
    df = engineer_features(dummy_df())
    for c in FEAT_COLS + ["Log_Return", "Direction"]:
        assert c in df.columns

def test_no_nan():
    df = engineer_features(dummy_df())
    assert df.isnull().sum().sum() == 0

def test_direction_binary():
    df = engineer_features(dummy_df())
    assert set(df["Direction"].unique()).issubset({0, 1})

def test_garch_positive():
    df = engineer_features(dummy_df())
    _, nv = garch_volatility(df["Log_Return"])
    assert nv > 0

def test_rsi_range():
    df = engineer_features(dummy_df())
    assert df["RSI"].between(0, 100).all()
