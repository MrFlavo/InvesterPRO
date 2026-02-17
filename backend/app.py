"""
PROP DESK V8.0 — FastAPI Backend
=================================
REST API that powers the Android trading app.
Deploy free on Render.com, Railway.app, or PythonAnywhere.

Endpoints:
  GET  /api/quote/{symbol}      → Real-time price quote
  GET  /api/analyze/{symbol}    → Full analysis with ML + candle patterns + signal grade
  POST /api/scan                → Scan watchlist for top setups
  GET  /api/health              → Health check
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import time
import os
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import warnings
warnings.filterwarnings("ignore")

# ML imports
try:
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

app = FastAPI(title="PROP DESK V8.0 API", version="8.0")

# CORS — allow Android app to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================
# CONFIGURATION
# =====================
FINNHUB_API_KEY = os.environ.get("FINNHUB_API_KEY", "d6a5mc9r01qsjlb9qr60d6a5mc9r01qsjlb9qr6g")
FINNHUB_BASE_URL = "https://finnhub.io/api/v1"
REQUEST_DELAY = 0.3
DEFAULT_INTERVAL = "15m"
DEFAULT_PERIOD = "30d"

# Simple in-memory cache
_cache = {}
_cache_ttl = {}
CACHE_SECONDS = 90

def cached(key, ttl=CACHE_SECONDS):
    """Check if cache is valid"""
    if key in _cache and key in _cache_ttl:
        if time.time() - _cache_ttl[key] < ttl:
            return _cache[key]
    return None

def set_cache(key, value):
    _cache[key] = value
    _cache_ttl[key] = time.time()

# =====================
# FINNHUB DATA PROVIDERS
# =====================
def get_finnhub_quote(symbol):
    """Fetch real-time quote from Finnhub"""
    clean_sym = symbol.upper().replace(".IS", "")
    finnhub_symbol = f"IS:{clean_sym}"
    
    cache_key = f"quote_{finnhub_symbol}"
    result = cached(cache_key, 60)
    if result:
        return result
    
    try:
        resp = requests.get(
            f"{FINNHUB_BASE_URL}/quote",
            params={"symbol": finnhub_symbol, "token": FINNHUB_API_KEY},
            timeout=5
        )
        if resp.status_code == 200:
            data = resp.json()
            if data and data.get("c", 0) > 0:
                result = {
                    "current": data["c"],
                    "high": data["h"],
                    "low": data["l"],
                    "open": data["o"],
                    "prev_close": data["pc"],
                    "change": data.get("d", 0),
                    "change_pct": data.get("dp", 0),
                    "timestamp": data.get("t", 0),
                    "source": "finnhub"
                }
                set_cache(cache_key, result)
                return result
    except Exception:
        pass
    return None

def get_finnhub_candles(symbol, resolution="15", hours_back=6):
    """Fetch OHLCV candle bars from Finnhub to bridge yfinance gap"""
    clean_sym = symbol.upper().replace(".IS", "")
    finnhub_symbol = f"IS:{clean_sym}"
    
    cache_key = f"candles_{finnhub_symbol}_{resolution}_{hours_back}"
    result = cached(cache_key)
    if result is not None:
        return result
    
    now_ts = int(datetime.now().timestamp())
    from_ts = now_ts - (hours_back * 3600)
    
    try:
        resp = requests.get(
            f"{FINNHUB_BASE_URL}/stock/candles",
            params={
                "symbol": finnhub_symbol,
                "resolution": resolution,
                "from": from_ts,
                "to": now_ts,
                "token": FINNHUB_API_KEY
            },
            timeout=8
        )
        if resp.status_code == 200:
            data = resp.json()
            if data and data.get("s") == "ok" and data.get("c"):
                df = pd.DataFrame({
                    "Open": data["o"],
                    "High": data["h"],
                    "Low": data["l"],
                    "Close": data["c"],
                    "Volume": data["v"],
                }, index=pd.to_datetime(data["t"], unit="s"))
                df = df[df["Close"] > 0]
                if not df.empty:
                    set_cache(cache_key, df)
                    return df
    except Exception:
        pass
    return None

def get_yf_quote(symbol):
    """Fallback quote from yfinance fast_info"""
    try:
        clean_sym = symbol.upper().replace(".IS", "") + ".IS"
        ticker = yf.Ticker(clean_sym)
        info = ticker.fast_info
        if info and hasattr(info, 'last_price') and info.last_price:
            return {
                "current": float(info.last_price),
                "prev_close": float(info.previous_close) if hasattr(info, 'previous_close') else 0,
                "open": float(info.open) if hasattr(info, 'open') else 0,
                "high": float(info.day_high) if hasattr(info, 'day_high') else 0,
                "low": float(info.day_low) if hasattr(info, 'day_low') else 0,
                "change": float(info.last_price - info.previous_close) if hasattr(info, 'previous_close') else 0,
                "change_pct": float((info.last_price - info.previous_close) / info.previous_close * 100) if hasattr(info, 'previous_close') and info.previous_close > 0 else 0,
                "timestamp": int(datetime.now().timestamp()),
                "source": "yfinance"
            }
    except Exception:
        pass
    return None

def get_realtime_quote(symbol):
    quote = get_finnhub_quote(symbol)
    if quote:
        return quote
    return get_yf_quote(symbol)

# =====================
# DATA FETCHING + MERGE
# =====================
def merge_yf_and_finnhub(df_yf, df_finnhub):
    """Merge yfinance historical + Finnhub recent candles"""
    if df_finnhub is None or df_finnhub.empty:
        return df_yf
    if df_yf is None or df_yf.empty:
        return df_finnhub
    try:
        if hasattr(df_yf.index, 'tz') and df_yf.index.tz is not None:
            if df_finnhub.index.tz is None:
                df_finnhub.index = df_finnhub.index.tz_localize(df_yf.index.tz)
            else:
                df_finnhub.index = df_finnhub.index.tz_convert(df_yf.index.tz)
        else:
            if df_finnhub.index.tz is not None:
                df_finnhub.index = df_finnhub.index.tz_localize(None)
        
        earliest_fh = df_finnhub.index.min()
        df_yf_old = df_yf[df_yf.index < earliest_fh]
        
        cols = ["Open", "High", "Low", "Close", "Volume"]
        df_yf_old = df_yf_old[[c for c in cols if c in df_yf_old.columns]]
        df_fh = df_finnhub[[c for c in cols if c in df_finnhub.columns]]
        
        merged = pd.concat([df_yf_old, df_fh]).sort_index()
        merged = merged[~merged.index.duplicated(keep='last')]
        return merged
    except Exception:
        return df_yf

def fetch_data(symbol, period=DEFAULT_PERIOD, interval=DEFAULT_INTERVAL):
    """Fetch + merge + calculate indicators"""
    cache_key = f"data_{symbol}_{period}_{interval}"
    result = cached(cache_key)
    if result is not None:
        return result
    
    sym = symbol.upper().strip()
    if len(sym) <= 5 and not sym.endswith(".IS"):
        sym += ".IS"
    
    df = None
    for attempt in range(3):
        try:
            df = yf.download(sym, period=period, interval=interval, progress=False)
            if df is not None and not df.empty:
                break
        except Exception:
            time.sleep(1 * (attempt + 1))
    
    if df is None or df.empty:
        return None
    
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.title() for c in df.columns]
    
    # Finnhub candle merge
    try:
        last_ts = df.index[-1]
        now = datetime.now(last_ts.tz) if hasattr(last_ts, 'tz') and last_ts.tz else datetime.now()
        age_min = (now - last_ts).total_seconds() / 60
        
        if age_min > 20:
            res_map = {"2m": "5", "5m": "5", "15m": "15", "30m": "30", "1h": "60"}
            resolution = res_map.get(interval, "15")
            hours = max(4, int(age_min / 60) + 2)
            df_fh = get_finnhub_candles(sym, resolution, min(hours, 48))
            if df_fh is not None:
                df = merge_yf_and_finnhub(df, df_fh)
    except Exception:
        pass
    
    df = calculate_indicators(df)
    set_cache(cache_key, df)
    return df

# =====================
# VECTORIZED EMA
# =====================
def _ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

# =====================
# TECHNICAL INDICATORS
# =====================
def calculate_indicators(df):
    """Calculate all technical indicators"""
    if df is None or df.empty or len(df) < 5:
        return df
    
    df["EMA9"] = _ema(df["Close"], 9)
    df["EMA20"] = _ema(df["Close"], 20)
    df["EMA50"] = _ema(df["Close"], 50)
    df["EMA200"] = _ema(df["Close"], 200)
    
    # ATR
    tr1 = df["High"] - df["Low"]
    tr2 = abs(df["High"] - df["Close"].shift(1))
    tr3 = abs(df["Low"] - df["Close"].shift(1))
    df["TR"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR"] = df["TR"].rolling(window=14).mean()
    
    # RSI
    delta = df["Close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(50)
    
    # Bollinger Bands
    df["BB_MID"] = df["Close"].rolling(20).mean()
    bb_std = df["Close"].rolling(20).std()
    df["BB_UPPER"] = df["BB_MID"] + 2 * bb_std
    df["BB_LOWER"] = df["BB_MID"] - 2 * bb_std
    df["BB_WIDTH"] = ((df["BB_UPPER"] - df["BB_LOWER"]) / df["BB_MID"] * 100).fillna(0)
    
    # Stochastic
    low14 = df["Low"].rolling(14).min()
    high14 = df["High"].rolling(14).max()
    denom = (high14 - low14).replace(0, np.nan)
    df["STOCH_K"] = ((df["Close"] - low14) / denom * 100).fillna(50)
    df["STOCH_D"] = df["STOCH_K"].rolling(3).mean().fillna(50)
    
    # ADX
    plus_dm = df["High"].diff()
    minus_dm = -df["Low"].diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
    atr14 = df["ATR"].replace(0, np.nan)
    plus_di = 100 * _ema(plus_dm, 14) / atr14
    minus_di = 100 * _ema(minus_dm, 14) / atr14
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan) * 100).fillna(0)
    df["ADX"] = _ema(dx, 14).fillna(0)
    
    # Volume
    df["VOL_MA20"] = df["Volume"].rolling(20).mean()
    
    # OBV
    obv = (np.sign(df["Close"].diff()) * df["Volume"]).fillna(0).cumsum()
    df["OBV"] = obv
    df["OBV_EMA"] = _ema(obv, 20)
    
    # VWAP
    if "Volume" in df.columns:
        cum_vol = df["Volume"].cumsum()
        cum_vp = (df["Close"] * df["Volume"]).cumsum()
        df["VWAP"] = (cum_vp / cum_vol.replace(0, np.nan)).fillna(df["Close"])
    
    # MFI
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    mf = tp * df["Volume"]
    pos_mf = mf.where(tp > tp.shift(1), 0).rolling(14).sum()
    neg_mf = mf.where(tp < tp.shift(1), 0).rolling(14).sum()
    mfi_ratio = pos_mf / neg_mf.replace(0, np.nan)
    df["MFI"] = (100 - (100 / (1 + mfi_ratio))).fillna(50)
    
    # CMB Composite
    rsi_norm = df["RSI"] / 100
    mfi_norm = df["MFI"] / 100
    stoch_norm = df["STOCH_K"] / 100
    df["CMB_CI"] = (rsi_norm + mfi_norm + stoch_norm) / 3 * 100
    df["CMB_FAST"] = _ema(df["CMB_CI"], 5)
    df["CMB_SLOW"] = _ema(df["CMB_CI"], 20)
    
    return df

# =====================
# CANDLESTICK PATTERNS
# =====================
def detect_candle_patterns(df):
    """Detect candlestick patterns"""
    if df is None or len(df) < 5:
        return {"patterns": [], "score_adj": 0}
    
    patterns = []
    score_adj = 0
    last = df.iloc[-1]
    prev = df.iloc[-2]
    
    body = abs(last["Close"] - last["Open"])
    total = last["High"] - last["Low"] if last["High"] > last["Low"] else 0.001
    upper = last["High"] - max(last["Close"], last["Open"])
    lower = min(last["Close"], last["Open"]) - last["Low"]
    prev_body = abs(prev["Close"] - prev["Open"])
    is_green = last["Close"] > last["Open"]
    is_prev_red = prev["Close"] < prev["Open"]
    is_prev_green = prev["Close"] > prev["Open"]
    atr = float(last.get("ATR", total)) if last.get("ATR", 0) > 0 else total
    
    # Doji
    if total > 0 and body / total < 0.1:
        patterns.append({"name": "🕯️ Doji", "desc": "Indecision", "pts": 0, "type": "neutral"})
    
    # Hammer
    if total > 0 and lower > body * 2 and upper < body * 0.5 and last.get("RSI", 50) < 40:
        patterns.append({"name": "🔨 Hammer", "desc": "Bullish reversal at support", "pts": 8, "type": "bull"})
        score_adj += 8
    
    # Shooting Star
    if total > 0 and upper > body * 2 and lower < body * 0.5 and last.get("RSI", 50) > 65:
        patterns.append({"name": "💫 Shooting Star", "desc": "Bearish reversal", "pts": -8, "type": "bear"})
        score_adj -= 8
    
    # Bullish Engulfing
    if is_prev_red and is_green and last["Open"] <= prev["Close"] and last["Close"] >= prev["Open"] and body > prev_body * 1.1:
        patterns.append({"name": "🟢 Bullish Engulfing", "desc": "Buyers dominate", "pts": 12, "type": "bull"})
        score_adj += 12
    
    # Bearish Engulfing
    if is_prev_green and not is_green and last["Open"] >= prev["Close"] and last["Close"] <= prev["Open"] and body > prev_body * 1.1:
        patterns.append({"name": "🔴 Bearish Engulfing", "desc": "Sellers dominate", "pts": -12, "type": "bear"})
        score_adj -= 12
    
    # Morning Star (3-bar)
    if len(df) >= 3:
        c3, c2, c1 = df.iloc[-3], prev, last
        if (c3["Close"] < c3["Open"] and abs(c3["Close"] - c3["Open"]) > atr * 0.5 and
            abs(c2["Close"] - c2["Open"]) < atr * 0.2 and
            c1["Close"] > c1["Open"] and abs(c1["Close"] - c1["Open"]) > atr * 0.5):
            patterns.append({"name": "⭐ Morning Star", "desc": "Strong bullish reversal", "pts": 15, "type": "bull"})
            score_adj += 15
    
    # Evening Star
    if len(df) >= 3:
        c3, c2, c1 = df.iloc[-3], prev, last
        if (c3["Close"] > c3["Open"] and abs(c3["Close"] - c3["Open"]) > atr * 0.5 and
            abs(c2["Close"] - c2["Open"]) < atr * 0.2 and
            c1["Close"] < c1["Open"] and abs(c1["Close"] - c1["Open"]) > atr * 0.5):
            patterns.append({"name": "🌙 Evening Star", "desc": "Strong bearish reversal", "pts": -15, "type": "bear"})
            score_adj -= 15
    
    # Green Marubozu
    if total > 0 and body / total > 0.85:
        if is_green:
            patterns.append({"name": "🟩 Green Marubozu", "desc": "Strong bullish conviction", "pts": 7, "type": "bull"})
            score_adj += 7
        else:
            patterns.append({"name": "🟥 Red Marubozu", "desc": "Strong bearish conviction", "pts": -7, "type": "bear"})
            score_adj -= 7
    
    return {"patterns": patterns, "score_adj": max(-25, min(25, score_adj))}

# =====================
# ML MODEL
# =====================
_ml_models = {}

def prepare_ml_features(df, lookback=20):
    if len(df) < lookback + 10:
        return None, None
    
    features, labels = [], []
    
    for i in range(lookback, len(df) - 5):
        row = df.iloc[i]
        prev_row = df.iloc[i-1]
        hist = df.iloc[i-lookback:i]
        
        body = abs(row["Close"] - row["Open"])
        tr = row["High"] - row["Low"] if row["High"] > row["Low"] else 0.001
        upper = row["High"] - max(row["Close"], row["Open"])
        lower = min(row["Close"], row["Open"]) - row["Low"]
        prev_body = abs(prev_row["Close"] - prev_row["Open"])
        is_green = 1 if row["Close"] > row["Open"] else 0
        engulfing = 1 if (body > prev_body * 1.1 and is_green == 1 and prev_row["Close"] < prev_row["Open"]) else (
            -1 if (body > prev_body * 1.1 and is_green == 0 and prev_row["Close"] > prev_row["Open"]) else 0)
        
        returns_5 = (row["Close"] - hist["Close"].iloc[-5]) / hist["Close"].iloc[-5] * 100 if len(hist) >= 5 else 0
        returns_10 = (row["Close"] - hist["Close"].iloc[-10]) / hist["Close"].iloc[-10] * 100 if len(hist) >= 10 else 0
        recent = df.iloc[max(0, i-4):i+1]
        green_streak = sum(1 for j in range(len(recent)) if recent["Close"].iloc[j] > recent["Open"].iloc[j])
        
        vec = [
            row.get("RSI", 50), row.get("MFI", 50), row.get("STOCH_K", 50), row.get("STOCH_D", 50),
            row.get("ADX", 0),
            (row["Close"] - row.get("EMA20", row["Close"])) / row.get("ATR", 1) if row.get("ATR", 0) > 0 else 0,
            (row["Close"] - row.get("EMA50", row["Close"])) / row.get("ATR", 1) if row.get("ATR", 0) > 0 else 0,
            row.get("BB_WIDTH", 0),
            row["Volume"] / row.get("VOL_MA20", row["Volume"]) if row.get("VOL_MA20", 0) > 0 else 1,
            hist["Close"].pct_change().mean(), hist["Close"].pct_change().std(),
            row.get("CMB_CI", 0),
            (row.get("OBV", 0) - row.get("OBV_EMA", 0)),
            body / tr, upper / tr, lower / tr, is_green, engulfing,
            returns_5, returns_10, green_streak,
            (row["Close"] - row.get("VWAP", row["Close"])) / row.get("ATR", 1) if row.get("ATR", 0) > 0 else 0,
        ]
        features.append(vec)
        
        future_max = df.iloc[i+1:i+6]["Close"].max()
        labels.append(1 if (future_max - row["Close"]) / row["Close"] > 0.01 else 0)
    
    return np.array(features), np.array(labels)

def get_ml_model(symbol, df):
    if not ML_AVAILABLE:
        return None
    
    cache_key = f"ml_{symbol}"
    if cache_key in _ml_models:
        return _ml_models[cache_key]
    
    X, y = prepare_ml_features(df)
    if X is None or len(X) < 50:
        return None
    
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    model = xgb.XGBClassifier(max_depth=5, n_estimators=100, learning_rate=0.1, random_state=42, eval_metric='logloss')
    model.fit(X_train, y_train)
    
    result = {
        "model": model,
        "train_acc": model.score(X_train, y_train),
        "test_acc": model.score(X_test, y_test),
    }
    _ml_models[cache_key] = result
    return result

def get_ml_probability(df, model_data):
    if model_data is None or df is None or len(df) < 30:
        return 0.5
    
    last = df.iloc[-1]
    prev = df.iloc[-2]
    hist = df.iloc[-20:]
    
    body = abs(last["Close"] - last["Open"])
    tr = last["High"] - last["Low"] if last["High"] > last["Low"] else 0.001
    upper = last["High"] - max(last["Close"], last["Open"])
    lower = min(last["Close"], last["Open"]) - last["Low"]
    prev_body = abs(prev["Close"] - prev["Open"])
    is_green = 1 if last["Close"] > last["Open"] else 0
    engulfing = 1 if (body > prev_body * 1.1 and is_green == 1 and prev["Close"] < prev["Open"]) else (
        -1 if (body > prev_body * 1.1 and is_green == 0 and prev["Close"] > prev["Open"]) else 0)
    returns_5 = (last["Close"] - hist["Close"].iloc[-5]) / hist["Close"].iloc[-5] * 100 if len(hist) >= 5 else 0
    returns_10 = (last["Close"] - hist["Close"].iloc[-10]) / hist["Close"].iloc[-10] * 100 if len(hist) >= 10 else 0
    recent = df.iloc[-5:]
    green_streak = sum(1 for j in range(len(recent)) if recent["Close"].iloc[j] > recent["Open"].iloc[j])
    
    vec = [[
        last.get("RSI", 50), last.get("MFI", 50), last.get("STOCH_K", 50), last.get("STOCH_D", 50),
        last.get("ADX", 0),
        (last["Close"] - last.get("EMA20", last["Close"])) / last.get("ATR", 1) if last.get("ATR", 0) > 0 else 0,
        (last["Close"] - last.get("EMA50", last["Close"])) / last.get("ATR", 1) if last.get("ATR", 0) > 0 else 0,
        last.get("BB_WIDTH", 0),
        last["Volume"] / last.get("VOL_MA20", last["Volume"]) if last.get("VOL_MA20", 0) > 0 else 1,
        hist["Close"].pct_change().mean(), hist["Close"].pct_change().std(),
        last.get("CMB_CI", 0), (last.get("OBV", 0) - last.get("OBV_EMA", 0)),
        body / tr, upper / tr, lower / tr, is_green, engulfing,
        returns_5, returns_10, green_streak,
        (last["Close"] - last.get("VWAP", last["Close"])) / last.get("ATR", 1) if last.get("ATR", 0) > 0 else 0,
    ]]
    
    return float(model_data["model"].predict_proba(vec)[0][1])

# =====================
# SCORING + SIGNAL GRADE
# =====================
def calculate_score(df, symbol, ml_model=None):
    """Full scoring with ML + candle patterns + signal grade"""
    if df is None or len(df) < 50:
        return None
    
    last = df.iloc[-1]
    prev = df.iloc[-2]
    score = 50
    reasons = []
    
    # Trend & Regime (25 pts)
    bull = last["Close"] > last["EMA200"] and last["EMA50"] > last["EMA200"]
    above50 = last["Close"] > last["EMA50"]
    
    if bull:
        score += 15; reasons.append({"text": "Bull Regime: EMA50 > EMA200", "type": "bull"})
    else:
        score -= 15; reasons.append({"text": "Bear/Neutral Regime", "type": "bear"})
    if above50:
        score += 10; reasons.append({"text": "Price above EMA50", "type": "bull"})
    
    # VWAP (20 pts)
    vwap_dist = 0
    if "VWAP" in last:
        vwap_dist = (last["Close"] - last["VWAP"]) / last["VWAP"] * 100
        if vwap_dist > 0.5:
            score += 20; reasons.append({"text": f"VWAP +{vwap_dist:.2f}% (strong)", "type": "bull"})
        elif vwap_dist > 0:
            score += 10; reasons.append({"text": "Above VWAP", "type": "bull"})
        elif vwap_dist < -1:
            score -= 10; reasons.append({"text": "Below VWAP significantly", "type": "bear"})
    
    # RSI (15 pts)
    rsi = float(last["RSI"])
    if bull and 40 <= rsi <= 55:
        score += 15; reasons.append({"text": f"RSI {rsi:.0f}: Pullback zone", "type": "bull"})
    elif rsi < 30 and rsi > prev["RSI"]:
        score += 18; reasons.append({"text": f"RSI {rsi:.0f}: Oversold bounce", "type": "bull"})
    elif rsi > 90:
        score -= 12; reasons.append({"text": f"RSI {rsi:.0f}: Extreme overbought", "type": "bear"})
    
    # MFI (15 pts)
    mfi = float(last.get("MFI", 50))
    if mfi < 20:
        score += 15; reasons.append({"text": f"MFI {mfi:.0f}: Oversold with volume", "type": "bull"})
    elif 30 < mfi < 70:
        score += 10; reasons.append({"text": f"MFI {mfi:.0f}: Healthy flow", "type": "neutral"})
    elif mfi > 80:
        score -= 10; reasons.append({"text": f"MFI {mfi:.0f}: Overbought", "type": "bear"})
    
    # Stochastic (10 pts)
    stoch_k = float(last["STOCH_K"])
    stoch_d = float(last["STOCH_D"])
    if stoch_k < 20 and stoch_k > stoch_d:
        score += 10; reasons.append({"text": f"Stoch oversold crossover ({stoch_k:.0f})", "type": "bull"})
    elif stoch_k > 80:
        score -= 5; reasons.append({"text": f"Stoch overbought ({stoch_k:.0f})", "type": "bear"})
    
    # ADX (10 pts)
    adx = float(last["ADX"])
    if adx > 25:
        score += 10; reasons.append({"text": f"ADX {adx:.0f}: Strong trend", "type": "bull"})
    elif adx < 20:
        score -= 5; reasons.append({"text": f"ADX {adx:.0f}: Weak trend", "type": "bear"})
    
    # Volume (10 pts)
    vol_ratio = last["Volume"] / last.get("VOL_MA20", last["Volume"]) if last.get("VOL_MA20", 0) > 0 else 1
    if vol_ratio > 1.5:
        score += 10; reasons.append({"text": f"Volume {vol_ratio:.1f}x above avg", "type": "bull"})
    elif vol_ratio < 0.7:
        score -= 5; reasons.append({"text": f"Volume {vol_ratio:.1f}x below avg", "type": "bear"})
    
    # OBV (8 pts)
    if last.get("OBV", 0) > last.get("OBV_EMA", 0):
        score += 8; reasons.append({"text": "OBV above EMA (accumulation)", "type": "bull"})
    
    # BB Squeeze (8 pts)
    bb_w = last.get("BB_WIDTH", 5)
    if bb_w < 2 and last["Close"] > last["EMA20"]:
        score += 8; reasons.append({"text": f"BB Squeeze: {bb_w:.1f}% (breakout)", "type": "bull"})
    
    # CMB (10 pts)
    if (last.get("CMB_FAST", 0) > last.get("CMB_SLOW", 0) and
        last.get("CMB_CI", 0) > last.get("CMB_FAST", 0) and
        last.get("CMB_CI", 0) > prev.get("CMB_CI", 0)):
        score += 10; reasons.append({"text": "CMB: Strong composite momentum", "type": "bull"})
    
    # ML (20 pts)
    ml_prob = 0.5
    if ml_model and ML_AVAILABLE:
        ml_prob = get_ml_probability(df, ml_model)
        if ml_prob > 0.65:
            boost = int((ml_prob - 0.5) * 40)
            score += boost; reasons.append({"text": f"ML: {ml_prob*100:.0f}% (+{boost}pts)", "type": "bull"})
        elif ml_prob < 0.35:
            pen = int((0.5 - ml_prob) * 30)
            score -= pen; reasons.append({"text": f"ML: {ml_prob*100:.0f}% (-{pen}pts)", "type": "bear"})
    
    # Candle patterns (±25 pts)
    candles = detect_candle_patterns(df)
    score += candles["score_adj"]
    
    # Risk/Reward
    price = float(last["Close"])
    atr = float(last["ATR"])
    stop_dist = atr * 1.5
    stop = price - stop_dist
    tp_pct = 0.015 + (max(0, score - 50) / 1000)
    tp_pct = max(0.01, min(0.04, tp_pct))
    target = price * (1 + tp_pct)
    rr = (target - price) / stop_dist if stop_dist > 0 else 0
    
    final_score = max(0, min(100, int(score)))
    
    # Signal grade
    if final_score >= 85 and ml_prob >= 0.70:
        grade = {"grade": "A+", "label": "EXCEPTIONAL", "color": "#00e676"}
    elif final_score >= 80 and ml_prob >= 0.65:
        grade = {"grade": "A+", "label": "EXCEPTIONAL", "color": "#00e676"}
    elif final_score >= 75 and ml_prob >= 0.60:
        grade = {"grade": "A", "label": "STRONG BUY", "color": "#00c853"}
    elif final_score >= 70 and ml_prob >= 0.55:
        grade = {"grade": "B+", "label": "BUY", "color": "#76ff03"}
    elif final_score >= 65:
        grade = {"grade": "B", "label": "LEAN BUY", "color": "#c6ff00"}
    elif final_score >= 55:
        grade = {"grade": "C", "label": "NEUTRAL", "color": "#ffd600"}
    elif final_score >= 45:
        grade = {"grade": "D", "label": "WEAK", "color": "#ff9100"}
    else:
        grade = {"grade": "F", "label": "AVOID", "color": "#d50000"}
    
    # Chart data (last 100 bars OHLCV for the app)
    tail = df.tail(100)
    chart_data = []
    for idx, row in tail.iterrows():
        ts = int(idx.timestamp()) if hasattr(idx, 'timestamp') else 0
        chart_data.append({
            "t": ts,
            "o": round(float(row["Open"]), 4),
            "h": round(float(row["High"]), 4),
            "l": round(float(row["Low"]), 4),
            "c": round(float(row["Close"]), 4),
            "v": int(row["Volume"]),
        })
    
    # Indicator series for chart overlay
    indicators = {
        "ema9": [round(float(x), 4) for x in tail["EMA9"].fillna(0).tolist()],
        "ema20": [round(float(x), 4) for x in tail["EMA20"].fillna(0).tolist()],
        "ema50": [round(float(x), 4) for x in tail["EMA50"].fillna(0).tolist()],
        "vwap": [round(float(x), 4) for x in tail["VWAP"].fillna(0).tolist()] if "VWAP" in tail else [],
        "rsi": [round(float(x), 2) for x in tail["RSI"].fillna(50).tolist()],
        "mfi": [round(float(x), 2) for x in tail["MFI"].fillna(50).tolist()] if "MFI" in tail else [],
        "bb_upper": [round(float(x), 4) for x in tail["BB_UPPER"].fillna(0).tolist()],
        "bb_lower": [round(float(x), 4) for x in tail["BB_LOWER"].fillna(0).tolist()],
    }
    
    # Data freshness
    last_ts = df.index[-1]
    now = datetime.now(last_ts.tz) if hasattr(last_ts, 'tz') and last_ts.tz else datetime.now()
    age_min = (now - last_ts).total_seconds() / 60
    
    return {
        "symbol": symbol.replace(".IS", ""),
        "score": final_score,
        "signal": grade,
        "reasons": reasons,
        "candle_patterns": candles["patterns"],
        "price": round(price, 4),
        "stop": round(stop, 4),
        "target": round(target, 4),
        "rr": round(rr, 2),
        "tp_pct": round(tp_pct * 100, 2),
        "rsi": round(rsi, 1),
        "mfi": round(mfi, 1),
        "adx": round(adx, 1),
        "stoch_k": round(stoch_k, 1),
        "vwap_dist": round(vwap_dist, 2),
        "ml_prob": round(ml_prob, 4),
        "vol_ratio": round(vol_ratio, 2),
        "chart": chart_data,
        "indicators": indicators,
        "data_age_min": round(age_min, 1),
    }

# =====================
# API ENDPOINTS
# =====================
@app.get("/api/health")
def health():
    return {"status": "ok", "version": "8.0", "ml_available": ML_AVAILABLE, "timestamp": int(time.time())}

@app.get("/api/quote/{symbol}")
def quote(symbol: str):
    """Get real-time quote for a symbol"""
    q = get_realtime_quote(symbol)
    if q is None:
        raise HTTPException(404, f"No quote available for {symbol}")
    return q

@app.get("/api/analyze/{symbol}")
def analyze(symbol: str):
    """Full analysis: ML + candle patterns + signal grade + chart data"""
    df = fetch_data(symbol)
    if df is None or len(df) < 50:
        raise HTTPException(404, f"Insufficient data for {symbol}")
    
    ml_model = get_ml_model(symbol, df)
    result = calculate_score(df, symbol, ml_model)
    
    if result is None:
        raise HTTPException(500, "Analysis failed")
    
    # Add live quote
    result["quote"] = get_realtime_quote(symbol)
    result["ml_accuracy"] = ml_model["test_acc"] if ml_model else None
    
    return result

@app.post("/api/scan")
def scan(body: dict = None):
    """Scan a watchlist for top setups"""
    if body is None:
        body = {}
    
    symbols = body.get("symbols", [
        "THYAO", "GARAN", "AKBNK", "ASELS", "TCELL",
        "TUPRS", "FROTO", "SISE", "KCHOL", "EREGL",
        "SAHOL", "PGSUS", "BIMAS", "TOASO", "SASA",
        "KOZAL", "PETKM", "TAVHL", "VESTL", "MGROS"
    ])
    min_score = body.get("min_score", 60)
    top_n = body.get("top_n", 10)
    
    results = []
    
    def scan_one(sym):
        try:
            time.sleep(REQUEST_DELAY)
            df = fetch_data(sym)
            if df is None or len(df) < 50:
                return None
            ml_model = get_ml_model(sym, df)
            result = calculate_score(df, sym, ml_model)
            if result and result["score"] >= min_score:
                # Don't include full chart in scan results (too heavy)
                result.pop("chart", None)
                result.pop("indicators", None)
                result["quote"] = get_realtime_quote(sym)
                return result
        except Exception:
            return None
    
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = {ex.submit(scan_one, s): s for s in symbols}
        for f in as_completed(futures):
            r = f.result()
            if r:
                results.append(r)
    
    results.sort(key=lambda x: (x["score"], x["ml_prob"]), reverse=True)
    
    return {
        "results": results[:top_n],
        "total_found": len(results),
        "scanned": len(symbols),
        "timestamp": int(time.time())
    }

# =====================
# RUN
# =====================
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
