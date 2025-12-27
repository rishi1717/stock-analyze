"""Technical analysis indicators."""
from typing import List, Tuple
import pandas as pd
import numpy as np


def calculate_sma(data: pd.DataFrame, periods: List[int] = [20, 50, 200]) -> pd.DataFrame:
    """Calculate Simple Moving Averages."""
    df = data.copy()
    for period in periods:
        df[f"sma_{period}"] = df["close"].rolling(window=period).mean()
    return df


def calculate_ema(data: pd.DataFrame, periods: List[int] = [12, 26]) -> pd.DataFrame:
    """Calculate Exponential Moving Averages."""
    df = data.copy()
    for period in periods:
        df[f"ema_{period}"] = df["close"].ewm(span=period, adjust=False).mean()
    return df


def calculate_rsi(data: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Calculate Relative Strength Index."""
    df = data.copy()
    delta = df["close"].diff()

    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))

    return df


def calculate_macd(data: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """Calculate MACD (Moving Average Convergence Divergence)."""
    df = data.copy()

    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()

    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=signal, adjust=False).mean()
    df["macd_histogram"] = df["macd"] - df["macd_signal"]

    return df


def calculate_bollinger_bands(data: pd.DataFrame, period: int = 20, std_dev: int = 2) -> pd.DataFrame:
    """Calculate Bollinger Bands."""
    df = data.copy()

    df["bb_middle"] = df["close"].rolling(window=period).mean()
    rolling_std = df["close"].rolling(window=period).std()

    df["bb_upper"] = df["bb_middle"] + (rolling_std * std_dev)
    df["bb_lower"] = df["bb_middle"] - (rolling_std * std_dev)
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]

    return df


def calculate_volume_indicators(data: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """Calculate volume-based indicators."""
    df = data.copy()

    df["volume_sma"] = df["volume"].rolling(window=period).mean()
    df["volume_ratio"] = df["volume"] / df["volume_sma"]

    return df


def calculate_support_resistance(data: pd.DataFrame, window: int = 20) -> dict:
    """Calculate support and resistance levels."""
    recent = data.tail(window)

    support = recent["low"].min()
    resistance = recent["high"].max()

    pivot = (recent["high"].iloc[-1] + recent["low"].iloc[-1] + recent["close"].iloc[-1]) / 3
    r1 = 2 * pivot - recent["low"].iloc[-1]
    s1 = 2 * pivot - recent["high"].iloc[-1]

    return {
        "support": support,
        "resistance": resistance,
        "pivot": pivot,
        "r1": r1,
        "s1": s1,
    }


def calculate_all_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate all technical indicators."""
    df = data.copy()

    df = calculate_sma(df)
    df = calculate_ema(df)
    df = calculate_rsi(df)
    df = calculate_macd(df)
    df = calculate_bollinger_bands(df)
    df = calculate_volume_indicators(df)

    return df


def get_technical_signals(data: pd.DataFrame) -> dict:
    """
    Analyze technical indicators and return signals.

    Returns dict with signal name, value, and interpretation.
    """
    if data.empty or len(data) < 200:
        return {}

    latest = data.iloc[-1]
    signals = {}

    # RSI Signal
    rsi = latest.get("rsi", 50)
    if rsi > 70:
        signals["rsi"] = {"value": rsi, "signal": "Overbought", "score": -1}
    elif rsi < 30:
        signals["rsi"] = {"value": rsi, "signal": "Oversold", "score": 1}
    else:
        signals["rsi"] = {"value": rsi, "signal": "Neutral", "score": 0}

    # MACD Signal
    macd = latest.get("macd", 0)
    macd_signal = latest.get("macd_signal", 0)
    if macd > macd_signal:
        signals["macd"] = {"value": macd, "signal": "Bullish", "score": 1}
    else:
        signals["macd"] = {"value": macd, "signal": "Bearish", "score": -1}

    # Moving Average Signal (Price vs SMA 50)
    price = latest["close"]
    sma_50 = latest.get("sma_50", price)
    sma_200 = latest.get("sma_200", price)

    if price > sma_50 > sma_200:
        signals["trend"] = {"value": "Uptrend", "signal": "Strong Bullish", "score": 2}
    elif price > sma_50:
        signals["trend"] = {"value": "Above SMA50", "signal": "Bullish", "score": 1}
    elif price < sma_50 < sma_200:
        signals["trend"] = {"value": "Downtrend", "signal": "Strong Bearish", "score": -2}
    else:
        signals["trend"] = {"value": "Below SMA50", "signal": "Bearish", "score": -1}

    # Bollinger Bands Signal
    bb_upper = latest.get("bb_upper", price * 1.1)
    bb_lower = latest.get("bb_lower", price * 0.9)

    if price >= bb_upper:
        signals["bollinger"] = {"value": "Upper Band", "signal": "Overbought", "score": -1}
    elif price <= bb_lower:
        signals["bollinger"] = {"value": "Lower Band", "signal": "Oversold", "score": 1}
    else:
        signals["bollinger"] = {"value": "Middle", "signal": "Neutral", "score": 0}

    # Volume Signal
    volume_ratio = latest.get("volume_ratio", 1)
    if volume_ratio > 1.5:
        signals["volume"] = {"value": f"{volume_ratio:.2f}x avg", "signal": "High Volume", "score": 1}
    elif volume_ratio < 0.5:
        signals["volume"] = {"value": f"{volume_ratio:.2f}x avg", "signal": "Low Volume", "score": -1}
    else:
        signals["volume"] = {"value": f"{volume_ratio:.2f}x avg", "signal": "Normal", "score": 0}

    return signals


def calculate_technical_score(signals: dict) -> Tuple[float, str]:
    """
    Calculate overall technical score from signals.

    Returns (score_percentage, recommendation)
    """
    if not signals:
        return 50, "Insufficient Data"

    total_score = sum(s["score"] for s in signals.values())
    max_score = len(signals) * 2  # Max possible score
    min_score = -max_score

    # Normalize to 0-100
    normalized = ((total_score - min_score) / (max_score - min_score)) * 100

    if normalized >= 70:
        recommendation = "Strong Buy"
    elif normalized >= 55:
        recommendation = "Buy"
    elif normalized >= 45:
        recommendation = "Hold"
    elif normalized >= 30:
        recommendation = "Sell"
    else:
        recommendation = "Strong Sell"

    return normalized, recommendation
