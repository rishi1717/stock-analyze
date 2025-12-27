"""Fetch stock data from Yahoo Finance."""
from typing import Optional
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
from .utils import get_nse_symbol


def get_stock_info(symbol: str) -> Optional[dict]:
    """Get basic stock information."""
    try:
        ticker = yf.Ticker(get_nse_symbol(symbol))
        info = ticker.info

        return {
            "symbol": symbol.upper(),
            "name": info.get("longName", info.get("shortName", symbol)),
            "current_price": info.get("currentPrice", info.get("regularMarketPrice", 0)),
            "previous_close": info.get("previousClose", 0),
            "open": info.get("open", info.get("regularMarketOpen", 0)),
            "day_high": info.get("dayHigh", info.get("regularMarketDayHigh", 0)),
            "day_low": info.get("dayLow", info.get("regularMarketDayLow", 0)),
            "volume": info.get("volume", info.get("regularMarketVolume", 0)),
            "market_cap": info.get("marketCap", 0),
            "pe_ratio": info.get("trailingPE", 0),
            "52_week_high": info.get("fiftyTwoWeekHigh", 0),
            "52_week_low": info.get("fiftyTwoWeekLow", 0),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
        }
    except Exception as e:
        print(f"Error fetching stock info: {e}")
        return None


def get_historical_data(symbol: str, period: str = "5y") -> Optional[pd.DataFrame]:
    """
    Get historical price data.

    Args:
        symbol: Stock symbol
        period: Data period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, max)
    """
    try:
        ticker = yf.Ticker(get_nse_symbol(symbol))
        df = ticker.history(period=period)

        if df.empty:
            return None

        df = df.reset_index()
        df.columns = [col.lower().replace(" ", "_") for col in df.columns]
        return df
    except Exception as e:
        print(f"Error fetching historical data: {e}")
        return None


def get_stock_data_for_prediction(symbol: str, years: int = 5) -> Optional[pd.DataFrame]:
    """
    Get historical data formatted for Prophet prediction.

    Returns DataFrame with 'ds' (date) and 'y' (price) columns.
    """
    try:
        ticker = yf.Ticker(get_nse_symbol(symbol))
        end_date = datetime.now()
        start_date = end_date - timedelta(days=years * 365)

        df = ticker.history(start=start_date, end=end_date)

        if df.empty:
            return None

        df = df.reset_index()
        prophet_df = pd.DataFrame({
            "ds": pd.to_datetime(df["Date"]).dt.tz_localize(None),
            "y": df["Close"]
        })

        return prophet_df
    except Exception as e:
        print(f"Error fetching prediction data: {e}")
        return None


def validate_symbol(symbol: str) -> bool:
    """Check if a symbol is valid and has data."""
    try:
        ticker = yf.Ticker(get_nse_symbol(symbol))
        hist = ticker.history(period="5d")
        return not hist.empty
    except:
        return False
