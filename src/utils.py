"""Utility functions for the stock analysis app."""
from typing import List, Tuple
import json
from pathlib import Path

# Common NSE stocks for autocomplete
NSE_STOCKS = {
    "RELIANCE": "Reliance Industries",
    "TCS": "Tata Consultancy Services",
    "HDFCBANK": "HDFC Bank",
    "INFY": "Infosys",
    "ICICIBANK": "ICICI Bank",
    "HINDUNILVR": "Hindustan Unilever",
    "SBIN": "State Bank of India",
    "BHARTIARTL": "Bharti Airtel",
    "ITC": "ITC Limited",
    "KOTAKBANK": "Kotak Mahindra Bank",
    "LT": "Larsen & Toubro",
    "AXISBANK": "Axis Bank",
    "ASIANPAINT": "Asian Paints",
    "MARUTI": "Maruti Suzuki",
    "TITAN": "Titan Company",
    "SUNPHARMA": "Sun Pharma",
    "ULTRACEMCO": "UltraTech Cement",
    "BAJFINANCE": "Bajaj Finance",
    "WIPRO": "Wipro",
    "HCLTECH": "HCL Technologies",
    "ONGC": "Oil & Natural Gas Corp",
    "NTPC": "NTPC Limited",
    "POWERGRID": "Power Grid Corp",
    "TATAMOTORS": "Tata Motors",
    "TATASTEEL": "Tata Steel",
    "JSWSTEEL": "JSW Steel",
    "TECHM": "Tech Mahindra",
    "ADANIENT": "Adani Enterprises",
    "ADANIPORTS": "Adani Ports",
    "COALINDIA": "Coal India",
    "BPCL": "Bharat Petroleum",
    "GRASIM": "Grasim Industries",
    "CIPLA": "Cipla",
    "DRREDDY": "Dr. Reddy's Labs",
    "DIVISLAB": "Divi's Laboratories",
    "EICHERMOT": "Eicher Motors",
    "BAJAJFINSV": "Bajaj Finserv",
    "HEROMOTOCO": "Hero MotoCorp",
    "BRITANNIA": "Britannia Industries",
    "NESTLEIND": "Nestle India",
    "APOLLOHOSP": "Apollo Hospitals",
    "HINDALCO": "Hindalco Industries",
    "INDUSINDBK": "IndusInd Bank",
    "SBILIFE": "SBI Life Insurance",
    "HDFCLIFE": "HDFC Life Insurance",
    "TATACONSUM": "Tata Consumer Products",
    "M&M": "Mahindra & Mahindra",
    "BAJAJ-AUTO": "Bajaj Auto",
    "UPL": "UPL Limited",
}


def get_nse_symbol(symbol: str) -> str:
    """Convert symbol to NSE format (append .NS)."""
    symbol = symbol.upper().strip()
    if not symbol.endswith(".NS"):
        return f"{symbol}.NS"
    return symbol


def search_stocks(query: str) -> List[Tuple[str, str]]:
    """Search stocks by symbol or name."""
    query = query.upper().strip()
    results = []
    for symbol, name in NSE_STOCKS.items():
        if query in symbol or query in name.upper():
            results.append((symbol, name))
    return results[:10]


def format_currency(value: float) -> str:
    """Format value as Indian currency."""
    if value >= 10000000:  # 1 Crore
        return f"₹{value/10000000:.2f} Cr"
    elif value >= 100000:  # 1 Lakh
        return f"₹{value/100000:.2f} L"
    else:
        return f"₹{value:,.2f}"


def format_change(change: float, change_pct: float) -> Tuple[str, str]:
    """Format price change with color indicator."""
    if change >= 0:
        return f"+₹{change:.2f} (+{change_pct:.2f}%)", "green"
    else:
        return f"₹{change:.2f} ({change_pct:.2f}%)", "red"
