"""Search history management."""
from typing import List
import json
from pathlib import Path
from datetime import datetime

HISTORY_FILE = Path(__file__).parent.parent / "data" / "history.json"
MAX_HISTORY = 20


def load_history() -> List[dict]:
    """Load search history from file."""
    try:
        if HISTORY_FILE.exists():
            with open(HISTORY_FILE, "r") as f:
                return json.load(f)
    except (json.JSONDecodeError, IOError):
        pass
    return []


def save_history(history: List[dict]) -> None:
    """Save search history to file."""
    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_FILE, "w") as f:
            json.dump(history, f, indent=2, default=str)
    except IOError as e:
        print(f"Error saving history: {e}")


def add_to_history(
    symbol: str,
    name: str,
    price: float,
    technical_score: float = 0,
    sentiment_score: float = 0,
) -> None:
    """Add a stock to search history."""
    history = load_history()

    # Remove existing entry for same symbol
    history = [h for h in history if h.get("symbol") != symbol]

    # Add new entry at beginning
    history.insert(0, {
        "symbol": symbol,
        "name": name,
        "price": price,
        "technical_score": technical_score,
        "sentiment_score": sentiment_score,
        "timestamp": datetime.now().isoformat(),
    })

    # Keep only recent entries
    history = history[:MAX_HISTORY]

    save_history(history)


def get_history() -> List[dict]:
    """Get search history."""
    return load_history()


def clear_history() -> None:
    """Clear all search history."""
    save_history([])


def remove_from_history(symbol: str) -> None:
    """Remove a specific stock from history."""
    history = load_history()
    history = [h for h in history if h.get("symbol") != symbol]
    save_history(history)
