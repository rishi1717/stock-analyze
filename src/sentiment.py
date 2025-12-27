"""News fetching and sentiment analysis."""
from typing import List
import feedparser
import requests
from bs4 import BeautifulSoup
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from datetime import datetime
from urllib.parse import quote


def fetch_google_news(query: str, num_articles: int = 10) -> List[dict]:
    """
    Fetch news from Google News RSS.

    Args:
        query: Search query (stock name or symbol)
        num_articles: Number of articles to fetch
    """
    try:
        encoded_query = quote(f"{query} stock NSE India")
        url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"

        feed = feedparser.parse(url)
        articles = []

        for entry in feed.entries[:num_articles]:
            articles.append({
                "title": entry.get("title", ""),
                "link": entry.get("link", ""),
                "published": entry.get("published", ""),
                "source": entry.get("source", {}).get("title", "Unknown"),
            })

        return articles
    except Exception as e:
        print(f"Error fetching Google News: {e}")
        return []


def fetch_economic_times_news(symbol: str) -> List[dict]:
    """
    Fetch news from Economic Times (backup source).
    """
    try:
        url = f"https://economictimes.indiatimes.com/topic/{symbol}"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        response = requests.get(url, headers=headers, timeout=10)

        if response.status_code != 200:
            return []

        soup = BeautifulSoup(response.text, "html.parser")
        articles = []

        headlines = soup.find_all("a", class_="heading", limit=10)
        for headline in headlines:
            articles.append({
                "title": headline.get_text(strip=True),
                "link": "https://economictimes.indiatimes.com" + headline.get("href", ""),
                "source": "Economic Times",
            })

        return articles
    except Exception as e:
        print(f"Error fetching ET news: {e}")
        return []


def analyze_sentiment(text: str) -> dict:
    """
    Analyze sentiment of text using VADER.

    Returns dict with compound score and label.
    """
    analyzer = SentimentIntensityAnalyzer()
    scores = analyzer.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "compound": compound,
        "positive": scores["pos"],
        "negative": scores["neg"],
        "neutral": scores["neu"],
        "label": label,
    }


def get_news_with_sentiment(symbol: str, company_name: str = "") -> List[dict]:
    """
    Fetch news and analyze sentiment for each article.

    Args:
        symbol: Stock symbol
        company_name: Full company name for better search results
    """
    search_query = company_name if company_name else symbol
    articles = fetch_google_news(search_query)

    if not articles:
        articles = fetch_economic_times_news(symbol)

    for article in articles:
        sentiment = analyze_sentiment(article["title"])
        article["sentiment"] = sentiment

    return articles


def calculate_overall_sentiment(articles: List[dict]) -> dict:
    """
    Calculate overall sentiment from multiple articles.
    """
    if not articles:
        return {
            "score": 0,
            "label": "No Data",
            "positive_count": 0,
            "negative_count": 0,
            "neutral_count": 0,
        }

    total_compound = 0
    positive_count = 0
    negative_count = 0
    neutral_count = 0

    for article in articles:
        sentiment = article.get("sentiment", {})
        total_compound += sentiment.get("compound", 0)

        label = sentiment.get("label", "Neutral")
        if label == "Positive":
            positive_count += 1
        elif label == "Negative":
            negative_count += 1
        else:
            neutral_count += 1

    avg_compound = total_compound / len(articles)

    if avg_compound >= 0.15:
        overall_label = "Very Positive"
    elif avg_compound >= 0.05:
        overall_label = "Positive"
    elif avg_compound <= -0.15:
        overall_label = "Very Negative"
    elif avg_compound <= -0.05:
        overall_label = "Negative"
    else:
        overall_label = "Neutral"

    # Convert to 0-100 scale
    sentiment_score = ((avg_compound + 1) / 2) * 100

    return {
        "score": sentiment_score,
        "compound": avg_compound,
        "label": overall_label,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "neutral_count": neutral_count,
        "total_articles": len(articles),
    }
