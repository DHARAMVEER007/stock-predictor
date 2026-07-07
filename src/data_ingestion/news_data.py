"""
Pulls recent news headlines for a ticker, to be scored for sentiment
in src/features/sentiment.py using FinBERT.
"""

import requests
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config.settings import NEWSAPI_KEY


def fetch_headlines(ticker: str, company_name: str, page_size: int = 20) -> list:
    """
    Fetch recent headlines mentioning the company from NewsAPI.
    Requires NEWSAPI_KEY set in .env (free tier: https://newsapi.org).
    """
    if not NEWSAPI_KEY:
        raise ValueError("NEWSAPI_KEY not set. Add it to your .env file.")

    url = "https://newsapi.org/v2/everything"
    params = {
        "q": company_name,
        "sortBy": "publishedAt",
        "pageSize": page_size,
        "language": "en",
        "apiKey": NEWSAPI_KEY,
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    articles = response.json().get("articles", [])
    return [
        {"ticker": ticker, "title": a["title"], "published_at": a["publishedAt"]}
        for a in articles
    ]


if __name__ == "__main__":
    headlines = fetch_headlines("AAPL", "Apple")
    for h in headlines[:5]:
        print(h["published_at"], "-", h["title"])
