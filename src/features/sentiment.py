"""
Scores news headlines for financial sentiment using FinBERT
(a BERT model fine-tuned on financial text — understands terms like
"beats earnings" or "misses guidance" far better than generic sentiment models).
"""

from transformers import BertTokenizer, BertForSequenceClassification
import torch
import pandas as pd

_MODEL_NAME = "yiyanghkust/finbert-tone"
_tokenizer = None
_model = None


def _load_model():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = BertTokenizer.from_pretrained(_MODEL_NAME)
        _model = BertForSequenceClassification.from_pretrained(_MODEL_NAME)
        _model.eval()
    return _tokenizer, _model


def score_headline(text: str) -> dict:
    """Returns sentiment label and confidence for a single headline."""
    tokenizer, model = _load_model()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
    labels = ["neutral", "positive", "negative"]  # FinBERT-tone label order
    idx = torch.argmax(probs).item()
    return {"label": labels[idx], "confidence": probs[idx].item()}


def score_headlines_df(headlines: list) -> pd.DataFrame:
    """Scores a list of headline dicts (from news_data.fetch_headlines) and
    returns a DataFrame with sentiment columns attached."""
    rows = []
    for h in headlines:
        result = score_headline(h["title"])
        rows.append({**h, **result})
    return pd.DataFrame(rows)


def daily_sentiment_score(sentiment_df: pd.DataFrame) -> float:
    """
    Collapses a set of scored headlines into a single daily score from -1 to 1:
    positive sentiment counts as +confidence, negative as -confidence, neutral as 0.
    """
    def to_signed(row):
        if row["label"] == "positive":
            return row["confidence"]
        elif row["label"] == "negative":
            return -row["confidence"]
        return 0.0

    if sentiment_df.empty:
        return 0.0
    return sentiment_df.apply(to_signed, axis=1).mean()


if __name__ == "__main__":
    print(score_headline("Apple beats earnings expectations, raises guidance"))
    print(score_headline("Company misses revenue targets amid weak demand"))
