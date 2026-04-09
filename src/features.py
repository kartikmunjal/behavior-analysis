"""
Feature engineering for behavioral analysis.

Provides:
  - Time-based feature extraction (hour, day, period-of-day, etc.)
  - Text cleaning tuned for search queries (removes Google-specific noise)
  - Topic modelling via TF-IDF + NMF (no heavy model downloads required)
  - Cross-surface session stitching (search → YouTube within a time window)
  - Intent-satisfaction scoring (the core signal for the personal recommender)
"""

import re
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ── Stopwords ─────────────────────────────────────────────────────────────────
# Extends standard English stopwords with Google-ecosystem noise terms.
_STOPWORDS = frozenset(
    [
        # Standard
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "was", "are", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "this", "that", "these", "those",
        "i", "me", "my", "we", "you", "he", "she", "it", "they", "what",
        "how", "when", "where", "why", "who", "which", "your", "our",
        # Google-ecosystem noise
        "google", "com", "www", "http", "https", "youtube", "search",
        "near", "best", "top", "vs", "reddit", "wiki", "wikipedia",
        "review", "reviews", "2024", "2025", "2026",
    ]
)


# ── Time features ─────────────────────────────────────────────────────────────

_PERIOD_BINS   = [-1, 5, 11, 16, 20, 23]
_PERIOD_LABELS = ["Night", "Morning", "Afternoon", "Evening", "Late Night"]


def add_time_features(df: pd.DataFrame, ts_col: str = "timestamp_utc") -> pd.DataFrame:
    """
    Add granular time columns derived from a UTC timestamp column.

    New columns: year, month, day_of_week, hour, period_of_day,
                 year_month (Period), year_week (Period), is_weekend
    """
    df = df.copy()
    ts = df[ts_col]

    df["year"]         = ts.dt.year
    df["month"]        = ts.dt.month
    df["day_of_week"]  = ts.dt.day_name()
    df["hour"]         = ts.dt.hour
    df["is_weekend"]   = ts.dt.dayofweek >= 5
    df["period_of_day"] = pd.cut(df["hour"], bins=_PERIOD_BINS, labels=_PERIOD_LABELS)
    df["year_month"]   = ts.dt.to_period("M")
    df["year_week"]    = ts.dt.to_period("W")

    return df


# ── Text normalisation ────────────────────────────────────────────────────────

def clean_query(text: str) -> str:
    """
    Normalise a search query for NLP:
      - Lowercase
      - Strip punctuation and digits
      - Remove stopwords and single-character tokens
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in _STOPWORDS and len(w) > 2]
    return " ".join(tokens)


# ── Topic modelling ───────────────────────────────────────────────────────────

class TopicModel(NamedTuple):
    doc_topics:   pd.DataFrame   # (n_docs,) dominant_topic + topic_* weights
    topic_words:  pd.DataFrame   # topic_id, label, top_words
    topic_labels: list[str]      # short labels for plotting
    vectorizer:   TfidfVectorizer
    nmf:          NMF


def fit_topic_model(
    texts: pd.Series,
    n_topics: int = 12,
    n_top_words: int = 8,
    max_features: int = 6_000,
) -> TopicModel:
    """
    Fit a TF-IDF + NMF topic model on a series of text strings.

    Why NMF over LDA?
      - Faster on large corpora
      - Parts-based decomposition → cleaner, more interpretable topics
      - Works well with short texts (search queries)

    Returns a TopicModel namedtuple with everything needed for inference
    and visualisation.
    """
    cleaned = texts.apply(clean_query)
    non_empty_mask = cleaned.str.len() > 0

    vec = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.80,
        sublinear_tf=True,
    )
    tfidf = vec.fit_transform(cleaned[non_empty_mask])

    nmf_model = NMF(n_components=n_topics, random_state=42, max_iter=500, l1_ratio=0.1)
    W = nmf_model.fit_transform(tfidf)   # document × topic weights
    H = nmf_model.components_            # topic × word weights

    feature_names = vec.get_feature_names_out()

    # Build per-topic word summary
    topic_rows = []
    topic_labels = []
    for i, row in enumerate(H):
        top_idx = row.argsort()[-n_top_words:][::-1]
        words = [feature_names[j] for j in top_idx]
        label = " | ".join(words[:3])
        topic_rows.append({"topic_id": i, "label": label, "top_words": words})
        topic_labels.append(label)
    topic_words_df = pd.DataFrame(topic_rows)

    # Build per-document weight matrix
    doc_weights = pd.DataFrame(
        W,
        columns=[f"topic_{i}" for i in range(n_topics)],
        index=texts[non_empty_mask].index,
    )
    doc_weights["dominant_topic"] = W.argmax(axis=1)

    return TopicModel(
        doc_topics=doc_weights,
        topic_words=topic_words_df,
        topic_labels=topic_labels,
        vectorizer=vec,
        nmf=nmf_model,
    )


def assign_topics(model: TopicModel, texts: pd.Series) -> pd.DataFrame:
    """
    Apply a fitted TopicModel to new texts (e.g., video titles).
    Returns a DataFrame with dominant_topic and topic weight columns.
    """
    cleaned = texts.apply(clean_query)
    tfidf   = model.vectorizer.transform(cleaned)
    W       = model.nmf.transform(tfidf)
    df      = pd.DataFrame(W, columns=[f"topic_{i}" for i in range(W.shape[1])], index=texts.index)
    df["dominant_topic"] = W.argmax(axis=1)
    return df


# ── Cross-surface session stitching ───────────────────────────────────────────

def find_cross_surface_pairs(
    search_df: pd.DataFrame,
    watch_df: pd.DataFrame,
    pre_window_min: int = 60,
    post_window_min: int = 60,
) -> pd.DataFrame:
    """
    Stitch search and YouTube watch events into (search, watch) pairs.

    For every YouTube watch event, we look back `pre_window_min` minutes
    for preceding searches (the "intent" signal) and forward `post_window_min`
    minutes for follow-up searches (the "satisfaction" signal).

    Parameters
    ----------
    search_df : DataFrame with columns [timestamp_utc, title] (search queries)
    watch_df  : DataFrame with columns [timestamp_utc, title, channel, video_id]
    pre_window_min  : how far back to look for a preceding search
    post_window_min : how far forward to look for a follow-up search

    Returns
    -------
    DataFrame with one row per (search → watch) pair, including
    whether a follow-up search occurred.
    """
    s = search_df[["timestamp_utc", "title"]].rename(
        columns={"timestamp_utc": "search_time", "title": "search_query"}
    )
    w = watch_df[["timestamp_utc", "title", "channel", "video_id"]].rename(
        columns={"timestamp_utc": "watch_time", "title": "watch_title"}
    )

    pairs = []
    for _, watch in w.iterrows():
        wt = watch["watch_time"]

        # Searches within `pre_window_min` before the watch
        pre_searches = s[
            (s["search_time"] >= wt - pd.Timedelta(minutes=pre_window_min))
            & (s["search_time"] <= wt)
        ]

        # Searches within `post_window_min` after the watch (satisfaction proxy)
        post_searches = s[
            (s["search_time"] > wt)
            & (s["search_time"] <= wt + pd.Timedelta(minutes=post_window_min))
        ]
        has_followup = len(post_searches) > 0
        followup_query = post_searches["search_query"].iloc[0] if has_followup else None

        for _, srch in pre_searches.iterrows():
            pairs.append(
                {
                    "search_time":    srch["search_time"],
                    "search_query":   srch["search_query"],
                    "watch_time":     wt,
                    "watch_title":    watch["watch_title"],
                    "channel":        watch["channel"],
                    "video_id":       watch["video_id"],
                    "lag_minutes":    (wt - srch["search_time"]).total_seconds() / 60,
                    "has_followup":   has_followup,
                    "followup_query": followup_query,
                }
            )

    return pd.DataFrame(pairs)


# ── Intent satisfaction scoring ───────────────────────────────────────────────

def score_video_satisfaction(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a per-video intent-satisfaction score from cross-surface pairs.

    Score = fraction of times a video was preceded by a search AND followed
    by a deeper search (our proxy for "this video genuinely satisfied curiosity").

    Videos seen only once get a prior of 0.5 (neutral, not penalised).

    Returns a DataFrame indexed by video_id with columns:
        watch_count, satisfied_count, satisfaction_rate, satisfaction_score
    """
    if pairs_df.empty:
        return pd.DataFrame()

    grp = pairs_df.groupby("video_id").agg(
        watch_title=("watch_title", "first"),
        channel=("channel", "first"),
        watch_count=("watch_time", "count"),
        satisfied_count=("has_followup", "sum"),
    ).reset_index()

    # Bayesian-smoothed satisfaction rate (beta distribution, prior α=β=2)
    alpha, beta = 2, 2
    grp["satisfaction_score"] = (
        (grp["satisfied_count"] + alpha)
        / (grp["watch_count"] + alpha + beta)
    )
    grp["satisfaction_rate"] = grp["satisfied_count"] / grp["watch_count"]

    return grp.sort_values("satisfaction_score", ascending=False).reset_index(drop=True)


def recommend_by_intent(
    candidate_titles: pd.Series,
    satisfied_queries: pd.Series,
    model: TopicModel,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Rank candidate video titles by their semantic alignment with
    queries that historically led to satisfying watches.

    This is a content-based recommender that replaces watch-time
    optimisation with intent-satisfaction optimisation.

    Parameters
    ----------
    candidate_titles  : Series of video titles to rank
    satisfied_queries : Series of search queries that preceded satisfied watches
    model             : Fitted TopicModel (used for consistent vectorisation)
    top_n             : Number of top recommendations to return

    Returns
    -------
    DataFrame of top_n candidates ranked by intent_alignment_score
    """
    # Re-use the fitted TF-IDF vectorizer for consistent embedding space
    vec = model.vectorizer

    candidate_vecs = vec.transform(candidate_titles.apply(clean_query))
    satisfied_vecs  = vec.transform(satisfied_queries.apply(clean_query))

    # Mean vector of satisfied queries (the "intent centroid")
    intent_centroid = satisfied_vecs.mean(axis=0)

    scores = cosine_similarity(candidate_vecs, intent_centroid).flatten()

    result = pd.DataFrame(
        {"title": candidate_titles.values, "intent_alignment_score": scores},
        index=candidate_titles.index,
    )
    return result.nlargest(top_n, "intent_alignment_score").reset_index(drop=True)
