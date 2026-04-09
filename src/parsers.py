"""
Parsers for Google Takeout data exports.

All My Activity HTML files share the same Material Design Lite structure:
  - Each activity is wrapped in <div class="outer-cell ...">
  - Main content sits in <div class="content-cell mdl-cell--6-col ...">
  - Timestamps always follow the format: "8 Apr 2026, 11:18:14 GMT-06:00"

Usage:
    from src.parsers import parse_activity_html, parse_youtube_watch_history
    search_df = parse_activity_html(SEARCH_HTML, source="search")
"""

import json
import re
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote_plus

import pandas as pd
from bs4 import BeautifulSoup
from dateutil import parser as dateutil_parser


# Matches Google's activity timestamp format across all locale variants
_TIMESTAMP_RE = re.compile(
    r"\d{1,2}\s+\w+\s+\d{4},\s+\d{2}:\d{2}:\d{2}\s+GMT[+-]\d{1,2}:\d{2}"
)


def _parse_timestamp(text: str) -> pd.Timestamp | None:
    """Convert Google's "8 Apr 2026, 11:18:14 GMT-06:00" to UTC Timestamp."""
    match = _TIMESTAMP_RE.search(text)
    if not match:
        return None
    try:
        raw = match.group(0).replace("GMT", "").strip()
        return pd.Timestamp(dateutil_parser.parse(raw)).tz_convert("UTC")
    except Exception:
        return None


def _search_query_from_url(url: str) -> str | None:
    """Pull the raw query string out of a Google Search URL."""
    try:
        params = parse_qs(urlparse(url).query)
        q = params.get("q", params.get("query", [None]))[0]
        return unquote_plus(q) if q else None
    except Exception:
        return None


# ── Core HTML activity parser ────────────────────────────────────────────────

def parse_activity_html(filepath: Path, source: str) -> pd.DataFrame:
    """
    Parse any Google My Activity HTML export into a tidy DataFrame.

    Works for: Search, YouTube, Maps, Assistant, Discover, Gemini, etc.
    All share the same Material Design Lite template.

    Parameters
    ----------
    filepath : Path
        Path to the 'My Activity.html' file for a given product.
    source : str
        Short identifier, e.g. "search", "youtube", "maps".

    Returns
    -------
    DataFrame with columns:
        timestamp_utc, source, action, title, url, channel, raw_text
    """
    size_mb = filepath.stat().st_size / 1e6
    print(f"  Parsing {source} activity ({size_mb:.1f} MB) ...")

    with open(filepath, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "lxml")

    records = []
    for cell in soup.select("div.outer-cell"):
        content = cell.select_one(
            "div.content-cell.mdl-cell--6-col.mdl-typography--body-1"
        )
        if content is None:
            continue

        text = content.get_text(separator="\n").strip()
        ts = _parse_timestamp(text)
        if ts is None:
            continue

        links = content.find_all("a")
        first_line = text.split("\n")[0].strip()
        action = first_line.split()[0] if first_line else "Unknown"

        title = url = channel = None
        if links:
            title = links[0].get_text(strip=True)
            url = links[0].get("href", "")
        if len(links) > 1:
            channel = links[1].get_text(strip=True)

        # For Search, the meaningful data lives in the URL's q= parameter
        if source == "search" and url:
            query = _search_query_from_url(url)
            if query:
                title = query

        records.append(
            {
                "timestamp_utc": ts,
                "source": source,
                "action": action,
                "title": title,
                "url": url,
                "channel": channel,
                "raw_text": first_line[:300],
            }
        )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("timestamp_utc").reset_index(drop=True)
    print(f"    → {len(df):,} records")
    return df


# ── YouTube watch history (Takeout 5) ────────────────────────────────────────

def parse_youtube_watch_history(filepath: Path) -> pd.DataFrame:
    """
    Parse the YouTube watch-history.html from Takeout 5.

    This is structurally identical to My Activity HTML but lives in a
    separate export and contains richer video metadata (channel links).

    Returns
    -------
    DataFrame with columns:
        timestamp_utc, source, action, title, video_id, video_url,
        channel, channel_url
    """
    size_mb = filepath.stat().st_size / 1e6
    print(f"  Parsing YouTube watch history ({size_mb:.1f} MB) ...")

    with open(filepath, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "lxml")

    records = []
    for cell in soup.select("div.outer-cell"):
        content = cell.select_one(
            "div.content-cell.mdl-cell--6-col.mdl-typography--body-1"
        )
        if content is None:
            continue

        text = content.get_text(separator="\n").strip()
        ts = _parse_timestamp(text)
        if ts is None:
            continue

        links = content.find_all("a")
        title = video_url = channel = channel_url = video_id = None

        if links:
            title = links[0].get_text(strip=True)
            video_url = links[0].get("href", "")
            params = parse_qs(urlparse(video_url).query)
            video_id = params.get("v", [None])[0]
        if len(links) > 1:
            channel = links[1].get_text(strip=True)
            channel_url = links[1].get("href", "")

        records.append(
            {
                "timestamp_utc": ts,
                "source": "youtube_watch",
                "action": "Watched",
                "title": title,
                "video_id": video_id,
                "video_url": video_url,
                "channel": channel,
                "channel_url": channel_url,
            }
        )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("timestamp_utc").reset_index(drop=True)
    print(f"    → {len(df):,} records")
    return df


# ── Access log CSV ────────────────────────────────────────────────────────────

def parse_access_log(filepath: Path) -> pd.DataFrame:
    """
    Parse the Access Log CSV (54K+ device/product access events).

    Extracts device type, OS, browser, product, and timestamp.
    The User Agent field is free-form text; we regex-parse it into
    structured columns.
    """
    print(f"  Parsing access log ({filepath.stat().st_size / 1e6:.1f} MB) ...")

    df = pd.read_csv(filepath)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"activity_timestamp": "timestamp_utc"})
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    ua = df["user_agent_string"].fillna("")
    df["device_type"] = ua.str.extract(r"Device Type\s*:\s*(\w+)", expand=False)
    df["os"]          = ua.str.extract(r"Os\s*:\s*([\w_]+)", expand=False)
    df["browser"]     = ua.str.extract(r"App\s*:\s*([\w\s]+?)(?:\.|,|$)", expand=False).str.strip()
    df["app_version"] = ua.str.extract(r"App Version\s*:\s*([\d.]+)", expand=False)

    df = df.sort_values("timestamp_utc").reset_index(drop=True)
    print(f"    → {len(df):,} records")
    return df


# ── Google Play Store installs ────────────────────────────────────────────────

def parse_play_store_installs(filepath: Path) -> pd.DataFrame:
    """
    Parse Google Play Store install history JSON.

    Returns one row per app with first-install and last-update timestamps.
    """
    print("  Parsing Play Store installs ...")

    with open(filepath, "r", encoding="utf-8") as f:
        raw = json.load(f)

    records = []
    for item in raw:
        inst = item.get("install", {})
        doc  = inst.get("doc", {})
        records.append(
            {
                "app_name":      doc.get("title"),
                "document_type": doc.get("documentType"),
                "first_install": pd.to_datetime(inst.get("firstInstallationTime"), utc=True, errors="coerce"),
                "last_update":   pd.to_datetime(inst.get("lastUpdateTime"),        utc=True, errors="coerce"),
            }
        )

    df = pd.DataFrame(records).dropna(subset=["first_install"])
    df = df.sort_values("first_install").reset_index(drop=True)
    print(f"    → {len(df):,} apps")
    return df


# ── Unified event log builder ─────────────────────────────────────────────────

def build_unified_events(*dfs: pd.DataFrame) -> pd.DataFrame:
    """
    Concatenate multiple parsed DataFrames into a single unified event log.

    Normalises to common columns: [timestamp_utc, source, action, title, url]
    """
    common = ["timestamp_utc", "source", "action", "title", "url"]
    pieces = []
    for df in dfs:
        available = [c for c in common if c in df.columns]
        pieces.append(df[available].assign(**{c: None for c in common if c not in available}))

    unified = pd.concat(pieces, ignore_index=True)
    unified = unified.sort_values("timestamp_utc").reset_index(drop=True)
    return unified
