"""
Configuration — update TAKEOUT_2_DIR and TAKEOUT_5_DIR to point at your
own Google Takeout export directories before running any notebooks.
"""
from pathlib import Path

# ── Raw export locations (update these) ──────────────────────────────────────
TAKEOUT_2_DIR = Path("/Users/kartikmunjal/Downloads/Takeout 2")
TAKEOUT_5_DIR = Path("/Users/kartikmunjal/Downloads/Takeout 5")

# ── Derived paths (no need to change) ────────────────────────────────────────
REPO_DIR      = Path(__file__).parent
DATA_DIR      = REPO_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR   = REPO_DIR / "outputs"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Raw source files ──────────────────────────────────────────────────────────
SEARCH_HTML        = TAKEOUT_2_DIR / "My Activity/Search/My Activity.html"
YOUTUBE_HTML       = TAKEOUT_2_DIR / "My Activity/YouTube/My Activity.html"
MAPS_HTML          = TAKEOUT_2_DIR / "My Activity/Maps/My Activity.html"
ASSISTANT_HTML     = TAKEOUT_2_DIR / "My Activity/Assistant/My Activity.html"
DISCOVER_HTML      = TAKEOUT_2_DIR / "My Activity/Discover/My Activity.html"

WATCH_HISTORY_HTML = TAKEOUT_5_DIR / "YouTube and YouTube Music/history/watch-history.html"
YT_SEARCH_HTML     = TAKEOUT_5_DIR / "YouTube and YouTube Music/history/search-history.html"

ACCESS_LOG_CSV     = TAKEOUT_2_DIR / "Access log activity/Activities \u2013 A list of Google services accessed by.csv"
PLAY_STORE_JSON    = TAKEOUT_2_DIR / "Google Play Store/Installs.json"
CALENDAR_ICS       = TAKEOUT_2_DIR / "Calendar/kartikmunjal19@gmail.com.ics"

# ── Processed outputs ─────────────────────────────────────────────────────────
UNIFIED_EVENTS_PARQUET = PROCESSED_DIR / "unified_events.parquet"
SEARCH_PARQUET         = PROCESSED_DIR / "search.parquet"
YOUTUBE_PARQUET        = PROCESSED_DIR / "youtube.parquet"
MAPS_PARQUET           = PROCESSED_DIR / "maps.parquet"
ACCESS_LOG_PARQUET     = PROCESSED_DIR / "access_log.parquet"
WATCH_HISTORY_PARQUET  = PROCESSED_DIR / "watch_history.parquet"
TOPICS_PARQUET         = PROCESSED_DIR / "search_topics.parquet"
CROSS_SURFACE_PARQUET  = PROCESSED_DIR / "cross_surface_pairs.parquet"
