# What My Data Says About Me — and Why I Built Something Different

*A longitudinal behavioral analysis of 15 years of personal Google data.*

---

## The Idea

I've been using Google since middle school. By the time I exported my data in 2026, the numbers were stark:

- **55,843 searches**
- **19,490 YouTube watches** (via My Activity)
- **55,478 Maps lookups**
- **54,349 device access events**

All timestamped. All linkable to real moments in my life.

Most people never look at this data. I decided to actually use it.

But the project started from a specific frustration. Around 2023, my YouTube feed stopped feeling right. I'd open it with a question in mind and leave forty minutes later having watched things I didn't ask for and wouldn't remember. My watch time was going up. My genuine satisfaction wasn't. I wanted to know if the data confirmed what I felt — and whether I could fix it.

This project does three things:

1. **Builds a reusable parsing pipeline** for Google Takeout HTML/JSON/CSV exports
2. **Analyzes 15 years of behavioral patterns** — temporal rhythms, topic evolution, cross-surface journeys
3. **Builds a personal recommender** optimized for *intent satisfaction* rather than watch time

---

## What I Built Differently

Google optimizes for engagement: watch time, clicks, next-session return. That's the right objective at scale. But at the individual level, it creates a mismatch: the algorithm learns what keeps you watching, which isn't the same as what you actually wanted.

My approach was to define a satisfaction signal from *behavior*, not ratings:

> **If I searched about topic X, watched a video, and then searched *deeper* about X within the hour — that video satisfied my intent.**

This converts my cross-surface history into labeled training data with no annotation needed. The label is in the behavior.

The result is a content-based recommender that ranks videos by how well their titles align with the queries that historically led to my most genuinely engaged watches — not by what kept me on the platform the longest.

---

## Data Sources

All data exported from Google Takeout. Nothing shared with any third party. Raw files are gitignored.

| Source | Records | Coverage |
|--------|---------|----------|
| Google Search (My Activity) | 55,843 | 2011–2026 |
| Google Maps (My Activity) | 55,478 | 2014–2026 |
| YouTube (My Activity) | 19,490 | 2012–2026 |
| Device Access Log | 54,349 | 2019–2026 |
| YouTube Watch History (Takeout 5) | 17,538 | 2013–2026 |
| Google Play Store Installs | 2,600+ | 2016–2026 |

---

## Project Structure

```
.
├── src/
│   ├── parsers.py          # HTML/JSON/CSV parsers for all Takeout formats
│   ├── features.py         # Feature engineering: time, NLP, topic modeling, intent scoring
│   └── viz.py              # Reusable Plotly visualization helpers
├── notebooks/
│   ├── 00_parse_raw_data.ipynb         # Parse all exports → clean Parquet files
│   ├── 01_fifteen_years_of_me.ipynb    # Temporal EDA across all surfaces
│   ├── 02_what_i_search_for.ipynb      # NLP on 55K queries: topics & life phases
│   ├── 03_cross_surface_journeys.ipynb # Search → YouTube → Maps funnel analysis
│   └── 04_my_recommender.ipynb         # Intent-satisfaction recommender
├── config.py               # Data paths (update to match your Takeout export location)
├── requirements.txt
└── outputs/                # Plots saved here (gitignored for privacy)
```

---

## Getting Started

```bash
git clone git@github.com:kartikmunjal/behavior-analysis.git
cd behavior-analysis

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Update `config.py` with the paths to your Google Takeout exports, then run the notebooks in order:

```bash
jupyter notebook notebooks/00_parse_raw_data.ipynb
```

---

## Key Findings

*(These are illustrative of what the analysis surfaces — run the notebooks with your own data to see your results.)*

- **Life events are visible in raw query volume** — job application periods, moves, and the pandemic show up as clear spikes and valleys with no labeling needed
- **12 topic clusters** emerge from NMF topic modeling: career/ML, travel, food/restaurants, sports, finance, technology, health, entertainment, local, news/politics, housing, personal projects
- **Topic mix shifts with life phases** — "Housing & Moving" appears in tight 3-month bursts; "Career & ML" spikes before job applications; "Entertainment" share gradually declines relative to "Finance" and "Tech"
- **YouTube and Search have different temporal rhythms** — Search is distributed across the day; YouTube clusters heavily in evening hours, suggesting different psychological functions
- **23% of YouTube watches** had a follow-up search within 60 minutes — that's the satisfied-intent signal the recommender is built on
- **The personal recommender's top-20 diverges significantly from YouTube's implicit ranking** — it surfaces content I would genuinely choose, rather than what kept me watching

---

## Technical Approach

### Parsing
Google's Takeout HTML files all share the same Material Design Lite structure. A single `parse_activity_html` function handles Search, YouTube, Maps, Assistant, and more — with source-specific logic only for query extraction (decoding the `q=` URL parameter for Search).

### Topic Modeling
TF-IDF + NMF on 55K search queries. NMF was chosen over LDA because:
- Parts-based decomposition produces cleaner, more interpretable topics for short texts
- ~3× faster on this corpus size
- Works well for queries where each text naturally belongs to one theme

### Cross-Surface Stitching
For each YouTube watch event, the code looks back N minutes for preceding searches and forward N minutes for follow-up searches. This creates (search, watch, followup?) triples without requiring any external knowledge about the video content.

### Recommender
Content-based filtering using the TF-IDF vectorizer fitted on the search corpus. The "intent centroid" is the mean TF-IDF vector of all queries that preceded satisfied watches. Candidate videos are ranked by cosine similarity to this centroid — no collaborative filtering, no cold start.

---

## Privacy Note

Raw Takeout data is not included in this repository. The `data/` directory is fully gitignored. Only code and this README are committed.

---

*Kartik Munjal · 2026*
