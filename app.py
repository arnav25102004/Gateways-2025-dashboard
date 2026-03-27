"""GATEWAYS-2025 - National Level Fest Dashboard."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import os
import json
import re
from urllib.request import urlopen

import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer


st.set_page_config(
    page_title="GATEWAYS-2025 Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


STRANGER_CSS = """
<style>
* {
    font-family: Arial, sans-serif !important;
}

/* Root variables */
:root {
    --st-bg:           #0a0a0f;
    --st-card-bg:      #111119;
    --st-card-border:  #1e1e2e;
    --st-accent-red:   #e50914;
    --st-accent-glow:  #ff1744;
    --st-neon-pink:    #ff006e;
    --st-neon-blue:    #00d4ff;
    --st-neon-purple:  #9d4edd;
    --st-text-primary: #e8e6e3;
    --st-text-muted:   #8a8a9a;
    --st-gold:         #ffd700;
}

/* â”€â”€ Global background â”€â”€ */
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background: linear-gradient(180deg, #050508 0%, #0a0a14 30%, #0d0d1a 70%, #0a0a14 100%) !important;
    color: var(--st-text-primary) !important;
}

/* â”€â”€ Sidebar â”€â”€ */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0a12 0%, #111120 100%) !important;
    border-right: 1px solid var(--st-accent-red) !important;
    box-shadow: 2px 0 20px rgba(229, 9, 20, 0.15) !important;
}
[data-testid="stSidebar"] * {
    color: var(--st-text-primary) !important;
}

/* â”€â”€ Tabs â”€â”€ */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(15, 15, 25, 0.8) !important;
    border-radius: 12px;
    padding: 6px;
    border: 1px solid var(--st-card-border);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: var(--st-text-muted) !important;
    font-size: 0.8rem !important;
    letter-spacing: 1px;
    padding: 10px 20px !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(229, 9, 20, 0.25), rgba(157, 78, 221, 0.2)) !important;
    color: var(--st-accent-glow) !important;
    border: 1px solid var(--st-accent-red) !important;
    box-shadow: 0 0 15px rgba(229, 9, 20, 0.3) !important;
}

/* â”€â”€ Metric cards â”€â”€ */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #111119 0%, #161625 100%) !important;
    border: 1px solid var(--st-card-border) !important;
    border-radius: 16px !important;
    padding: 20px 24px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.03) !important;
}
[data-testid="stMetricLabel"] {
    font-family: 'Arial', sans-serif !important;
    font-size: 0.7rem !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    color: var(--st-text-muted) !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Arial', serif !important;
    font-weight: 900 !important;
    font-size: 2rem !important;
    background: linear-gradient(135deg, var(--st-accent-glow), var(--st-neon-purple)) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
}

/* â”€â”€ Plotly chart wrappers â”€â”€ */
[data-testid="stPlotlyChart"] {
    background: var(--st-card-bg) !important;
    border: 1px solid var(--st-card-border) !important;
    border-radius: 16px !important;
    padding: 8px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3) !important;
    overflow: hidden !important;
}

/* â”€â”€ DataFrames â”€â”€ */
[data-testid="stDataFrame"] {
    border-radius: 16px !important;
    overflow: hidden !important;
    border: 1px solid var(--st-card-border) !important;
}

/* â”€â”€ Selectbox / Multiselect â”€â”€ */
.stSelectbox > div > div, .stMultiSelect > div > div {
    background: var(--st-card-bg) !important;
    border: 1px solid var(--st-card-border) !important;
    border-radius: 10px !important;
    color: var(--st-text-primary) !important;
}

/* â”€â”€ Header glow anim â”€â”€ */
@keyframes flicker {
    0%, 19%, 21%, 23%, 25%, 54%, 56%, 100% {
        text-shadow:
            0 0 4px #fff,
            0 0 11px #fff,
            0 0 19px #fff,
            0 0 40px var(--st-accent-red),
            0 0 80px var(--st-accent-red),
            0 0 90px var(--st-accent-red),
            0 0 100px var(--st-accent-red),
            0 0 150px var(--st-accent-red);
    }
    20%, 24%, 55% {
        text-shadow: none;
    }
}

.stranger-title {
    font-family: 'Arial', serif;
    font-weight: 900;
    font-size: 3.2rem;
    color: var(--st-accent-glow);
    text-align: center;
    letter-spacing: 6px;
    text-transform: uppercase;
    animation: none;
    text-shadow: none;
    margin: 0;
    padding: 10px 0;
}

.stranger-subtitle {
    font-family: 'Arial', sans-serif;
    font-weight: 400;
    font-size: 0.85rem;
    color: var(--st-text-muted);
    text-align: center;
    letter-spacing: 4px;
    text-transform: uppercase;
    margin-top: -5px;
}

/* â”€â”€ Section headers â”€â”€ */
.section-header {
    font-family: 'Arial', sans-serif;
    font-weight: 700;
    font-size: 1.1rem;
    color: var(--st-neon-blue);
    letter-spacing: 2px;
    text-transform: uppercase;
    border-left: 3px solid var(--st-accent-red);
    padding-left: 14px;
    margin: 30px 0 16px 0;
}

/* â”€â”€ Sentiment badges â”€â”€ */
.badge-positive {
    background: linear-gradient(135deg, #00c853, #00e676);
    color: #000; padding: 4px 14px; border-radius: 20px;
    font-weight: 700; font-size: 0.8rem;
}
.badge-neutral {
    background: linear-gradient(135deg, #ffd600, #ffab00);
    color: #000; padding: 4px 14px; border-radius: 20px;
    font-weight: 700; font-size: 0.8rem;
}
.badge-negative {
    background: linear-gradient(135deg, #ff1744, #d50000);
    color: #fff; padding: 4px 14px; border-radius: 20px;
    font-weight: 700; font-size: 0.8rem;
}

/* â”€â”€ Insight cards â”€â”€ */
.insight-card {
    background: linear-gradient(135deg, #111119, #1a1a2e);
    border: 1px solid var(--st-card-border);
    border-left: 4px solid var(--st-accent-red);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
    font-family: 'Arial', sans-serif;
    font-size: 0.9rem;
    color: var(--st-text-primary);
}

/* â”€â”€ Hide Streamlit branding â”€â”€ */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* â”€â”€ Scrollbar â”€â”€ */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: var(--st-accent-red); border-radius: 3px; }

/* â”€â”€ Divider â”€â”€ */
hr {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--st-accent-red), var(--st-neon-purple), transparent);
    margin: 20px 0;
}
</style>
"""

st.markdown(STRANGER_CSS, unsafe_allow_html=True)



PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial, sans-serif", color="#e8e6e3", size=12),
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.04)",
            zerolinecolor="rgba(255,255,255,0.06)",
            tickfont=dict(color="#8a8a9a"),
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.04)",
            zerolinecolor="rgba(255,255,255,0.06)",
            tickfont=dict(color="#8a8a9a"),
        ),
        colorway=[
            "#e50914", "#9d4edd", "#00d4ff", "#ff006e",
            "#ffd700", "#00e676", "#ff6d00", "#76ff03",
        ],
        margin=dict(l=40, r=20, t=50, b=40),
        hoverlabel=dict(
            bgcolor="#1a1a2e",
            bordercolor="#e50914",
            font_color="#e8e6e3",
            font_size=13,
        ),
    )
)


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 3 Â·  DATA LOADING
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

@st.cache_data
def load_data():
    """Load the fest dataset from CSV."""
    csv_path = os.path.join(os.path.dirname(__file__), "C5-FestDataset - fest_dataset.csv")
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    # Standardise column names for convenience
    df.rename(columns={
        "Feedback on Fest": "Feedback",
        "Event Name": "Event",
        "Event Type": "EventType",
        "Amount Paid": "AmountPaid",
    }, inplace=True)
    df["Feedback"] = df["Feedback"].fillna("").astype(str)
    df["State"] = df["State"].fillna("").astype(str).str.strip()
    return df


@st.cache_data
def load_india_geojson_and_states():
    geojson_url = (
        "https://gist.githubusercontent.com/jbrobst/56c13bbbf9d97d187fea01ca62ea5112/"
        "raw/e388c4cae20aa53cb5090210a42ebb9b765c0a36/india_states.geojson"
    )
    with urlopen(geojson_url) as response:
        india_geojson = json.load(response)
    all_states = sorted([f["properties"]["ST_NM"] for f in india_geojson["features"]])
    return india_geojson, all_states


def setup_nltk():
    ok = True
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("sentiment/vader_lexicon", "vader_lexicon"),
    ]
    for path_name, package_name in resources:
        try:
            nltk.data.find(path_name)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
                nltk.data.find(path_name)
            except Exception:
                ok = False
    return ok


def normalize_key(text: str) -> str:
    text = str(text).lower().replace("&", "and")
    return re.sub(r"[^a-z0-9]", "", text)


def normalize_state_name(state_name: str, valid_states: list[str]) -> str:
    valid_map = {normalize_key(s): s for s in valid_states}
    aliases = {
        "nctofdelhi": "Delhi",
        "andamanandnicobarislands": "Andaman & Nicobar Island",
        "jammuandkashmir": "Jammu & Kashmir",
        "dadraandnagarhavelianddamananddiu": "Dadra and Nagar Haveli and Daman and Diu",
    }
    key = normalize_key(state_name)
    if key in valid_map:
        return valid_map[key]
    if key in aliases and aliases[key] in valid_states:
        return aliases[key]
    return state_name


def disable_hover(fig):
    fig.update_layout(hovermode=False)
    for trace in fig.data:
        try:
            trace.update(hovertemplate=None, hoverinfo="skip")
        except Exception:
            try:
                trace.update(hovertemplate=None)
            except Exception:
                pass
    return fig


def add_nltk_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    if not setup_nltk():
        # Fallback to keyword sentiment to avoid runtime failure.
        return enrich_sentiment(df)
    sia = SentimentIntensityAnalyzer()
    out = df.copy()
    out["SentimentScore"] = out["Feedback"].apply(lambda t: float(sia.polarity_scores(t)["compound"]))

    def score_to_label(score: float) -> str:
        if score >= 0.05:
            return "Positive"
        if score <= -0.05:
            return "Negative"
        return "Neutral"

    out["Sentiment"] = out["SentimentScore"].apply(score_to_label)
    return out


def text_analysis_table(feedback_series: pd.Series, top_n: int = 20) -> pd.DataFrame:
    nltk_ready = setup_nltk()
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english")) if nltk_ready else set()

    words = []
    for text in feedback_series.dropna().astype(str):
        tokens = word_tokenize(text.lower()) if nltk_ready else text.lower().split()
        words.extend([t for t in tokens if t.isalpha() and t not in stop_words and len(t) > 2])

    count_map = Counter(words)
    top_words = count_map.most_common(top_n)
    if not top_words:
        return pd.DataFrame(columns=["Word", "Count", "Stem", "Lemma"])

    rows = []
    for word, count in top_words:
        rows.append({
            "Word": word,
            "Count": count,
            "Stem": stemmer.stem(word) if nltk_ready else word,
            "Lemma": lemmatizer.lemmatize(word) if nltk_ready else word,
        })
    return pd.DataFrame(rows)


df_raw = load_data()


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 4 Â·  SIMPLE KEYWORD SENTIMENT (no NLTK/TextBlob)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

POSITIVE_WORDS = {
    "excellent", "amazing", "great", "good", "creative", "Arialactive",
    "engaging", "fun", "informative", "useful", "Arialesting", "practical",
    "well organized", "well structured", "challenging", "beautiful", "love",
    "wonderful", "fantastic", "brilliant", "enjoyed", "learning",
}
NEGATIVE_WORDS = {
    "bad", "poor", "boring", "waste", "disappointed", "worst", "terrible",
    "awful", "improvement", "needs", "slow", "confusing", "unclear",
}


def classify_sentiment(text: str) -> str:
    """Keyword-based sentiment classifier."""
    text_lower = str(text).lower()
    pos_hits = sum(1 for w in POSITIVE_WORDS if w in text_lower)
    neg_hits = sum(1 for w in NEGATIVE_WORDS if w in text_lower)
    if pos_hits > neg_hits:
        return "Positive"
    elif neg_hits > pos_hits:
        return "Negative"
    else:
        # Use rating as tie-breaker when available
        return "Neutral"


def enrich_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Add Sentiment column to dataframe."""
    df = df.copy()
    df["Sentiment"] = df["Feedback"].apply(classify_sentiment)
    # Override neutrals based on rating
    df.loc[(df["Sentiment"] == "Neutral") & (df["Rating"] >= 4), "Sentiment"] = "Positive"
    df.loc[(df["Sentiment"] == "Neutral") & (df["Rating"] <= 2), "Sentiment"] = "Negative"
    return df


df_raw = add_nltk_sentiment(df_raw)
INDIA_GEOJSON, INDIA_STATES = load_india_geojson_and_states()

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 5 Â·  SIDEBAR
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

with st.sidebar:
    # Title
    st.markdown("""
    <div style="text-align:center; padding: 10px 0 5px 0;">
        <span style="font-family:'Arial',serif; font-weight:900; font-size:1.8rem;
                 color:#e50914; letter-spacing:3px;">GATEWAYS</span><br>
        <span style="font-family:'Arial',sans-serif; font-size:0.65rem;
                 color:#8a8a9a; letter-spacing:3px;">2025</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Filters
    st.markdown('<p style="font-family:Arial,sans-serif; font-size:0.7rem; letter-spacing:2px; color:#00d4ff; margin-bottom:4px;">FILTERS</p>', unsafe_allow_html=True)

    all_events = sorted(df_raw["Event"].unique())
    selected_events = st.multiselect(
        "Event Name",
        options=all_events,
        default=all_events,
        key="filter_event",
    )

    all_event_types = sorted(df_raw["EventType"].unique())
    selected_event_types = st.multiselect(
        "Event Type",
        options=all_event_types,
        default=all_event_types,
        key="filter_event_type",
    )

    all_states = sorted(df_raw["State"].unique())
    selected_states = st.multiselect(
        "State",
        options=all_states,
        default=all_states,
        key="filter_state",
    )

    st.markdown("---")

    # Quick stats
    st.markdown('<p style="font-family:Arial,sans-serif; font-size:0.7rem; letter-spacing:2px; color:#9d4edd; margin-bottom:4px;">QUICK STATS</p>', unsafe_allow_html=True)
    st.caption(f"Total records in dataset: **{len(df_raw)}**")
    st.caption(f"Unique colleges: **{df_raw['College'].nunique()}**")
    st.caption(f"Unique states: **{df_raw['State'].nunique()}**")

    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; padding:10px 0;">
        <span style="font-family:'Arial',sans-serif; font-size:0.65rem;
                 color:#555;">Built using Streamlit and Plotly</span>
    </div>
    """, unsafe_allow_html=True)


# â”€â”€ Apply filters â”€â”€
df = df_raw[
    (df_raw["Event"].isin(selected_events)) &
    (df_raw["EventType"].isin(selected_event_types)) &
    (df_raw["State"].isin(selected_states))
].copy()


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 6 Â·  HEADER
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

st.markdown("""
<div style="padding:20px 0 0 0;">
    <h1 class="stranger-title">GATEWAYS 2025</h1>
    <p class="stranger-subtitle">National Level Fest Dashboard</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 7 Â·  TABS
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

tab_overview, tab_geo, tab_feedback = st.tabs([
    "Overview",
    "Geographic Analysis",
    "Feedback Insights",
])

# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# TAB 1 â€” OVERVIEW
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
with tab_overview:
    # â”€â”€ Metric cards â”€â”€
    st.markdown('<div class="section-header">Key Metrics</div>', unsafe_allow_html=True)

    total_participants = len(df)
    avg_rating = round(df["Rating"].mean(), 2) if len(df) > 0 else 0
    top_college = df["College"].value_counts().idxmax() if len(df) > 0 else "N/A"
    total_revenue = int(df["AmountPaid"].sum()) if len(df) > 0 else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Participants", f"{total_participants}")
    m2.metric("Average Rating", f"{avg_rating}")
    m3.metric("Top College", top_college)
    m4.metric("Total Revenue", f"Rs {total_revenue:,}")

    st.markdown("---")

    # â”€â”€ Event-wise Participation (Bar) â”€â”€
    st.markdown('<div class="section-header">Event-wise Participation</div>', unsafe_allow_html=True)

    if len(df) > 0:
        event_counts = df["Event"].value_counts().reset_index()
        event_counts.columns = ["Event", "Participants"]

        fig_bar = px.bar(
            event_counts,
            x="Event",
            y="Participants",
            text="Participants",
            color="Participants",
            color_continuous_scale=[
                [0, "#1a1a2e"],
                [0.3, "#9d4edd"],
                [0.6, "#e50914"],
                [1, "#ff1744"],
            ],
        )
        fig_bar.update_traces(
            textposition="outside",
            textfont=dict(color="#e8e6e3", size=13, family="Arial"),
            marker_line_color="#e50914",
            marker_line_width=1,
        )
        fig_bar.update_layout(
            **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
            title="Participants per Event",
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_title="",
            yaxis_title="Count",
            height=420,
        )
        st.plotly_chart(disable_hover(fig_bar), use_container_width=True)
    else:
        st.warning("No data matches your current filters.")

    st.markdown("---")

    # â”€â”€ College-wise distribution (Donut) + Event Type split â”€â”€
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="section-header">College-wise Distribution</div>', unsafe_allow_html=True)
        if len(df) > 0:
            college_counts = df["College"].value_counts().reset_index()
            college_counts.columns = ["College", "Count"]

            fig_donut = px.pie(
                college_counts,
                values="Count",
                names="College",
                hole=0.55,
                color_discrete_sequence=[
                    "#e50914", "#9d4edd", "#00d4ff", "#ff006e",
                    "#ffd700", "#00e676", "#ff6d00", "#76ff03",
                    "#448aff", "#ff4081", "#69f0ae", "#ffab40",
                    "#7c4dff", "#18ffff", "#eeff41",
                ],
            )
            fig_donut.update_traces(
                textinfo="percent+label",
                textfont_size=10,
                textfont_color="#e8e6e3",
                marker=dict(line=dict(color="#0a0a0f", width=2)),
            )
            fig_donut.update_layout(
                **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
                title="College Representation",
                showlegend=False,
                height=420,
                annotations=[
                    dict(
                        text=f"<b>{df['College'].nunique()}</b><br>Colleges",
                        x=0.5, y=0.5, font_size=16,
                        font_color="#00d4ff",
                        font_family="Arial",
                        showarrow=False,
                    )
                ],
            )
            st.plotly_chart(disable_hover(fig_donut), use_container_width=True)

    with col_right:
        st.markdown('<div class="section-header">Event Type Breakdown</div>', unsafe_allow_html=True)
        if len(df) > 0:
            type_counts = df["EventType"].value_counts().reset_index()
            type_counts.columns = ["EventType", "Count"]

            fig_type = px.pie(
                type_counts,
                values="Count",
                names="EventType",
                hole=0.55,
                color_discrete_sequence=["#e50914", "#9d4edd"],
            )
            fig_type.update_traces(
                textinfo="percent+label",
                textfont_size=12,
                textfont_color="#e8e6e3",
                marker=dict(line=dict(color="#0a0a0f", width=2)),
            )
            fig_type.update_layout(
                **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
                title="Individual vs Group",
                showlegend=False,
                height=420,
                annotations=[
                    dict(
                        text=f"<b>{len(df)}</b><br>Total",
                        x=0.5, y=0.5, font_size=16,
                        font_color="#ff006e",
                        font_family="Arial",
                        showarrow=False,
                    )
                ],
            )
            st.plotly_chart(disable_hover(fig_type), use_container_width=True)

    st.markdown("---")

    # â”€â”€ Rating distribution â”€â”€
    st.markdown('<div class="section-header">Rating Distribution</div>', unsafe_allow_html=True)
    if len(df) > 0:
        rating_counts = df["Rating"].value_counts().sort_index().reset_index()
        rating_counts.columns = ["Rating", "Count"]
        rating_counts["Rating"] = rating_counts["Rating"].apply(lambda r: str(int(r)))

        fig_rating = px.bar(
            rating_counts,
            x="Rating",
            y="Count",
            text="Count",
            color="Count",
            color_continuous_scale=[
                [0, "#1a1a2e"],
                [0.5, "#9d4edd"],
                [1, "#e50914"],
            ],
        )
        fig_rating.update_traces(
            textposition="outside",
            textfont=dict(color="#e8e6e3", size=13),
            marker_line_color="#9d4edd",
            marker_line_width=1,
        )
        fig_rating.update_layout(
            **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
            title="Rating Distribution across All Events",
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_title="Rating",
            yaxis_title="Count",
            height=380,
        )
        st.plotly_chart(disable_hover(fig_rating), use_container_width=True)

    # â”€â”€ Avg rating per event (horizontal bar) â”€â”€
    st.markdown('<div class="section-header">Average Rating per Event</div>', unsafe_allow_html=True)
    if len(df) > 0:
        avg_per_event = df.groupby("Event")["Rating"].mean().sort_values().reset_index()
        avg_per_event.columns = ["Event", "AvgRating"]
        avg_per_event["AvgRating"] = avg_per_event["AvgRating"].round(2)

        fig_avg = px.bar(
            avg_per_event,
            y="Event",
            x="AvgRating",
            orientation="h",
            text="AvgRating",
            color="AvgRating",
            color_continuous_scale=[
                [0, "#e50914"],
                [0.5, "#9d4edd"],
                [1, "#00d4ff"],
            ],
        )
        fig_avg.update_traces(
            textposition="outside",
            textfont=dict(color="#e8e6e3", size=12, family="Arial"),
            marker_line_color="#00d4ff",
            marker_line_width=1,
        )
        fig_avg.update_layout(
            **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
            title="Average Rating by Event",
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_title="Avg Rating",
            yaxis_title="",
            height=380,
        )
        st.plotly_chart(disable_hover(fig_avg), use_container_width=True)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# TAB 2 â€” GEOGRAPHIC ANALYSIS
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
with tab_geo:
    st.markdown('<div class="section-header">Participant Distribution across India</div>', unsafe_allow_html=True)

    if len(df) > 0:
        # State-wise counts including non-participating states/UTs
        map_df = df.copy()
        map_df["StateMapped"] = map_df["State"].apply(lambda s: normalize_state_name(s, INDIA_STATES))
        state_counts = map_df["StateMapped"].value_counts().reset_index()
        state_counts.columns = ["State", "Participants"]
        all_state_df = pd.DataFrame({"State": INDIA_STATES})
        state_counts = all_state_df.merge(state_counts, on="State", how="left")
        state_counts["Participants"] = state_counts["Participants"].fillna(0).astype(int)

        fig_map = px.choropleth(
            state_counts,
            geojson=INDIA_GEOJSON,
            featureidkey="properties.ST_NM",
            locations="State",
            color="Participants",
            color_continuous_scale=[
                [0, "#0a0a14"],
                [0.2, "#1a1a3e"],
                [0.4, "#9d4edd"],
                [0.6, "#e50914"],
                [0.8, "#ff1744"],
                [1, "#ff6d00"],
            ],
            hover_name="State",
            hover_data={"Participants": True, "State": False},
        )
        fig_map.update_traces(marker_line_color="#ffffff", marker_line_width=0.8)
        fig_map.update_geos(
            visible=True,
            fitbounds="locations",
            bgcolor="rgba(0,0,0,0)",
            showcountries=False,
            showsubunits=True,
            subunitcolor="#ffffff",
            subunitwidth=0.8,
        )
        fig_map.update_layout(
            **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
            title="India - State-wise Participant Heatmap",
            height=620,
            geo=dict(bgcolor="rgba(0,0,0,0)"),
            coloraxis_colorbar=dict(
                title="Count",
                tickfont=dict(color="#8a8a9a"),
                title_font=dict(color="#00d4ff", family="Arial"),
            ),
        )
        st.plotly_chart(disable_hover(fig_map), use_container_width=True)

        st.markdown("---")

        # â”€â”€ State-wise bar chart â”€â”€
        st.markdown('<div class="section-header">State-wise Participation Breakdown</div>', unsafe_allow_html=True)

        state_sorted = state_counts.sort_values("Participants", ascending=True)

        fig_state_bar = px.bar(
            state_sorted,
            y="State",
            x="Participants",
            orientation="h",
            text="Participants",
            color="Participants",
            color_continuous_scale=[
                [0, "#1a1a2e"],
                [0.5, "#9d4edd"],
                [1, "#e50914"],
            ],
        )
        fig_state_bar.update_traces(
            textposition="outside",
            textfont=dict(color="#e8e6e3", size=12, family="Arial"),
            marker_line_color="#e50914",
            marker_line_width=1,
        )
        fig_state_bar.update_layout(
            **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
            title="Participants by State",
            showlegend=False,
            coloraxis_showscale=False,
            xaxis_title="Count",
            yaxis_title="",
            height=450,
        )
        st.plotly_chart(disable_hover(fig_state_bar), use_container_width=True)

        st.markdown("---")

        # State x Event heatmap
        st.markdown('<div class="section-header">State x Event Heatmap</div>', unsafe_allow_html=True)

        pivot = df.groupby(["State", "Event"]).size().reset_index(name="Count")
        pivot_wide = pivot.pivot(index="State", columns="Event", values="Count").fillna(0)

        fig_heatmap = px.imshow(
            pivot_wide.values,
            labels=dict(x="Event", y="State", color="Participants"),
            x=pivot_wide.columns.tolist(),
            y=pivot_wide.index.tolist(),
            color_continuous_scale=[
                [0, "#0a0a14"],
                [0.3, "#9d4edd"],
                [0.6, "#e50914"],
                [1, "#ff6d00"],
            ],
            aspect="auto",
        )
        fig_heatmap.update_layout(
            **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
            title="Participation Intensity - State x Event",
            height=450,
            coloraxis_colorbar=dict(
                title="Count",
                tickfont=dict(color="#8a8a9a"),
                title_font=dict(color="#00d4ff", family="Arial"),
            ),
        )
        st.plotly_chart(disable_hover(fig_heatmap), use_container_width=True)

    else:
        st.warning("No data matches your current filters.")


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# TAB 3 â€” FEEDBACK INSIGHTS
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
with tab_feedback:
    st.markdown('<div class="section-header">Sentiment Analysis</div>', unsafe_allow_html=True)

    if len(df) > 0:
        sent_counts = df["Sentiment"].value_counts().reset_index()
        sent_counts.columns = ["Sentiment", "Count"]

        col_sent_chart, col_sent_stats = st.columns([2, 1])

        with col_sent_chart:
            color_map = {
                "Positive": "#00e676",
                "Neutral": "#ffd600",
                "Negative": "#ff1744",
            }
            fig_sent = px.pie(
                sent_counts,
                values="Count",
                names="Sentiment",
                hole=0.6,
                color="Sentiment",
                color_discrete_map=color_map,
            )
            fig_sent.update_traces(
                textinfo="percent+label",
                textfont_size=13,
                textfont_color="#e8e6e3",
                marker=dict(line=dict(color="#0a0a0f", width=2)),
            )
            fig_sent.update_layout(
                **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
                title="Overall Sentiment Distribution",
                showlegend=True,
                height=400,
                legend=dict(
                    font=dict(color="#e8e6e3", family="Arial"),
                    bgcolor="rgba(0,0,0,0)",
                ),
                annotations=[
                    dict(
                        text="<b>Sentiment</b>",
                        x=0.5, y=0.5, font_size=14,
                        font_color="#00d4ff",
                        font_family="Arial",
                        showarrow=False,
                    )
                ],
            )
            st.plotly_chart(disable_hover(fig_sent), use_container_width=True)

        with col_sent_stats:
            st.markdown("<br><br>", unsafe_allow_html=True)
            for _, row in sent_counts.iterrows():
                badge_cls = f"badge-{row['Sentiment'].lower()}"
                pct = round(row["Count"] / len(df) * 100, 1)
                st.markdown(
                    f'<div style="margin:12px 0;">'
                    f'<span class="{badge_cls}">{row["Sentiment"]}</span> '
                    f'<span style="color:#e8e6e3; font-family:Arial; font-size:1.1rem; margin-left:8px;">'
                    f'{row["Count"]}</span> '
                    f'<span style="color:#8a8a9a; font-size:0.85rem;">({pct}%)</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown("---")

        # â”€â”€ Sentiment by Event â”€â”€
        st.markdown('<div class="section-header">Sentiment Breakdown by Event</div>', unsafe_allow_html=True)

        sent_by_event = df.groupby(["Event", "Sentiment"]).size().reset_index(name="Count")

        fig_sent_event = px.bar(
            sent_by_event,
            x="Event",
            y="Count",
            color="Sentiment",
            barmode="group",
            color_discrete_map=color_map,
            text="Count",
        )
        fig_sent_event.update_traces(
            textposition="outside",
            textfont=dict(color="#e8e6e3", size=11),
            marker_line_color="rgba(255,255,255,0.1)",
            marker_line_width=1,
        )
        fig_sent_event.update_layout(
            **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
            title="Sentiment Distribution per Event",
            height=420,
            legend=dict(
                font=dict(color="#e8e6e3", family="Arial"),
                bgcolor="rgba(0,0,0,0)",
            ),
            xaxis_title="",
            yaxis_title="Count",
        )
        st.plotly_chart(disable_hover(fig_sent_event), use_container_width=True)

        st.markdown("---")

        # â”€â”€ Feedback word frequency â”€â”€
        st.markdown('<div class="section-header">Most Common Feedback Phrases</div>', unsafe_allow_html=True)

        # Extract meaningful phrases
        all_feedback = " ".join(df["Feedback"].dropna().astype(str).tolist()).lower()
        # Simple trigram-ish approach: split and count popular 2-3 word combos
        words = all_feedback.replace(",", "").replace(".", "").split()
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        trigrams = [f"{words[i]} {words[i+1]} {words[i+2]}" for i in range(len(words) - 2)]

        # Filter stopwords for display
        stop = {"and", "the", "is", "in", "to", "a", "of", "for", "on", "it", "with"}
        bigrams = [b for b in bigrams if not all(w in stop for w in b.split())]
        trigrams = [t for t in trigrams if not all(w in stop for w in t.split())]

        phrase_counter = Counter(bigrams + trigrams)
        top_phrases = phrase_counter.most_common(12)

        if top_phrases:
            phrase_df = pd.DataFrame(top_phrases, columns=["Phrase", "Frequency"])
            fig_phrases = px.bar(
                phrase_df.sort_values("Frequency"),
                y="Phrase",
                x="Frequency",
                orientation="h",
                text="Frequency",
                color="Frequency",
                color_continuous_scale=[
                    [0, "#1a1a2e"],
                    [0.5, "#9d4edd"],
                    [1, "#ff006e"],
                ],
            )
            fig_phrases.update_traces(
                textposition="outside",
                textfont=dict(color="#e8e6e3", size=11),
                marker_line_color="#ff006e",
                marker_line_width=1,
            )
            fig_phrases.update_layout(
                **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
                title="Top Feedback Phrases",
                showlegend=False,
                coloraxis_showscale=False,
                xaxis_title="Frequency",
                yaxis_title="",
                height=420,
            )
            st.plotly_chart(disable_hover(fig_phrases), use_container_width=True)

        st.markdown("---")

        # â”€â”€ Text analysis section â”€â”€
        st.markdown('<div class="section-header">Text Analysis (Word Count, Stemming, Lemmatization)</div>', unsafe_allow_html=True)

        analysis_df = text_analysis_table(df["Feedback"], top_n=20)
        if len(analysis_df) > 0:
            st.dataframe(analysis_df, use_container_width=True, height=360)

            lemma_counts = analysis_df.groupby("Lemma", as_index=False)["Count"].sum().sort_values("Count", ascending=False)
            fig_lemma = px.bar(
                lemma_counts.head(12).sort_values("Count"),
                y="Lemma",
                x="Count",
                orientation="h",
                color="Count",
                color_continuous_scale=[[0, "#1a1a2e"], [0.5, "#9d4edd"], [1, "#00d4ff"]],
            )
            fig_lemma.update_layout(
                **PLOTLY_TEMPLATE["layout"].to_plotly_json(),
                title="Top Lemmas in Feedback",
                showlegend=False,
                coloraxis_showscale=False,
                xaxis_title="Word Count",
                yaxis_title="",
                height=420,
            )
            st.plotly_chart(disable_hover(fig_lemma), use_container_width=True)
        else:
            st.info("No text available for analysis with current filters.")

    else:
        st.warning("No data matches your current filters.")


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 8 Â·  FOOTER
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
st.markdown("---")

# Footer photo (place your image in Gateways_ete folder using one of these names).
photo_file = None
for candidate in ["arnav.jpg", "arnav.jpeg", "arnav.png", "profile.jpg", "profile.png"]:
    candidate_path = os.path.join(os.path.dirname(__file__), candidate)
    if os.path.exists(candidate_path):
        photo_file = candidate_path
        break

if photo_file:
    left_col, mid_col, right_col = st.columns([2, 1, 2])
    with mid_col:
        st.image(photo_file, width=140)
else:
    st.caption("Add your photo file in this folder as arnav.jpg / arnav.png to show it in the footer.")

st.markdown("""
<div style="text-align:center; padding:20px 0 40px 0;">
    <span style="font-family:'Arial',serif; font-weight:700; font-size:1.2rem;
                 color:#e50914; letter-spacing:3px;">GATEWAYS 2025</span><br>
    <span style="font-family:'Arial',sans-serif; font-size:0.6rem;
                 color:#555; letter-spacing:2px;">NATIONAL LEVEL FEST by Christ University - DASHBOARD </span><br>
    <span style="font-family:'Arial',sans-serif; font-size:0.8rem;
                 color:#d9d9d9; margin-top:8px; display:inline-block; font-weight:600;">
        Built by Core Committee Head of Gateways - Arnav Narula
    </span><br>
    <span style="font-family:'Arial',sans-serif; font-size:0.55rem;
                 color:#444; margin-top:4px; display:inline-block;">
        Powered by Streamlit - Plotly - Pandas - NumPy
    </span>
</div>
""", unsafe_allow_html=True)

