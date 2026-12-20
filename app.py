import base64
import html as html_lib
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(
    page_title="NBA WinRate Predictor",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

# Example data — replace with the model output from the other team members.
DATA = {
    "Team": [
        "Boston Celtics",
        "Los Angeles Lakers",
        "Golden State Warriors",
        "Denver Nuggets",
    ],
    "Actual Win Rate": [0.72, 0.65, 0.68, 0.70],
    "Predicted Win Rate": [0.68, 0.63, 0.71, 0.67],
}
SEASONS = ["2024-25", "2023-24", "2022-23"]
DATA_BADGE = "Illustrative data"

# Team abbreviations and colors for a league-ready team badge.
TEAM_META = {
    "Atlanta Hawks": {"abbr": "ATL", "c1": "#E03A3E", "c2": "#C1D32F"},
    "Boston Celtics": {"abbr": "BOS", "c1": "#007A33", "c2": "#BA9653"},
    "Brooklyn Nets": {"abbr": "BKN", "c1": "#111111", "c2": "#777777"},
    "Charlotte Hornets": {"abbr": "CHA", "c1": "#1D1160", "c2": "#00788C"},
    "Chicago Bulls": {"abbr": "CHI", "c1": "#CE1141", "c2": "#111111"},
    "Cleveland Cavaliers": {"abbr": "CLE", "c1": "#860038", "c2": "#FDBB30"},
    "Dallas Mavericks": {"abbr": "DAL", "c1": "#00538C", "c2": "#002B5E"},
    "Denver Nuggets": {"abbr": "DEN", "c1": "#0E2240", "c2": "#FEC524"},
    "Detroit Pistons": {"abbr": "DET", "c1": "#C8102E", "c2": "#1D42BA"},
    "Golden State Warriors": {"abbr": "GSW", "c1": "#1D428A", "c2": "#FFC72C"},
    "Houston Rockets": {"abbr": "HOU", "c1": "#CE1141", "c2": "#111111"},
    "Indiana Pacers": {"abbr": "IND", "c1": "#002D62", "c2": "#FDBB30"},
    "LA Clippers": {"abbr": "LAC", "c1": "#C8102E", "c2": "#1D428A"},
    "Los Angeles Lakers": {"abbr": "LAL", "c1": "#552583", "c2": "#FDB927"},
    "Memphis Grizzlies": {"abbr": "MEM", "c1": "#5D76A9", "c2": "#12173F"},
    "Miami Heat": {"abbr": "MIA", "c1": "#98002E", "c2": "#F9A01B"},
    "Milwaukee Bucks": {"abbr": "MIL", "c1": "#00471B", "c2": "#EEE1C6"},
    "Minnesota Timberwolves": {"abbr": "MIN", "c1": "#0C2340", "c2": "#236192"},
    "New Orleans Pelicans": {"abbr": "NOP", "c1": "#0C2340", "c2": "#C8102E"},
    "New York Knicks": {"abbr": "NYK", "c1": "#006BB6", "c2": "#F58426"},
    "Oklahoma City Thunder": {"abbr": "OKC", "c1": "#007AC1", "c2": "#EF3B24"},
    "Orlando Magic": {"abbr": "ORL", "c1": "#0077C0", "c2": "#C4CED4"},
    "Philadelphia 76ers": {"abbr": "PHI", "c1": "#006BB6", "c2": "#ED174C"},
    "Phoenix Suns": {"abbr": "PHX", "c1": "#1D1160", "c2": "#E56020"},
    "Portland Trail Blazers": {"abbr": "POR", "c1": "#E03A3E", "c2": "#111111"},
    "Sacramento Kings": {"abbr": "SAC", "c1": "#5A2D81", "c2": "#63727A"},
    "San Antonio Spurs": {"abbr": "SAS", "c1": "#111111", "c2": "#C4CED4"},
    "Toronto Raptors": {"abbr": "TOR", "c1": "#CE1141", "c2": "#111111"},
    "Utah Jazz": {"abbr": "UTA", "c1": "#002B5C", "c2": "#F9A01B"},
    "Washington Wizards": {"abbr": "WAS", "c1": "#002B5C", "c2": "#E31837"},
}


def team_meta(name: str) -> dict:
    if name in TEAM_META:
        return TEAM_META[name]
    letters = "".join(ch for ch in str(name) if ch.isalpha())
    return {
        "abbr": (letters[:3] or "NBA").upper(),
        "c1": "#1D4ED8",
        "c2": "#0E9F6E",
    }


def as_rate(value) -> float:
    """Accept 0.72 or 72 and store the rate as a fraction."""
    value = float(value)
    return value / 100.0 if value > 1 else value


def signed_pp(value: float, decimals: int = 1) -> str:
    """Format a fraction as signed percentage points."""
    if abs(value) < 0.00005:
        return f"{0:.{decimals}f} pp"
    return f"{value * 100:+.{decimals}f} pp"


def bias_direction(value: float) -> str:
    if abs(value) < 0.00005:
        return "Exact match"
    return "Overpredicted" if value > 0 else "Underpredicted"


df = pd.DataFrame(DATA)
for rate_column in ("Actual Win Rate", "Predicted Win Rate"):
    df[rate_column] = df[rate_column].map(as_rate)

df["Prediction Error"] = (
    df["Actual Win Rate"] - df["Predicted Win Rate"]
).abs()
# Signed bias: positive means the model overpredicted; negative means it
# underpredicted. The website displays both the magnitude and the direction.
df["Prediction Bias"] = df["Predicted Win Rate"] - df["Actual Win Rate"]
df["Abbr"] = df["Team"].map(lambda name: team_meta(name)["abbr"])

ranked_df = (
    df.sort_values(["Predicted Win Rate", "Team"], ascending=[False, True])
    .reset_index(drop=True)
)

# ---------------------------------------------------------------------------
# Global styling
# ---------------------------------------------------------------------------

GLOBAL_CSS = r"""
<style>
  :root {
    --ink: #0B1B33;
    --ink-2: #22344D;
    --muted: #72839A;
    --line: #E3ECF7;
    --line-soft: #EEF4FB;
    --blue: #2F6FED;
    --green: #0E9F6E;
    --amber: #E07A15;
  }

  html { color-scheme: light; scroll-behavior: smooth; }
  * { box-sizing: border-box; }

  body, .stApp {
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif;
    color: var(--ink);
  }

  .stApp { background: #F5F8FC; }

  [data-testid="stAppViewContainer"] {
    background:
      radial-gradient(1100px 520px at 86% -8%, rgba(47, 111, 237, 0.11), transparent 62%),
      radial-gradient(900px 460px at -8% 28%, rgba(14, 159, 110, 0.07), transparent 60%),
      linear-gradient(180deg, #F7F9FD 0%, #F4F7FB 46%, #F7F9FD 100%);
  }

  [data-testid="stHeader"],
  [data-testid="stToolbar"],
  [data-testid="stDecoration"],
  [data-testid="stSidebar"],
  [data-testid="stSidebarCollapsedControl"],
  [data-testid="stExpandSidebarButton"] {
    display: none !important;
  }

  footer { display: none !important; }

  [data-testid="stMainBlockContainer"] {
    max-width: 1160px;
    padding: 1.7rem 1.7rem 3rem;
  }

  .stApp iframe { border: 0 !important; }

  /* ---------- Section cards ---------- */
  .st-key-control-panel,
  .st-key-compare-panel,
  .st-key-league-panel,
  .st-key-ranking-panel {
    border: 1px solid var(--line) !important;
    border-radius: 26px !important;
    background: rgba(255, 255, 255, 0.94) !important;
    box-shadow: 0 20px 50px rgba(15, 42, 74, 0.07) !important;
    padding: 1.22rem 1.3rem !important;
  }

  .st-key-compare-panel { padding: 1.05rem 1.2rem !important; }
  .st-key-league-panel { padding-bottom: 0.65rem !important; }
  .st-key-ranking-panel { padding-top: 1.05rem !important; }

  /* ---------- Selectboxes ---------- */
  [data-testid="stSelectbox"] { margin-bottom: 0 !important; }

  [data-testid="stSelectbox"] label p {
    margin-bottom: 0.38rem !important;
    color: #6C7E95 !important;
    font-size: 0.72rem !important;
    font-weight: 800 !important;
    letter-spacing: 0.09em !important;
    text-transform: uppercase;
  }

  [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    min-height: 50px;
    border: 1px solid #DCE6F3 !important;
    border-radius: 14px !important;
    background: #FAFCFF !important;
    box-shadow: 0 1px 0 rgba(15, 42, 74, 0.02) !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
  }

  [data-testid="stSelectbox"] [data-baseweb="select"] > div:hover {
    border-color: #B5C8E2 !important;
    background: #FFFFFF !important;
  }

  [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
    border-color: var(--blue) !important;
    background: #FFFFFF !important;
    box-shadow: 0 0 0 4px rgba(47, 111, 237, 0.10) !important;
  }

  [data-testid="stSelectbox"] [data-baseweb="select"] div[role="combobox"],
  [data-testid="stSelectbox"] [data-baseweb="select"] input,
  [data-testid="stSelectbox"] [data-baseweb="select"] span {
    color: #162B46 !important;
    font-weight: 650;
  }

  [data-testid="stSelectbox"] [data-baseweb="select"] svg {
    color: #7C8EA6 !important;
  }

  /* ---------- Hero ---------- */
  .hero {
    position: relative;
    display: flex;
    align-items: center;
    gap: 28px;
    overflow: hidden;
    padding: 2.55rem 2.7rem;
    margin: 0 0 0.2rem;
    border: 1px solid rgba(221, 233, 248, 0.95);
    border-radius: 30px;
    background:
      radial-gradient(650px 310px at 92% 8%, rgba(47, 111, 237, 0.15), transparent 70%),
      radial-gradient(520px 300px at 2% 100%, rgba(14, 159, 110, 0.08), transparent 68%),
      linear-gradient(135deg, #FFFFFF 0%, #F8FBFF 55%, #F3F8FF 100%);
    box-shadow: 0 24px 65px rgba(15, 42, 74, 0.08);
  }

  .hero::before {
    content: "";
    position: absolute;
    top: -180px;
    right: -90px;
    width: 420px;
    height: 420px;
    border-radius: 50%;
    border: 1px solid rgba(47, 111, 237, 0.13);
    box-shadow:
      0 0 0 34px rgba(47, 111, 237, 0.025),
      0 0 0 68px rgba(47, 111, 237, 0.017);
    pointer-events: none;
  }

  .hero::after {
    content: "";
    position: absolute;
    left: 38%;
    bottom: -170px;
    width: 360px;
    height: 360px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(245, 158, 11, 0.10), transparent 68%);
    pointer-events: none;
  }

  .hero-copy {
    position: relative;
    z-index: 1;
    flex: 1 1 auto;
    min-width: 0;
  }

  .hero-kicker {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    color: #5E7390;
    font-size: 0.70rem;
    font-weight: 800;
    letter-spacing: 0.14em;
    text-transform: uppercase;
  }

  .spark {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10B981;
    box-shadow: 0 0 0 5px rgba(16, 185, 129, 0.12);
  }

  .hero h1 {
    max-width: 760px;
    margin: 0.7rem 0 0.8rem;
    color: var(--ink);
    font-family: "Bahnschrift", "Segoe UI", Arial, sans-serif;
    font-size: clamp(2.6rem, 5vw, 4.1rem);
    font-weight: 800;
    line-height: 0.98;
    letter-spacing: -0.045em;
    text-wrap: balance;
  }

  .hero h1 span {
    background: linear-gradient(100deg, #2F6FED 8%, #0E9F6E 92%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
  }

  .hero-lede {
    max-width: 610px;
    margin: 0;
    color: #61728A;
    font-size: 1.02rem;
    line-height: 1.65;
  }

  .hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 9px;
    margin-top: 1.25rem;
  }

  .hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 7px 11px;
    border: 1px solid #E3ECF7;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.72);
    color: #52657D;
    font-size: 0.72rem;
    font-weight: 700;
  }

  .tag-dot { width: 6px; height: 6px; border-radius: 50%; }
  .tag-dot.green { background: var(--green); }
  .tag-dot.blue { background: var(--blue); }
  .tag-dot.amber { background: #F59E0B; }

  .hero-art {
    position: relative;
    z-index: 1;
    flex: 0 0 310px;
    width: 310px;
    height: 286px;
    align-self: center;
  }

  .hero-ball-img {
    position: relative;
    z-index: 1;
    display: block;
    width: 100%;
    height: 100%;
    object-fit: contain;
    overflow: visible;
  }

  .float-chip {
    position: absolute;
    display: flex;
    flex-direction: column;
    gap: 1px;
    min-width: 84px;
    padding: 9px 12px;
    border: 1px solid #E3ECF7;
    border-radius: 13px;
    background: rgba(255, 255, 255, 0.90);
    box-shadow: 0 10px 28px rgba(15, 42, 74, 0.10);
    backdrop-filter: blur(8px);
  }

  .float-chip span {
    color: #8494A9;
    font-size: 0.55rem;
    font-weight: 800;
    letter-spacing: 0.12em;
  }

  .float-chip b {
    color: var(--ink);
    font-family: "Bahnschrift", "Segoe UI", sans-serif;
    font-size: 0.95rem;
  }

  .chip-a { top: 28px; right: -8px; }
  .chip-b { bottom: 23px; left: -2px; }

  /* ---------- Section headings ---------- */
  .section-head {
    display: flex;
    align-items: flex-start;
    gap: 14px;
    margin: 0.42rem 0 0.05rem;
  }

  .section-no {
    flex: 0 0 auto;
    display: grid;
    place-items: center;
    width: 40px;
    height: 40px;
    margin-top: 1px;
    border: 1px solid #D7E5F8;
    border-radius: 13px;
    background: linear-gradient(180deg, #F7FAFF, #ECF4FF);
    color: var(--blue);
    font-family: "Bahnschrift", "Segoe UI", sans-serif;
    font-size: 1.05rem;
    font-weight: 800;
  }

  .section-copy h2 {
    margin: 0;
    color: var(--ink);
    font-family: "Bahnschrift", "Segoe UI", Arial, sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.025em;
  }

  .section-copy p {
    margin: 5px 0 0;
    color: var(--muted);
    font-size: 0.84rem;
    line-height: 1.45;
  }

  /* ---------- Selected team ---------- */
  .team-banner {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 24px;
    flex-wrap: wrap;
    padding: 1.45rem 1.55rem;
    margin-top: 0.1rem;
    border: 1px solid var(--line);
    border-radius: 26px;
    background:
      radial-gradient(480px 220px at 0% 0%, rgba(47, 111, 237, 0.07), transparent 70%),
      linear-gradient(180deg, #FFFFFF 0%, #FCFDFF 100%);
    box-shadow: 0 20px 50px rgba(15, 42, 74, 0.07);
  }

  .team-banner::before {
    content: "";
    position: absolute;
    top: 25px;
    bottom: 25px;
    left: 0;
    width: 4px;
    border-radius: 999px;
    background: linear-gradient(180deg, var(--team-a), var(--team-b));
  }

  .team-main {
    display: flex;
    align-items: center;
    gap: 17px;
    min-width: 0;
  }

  .team-mark {
    flex: 0 0 auto;
    display: grid;
    place-items: center;
    width: 72px;
    height: 72px;
    border-radius: 50%;
    background:
      radial-gradient(circle at 30% 24%, rgba(255, 255, 255, 0.38), transparent 36%),
      linear-gradient(135deg, var(--team-a), var(--team-b));
    color: #FFFFFF;
    font-family: "Bahnschrift", "Segoe UI", sans-serif;
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    text-shadow: 0 1px 4px rgba(0, 0, 0, 0.24);
    box-shadow:
      0 10px 24px rgba(15, 42, 74, 0.18),
      inset 0 0 0 4px rgba(255, 255, 255, 0.18);
  }

  .team-kicker {
    margin-bottom: 4px;
    color: #8898AC;
    font-size: 0.62rem;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
  }

  .team-name {
    margin: 0;
    color: var(--ink);
    font-family: "Bahnschrift", "Segoe UI", Arial, sans-serif;
    font-size: clamp(1.45rem, 2.4vw, 2rem);
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.025em;
  }

  .team-meta {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 7px;
    color: #7B8B9F;
    font-size: 0.8rem;
    font-weight: 600;
  }

  .meta-dot {
    width: 3px;
    height: 3px;
    border-radius: 50%;
    background: #AEC0D5;
  }

  .team-facts {
    display: flex;
    align-items: center;
    gap: 23px;
    flex-wrap: wrap;
  }

  .fact {
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 88px;
  }

  .fact span {
    color: #8B9BAD;
    font-size: 0.64rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }

  .fact strong {
    color: var(--ink);
    font-family: "Bahnschrift", "Segoe UI", sans-serif;
    font-size: 1.42rem;
    font-weight: 800;
    letter-spacing: -0.02em;
  }

  .fact strong.gap { color: var(--amber); }

  .fact-divider {
    width: 1px;
    height: 34px;
    background: #E5EDF7;
  }

  /* ---------- League panel ---------- */
  .league-stats {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 11px;
    margin-bottom: 0.15rem;
  }

  .league-stat {
    display: flex;
    flex-direction: column;
    gap: 4px;
    min-width: 0;
    padding: 13px 15px;
    border: 1px solid var(--line-soft);
    border-radius: 15px;
    background: #F8FAFD;
  }

  .league-stat .stat-label {
    color: #8797AA;
    font-size: 0.62rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }

  .league-stat strong {
    color: var(--ink);
    font-family: "Bahnschrift", "Segoe UI", sans-serif;
    font-size: 1.34rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .league-stat em {
    color: #8B9AAA;
    font-size: 0.68rem;
    font-style: normal;
    font-weight: 600;
  }

  .st-key-league-panel [data-testid="stPlotlyChart"] {
    margin-top: 0.1rem;
  }

  /* ---------- Ranking ---------- */
  .table-scroll {
    width: 100%;
    overflow-x: auto;
    border-radius: 16px;
  }

  .rank-table {
    width: 100%;
    min-width: 590px;
    border-collapse: separate;
    border-spacing: 0;
    color: var(--ink);
  }

  .rank-table thead th {
    padding: 7px 12px 11px;
    border-bottom: 1px solid #E5EDF7;
    color: #8494A8;
    font-size: 0.66rem;
    font-weight: 800;
    letter-spacing: 0.10em;
    text-align: left;
    text-transform: uppercase;
    white-space: nowrap;
  }

  .rank-table thead th.num { text-align: right; }

  .rank-table tbody td {
    padding: 12px 12px;
    border-bottom: 1px solid #EEF4FA;
    font-size: 0.9rem;
    vertical-align: middle;
  }

  .rank-table tbody tr:last-child td { border-bottom: 0; }

  .rank-row { transition: background 0.16s ease; }
  .rank-row:hover td { background: #FAFCFF; }
  .rank-row.current td { background: #F4F8FF; }
  .rank-row.current td:first-child { box-shadow: inset 3px 0 0 var(--blue); }

  .team-cell {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    white-space: nowrap;
  }

  .rank-pill {
    display: inline-grid;
    place-items: center;
    width: 24px;
    height: 24px;
    border: 1px solid #E0EAF6;
    border-radius: 8px;
    background: #F8FAFD;
    color: #6D7E94;
    font-family: "Bahnschrift", "Segoe UI", sans-serif;
    font-size: 0.74rem;
    font-weight: 800;
  }

  .rank-pill.top {
    border-color: #0B1B33;
    background: #0B1B33;
    color: #FFFFFF;
  }

  .mini-mark {
    display: inline-grid;
    place-items: center;
    width: 29px;
    height: 29px;
    border-radius: 50%;
    background:
      radial-gradient(circle at 30% 24%, rgba(255, 255, 255, 0.36), transparent 38%),
      linear-gradient(135deg, var(--team-a), var(--team-b));
    color: #FFFFFF;
    font-family: "Bahnschrift", "Segoe UI", sans-serif;
    font-size: 0.55rem;
    font-weight: 800;
    text-shadow: 0 1px 3px rgba(0, 0, 0, 0.28);
  }

  .team-label { color: #1A2F4A; }
  .team-label-short { display: none; color: #1A2F4A; }

  .you-chip {
    display: inline-block;
    padding: 3px 7px;
    border-radius: 999px;
    background: #EDF4FF;
    color: var(--blue);
    font-size: 0.57rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }

  .rank-table td.num {
    font-family: "Bahnschrift", "Segoe UI", sans-serif;
    font-size: 1rem;
    font-weight: 800;
    text-align: right;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }

  .rank-table td.actual { color: var(--green); }
  .rank-table td.predicted { color: var(--blue); }

  .err-pill {
    display: inline-block;
    min-width: 54px;
    padding: 4px 8px;
    border-radius: 999px;
    font-family: "Bahnschrift", "Segoe UI", sans-serif;
    font-size: 0.78rem;
    font-weight: 800;
    text-align: center;
    white-space: nowrap;
  }

  .err-pill.good { background: #EAF9F2; color: #087B56; }
  .err-pill.warn { background: #FFF6E8; color: #B4620E; }
  .err-dir {
    display: inline-block;
    margin-left: 3px;
    font-size: 0.9em;
    font-style: normal;
    font-weight: 800;
    opacity: 0.75;
  }

  .ranking-note {
    margin: 11px 0 0;
    color: #8A9AAD;
    font-size: 0.69rem;
    font-weight: 600;
  }

  /* ---------- Footer ---------- */
  .page-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
    padding: 0.35rem 4px 0;
    color: #91A0B2;
    font-size: 0.69rem;
    font-weight: 600;
  }

  .page-footer span:last-child { color: #7B8DA3; }

  /* ---------- Responsive ---------- */
  @media (max-width: 900px) {
    .hero { padding: 2rem 1.8rem; }
    .hero-art { flex-basis: 250px; width: 250px; height: 238px; }
    .hero h1 { font-size: clamp(2.35rem, 6vw, 3.3rem); }
    .chip-a { top: 18px; right: 0; }
    .chip-b { bottom: 14px; left: 0; }
    .league-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }

  @media (max-width: 760px) {
    [data-testid="stMainBlockContainer"] { padding: 1rem 0.85rem 2.2rem; }
    .hero {
      padding: 1.65rem 1.35rem;
      border-radius: 24px;
      flex-direction: column;
      align-items: flex-start;
      gap: 4px;
    }
    .hero-art { display: none; }
    .hero::before { right: -220px; }
    .hero h1 { font-size: clamp(2.35rem, 12vw, 3.35rem); }
    .hero-lede { font-size: 0.94rem; }
    .section-copy h2 { font-size: 1.35rem; }
    .team-banner { padding: 1.2rem 1.2rem 1.15rem 1.35rem; }
    .team-mark { width: 60px; height: 60px; font-size: 1.1rem; }
    .team-facts { width: 100%; gap: 18px; }
    .fact-divider { display: none; }
    .league-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .page-footer { padding-top: 0.1rem; }

    .st-key-control-panel,
    .st-key-compare-panel,
    .st-key-league-panel,
    .st-key-ranking-panel {
      border-radius: 22px !important;
      padding: 1rem 0.95rem !important;
    }

    .st-key-control-panel [data-testid="stHorizontalBlock"] {
      gap: 0.35rem !important;
    }
    .st-key-control-panel [data-testid="stColumn"] {
      margin-bottom: 0 !important;
    }

    .rank-table { min-width: 0; }
    .rank-table thead th {
      padding: 6px 5px 9px;
      font-size: 0.57rem;
      letter-spacing: 0.05em;
    }
    .rank-table tbody td {
      padding: 10px 5px;
      font-size: 0.76rem;
    }
    .team-cell { gap: 5px; }
    .team-label { display: none; }
    .team-label-short { display: inline; }
    .you-chip { display: none; }
    .rank-pill {
      width: 21px;
      height: 21px;
      border-radius: 7px;
      font-size: 0.64rem;
    }
    .mini-mark {
      width: 24px;
      height: 24px;
      font-size: 0;
    }
    .err-pill {
      min-width: 0;
      padding: 3px 6px;
      font-size: 0.66rem;
    }
    .rank-table td.num { font-size: 0.86rem; }
  }

  @media (prefers-reduced-motion: reduce) {
    * { scroll-behavior: auto !important; }
  }
</style>
"""


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------


def section_header(number: str, title: str, subtitle: str) -> str:
    return f"""
      <div class="section-head">
        <span class="section-no">{html_lib.escape(number)}</span>
        <div class="section-copy">
          <h2>{html_lib.escape(title)}</h2>
          <p>{html_lib.escape(subtitle)}</p>
        </div>
      </div>
    """


HERO_BALL_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 320">
  <defs>
    <radialGradient id="heroBall" cx="32%" cy="24%" r="82%">
      <stop offset="0%" stop-color="#FFD2A6"/>
      <stop offset="28%" stop-color="#FB923C"/>
      <stop offset="72%" stop-color="#EA580C"/>
      <stop offset="100%" stop-color="#9A3412"/>
    </radialGradient>
    <linearGradient id="heroArc" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#2F6FED" stop-opacity=".16"/>
      <stop offset="100%" stop-color="#0E9F6E" stop-opacity=".11"/>
    </linearGradient>
    <filter id="heroShadow" x="-30%" y="-30%" width="160%" height="180%">
      <feDropShadow dx="0" dy="20" stdDeviation="16" flood-color="#0B1B33" flood-opacity=".22"/>
    </filter>
  </defs>

  <circle cx="160" cy="160" r="139" fill="none" stroke="#D8E4F4" stroke-width="1.4" stroke-dasharray="3 8"/>
  <circle cx="160" cy="160" r="123" fill="none" stroke="url(#heroArc)" stroke-width="18"/>

  <circle cx="160" cy="160" r="98" fill="url(#heroBall)" filter="url(#heroShadow)"/>
  <ellipse cx="126" cy="111" rx="32" ry="19" fill="#FFFFFF" opacity=".18" transform="rotate(-28 126 111)"/>

  <g fill="none" stroke="#7C2D12" stroke-width="4.5" stroke-linecap="round" opacity=".72">
    <path d="M160 62 V258"/>
    <path d="M62 160 H258"/>
    <path d="M88 88 C130 122 130 198 88 232"/>
    <path d="M232 88 C190 122 190 198 232 232"/>
  </g>

  <circle cx="160" cy="160" r="98" fill="none" stroke="#9A3412" stroke-opacity=".32" stroke-width="2"/>
</svg>
"""
HERO_BALL_URI = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(HERO_BALL_SVG.encode("utf-8")).decode("ascii")
)

HERO_HTML = """
<section class="hero">
  <div class="hero-copy">
    <div class="hero-kicker">
      <span class="spark"></span>
      Linear Algebra · Final Project
    </div>
    <h1>NBA <span>WinRate</span> Predictor</h1>
    <p class="hero-lede">
      Matrix-Based Basketball Analytics — turning season statistics into a
      clear win-rate forecast.
    </p>
    <div class="hero-tags">
      <span class="hero-tag"><i class="tag-dot green"></i>Matrix model</span>
      <span class="hero-tag"><i class="tag-dot blue"></i>Interactive rings</span>
      <span class="hero-tag"><i class="tag-dot amber"></i>Season view</span>
    </div>
  </div>

  <div class="hero-art" aria-hidden="true">
    <img class="hero-ball-img" src="__HERO_BALL__" alt="">

    <div class="float-chip chip-a">
      <span>MODEL</span>
      <b>Matrix</b>
    </div>
    <div class="float-chip chip-b">
      <span>OUTPUT</span>
      <b>Win rate</b>
    </div>
  </div>
</section>
""".replace("__HERO_BALL__", HERO_BALL_URI)


def team_banner(team: str, season: str, selected, projected_rank: int) -> str:
    meta = team_meta(team)
    bias = float(selected["Prediction Bias"])
    season_display = season.replace("-", "–")
    if abs(bias) < 0.00005:
        bias_title = "Exact match"
    else:
        bias_title = (
            f"{bias_direction(bias)} by {abs(bias) * 100:.1f} "
            "percentage points"
        )

    return f"""
      <section class="team-banner" style="--team-a:{meta['c1']}; --team-b:{meta['c2']};">
        <div class="team-main">
          <div class="team-mark">{html_lib.escape(meta['abbr'])}</div>
          <div>
            <div class="team-kicker">Selected franchise</div>
            <h2 class="team-name">{html_lib.escape(team)}</h2>
            <div class="team-meta">
              <span>{html_lib.escape(season_display)} season</span>
              <span class="meta-dot"></span>
              <span>{html_lib.escape(DATA_BADGE)}</span>
            </div>
          </div>
        </div>

        <div class="team-facts">
          <div class="fact">
            <span>Projected rank</span>
            <strong>#{projected_rank}</strong>
          </div>
          <span class="fact-divider"></span>
          <div class="fact">
            <span>Bias · Pred − Actual</span>
            <strong class="gap" title="{html_lib.escape(bias_title)}">{signed_pp(bias)}</strong>
          </div>
        </div>
      </section>
    """


def league_stats_html(league: pd.DataFrame) -> str:
    mae = float(league["Prediction Error"].mean())
    rmse = math.sqrt(float((league["Prediction Error"] ** 2).mean()))
    mean_bias = float(league["Prediction Bias"].mean())
    closest = league.loc[league["Prediction Error"].idxmin()]
    closest_abbr = html_lib.escape(team_meta(closest["Team"])["abbr"])

    return f"""
      <div class="league-stats">
        <div class="league-stat">
          <span class="stat-label">League MAE</span>
          <strong>{mae:.1%}</strong>
          <em>Mean absolute error</em>
        </div>
        <div class="league-stat">
          <span class="stat-label">League RMSE</span>
          <strong>{rmse:.1%}</strong>
          <em>Root mean squared error</em>
        </div>
        <div class="league-stat">
          <span class="stat-label">Mean bias</span>
          <strong>{signed_pp(mean_bias)}</strong>
          <em>Predicted − actual</em>
        </div>
        <div class="league-stat">
          <span class="stat-label">Closest fit</span>
          <strong>{closest_abbr} · {closest['Prediction Error']:.1%}</strong>
          <em>Lowest absolute error</em>
        </div>
      </div>
    """


def ranking_html(league: pd.DataFrame, selected_team: str) -> str:
    rows = []
    ordered = league.sort_values(
        ["Predicted Win Rate", "Team"], ascending=[False, True]
    ).reset_index(drop=True)

    for index, row in ordered.iterrows():
        meta = team_meta(row["Team"])
        error = float(row["Prediction Error"])
        bias = float(row["Prediction Bias"])
        error_class = "good" if error <= 0.05 else "warn"
        is_current = row["Team"] == selected_team
        current_class = " current" if is_current else ""
        top_class = " top" if index == 0 else ""
        selected_chip = '<span class="you-chip">Selected</span>' if is_current else ""

        if abs(bias) < 0.00005:
            bias_arrow = ""
            bias_text = "Exact match"
        elif bias > 0:
            bias_arrow = '<span class="err-dir" aria-hidden="true">↑</span>'
            bias_text = f"Overpredicted by {abs(bias) * 100:.1f} pp"
        else:
            bias_arrow = '<span class="err-dir" aria-hidden="true">↓</span>'
            bias_text = f"Underpredicted by {abs(bias) * 100:.1f} pp"

        rows.append(
            f"""
              <tr class="rank-row{current_class}">
                <td>
                  <div class="team-cell" title="{html_lib.escape(row['Team'])}">
                    <span class="rank-pill{top_class}">{index + 1}</span>
                    <span class="mini-mark" aria-hidden="true" style="--team-a:{meta['c1']}; --team-b:{meta['c2']};">
                      {html_lib.escape(meta['abbr'])}
                    </span>
                    <span class="team-label">{html_lib.escape(row['Team'])}</span>
                    <span class="team-label-short">{html_lib.escape(meta['abbr'])}</span>
                    {selected_chip}
                  </div>
                </td>
                <td class="num predicted">{row['Predicted Win Rate']:.0%}</td>
                <td class="num actual">{row['Actual Win Rate']:.0%}</td>
                <td class="num">
                  <span class="err-pill {error_class}" title="{html_lib.escape(bias_text)}">{error:.1%}{bias_arrow}</span>
                </td>
              </tr>
            """
        )

    return f"""
      <div class="table-scroll">
        <table class="rank-table">
          <thead>
            <tr>
              <th>Team</th>
              <th class="num">Predicted</th>
              <th class="num">Actual</th>
              <th class="num">Error</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows)}
          </tbody>
        </table>
      </div>
      <p class="ranking-note">
        Teams are ordered by predicted win rate. Error is |Predicted − Actual|;
        ↓ means the model underpredicted and ↑ means it overpredicted.
      </p>
    """


def build_league_chart(league: pd.DataFrame, selected_team: str):
    """Build a team-level predicted-vs-actual scatter plot."""
    chart_df = league.copy()
    chart_df["Bias Text"] = chart_df["Prediction Bias"].map(
        lambda value: (
            "Exact match"
            if abs(value) < 0.00005
            else f"{bias_direction(value)} by {abs(value) * 100:.1f} pp"
        )
    )

    values = pd.concat(
        [chart_df["Actual Win Rate"], chart_df["Predicted Win Rate"]],
        ignore_index=True,
    )
    low = max(0.0, math.floor((float(values.min()) - 0.04) * 20) / 20)
    high = min(1.0, math.ceil((float(values.max()) + 0.04) * 20) / 20)
    if high - low < 0.15:
        center = (low + high) / 2
        low = max(0.0, center - 0.075)
        high = min(1.0, center + 0.075)
    tick_step = 0.05 if high - low <= 0.35 else 0.10
    tick_count = int(round((high - low) / tick_step))
    # The first x tick would sit under the y-axis corner label when both axes
    # use the same range, so leave that corner to the y-axis.
    x_tickvals = [
        round(low + tick_step * index, 4) for index in range(1, tick_count + 1)
    ]

    selected_row = chart_df.loc[chart_df["Team"] == selected_team]
    other_rows = chart_df.loc[chart_df["Team"] != selected_team].sort_values(
        ["Prediction Error", "Team"], ascending=[False, True]
    )

    label_all = len(chart_df) <= 12
    outlier_teams = set(
        chart_df.nlargest(min(3, len(chart_df)), "Prediction Error")["Team"]
    )
    other_labels = [
        row["Abbr"] if label_all or row["Team"] in outlier_teams else ""
        for _, row in other_rows.iterrows()
    ]
    other_colors = [
        team_meta(row["Team"])["c1"] for _, row in other_rows.iterrows()
    ]
    other_customdata = other_rows[
        ["Team", "Abbr", "Prediction Error", "Bias Text"]
    ].to_numpy()
    selected_customdata = selected_row[
        ["Team", "Abbr", "Prediction Error", "Bias Text"]
    ].to_numpy()

    hover_template = (
        "<b>%{customdata[0]}</b><br>"
        "Actual: %{x:.1%} · Predicted: %{y:.1%}<br>"
        "Error: %{customdata[2]:.1%} · %{customdata[3]}"
        "<extra></extra>"
    )

    fig = go.Figure()

    # The reference line goes behind the team markers.
    fig.add_trace(
        go.Scatter(
            x=[low, high],
            y=[low, high],
            mode="lines",
            name="Perfect prediction",
            line=dict(color="#A8B6C8", width=1.6, dash="dash"),
            hoverinfo="skip",
            showlegend=True,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=other_rows["Actual Win Rate"],
            y=other_rows["Predicted Win Rate"],
            mode="markers+text",
            text=other_labels,
            textposition="top center",
            textfont=dict(
                family="Segoe UI, Arial, sans-serif",
                size=10,
                color="#718198",
            ),
            customdata=other_customdata,
            marker=dict(
                color=other_colors,
                size=14,
                opacity=0.82,
                line=dict(color="#FFFFFF", width=1.5),
            ),
            hovertemplate=hover_template,
            name="Teams",
            showlegend=False,
        )
    )

    if not selected_row.empty:
        selected_meta = team_meta(selected_row.iloc[0]["Team"])
        fig.add_trace(
            go.Scatter(
                x=selected_row["Actual Win Rate"],
                y=selected_row["Predicted Win Rate"],
                mode="markers+text",
                text=selected_row["Abbr"],
                textposition="top center",
                textfont=dict(
                    family="Bahnschrift, Segoe UI, Arial, sans-serif",
                    size=13,
                    color="#0B1B33",
                ),
                customdata=selected_customdata,
                marker=dict(
                    color=[selected_meta["c1"]],
                    size=23,
                    opacity=1,
                    line=dict(color="#0B1B33", width=3),
                ),
                hovertemplate=hover_template,
                name="Selected team",
                showlegend=False,
            )
        )

    fig.update_layout(
        height=392,
        margin=dict(l=12, r=12, t=38, b=8),
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(family="Segoe UI, Arial, sans-serif", color="#52657D", size=12),
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.08,
            xanchor="left",
            x=0,
            bgcolor="rgba(0, 0, 0, 0)",
            font=dict(size=12, color="#40536B"),
            title_text="",
        ),
        hoverlabel=dict(
            bgcolor="#0B1B33",
            bordercolor="#0B1B33",
            font=dict(color="#FFFFFF", family="Segoe UI, Arial, sans-serif"),
        ),
    )
    fig.update_xaxes(
        title="Actual win rate",
        range=[low, high],
        tickformat=".0%",
        dtick=tick_step,
        showgrid=True,
        gridcolor="rgba(205, 219, 236, 0.34)",
        zeroline=False,
        ticklen=0,
        tickfont=dict(size=12, color="#72839A"),
        title_font=dict(size=12, color="#72839A"),
        linecolor="rgba(196, 211, 230, 0.65)",
        tickvals=x_tickvals,
        automargin=True,
        fixedrange=True,
    )
    fig.update_yaxes(
        title="Predicted win rate",
        range=[low, high],
        tickformat=".0%",
        dtick=tick_step,
        gridcolor="rgba(205, 219, 236, 0.42)",
        zeroline=False,
        tickfont=dict(size=12, color="#72839A"),
        title_font=dict(size=12, color="#72839A"),
        automargin=True,
        fixedrange=True,
    )
    return fig


def handle_league_click():
    """Select a team when its point in the league scatter is clicked."""
    state = st.session_state.get("league_chart")
    if not state:
        return

    selection = state.get("selection", {}) if hasattr(state, "get") else {}
    points = (
        selection.get("points", []) if hasattr(selection, "get") else []
    )
    if not points:
        return

    customdata = points[0].get("customdata") or []
    if not customdata:
        return

    clicked_team = customdata[0]
    if clicked_team in set(df["Team"]):
        st.session_state["team_selector"] = clicked_team


# ---------------------------------------------------------------------------
# Animated comparison card (iframe)
# ---------------------------------------------------------------------------

COMPARE_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { color-scheme: light; }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: transparent;
    color: #0B1B33;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif;
  }

  .compare-wrap {
    display: flex;
    flex-direction: column;
    width: 100%;
    height: 100%;
    padding: 2px 2px 1px;
  }

  .compare-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    min-height: 24px;
  }

  .legend {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 15px;
    color: #6E7F95;
    font-size: 11px;
    font-weight: 700;
  }

  .legend-item {
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }

  .legend-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
  }

  .legend-dot.actual { background: #0E9F6E; box-shadow: 0 0 0 4px rgba(14, 159, 110, 0.10); }
  .legend-dot.predicted { background: #2F6FED; box-shadow: 0 0 0 4px rgba(47, 111, 237, 0.10); }

  .badge {
    flex: 0 0 auto;
    padding: 5px 10px;
    border: 1px solid #FDE7C3;
    border-radius: 999px;
    background: #FFF8EC;
    color: #B45309;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    white-space: nowrap;
  }

  .rings {
    flex: 1 1 auto;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: clamp(12px, 5vw, 64px);
    min-height: 0;
    padding: 12px 0 4px;
  }

  .ring-col {
    flex: 1 1 0;
    min-width: 0;
    max-width: 340px;
    text-align: center;
  }

  .ring-wrap {
    position: relative;
    width: min(100%, 168px);
    aspect-ratio: 1 / 1;
    margin: 0 auto;
    border-radius: 50%;
    cursor: help;
    outline: none;
  }

  .ring-wrap:focus-visible {
    box-shadow: 0 0 0 4px rgba(47, 111, 237, 0.11);
  }

  svg {
    display: block;
    width: 100%;
    height: 100%;
    transform: rotate(-90deg);
    overflow: visible;
  }

  circle { fill: none; }
  .ticks { stroke: #DCE7F5; stroke-width: 1.35; stroke-dasharray: 1.3 6.4; opacity: 0.95; }
  .track { stroke-width: 12; }
  .arc { stroke-width: 12; stroke-linecap: round; filter: drop-shadow(0 4px 8px rgba(15, 42, 74, 0.10)); }

  .actual { --accent: #0E9F6E; --track: #E4F1EC; }
  .predicted { --accent: #2F6FED; --track: #E5EEFB; }

  .track { stroke: var(--track); }
  .arc { stroke: var(--accent); }

  .ring-value {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--accent);
    font-family: "Bahnschrift", "Segoe UI", Arial, sans-serif;
    font-size: clamp(28px, 7vw, 38px);
    font-weight: 800;
    letter-spacing: -0.035em;
    font-variant-numeric: tabular-nums;
    pointer-events: none;
  }

  .ring-label {
    margin-top: 10px;
    color: #172B45;
    font-family: "Bahnschrift", "Segoe UI", Arial, sans-serif;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.005em;
  }

  .ring-sub {
    margin-top: 3px;
    color: #8997A9;
    font-size: 11px;
    font-weight: 600;
  }

  .error-panel {
    display: grid;
    grid-template-columns: auto auto minmax(140px, 1fr);
    align-items: center;
    gap: 16px;
    margin-top: 12px;
    padding: 13px 15px;
    border: 1px solid #E7EEF8;
    border-radius: 18px;
    background: linear-gradient(135deg, #F9FBFD 0%, #F5FAFF 100%);
  }

  .error-head {
    display: flex;
    flex-direction: column;
    gap: 3px;
    white-space: nowrap;
  }

  .error-kicker {
    color: #7F8FA4;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.10em;
    text-transform: uppercase;
  }

  .error-caption {
    color: #73859B;
    font-size: 10px;
    font-weight: 700;
  }

  .error-value {
    color: #E07A15;
    font-family: "Bahnschrift", "Segoe UI", Arial, sans-serif;
    font-size: 28px;
    font-weight: 800;
    line-height: 1;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }

  .error-meter { min-width: 0; }

  .error-bar {
    height: 9px;
    overflow: hidden;
    border-radius: 999px;
    background: #E8EEF7;
  }

  .error-fill {
    display: block;
    width: 0%;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #F59E0B, #F97316);
  }

  .error-scale {
    display: flex;
    justify-content: space-between;
    margin-top: 5px;
    color: #95A3B5;
    font-size: 10px;
    font-weight: 600;
  }

  .tip {
    position: fixed;
    left: 0;
    top: 0;
    z-index: 9999;
    min-width: 165px;
    max-width: 250px;
    padding: 10px 12px;
    border: 1px solid #D8E4F3;
    border-radius: 12px;
    background: #FFFFFF;
    box-shadow: 0 15px 35px rgba(15, 42, 74, 0.18);
    opacity: 0;
    visibility: hidden;
    transform: translateY(4px);
    transition: opacity 0.12s ease, transform 0.12s ease, visibility 0.12s;
    pointer-events: none;
  }

  .tip.show {
    opacity: 1;
    visibility: visible;
    transform: translateY(0);
  }

  .tip-label {
    color: #7C8DA3;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.10em;
    text-transform: uppercase;
  }

  .tip-value {
    margin: 2px 0;
    color: #0B1B33;
    font-family: "Bahnschrift", "Segoe UI", Arial, sans-serif;
    font-size: 24px;
    font-weight: 800;
    line-height: 1.15;
  }

  .tip-note {
    color: #73849A;
    font-size: 10.5px;
    line-height: 1.45;
  }

  @media (max-width: 540px) {
    .rings { gap: 8px; }
    .ring-label { font-size: 13px; }
    .ring-sub { font-size: 10px; }
    .error-panel { grid-template-columns: minmax(0, 1fr) auto; gap: 10px; }
    .error-meter { grid-column: 1 / -1; }
  }
</style>
</head>
<body>
  <div class="compare-wrap">
    <div class="compare-top">
      <div class="legend">
        <span class="legend-item"><i class="legend-dot actual"></i>Actual</span>
        <span class="legend-item"><i class="legend-dot predicted"></i>Predicted</span>
      </div>
      <span class="badge">__DATA_BADGE__</span>
    </div>

    <div class="rings">
      <div class="ring-col actual">
        <div class="ring-wrap"
             tabindex="0"
             role="img"
             aria-label="Actual Win Rate __ACTUAL_PCT__ percent. __DETAIL__"
             data-label="Actual Win Rate"
             data-value="__ACTUAL_PCT__%"
             data-detail="__DETAIL__"
             data-target="__ACTUAL_TARGET__">
          <svg viewBox="0 0 180 180" aria-hidden="true">
            <circle class="ticks" cx="90" cy="90" r="88"/>
            <circle class="track" cx="90" cy="90" r="78"/>
            <circle class="arc" cx="90" cy="90" r="78"/>
          </svg>
          <span class="ring-value">0%</span>
        </div>
        <div class="ring-label">Actual Win Rate</div>
        <div class="ring-sub">Real season result</div>
      </div>

      <div class="ring-col predicted">
        <div class="ring-wrap"
             tabindex="0"
             role="img"
             aria-label="Predicted Win Rate __PREDICTED_PCT__ percent. __DETAIL__"
             data-label="Predicted Win Rate"
             data-value="__PREDICTED_PCT__%"
             data-detail="__DETAIL__"
             data-target="__PREDICTED_TARGET__">
          <svg viewBox="0 0 180 180" aria-hidden="true">
            <circle class="ticks" cx="90" cy="90" r="88"/>
            <circle class="track" cx="90" cy="90" r="78"/>
            <circle class="arc" cx="90" cy="90" r="78"/>
          </svg>
          <span class="ring-value">0%</span>
        </div>
        <div class="ring-label">Predicted Win Rate</div>
        <div class="ring-sub">Matrix model output</div>
      </div>
    </div>

    <div class="error-panel">
      <div class="error-head">
        <span class="error-kicker">Prediction Error</span>
        <span class="error-caption">__ERROR_DIRECTION__</span>
      </div>
      <div class="error-value" id="errorValue">0.0%</div>
      <div class="error-meter">
        <div class="error-bar"><i class="error-fill" id="errorFill"></i></div>
        <div class="error-scale"><span>0 pp</span><span>20+ pp</span></div>
      </div>
    </div>
  </div>

  <div id="tip" class="tip" role="status" aria-hidden="true"></div>

<script>
(function () {
  const CIRCUMFERENCE = 2 * Math.PI * 78;
  const DURATION = 1600;
  const reduceMotion = window.matchMedia(
    "(prefers-reduced-motion: reduce)"
  ).matches;
  const tip = document.getElementById("tip");
  const rings = Array.from(document.querySelectorAll(".ring-wrap"));

  function easeOutCubic(t) {
    return 1 - Math.pow(1 - t, 3);
  }

  function renderRing(ring, value) {
    const clamped = Math.max(0, Math.min(100, value));
    const arc = ring.querySelector(".arc");
    const number = ring.querySelector(".ring-value");

    arc.style.strokeDasharray = String(CIRCUMFERENCE);
    arc.style.strokeDashoffset = String(
      CIRCUMFERENCE * (1 - clamped / 100)
    );
    number.textContent = Math.round(clamped) + "%";
  }

  function animateRing(ring) {
    const target = Number(ring.dataset.target);

    if (reduceMotion) {
      renderRing(ring, target);
      return;
    }

    let start = null;

    function frame(timestamp) {
      if (start === null) start = timestamp;
      const progress = Math.min((timestamp - start) / DURATION, 1);
      renderRing(ring, target * easeOutCubic(progress));

      if (progress < 1) {
        requestAnimationFrame(frame);
      }
    }

    requestAnimationFrame(frame);
  }

  function setError(value) {
    document.getElementById("errorValue").textContent = value.toFixed(1) + "%";
    document.getElementById("errorFill").style.width =
      Math.min(value / 20, 1) * 100 + "%";
  }

  (function animateError() {
    const target = Number("__ERROR_TARGET__");

    if (reduceMotion) {
      setError(target);
      return;
    }

    let start = null;

    function frame(timestamp) {
      if (start === null) start = timestamp;
      const progress = Math.min((timestamp - start) / DURATION, 1);
      setError(target * easeOutCubic(progress));

      if (progress < 1) {
        requestAnimationFrame(frame);
      }
    }

    requestAnimationFrame(frame);
  })();

  function setTipContent(ring) {
    tip.replaceChildren();

    const label = document.createElement("div");
    label.className = "tip-label";
    label.textContent = ring.dataset.label;

    const value = document.createElement("div");
    value.className = "tip-value";
    value.textContent = ring.dataset.value;

    const note = document.createElement("div");
    note.className = "tip-note";
    note.textContent = ring.dataset.detail;

    tip.append(label, value, note);
  }

  function moveTip(x, y) {
    const pad = 8;
    const rect = tip.getBoundingClientRect();
    const left = Math.min(
      Math.max(pad, x + 14),
      Math.max(pad, window.innerWidth - rect.width - pad)
    );
    const top = Math.min(
      Math.max(pad, y + 14),
      Math.max(pad, window.innerHeight - rect.height - pad)
    );

    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }

  function showTip(ring, event) {
    setTipContent(ring);
    tip.classList.add("show");
    tip.setAttribute("aria-hidden", "false");

    if (event && typeof event.clientX === "number") {
      moveTip(event.clientX, event.clientY);
    } else {
      const rect = ring.getBoundingClientRect();
      moveTip(rect.left + rect.width / 2, rect.top + rect.height / 2);
    }
  }

  function hideTip() {
    tip.classList.remove("show");
    tip.setAttribute("aria-hidden", "true");
  }

  rings.forEach(function (ring) {
    animateRing(ring);

    ring.addEventListener("pointerenter", function (event) {
      showTip(ring, event);
    });
    ring.addEventListener("pointermove", function (event) {
      if (tip.classList.contains("show")) {
        moveTip(event.clientX, event.clientY);
      }
    });
    ring.addEventListener("pointerleave", hideTip);
    ring.addEventListener("focus", function () {
      showTip(ring, null);
    });
    ring.addEventListener("blur", hideTip);
  });
})();
</script>
</body>
</html>
"""


def build_comparison_html(selected, team: str, season: str) -> str:
    actual_pct = float(selected["Actual Win Rate"]) * 100
    predicted_pct = float(selected["Predicted Win Rate"]) * 100
    error_pct = abs(actual_pct - predicted_pct)
    bias = float(selected["Prediction Bias"])
    season_display = season.replace("-", "–")

    if abs(bias) < 0.00005:
        direction = "Exact match"
        detail_direction = "exact match"
    elif bias > 0:
        direction = "Model overpredicted"
        detail_direction = "overpredicted by"
    else:
        direction = "Model underpredicted"
        detail_direction = "underpredicted by"

    if abs(bias) < 0.00005:
        detail = f"{team} · {season_display} season · exact match"
    else:
        detail = (
            f"{team} · {season_display} season · "
            f"{detail_direction} {error_pct:.1f} pp"
        )

    replacements = {
        "__DATA_BADGE__": html_lib.escape(DATA_BADGE),
        "__ACTUAL_PCT__": f"{actual_pct:.1f}",
        "__PREDICTED_PCT__": f"{predicted_pct:.1f}",
        "__ACTUAL_TARGET__": f"{actual_pct:.4f}",
        "__PREDICTED_TARGET__": f"{predicted_pct:.4f}",
        "__ERROR_TARGET__": f"{error_pct:.4f}",
        "__ERROR_DIRECTION__": direction,
        "__DETAIL__": html_lib.escape(detail),
    }

    page = COMPARE_TEMPLATE
    for key, value in replacements.items():
        page = page.replace(key, value)
    return page


def render_html_iframe(page: str, height: int, alt: str) -> None:
    """Use the current Streamlit API, with a fallback for older installs."""
    if hasattr(st, "iframe"):
        st.iframe(page, height=height, alt=alt)
    else:
        components.html(page, height=height, scrolling=False)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
st.html(HERO_HTML)

st.html(
    section_header(
        "01",
        "Select a Team",
        "Pick a franchise and season to explore its win-rate forecast.",
    )
)

with st.container(key="control-panel"):
    team_column, season_column = st.columns([1.35, 0.8], gap="large")
    with team_column:
        team = st.selectbox(
            "Select a Team",
            df["Team"].tolist(),
            key="team_selector",
        )
    with season_column:
        season = st.selectbox(
            "Select Season",
            SEASONS,
            key="season_selector",
        )

selected = df.loc[df["Team"] == team].iloc[0]
selected_rank = int(
    ranked_df.index[ranked_df["Team"] == team][0] + 1
)

st.html(team_banner(team, season, selected, selected_rank))

st.html(
    section_header(
        "02",
        "Win Rate Comparison",
        "Actual and predicted win rates side by side. Hover over a ring to inspect the values.",
    )
)

with st.container(key="compare-panel"):
    render_html_iframe(
        build_comparison_html(selected, team, season),
        height=365,
        alt=f"Animated win-rate rings for {team} in {season}",
    )

st.html(
    section_header(
        "03",
        "League Comparison",
        "Each dot is a team: above the diagonal is an overprediction, below is an underprediction. Click any dot to focus that team.",
    )
)

with st.container(key="league-panel"):
    st.html(league_stats_html(df))
    st.plotly_chart(
        build_league_chart(df, team),
        width="stretch",
        theme=None,
        config={"displayModeBar": False, "displaylogo": False},
        key="league_chart",
        on_select=handle_league_click,
        selection_mode="points",
    )

st.html(
    section_header(
        "04",
        "Prediction vs Actual Ranking",
        "Teams ordered by predicted win rate, with the actual result and model error alongside.",
    )
)

with st.container(key="ranking-panel"):
    st.html(ranking_html(df, team))

st.html(
    """
    <div class="page-footer">
      <span>Linear Algebra Final Project · Matrix-Based Basketball Analytics</span>
      <span>Illustrative data · Built with Streamlit</span>
    </div>
    """
)
