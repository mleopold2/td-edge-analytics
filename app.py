import streamlit as st
import pandas as pd
import numpy as np
import requests
import pyarrow.parquet as pq
import math
import json
import hashlib

from io import BytesIO
from datetime import datetime, timezone
from pathlib import Path

# ============================================================
# TD EDGE ANALYTICS
# VERSION 12.0
# ADVANCED STATISTICAL RESEARCH EDITION
#
# Complete standalone app.py replacement.
# Uses free nflverse data.
# Historical sportsbook odds must be imported manually.
# Prediction storage is session-based unless a writable
# persistent storage location is configured.
# New models require independent historical validation.
# ============================================================

VERSION = "12.0"

BASE_URL = (
    "https://github.com/nflverse/"
    "nflverse-data/releases/download/"
)

SCHEDULE_URL = (
    "https://raw.githubusercontent.com/"
    "nflverse/nfldata/master/data/games.csv"
)

POSITIONS = ["QB", "RB", "WR", "TE", "FB"]

MARKETS = [
    "Anytime TD",
    "First TD",
    "2+ TD",
    "3+ TD",
]

MODELS = [
    "Season Probability",
    "V6 Probability",
    "Usage Probability",
    "V7 Probability",
    "Consensus Probability",
    "Weighted Consensus",
    "Workload Model",
    "Adaptive Consensus",
    "Adaptive Calibrated",
]

BASE_MODELS = MODELS[:7]

MARKET_DEFAULTS = {
    "Anytime TD": "Weighted Consensus",
    "First TD": "Usage Probability",
    "2+ TD": "Weighted Consensus Hybrid",
    "3+ TD": "Weighted Consensus Hybrid",
}

PAGES = [
    "Dashboard",
    "NFL Schedule",
    "Touchdown Probability Engine",
    "Game Matchup Research",
    "Weekly Leaderboard",
    "Best Value Leaderboard",
    "First Touchdown",
    "Multiple Touchdowns",
    "Team Scoring Projections",
    "Model Agreement",
    "Player Analytics",
    "Recent Performance",
    "Red Zone Report",
    "Defensive Matchups",
    "Team Opportunity Share",
    "Workload Trends",
    "Breakout Detector",
    "ATD Calculator",
    "Historical Backtesting",
    "Calibration Lab",
    "Position Model Analysis",
    "Independent Holdout Test",
    "Historical Odds Research",
    "Injury Impact",
    "Roster Intelligence",
    "Weekly Research Report",
    "Performance Tracker",
    "Closing Line Analysis",
    "Data Quality Center",
]

st.set_page_config(
    page_title="TD Edge Analytics 12.0",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .hero {
        background: linear-gradient(
            115deg, #101827, #1d395d
        );
        color: white;
        padding: 32px;
        border-radius: 12px;
        margin-bottom: 24px;
    }
    .hero h1 {
        color: white;
        margin-bottom: 12px;
    }
    .hero p {
        color: #dce6f5;
        margin-bottom: 0;
    }
    div[data-testid="stMetric"] {
        border: 1px solid #8993a3;
        border-radius: 10px;
        padding: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# GENERAL UTILITIES
# ============================================================

def clamp(value, low=0.000001, high=0.999999):
    return max(low, min(high, float(value)))


def safe_float(value, default=0.0):
    try:
        value = float(value)
        if not math.isfinite(value):
            return default
        return value
    except Exception:
        return default


def safe_div(numerator, denominator, default=0.0):
    if denominator == 0:
        return default
    return numerator / denominator


def fair_odds(probability):
    p = clamp(probability)

    if p >= 0.5:
        return int(round(-100 * p / (1 - p)))

    return int(round(100 * (1 - p) / p))


def implied_probability(odds):
    odds = safe_float(odds)

    if odds >= 100:
        return 100 / (odds + 100)

    if odds <= -100:
        return abs(odds) / (abs(odds) + 100)

    return np.nan


def decimal_odds(odds):
    odds = safe_float(odds)

    if odds >= 100:
        return 1 + odds / 100

    if odds <= -100:
        return 1 + 100 / abs(odds)

    return np.nan


def expected_value(probability, odds):
    d = decimal_odds(odds)

    if pd.isna(d):
        return np.nan

    return probability * d - 1


def poisson_tail(probability, count):
    p = clamp(probability)
    lam = -math.log(1 - p)

    cumulative = sum(
        math.exp(-lam)
        * lam ** k
        / math.factorial(k)
        for k in range(count)
    )

    return clamp(1 - cumulative)


def normalized_name(value):
    return "".join(
        character.lower()
        for character in str(value)
        if character.isalnum()
    )


def normalize_team(value):
    aliases = {
        "JAC": "JAX",
        "STL": "LA",
        "LAR": "LA",
        "OAK": "LV",
        "SD": "LAC",
        "WSH": "WAS",
    }

    value = str(value).strip().upper()

    return aliases.get(value, value)


def add_numeric_columns(frame, columns):
    frame = frame.copy()

    for column in columns:
        if column not in frame.columns:
            frame[column] = 0

        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        ).fillna(0)

    return frame


def export_csv(frame, filename, key=None):
    st.download_button(
        "Export CSV",
        frame.to_csv(index=False).encode("utf-8"),
        filename,
        "text/csv",
        key=key,
    )


def show_table(frame, filename=None, key=None):
    if frame is None or frame.empty:
        st.info("No matching records are available.")
        return

    st.dataframe(
        frame,
        use_container_width=True,
        hide_index=True,
    )

    if filename:
        export_csv(frame, filename, key)


def probability_display(frame, columns):
    result = frame.copy()

    for column in columns:
        if column in result.columns:
            result[column] = (
                result[column] * 100
            ).round(3)

    return result


def brier_score(actual, predicted):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)

    return float(np.mean((p - a) ** 2))


def log_loss(actual, predicted):
    a = np.asarray(actual, dtype=float)

    p = np.clip(
        np.asarray(predicted, dtype=float),
        0.000001,
        0.999999,
    )

    return float(
        -np.mean(
            a * np.log(p)
            + (1 - a) * np.log(1 - p)
        )
    )


def wilson_interval(successes, observations, z=1.96):
    if observations <= 0:
        return 0.0, 1.0

    p = successes / observations

    denominator = 1 + z * z / observations

    center = (
        p + z * z / (2 * observations)
    ) / denominator

    margin = (
        z
        * math.sqrt(
            p * (1 - p) / observations
            + z * z / (4 * observations ** 2)
        )
        / denominator
    )

    return max(0, center - margin), min(1, center + margin)


def game_key(team, opponent):
    return " vs ".join(sorted([team, opponent]))


# ============================================================
# FREE DATA SOURCES
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def download_parquet(path):
    response = requests.get(
        BASE_URL + path,
        timeout=180,
    )

    response.raise_for_status()

    return pq.read_table(
        BytesIO(response.content)
    ).to_pandas()


@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule(season):
    response = requests.get(
        SCHEDULE_URL,
        timeout=90,
    )

    response.raise_for_status()

    frame = pd.read_csv(
        BytesIO(response.content),
        low_memory=False,
    )

    frame = frame[
        (frame["season"] == season)
        & (frame["game_type"] == "REG")
    ].copy()

    for column in ["home_team", "away_team"]:
        frame[column] = frame[column].map(normalize_team)

    for column in [
        "home_score",
        "away_score",
        "spread_line",
        "total_line",
    ]:
        if column not in frame.columns:
            frame[column] = np.nan

        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    return frame.sort_values(
        ["week", "gameday"]
    ).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_player_data(season):
    frame = download_parquet(
        f"stats_player/stats_player_week_{season}.parquet"
    )

    if "season_type" in frame.columns:
        frame = frame[
            frame["season_type"] == "REG"
        ].copy()

    if "recent_team" not in frame.columns:
        if "team" in frame.columns:
            frame["recent_team"] = frame["team"]
        else:
            frame["recent_team"] = "UNK"

    if "player_display_name" not in frame.columns:
        frame["player_display_name"] = frame.get(
            "player_name",
            frame["player_id"],
        )

    frame = frame[
        frame["position"].isin(POSITIONS)
    ].copy()

    frame = add_numeric_columns(
        frame,
        [
            "week",
            "rushing_tds",
            "receiving_tds",
            "carries",
            "targets",
            "receptions",
            "rushing_yards",
            "receiving_yards",
        ],
    )

    frame["week"] = frame["week"].astype(int)

    frame["recent_team"] = frame[
        "recent_team"
    ].map(normalize_team)

    frame["touchdowns"] = (
        frame["rushing_tds"]
        + frame["receiving_tds"]
    )

    frame["scored_td"] = (
        frame["touchdowns"] >= 1
    ).astype(int)

    frame["scored_2"] = (
        frame["touchdowns"] >= 2
    ).astype(int)

    frame["scored_3"] = (
        frame["touchdowns"] >= 3
    ).astype(int)

    frame["opportunities"] = (
        frame["carries"] + frame["targets"]
    )

    return frame.sort_values(
        ["week", "player_id"]
    ).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_play_data(season):
    url = (
        BASE_URL
        + f"pbp/play_by_play_{season}.parquet"
    )

    response = requests.get(
        url,
        timeout=180,
    )

    response.raise_for_status()

    parquet = pq.ParquetFile(
        BytesIO(response.content)
    )

    desired = [
        "game_id",
        "game_date",
        "week",
        "season_type",
        "posteam",
        "defteam",
        "yardline_100",
        "play_type",
        "play_id",
        "qtr",
        "game_seconds_remaining",
        "rusher_player_id",
        "receiver_player_id",
        "td_player_id",
        "rush_attempt",
        "pass_attempt",
        "rush_touchdown",
        "pass_touchdown",
        "touchdown",
        "no_play",
    ]

    available = [
        c for c in desired
        if c in parquet.schema.names
    ]

    frame = parquet.read(
        columns=available
    ).to_pandas()

    if "season_type" in frame.columns:
        frame = frame[
            frame["season_type"] == "REG"
        ].copy()

    frame = add_numeric_columns(
        frame,
        [
            "week",
            "rush_attempt",
            "pass_attempt",
            "rush_touchdown",
            "pass_touchdown",
            "touchdown",
            "no_play",
        ],
    )

    for column in [
        "rusher_player_id",
        "receiver_player_id",
        "td_player_id",
    ]:
        if column not in frame.columns:
            frame[column] = None

    frame = frame[
        frame["no_play"] != 1
    ].copy()

    frame["week"] = frame["week"].astype(int)

    for column in ["posteam", "defteam"]:
        frame[column] = frame[column].map(
            lambda x: normalize_team(x)
            if pd.notna(x)
            else None
        )

    return frame.reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_rosters(season):
    candidates = [
        f"weekly_rosters/roster_weekly_{season}.parquet",
        f"rosters/roster_weekly_{season}.parquet",
        f"rosters/roster_{season}.parquet",
    ]

    for path in candidates:
        try:
            frame = download_parquet(path)

            if "gsis_id" in frame.columns:
                frame["player_id"] = frame["gsis_id"]

            if "player_id" not in frame.columns:
                continue

            if "team" in frame.columns:
                frame["team"] = frame["team"].map(
                    normalize_team
                )

            if "status" not in frame.columns:
                frame["status"] = "UNKNOWN"

            frame["source_file"] = path

            return frame

        except Exception:
            continue

    return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def build_opportunities(pbp):
    columns = [
        "game_id",
        "week",
        "posteam",
        "defteam",
        "yardline_100",
    ]

    rush = pbp[
        (pbp["rush_attempt"] == 1)
        & pbp["rusher_player_id"].notna()
    ][columns + [
        "rusher_player_id",
        "rush_touchdown",
    ]].copy()

    rush = rush.rename(
        columns={
            "rusher_player_id": "player_id",
            "rush_touchdown": "td",
        }
    )

    rush["type"] = "Carry"

    receiving = pbp[
        (pbp["pass_attempt"] == 1)
        & pbp["receiver_player_id"].notna()
    ][columns + [
        "receiver_player_id",
        "pass_touchdown",
    ]].copy()

    receiving = receiving.rename(
        columns={
            "receiver_player_id": "player_id",
            "pass_touchdown": "td",
        }
    )

    receiving["type"] = "Target"

    frame = pd.concat(
        [rush, receiving],
        ignore_index=True,
    )

    frame["yardline_100"] = pd.to_numeric(
        frame["yardline_100"],
        errors="coerce",
    )

    frame["opportunity"] = 1

    frame["carry"] = (
        frame["type"] == "Carry"
    ).astype(int)

    frame["target"] = (
        frame["type"] == "Target"
    ).astype(int)

    frame["red_zone"] = (
        frame["yardline_100"].between(1, 20)
    ).astype(int)

    frame["goal_line"] = (
        frame["yardline_100"].between(1, 5)
    ).astype(int)

    frame["zone"] = np.select(
        [
            frame["goal_line"] == 1,
            frame["red_zone"] == 1,
        ],
        [
            "Goal Line",
            "Red Zone",
        ],
        default="Outside Red Zone",
    )

    frame["rz_carry"] = (
        frame["red_zone"] * frame["carry"]
    )

    frame["rz_target"] = (
        frame["red_zone"] * frame["target"]
    )

    frame["gl_carry"] = (
        frame["goal_line"] * frame["carry"]
    )

    frame["gl_target"] = (
        frame["goal_line"] * frame["target"]
    )

    return frame


@st.cache_data(ttl=3600, show_spinner=False)
def first_touchdown_records(pbp):
    frame = pbp[
        pbp["touchdown"] == 1
    ].copy()

    if frame.empty:
        return pd.DataFrame(
            columns=[
                "game_id",
                "week",
                "player_id",
            ]
        )

    if "play_id" in frame.columns:
        frame = frame.sort_values(
            ["game_id", "play_id"]
        )
    else:
        frame = frame.sort_values(
            ["game_id", "week"]
        )

    frame = frame.groupby(
        "game_id",
        as_index=False,
    ).head(1).copy()

    frame["player_id"] = frame["td_player_id"]

    rush_mask = (
        frame["player_id"].isna()
        & (frame["rush_touchdown"] == 1)
    )

    frame.loc[
        rush_mask,
        "player_id",
    ] = frame.loc[
        rush_mask,
        "rusher_player_id",
    ]

    pass_mask = (
        frame["player_id"].isna()
        & (frame["pass_touchdown"] == 1)
    )

    frame.loc[
        pass_mask,
        "player_id",
    ] = frame.loc[
        pass_mask,
        "receiver_player_id",
    ]

    return frame[
        ["game_id", "week", "player_id"]
    ].reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def season_bundle(season):
    players = load_player_data(season)
    schedule = load_schedule(season)
    pbp = load_play_data(season)
    plays = build_opportunities(pbp)
    rosters = load_rosters(season)
    first = first_touchdown_records(pbp)

    return (
        players,
        schedule,
        pbp,
        plays,
        rosters,
        first,
    )


# ============================================================
# ROSTER ELIGIBILITY
# ============================================================

UNAVAILABLE_STATUSES = {
    "RES",
    "IR",
    "PUP",
    "NFI",
    "SUS",
    "SUSP",
    "CUT",
    "RET",
    "DEV",
    "INACTIVE",
    "INA",
    "OUT",
}


def roster_snapshot(rosters, week, historical=True):
    if rosters.empty:
        return {}

    frame = rosters.copy()

    if "week" in frame.columns:
        frame["week"] = pd.to_numeric(
            frame["week"],
            errors="coerce",
        )

        frame = frame[
            frame["week"] < week
        ].sort_values("week")

    elif historical:
        return {}

    frame = frame.dropna(
        subset=["player_id"]
    )

    frame = frame.drop_duplicates(
        "player_id",
        keep="last",
    )

    return frame.set_index(
        "player_id"
    ).to_dict("index")


def roster_status(snapshot, player_id):
    record = snapshot.get(player_id, {})

    status = record.get(
        "status",
        "UNKNOWN",
    )

    if pd.isna(status):
        return "UNKNOWN"

    return str(status).upper()


def is_unavailable(status):
    return status in UNAVAILABLE_STATUSES


# ============================================================
# PLAYER SUMMARIES
# ============================================================

def summarize_players(players):
    if players.empty:
        return pd.DataFrame()

    frame = players.sort_values("week")

    result = frame.groupby(
        "player_id",
        as_index=False,
    ).agg(
        Player=("player_display_name", "last"),
        Team=("recent_team", "last"),
        Position=("position", "last"),
        Games=("week", "nunique"),
        Last_Week=("week", "max"),
        Touchdowns=("touchdowns", "sum"),
        TD_Games=("scored_td", "sum"),
        Two_TD_Games=("scored_2", "sum"),
        Three_TD_Games=("scored_3", "sum"),
        Carries=("carries", "sum"),
        Targets=("targets", "sum"),
        Receptions=("receptions", "sum"),
        Opportunities=("opportunities", "sum"),
        Rushing_Yards=("rushing_yards", "sum"),
        Receiving_Yards=("receiving_yards", "sum"),
    )

    result["TD Frequency %"] = (
        100 * result["TD_Games"] / result["Games"]
    )

    result["2+ TD Rate %"] = (
        100 * result["Two_TD_Games"] / result["Games"]
    )

    result["3+ TD Rate %"] = (
        100 * result["Three_TD_Games"] / result["Games"]
    )

    result["Opportunities/Game"] = (
        result["Opportunities"] / result["Games"]
    )

    result["Carries/Game"] = (
        result["Carries"] / result["Games"]
    )

    result["Targets/Game"] = (
        result["Targets"] / result["Games"]
    )

    return result


def red_zone_report(plays, metadata):
    if plays.empty:
        return pd.DataFrame()

    result = plays.groupby(
        ["player_id", "posteam"],
        as_index=False,
    ).agg(
        Games=("game_id", "nunique"),
        Opportunities=("opportunity", "sum"),
        Red_Zone_Opportunities=("red_zone", "sum"),
        Goal_Line_Opportunities=("goal_line", "sum"),
        Red_Zone_Carries=("rz_carry", "sum"),
        Red_Zone_Targets=("rz_target", "sum"),
        Goal_Line_Carries=("gl_carry", "sum"),
        Goal_Line_Targets=("gl_target", "sum"),
        Touchdowns=("td", "sum"),
    )

    result = result.merge(
        metadata[
            ["player_id", "Player", "Position"]
        ],
        on="player_id",
        how="left",
    )

    return result.rename(
        columns={"posteam": "Team"}
    )


def defensive_report(pbp, plays, metadata):
    if plays.empty:
        return pd.DataFrame()

    tagged = plays.merge(
        metadata[
            ["player_id", "Position"]
        ],
        on="player_id",
        how="left",
    )

    games = pbp.dropna(
        subset=["defteam"]
    ).groupby(
        "defteam"
    )["game_id"].nunique()

    result = tagged.groupby(
        ["defteam", "Position"],
        as_index=False,
    ).agg(
        Touchdowns=("td", "sum"),
        Opportunities=("opportunity", "sum"),
        Red_Zone_Allowed=("red_zone", "sum"),
        Goal_Line_Allowed=("goal_line", "sum"),
    )

    result["Games"] = result[
        "defteam"
    ].map(games).fillna(0)

    result["TDs/Game"] = (
        result["Touchdowns"]
        / result["Games"].replace(0, np.nan)
    )

    result["Red Zone/Game"] = (
        result["Red_Zone_Allowed"]
        / result["Games"].replace(0, np.nan)
    )

    result["Goal Line/Game"] = (
        result["Goal_Line_Allowed"]
        / result["Games"].replace(0, np.nan)
    )

    result["Position Percentile"] = (
        result.groupby("Position")["TDs/Game"]
        .rank(pct=True)
        * 100
    )

    result["Matchup Grade"] = pd.cut(
        result["Position Percentile"],
        bins=[0, 20, 40, 60, 80, 100],
        labels=["F", "D", "C", "B", "A"],
        include_lowest=True,
    )

    return result.rename(
        columns={"defteam": "Defense"}
    )


# ============================================================
# TEAM SCORING MODEL
# ============================================================

def team_scoring_projections(
    schedule,
    week,
    include_market=False,
):
    history = schedule[
        (schedule["week"] < week)
        & schedule["home_score"].notna()
        & schedule["away_score"].notna()
    ]

    home = history[
        [
            "home_team",
            "home_score",
            "away_score",
        ]
    ].rename(
        columns={
            "home_team": "Team",
            "home_score": "Points",
            "away_score": "Allowed",
        }
    )

    away = history[
        [
            "away_team",
            "away_score",
            "home_score",
        ]
    ].rename(
        columns={
            "away_team": "Team",
            "away_score": "Points",
            "home_score": "Allowed",
        }
    )

    combined = pd.concat(
        [home, away],
        ignore_index=True,
    )

    averages = combined.groupby("Team").agg(
        Points=("Points", "mean"),
        Allowed=("Allowed", "mean"),
        Games=("Points", "size"),
    ).to_dict("index")

    league_average = (
        combined["Points"].mean()
        if not combined.empty
        else 22.0
    )

    records = []

    for _, game in schedule[
        schedule["week"] == week
    ].iterrows():

        for location in ["Home", "Away"]:
            if location == "Home":
                team = game["home_team"]
                opponent = game["away_team"]
                direction = 1
            else:
                team = game["away_team"]
                opponent = game["home_team"]
                direction = -1

            own = averages.get(team, {})
            defense = averages.get(opponent, {})

            own_points = own.get(
                "Points",
                league_average,
            )

            allowed = defense.get(
                "Allowed",
                league_average,
            )

            historical = (
                0.55 * own_points
                + 0.45 * allowed
                + 0.65 * direction
            )

            total = game["total_line"]
            spread = game["spread_line"]

            market_points = np.nan

            if pd.notna(total) and pd.notna(spread):
                market_points = (
                    total + direction * spread
                ) / 2

            projection = historical

            source = "Historical"

            if include_market and pd.notna(market_points):
                projection = (
                    0.45 * historical
                    + 0.55 * market_points
                )

                source = "Historical + Market"

            records.append({
                "Team": team,
                "Opponent": opponent,
                "Location": location,
                "Historical Points/Game": own_points,
                "Opponent Points Allowed/Game": allowed,
                "Market Implied Points": market_points,
                "Projected Points": projection,
                "Game Total": total,
                "Spread": spread,
                "Source": source,
            })

    return pd.DataFrame(records)


# ============================================================
# MODEL CONTEXT
# ============================================================

def make_model_context(
    history,
    pbp,
    plays,
    first,
    window,
):
    cutoff = int(history["week"].max())

    recent_start = cutoff - window + 1

    pbp = pbp[
        pbp["week"] <= cutoff
    ].copy()

    plays = plays[
        plays["week"] <= cutoff
    ].copy()

    recent = history[
        history["week"] >= recent_start
    ]

    recent_plays = plays[
        plays["week"] >= recent_start
    ]

    metadata = summarize_players(history)

    tagged = plays.merge(
        metadata[
            ["player_id", "Position"]
        ],
        on="player_id",
        how="left",
    )

    conversion = tagged.groupby(
        ["Position", "zone", "type"]
    ).agg(
        TD=("td", "sum"),
        N=("opportunity", "sum"),
    ).to_dict("index")

    global_conversion = plays.groupby(
        ["zone", "type"]
    ).agg(
        TD=("td", "sum"),
        N=("opportunity", "sum"),
    ).to_dict("index")

    defense_games = pbp.dropna(
        subset=["defteam"]
    ).groupby(
        "defteam"
    )["game_id"].nunique().to_dict()

    defense_tds = tagged.groupby(
        ["defteam", "Position"]
    )["td"].sum().to_dict()

    league_tds = tagged.groupby(
        "Position"
    )["td"].sum().to_dict()

    team_usage = recent_plays.groupby(
        "posteam"
    ).agg(
        Opportunities=("opportunity", "sum"),
        RedZone=("red_zone", "sum"),
        GoalLine=("goal_line", "sum"),
    ).to_dict("index")

    position_rates = history.groupby(
        "position"
    )["scored_td"].mean().to_dict()

    first_history = first[
        first["week"] <= cutoff
    ]

    first_counts = first_history[
        "player_id"
    ].value_counts().to_dict()

    game_count = pbp["game_id"].nunique()

    return {
        "cutoff": cutoff,
        "metadata": metadata,
        "player_groups": {
            k: v for k, v
            in history.groupby("player_id")
        },
        "recent_groups": {
            k: v for k, v
            in recent.groupby("player_id")
        },
        "play_groups": {
            k: v for k, v
            in plays.groupby("player_id")
        },
        "recent_play_groups": {
            k: v for k, v
            in recent_plays.groupby("player_id")
        },
        "conversion": conversion,
        "global_conversion": global_conversion,
        "defense_games": defense_games,
        "defense_tds": defense_tds,
        "league_tds": league_tds,
        "team_usage": team_usage,
        "position_rates": position_rates,
        "first_counts": first_counts,
        "game_count": game_count,
    }


def conversion_rate(context, position, zone, kind):
    defaults = {
        "Outside Red Zone": 0.015,
        "Red Zone": 0.08,
        "Goal Line": 0.30,
    }

    default = defaults[zone]

    global_record = context[
        "global_conversion"
    ].get((zone, kind), {})

    global_rate = (
        global_record.get("TD", 0)
        + 30 * default
    ) / (
        global_record.get("N", 0) + 30
    )

    record = context["conversion"].get(
        (position, zone, kind),
        {},
    )

    return (
        record.get("TD", 0)
        + 30 * global_rate
    ) / (
        record.get("N", 0) + 30
    )


# ============================================================
# CORE PREDICTION MODELS
# ============================================================

def predict_player(context, player_id, opponent):
    history = context["player_groups"].get(
        player_id
    )

    if history is None or history.empty:
        return None

    latest = history.iloc[-1]

    team = latest["recent_team"]
    position = latest["position"]

    games = history["week"].nunique()

    scores = int(history["scored_td"].sum())

    recent = context["recent_groups"].get(
        player_id,
        history.iloc[0:0],
    )

    recent_games = recent["week"].nunique()

    recent_scores = recent["scored_td"].sum()

    baseline = (scores + 1) / (games + 4)

    recent_probability = (
        recent_scores + 4 * baseline
    ) / (recent_games + 4)

    legacy = (
        0.65 * baseline
        + 0.35 * recent_probability
    )

    player_plays = context["play_groups"].get(
        player_id,
        pd.DataFrame(),
    )

    recent_plays = context[
        "recent_play_groups"
    ].get(
        player_id,
        pd.DataFrame(),
    )

    expected_tds = 0.0

    zones = [
        "Outside Red Zone",
        "Red Zone",
        "Goal Line",
    ]

    for zone in zones:
        for kind in ["Carry", "Target"]:

            season_count = 0
            recent_count = 0

            if not player_plays.empty:
                season_count = len(
                    player_plays[
                        (player_plays["zone"] == zone)
                        & (player_plays["type"] == kind)
                    ]
                )

            if not recent_plays.empty:
                recent_count = len(
                    recent_plays[
                        (recent_plays["zone"] == zone)
                        & (recent_plays["type"] == kind)
                    ]
                )

            season_usage = season_count / games

            recent_usage = (
                recent_count + 4 * season_usage
            ) / (recent_games + 4)

            projected_usage = (
                0.60 * season_usage
                + 0.40 * recent_usage
            )

            expected_tds += (
                projected_usage
                * conversion_rate(
                    context,
                    position,
                    zone,
                    kind,
                )
            )

    total_defense_games = sum(
        context["defense_games"].values()
    )

    league_rate = safe_div(
        context["league_tds"].get(position, 0),
        total_defense_games,
        0.2,
    )

    opponent_games = context[
        "defense_games"
    ].get(opponent, 0)

    opponent_tds = context[
        "defense_tds"
    ].get((opponent, position), 0)

    opponent_rate = (
        opponent_tds + 6 * league_rate
    ) / (opponent_games + 6)

    defense_factor = clamp(
        safe_div(
            opponent_rate,
            league_rate,
            1.0,
        ),
        0.75,
        1.25,
    )

    usage_probability = (
        1 - math.exp(
            -expected_tds * defense_factor
        )
    )

    if player_plays.empty:
        usage_probability = baseline

    recent_opportunities = recent[
        "opportunities"
    ].sum()

    season_opportunities = history[
        "opportunities"
    ].sum()

    season_usage_pg = (
        season_opportunities / games
    )

    recent_usage_pg = safe_div(
        recent_opportunities,
        recent_games,
        season_usage_pg,
    )

    workload_ratio = safe_div(
        recent_usage_pg,
        season_usage_pg,
        1.0,
    )

    rz = 0
    gl = 0
    play_count = 0

    if not recent_plays.empty:
        team_plays = recent_plays[
            recent_plays["posteam"] == team
        ]

        rz = int(team_plays["red_zone"].sum())
        gl = int(team_plays["goal_line"].sum())
        play_count = len(team_plays)

    team_totals = context[
        "team_usage"
    ].get(team, {})

    opportunity_share = safe_div(
        play_count,
        team_totals.get("Opportunities", 0),
    )

    rz_share = safe_div(
        rz,
        team_totals.get("RedZone", 0),
    )

    gl_share = safe_div(
        gl,
        team_totals.get("GoalLine", 0),
    )

    share_factor = clamp(
        1 + 0.15 * (
            rz_share - opportunity_share
        ),
        0.90,
        1.10,
    )

    usage_probability = clamp(
        usage_probability * share_factor
    )

    usage_weight = (
        0.45 * games / (games + 4)
    )

    if player_plays.empty:
        usage_weight = 0

    v7 = (
        (1 - usage_weight) * baseline
        + usage_weight * usage_probability
    )

    consensus = np.mean([
        baseline,
        legacy,
        usage_probability,
        v7,
    ])

    weighted = (
        0.15 * baseline
        + 0.10 * legacy
        + 0.45 * usage_probability
        + 0.30 * v7
    )

    workload_multiplier = clamp(
        1 + 0.35 * (workload_ratio - 1),
        0.70,
        1.35,
    )

    weighted_lambda = -math.log(
        1 - clamp(weighted)
    )

    workload = (
        1 - math.exp(
            -weighted_lambda
            * workload_multiplier
        )
    )

    position_prior = context[
        "position_rates"
    ].get(position, 0.15)

    two_rate = (
        history["scored_2"].sum()
        + 8 * poisson_tail(
            position_prior,
            2,
        )
    ) / (games + 8)

    three_rate = (
        history["scored_3"].sum()
        + 12 * poisson_tail(
            position_prior,
            3,
        )
    ) / (games + 12)

    record = {
        "player_id": player_id,
        "Player": latest["player_display_name"],
        "Team": team,
        "Position": position,
        "Opponent": opponent,
        "Games": games,
        "Touchdowns": int(
            history["touchdowns"].sum()
        ),
        "Last Week": int(latest["week"]),
        "Recent Games": recent_games,
        "Season Probability": clamp(baseline),
        "V6 Probability": clamp(legacy),
        "Usage Probability": clamp(
            usage_probability
        ),
        "V7 Probability": clamp(v7),
        "Consensus Probability": clamp(
            consensus
        ),
        "Weighted Consensus": clamp(weighted),
        "Workload Model": clamp(workload),
        "Adaptive Consensus": clamp(weighted),
        "Adaptive Calibrated": clamp(weighted),
        "Position Prior": clamp(position_prior),
        "Recent Carries/Game": safe_div(
            recent["carries"].sum(),
            recent_games,
        ),
        "Recent Targets/Game": safe_div(
            recent["targets"].sum(),
            recent_games,
        ),
        "Recent Opportunities/Game": recent_usage_pg,
        "Season Opportunities/Game": season_usage_pg,
        "Workload Change %": (
            100 * (workload_ratio - 1)
        ),
        "Red Zone Opportunities": rz,
        "Goal Line Opportunities": gl,
        "Opportunity Share %": (
            opportunity_share * 100
        ),
        "Red Zone Share %": rz_share * 100,
        "Goal Line Share %": gl_share * 100,
        "Opponent Position TDs/Game": opponent_rate,
        "Defense Factor": defense_factor,
        "Expected TDs": expected_tds * defense_factor,
        "Historical 2+ TD Rate": two_rate,
        "Historical 3+ TD Rate": three_rate,
        "First TD Count": context[
            "first_counts"
        ].get(player_id, 0),
    }

    return record


# ============================================================
# PREGAME PREDICTION GENERATION
# ============================================================

def completed_games(schedule):
    return schedule[
        schedule["home_score"].notna()
        & schedule["away_score"].notna()
    ]


def available_week(schedule, players):
    pending = schedule[
        schedule["home_score"].isna()
        | schedule["away_score"].isna()
    ]

    if not pending.empty:
        return int(pending["week"].min())

    return min(
        18,
        int(players["week"].max()) + 1,
    )


def generate_predictions(
    players,
    schedule,
    pbp,
    plays,
    rosters,
    first,
    week,
    positions,
    minimum,
    window,
    require_recent=True,
    exclude_unavailable=True,
    historical=True,
):
    prior = players[
        players["week"] < week
    ].copy()

    if prior.empty:
        return pd.DataFrame()

    prior_pbp = pbp[
        pbp["week"] < week
    ]

    if prior_pbp.empty:
        return pd.DataFrame()

    cutoff = min(
        int(prior["week"].max()),
        int(prior_pbp["week"].max()),
    )

    prior = prior[
        prior["week"] <= cutoff
    ]

    context = make_model_context(
        prior,
        pbp,
        plays,
        first,
        window,
    )

    snapshot = roster_snapshot(
        rosters,
        week,
        historical=historical,
    )

    matchups = {}

    games = schedule[
        schedule["week"] == week
    ]

    for _, game in games.iterrows():
        matchups[game["home_team"]] = (
            game["away_team"],
            game["game_id"],
        )

        matchups[game["away_team"]] = (
            game["home_team"],
            game["game_id"],
        )

    projections = team_scoring_projections(
        schedule,
        week,
        include_market=False,
    )

    points_map = {}

    if not projections.empty:
        points_map = projections.set_index(
            "Team"
        )["Projected Points"].to_dict()

    rows = []

    for _, player in context[
        "metadata"
    ].iterrows():

        if player["Position"] not in positions:
            continue

        if player["Games"] < minimum:
            continue

        if (
            require_recent
            and player["Last_Week"] < cutoff - 1
        ):
            continue

        player_id = player["player_id"]

        status = roster_status(
            snapshot,
            player_id,
        )

        if (
            exclude_unavailable
            and is_unavailable(status)
        ):
            continue

        team = player["Team"]

        roster_team = snapshot.get(
            player_id,
            {},
        ).get("team")

        if pd.notna(roster_team):
            roster_team = normalize_team(
                roster_team
            )

            if roster_team in matchups:
                team = roster_team

        if team not in matchups:
            continue

        opponent, game_id = matchups[team]

        result = predict_player(
            context,
            player_id,
            opponent,
        )

        if result is None:
            continue

        result["Team"] = team
        result["Game ID"] = game_id
        result["Game"] = game_key(team, opponent)
        result["Roster Status"] = status
        result["Week"] = week
        result["Data Cutoff"] = cutoff
        result["Projected Team Points"] = (
            points_map.get(team, 22.0)
        )

        rows.append(result)

    return pd.DataFrame(rows)


# ============================================================
# ADAPTIVE MODEL TRAINING
# ============================================================

def learn_weights(training):
    if training.empty or len(training) < 200:
        return {
            "Season Probability": 0.15,
            "V6 Probability": 0.10,
            "Usage Probability": 0.45,
            "V7 Probability": 0.30,
            "Consensus Probability": 0.0,
            "Weighted Consensus": 0.0,
            "Workload Model": 0.0,
        }

    losses = {}

    for model in BASE_MODELS:
        losses[model] = brier_score(
            training["Actual"],
            training[model],
        )

    minimum_loss = min(losses.values())

    raw = {
        model: math.exp(
            -150 * (loss - minimum_loss)
        )
        for model, loss in losses.items()
    }

    total = sum(raw.values())

    return {
        model: value / total
        for model, value in raw.items()
    }


def apply_weights(frame, weights):
    result = np.zeros(len(frame))

    for model, weight in weights.items():
        if model in frame.columns:
            result += (
                frame[model].to_numpy()
                * weight
            )

    return np.clip(
        result,
        0.000001,
        0.999999,
    )


def fit_calibration(
    training,
    prediction_column,
    actual_column="Actual",
    bins=10,
    position_specific=True,
):
    if training.empty:
        return {}

    frame = training.copy()

    frame["Bin"] = np.minimum(
        bins - 1,
        np.floor(
            frame[prediction_column] * bins
        ).astype(int),
    )

    result = {}

    global_groups = frame.groupby("Bin")

    for bin_number, group in global_groups:
        result[("ALL", int(bin_number))] = {
            "N": len(group),
            "Actual": group[actual_column].sum(),
            "Predicted": group[
                prediction_column
            ].mean(),
        }

    if position_specific:
        for (
            position,
            bin_number,
        ), group in frame.groupby(
            ["Position", "Bin"]
        ):
            result[
                (position, int(bin_number))
            ] = {
                "N": len(group),
                "Actual": group[
                    actual_column
                ].sum(),
                "Predicted": group[
                    prediction_column
                ].mean(),
            }

    return result


def calibrated_probability(
    probability,
    position,
    calibration,
    bins=10,
):
    p = clamp(probability)

    bin_number = min(
        bins - 1,
        int(p * bins),
    )

    global_record = calibration.get(
        ("ALL", bin_number),
        {},
    )

    global_n = global_record.get("N", 0)

    global_rate = (
        global_record.get("Actual", 0)
        + 60 * p
    ) / (global_n + 60)

    position_record = calibration.get(
        (position, bin_number),
        {},
    )

    position_n = position_record.get("N", 0)

    position_rate = (
        position_record.get("Actual", 0)
        + 80 * global_rate
    ) / (position_n + 80)

    return clamp(
        0.25 * p + 0.75 * position_rate
    )


def apply_calibration(
    frame,
    prediction_column,
    calibration,
    bins=10,
):
    return np.array([
        calibrated_probability(
            probability,
            position,
            calibration,
            bins,
        )
        for probability, position in zip(
            frame[prediction_column],
            frame["Position"],
        )
    ])


# ============================================================
# MARKET-SPECIFIC MODELS
# ============================================================

def market_probability_columns(market):
    if market == "Anytime TD":
        return MODELS + [
            "Historical Position Baseline",
        ]

    if market == "First TD":
        return [
            f"First::{model}"
            for model in MODELS
        ]

    prefix = "Two" if market == "2+ TD" else "Three"

    return [
        f"{prefix}::{model}"
        for model in MODELS
    ] + [
        f"{prefix}::{model} Hybrid"
        for model in MODELS
    ]


def add_market_probabilities(
    frame,
    first_coverage=0.85,
):
    if frame.empty:
        return frame

    frame = frame.copy()

    frame["Historical Position Baseline"] = (
        frame["Position Prior"]
    )

    first_coverage = clamp(
        first_coverage,
        0.10,
        0.99,
    )

    for model in MODELS:
        p = frame[model].clip(
            0.000001,
            0.999999,
        )

        lam = -np.log1p(-p)

        two = (
            1 - np.exp(-lam) * (1 + lam)
        )

        three = (
            1
            - np.exp(-lam)
            * (1 + lam + lam ** 2 / 2)
        )

        frame[f"Two::{model}"] = two.clip(
            0.000001,
            0.999999,
        )

        frame[f"Three::{model}"] = three.clip(
            0.000001,
            0.999999,
        )

        frame[f"Two::{model} Hybrid"] = (
            0.75 * two
            + 0.25 * frame[
                "Historical 2+ TD Rate"
            ]
        ).clip(
            0.000001,
            p,
        )

        frame[f"Three::{model} Hybrid"] = (
            0.80 * three
            + 0.20 * frame[
                "Historical 3+ TD Rate"
            ]
        ).clip(
            0.000001,
            frame[f"Two::{model} Hybrid"],
        )

        first_history_factor = (
            1
            + 0.25
            * frame["First TD Count"]
            / frame["Games"].clip(lower=1)
        )

        scoring_factor = (
            frame["Projected Team Points"]
            / 22
        ).clip(0.65, 1.50)

        weights = (
            lam
            * first_history_factor
            * scoring_factor
        )

        denominator = weights.groupby(
            frame["Game ID"]
        ).transform("sum")

        first_probability = (
            first_coverage
            * weights
            / denominator.replace(0, np.nan)
        ).fillna(0)

        frame[f"First::{model}"] = (
            first_probability
        )

    return frame


def actual_column_for_market(market):
    return {
        "Anytime TD": "Actual",
        "First TD": "Actual First",
        "2+ TD": "Actual Two",
        "3+ TD": "Actual Three",
    }[market]


def clean_model_name(column):
    return column.split("::")[-1]


def market_column(market, model):
    if market == "Anytime TD":
        return model

    prefix = {
        "First TD": "First",
        "2+ TD": "Two",
        "3+ TD": "Three",
    }[market]

    return f"{prefix}::{model}"


# ============================================================
# HISTORICAL BACKTESTING
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def raw_backtest(
    season,
    positions,
    minimum,
    window,
    require_recent,
    population,
):
    (
        players,
        schedule,
        pbp,
        plays,
        rosters,
        first,
    ) = season_bundle(season)

    finished = completed_games(schedule)

    available_pbp_games = set(
        pbp["game_id"].unique()
    )

    finished = finished[
        finished["game_id"].isin(
            available_pbp_games
        )
    ]

    records = []

    max_week = min(
        int(players["week"].max()),
        int(pbp["week"].max()),
    )

    for week in range(2, max_week + 1):

        predictions = generate_predictions(
            players,
            schedule,
            pbp,
            plays,
            rosters,
            first,
            week,
            positions,
            minimum,
            window,
            require_recent,
            True,
            True,
        )

        if predictions.empty:
            continue

        finished_ids = set(
            finished[
                finished["week"] == week
            ]["game_id"]
        )

        predictions = predictions[
            predictions["Game ID"].isin(
                finished_ids
            )
        ].copy()

        if predictions.empty:
            continue

        actual = players[
            players["week"] == week
        ].groupby(
            "player_id"
        ).agg(
            Actual_TDs=("touchdowns", "sum"),
            Actual_Team=("recent_team", "last"),
        ).reset_index()

        predictions = predictions.merge(
            actual,
            on="player_id",
            how="left",
        )

        if population == "Observed Participants":
            predictions = predictions[
                predictions["Actual_TDs"].notna()
            ].copy()

        predictions = predictions[
            predictions["Actual_Team"].isna()
            | (
                predictions["Actual_Team"]
                == predictions["Team"]
            )
        ].copy()

        predictions["Observed Participant"] = (
            predictions["Actual_TDs"].notna()
        )

        predictions["Actual_TDs"] = (
            predictions["Actual_TDs"].fillna(0)
        )

        predictions["Actual"] = (
            predictions["Actual_TDs"] >= 1
        ).astype(int)

        predictions["Actual Two"] = (
            predictions["Actual_TDs"] >= 2
        ).astype(int)

        predictions["Actual Three"] = (
            predictions["Actual_TDs"] >= 3
        ).astype(int)

        first_map = first[
            first["week"] == week
        ].set_index(
            "game_id"
        )["player_id"].to_dict()

        predictions["Actual First"] = [
            int(
                pd.notna(
                    first_map.get(game_id)
                )
                and first_map.get(game_id) == player_id
            )
            for game_id, player_id in zip(
                predictions["Game ID"],
                predictions["player_id"],
            )
        ]

        predictions["Season"] = season

        records.append(predictions)

    if not records:
        return pd.DataFrame()

    return pd.concat(
        records,
        ignore_index=True,
    )


@st.cache_data(show_spinner=False)
def walk_forward_training(raw):
    if raw.empty:
        return raw

    raw = raw.sort_values(
        ["Season", "Week", "Game ID", "player_id"]
    ).reset_index(drop=True)

    prior_parts = []
    evaluated = []

    for (_, _), current in raw.groupby(
        ["Season", "Week"],
        sort=True,
    ):
        current = current.copy()

        prior = (
            pd.concat(
                prior_parts,
                ignore_index=True,
            )
            if prior_parts
            else pd.DataFrame()
        )

        current["Earlier Training Observations"] = (
            len(prior)
        )

        weights = learn_weights(prior)

        current["Adaptive Consensus"] = (
            apply_weights(current, weights)
        )

        if len(prior) >= 200:
            calibration = fit_calibration(
                prior,
                "Adaptive Consensus",
                "Actual",
                10,
                True,
            )

            current["Adaptive Calibrated"] = (
                apply_calibration(
                    current,
                    "Adaptive Consensus",
                    calibration,
                    10,
                )
            )

        else:
            current["Adaptive Calibrated"] = (
                current["Adaptive Consensus"]
            )

        coverage = 0.85

        if not prior.empty:
            game_outcomes = prior.groupby(
                ["Season", "Game ID"]
            )["Actual First"].sum()

            coverage = (
                game_outcomes.clip(0, 1).sum()
                + 85
            ) / (len(game_outcomes) + 100)

        current = add_market_probabilities(
            current,
            coverage,
        )

        evaluated.append(current)
        prior_parts.append(current)

    return pd.concat(
        evaluated,
        ignore_index=True,
    )


def evaluate_models(frame, market):
    if frame.empty:
        return pd.DataFrame()

    actual_column = actual_column_for_market(
        market
    )

    actual = frame[actual_column]

    rows = []

    for column in market_probability_columns(
        market
    ):
        if column not in frame.columns:
            continue

        predicted = frame[column]

        valid = predicted.notna() & actual.notna()

        if not valid.any():
            continue

        p = predicted[valid]
        a = actual[valid]

        rows.append({
            "Model": clean_model_name(column),
            "Brier Score": brier_score(a, p),
            "Log Loss": log_loss(a, p),
            "Average Prediction %": (
                p.mean() * 100
            ),
            "Actual TD Rate %": (
                a.mean() * 100
            ),
            "Bias (pp)": (
                (p.mean() - a.mean()) * 100
            ),
            "Observations": int(valid.sum()),
            "Positive Outcomes": int(a.sum()),
        })

    return pd.DataFrame(rows).sort_values(
        ["Brier Score", "Log Loss"]
    ).reset_index(drop=True)


def reliability_table(
    frame,
    prediction_column,
    actual_column,
    bins=10,
):
    result = frame[
        [
            prediction_column,
            actual_column,
        ]
    ].dropna().copy()

    result["Probability Band"] = pd.cut(
        result[prediction_column],
        bins=np.linspace(0, 1, bins + 1),
        include_lowest=True,
    )

    result = result.groupby(
        "Probability Band",
        observed=True,
    ).agg(
        Observations=(actual_column, "size"),
        Predicted=(prediction_column, "mean"),
        Actual=(actual_column, "mean"),
        Positive_Outcomes=(actual_column, "sum"),
    ).reset_index()

    intervals = [
        wilson_interval(
            successes,
            observations,
        )
        for successes, observations in zip(
            result["Positive_Outcomes"],
            result["Observations"],
        )
    ]

    result["Predicted %"] = (
        result["Predicted"] * 100
    )

    result["Actual %"] = (
        result["Actual"] * 100
    )

    result["Calibration Error (pp)"] = (
        result["Predicted %"]
        - result["Actual %"]
    )

    result["Observed Rate Lower 95%"] = [
        x[0] * 100 for x in intervals
    ]

    result["Observed Rate Upper 95%"] = [
        x[1] * 100 for x in intervals
    ]

    result["Probability Band"] = result[
        "Probability Band"
    ].astype(str)

    return result.drop(
        columns=["Predicted", "Actual"]
    )


# ============================================================
# LIVE CALIBRATION AND MARKET DEFAULTS
# ============================================================

def prior_training_data(season, week):
    training = st.session_state.get(
        "backtest_data",
        pd.DataFrame(),
    )

    if training.empty:
        return training

    return training[
        (training["Season"] < season)
        | (
            (training["Season"] == season)
            & (training["Week"] < week)
        )
    ].copy()


def prepare_live_predictions(
    frame,
    season,
    week,
):
    if frame.empty:
        return frame

    training = prior_training_data(
        season,
        week,
    )

    weights = learn_weights(training)

    frame["Adaptive Consensus"] = (
        apply_weights(frame, weights)
    )

    if len(training) >= 200:
        calibration = fit_calibration(
            training,
            "Adaptive Consensus",
            "Actual",
            10,
            True,
        )

        frame["Adaptive Calibrated"] = (
            apply_calibration(
                frame,
                "Adaptive Consensus",
                calibration,
            )
        )

        frame["Calibration Source"] = (
            "Earlier historical observations"
        )

    else:
        frame["Adaptive Calibrated"] = (
            frame["Adaptive Consensus"]
        )

        frame["Calibration Source"] = (
            "Uncalibrated fallback"
        )

    coverage = 0.85

    if not training.empty:
        games = training.groupby(
            ["Season", "Game ID"]
        )["Actual First"].sum()

        coverage = (
            games.clip(0, 1).sum() + 85
        ) / (len(games) + 100)

    return add_market_probabilities(
        frame,
        coverage,
    )


def choose_market_model(
    season,
    week,
    market,
    automatic=True,
):
    if not automatic:
        return MARKET_DEFAULTS[market]

    training = prior_training_data(
        season,
        week,
    )

    if len(training) < 1000:
        return MARKET_DEFAULTS[market]

    training = training[
        training[
            "Earlier Training Observations"
        ] >= 200
    ]

    if len(training) < 1000:
        return MARKET_DEFAULTS[market]

    results = evaluate_models(
        training,
        market,
    )

    if results.empty:
        return MARKET_DEFAULTS[market]

    return results.iloc[0]["Model"]


def select_market_probability(
    frame,
    market,
    model,
    season,
    week,
    live_calibration=False,
):
    frame = frame.copy()

    column = market_column(market, model)

    if column not in frame.columns:
        column = market_column(
            market,
            MARKET_DEFAULTS[market],
        )

    frame["Raw Probability"] = frame[column]

    frame["Probability"] = frame[column]

    frame["Selected Model"] = clean_model_name(
        column
    )

    frame["Live Calibration Applied"] = False

    training = prior_training_data(
        season,
        week,
    )

    if (
        live_calibration
        and len(training) >= 200
        and column in training.columns
        and market != "First TD"
    ):
        calibration = fit_calibration(
            training,
            column,
            actual_column_for_market(market),
            10,
            True,
        )

        frame["Probability"] = apply_calibration(
            frame,
            column,
            calibration,
        )

        if market in ["2+ TD", "3+ TD"]:
            frame["Probability"] = np.minimum(
                frame["Probability"],
                frame[model.replace(" Hybrid", "")]
                if model.replace(
                    " Hybrid", ""
                ) in frame.columns
                else 1,
            )

        frame["Live Calibration Applied"] = True

    frame["Probability %"] = (
        frame["Probability"] * 100
    )

    frame["Fair Odds"] = frame[
        "Probability"
    ].map(fair_odds)

    frame["Model Spread"] = (
        frame[BASE_MODELS].max(axis=1)
        - frame[BASE_MODELS].min(axis=1)
    ) * 100

    frame["Model Agreement"] = pd.cut(
        frame["Model Spread"],
        bins=[-1, 5, 12, 100],
        labels=["High", "Moderate", "Low"],
    )

    frame = frame.sort_values(
        "Probability",
        ascending=False,
    ).reset_index(drop=True)

    frame.insert(
        0,
        "Rank",
        range(1, len(frame) + 1),
    )

    return frame


# ============================================================
# PREDICTION TRACKER STORAGE
# ============================================================

TRACKER_COLUMNS = [
    "Prediction ID",
    "Season",
    "Week",
    "Player ID",
    "Player",
    "Team",
    "Game ID",
    "Market",
    "Model",
    "Probability",
    "Sportsbook Odds",
    "Closing Odds",
    "Outcome",
    "Recorded At",
    "Pregame Verified",
    "Stake Units",
]

if "predictions" not in st.session_state:
    st.session_state.predictions = []

if "backtest_data" not in st.session_state:
    st.session_state.backtest_data = pd.DataFrame()


def tracker_frame():
    frame = pd.DataFrame(
        st.session_state.predictions
    )

    for column in TRACKER_COLUMNS:
        if column not in frame.columns:
            frame[column] = None

    return frame[TRACKER_COLUMNS]


def update_tracker(frame):
    st.session_state.predictions = (
        frame.to_dict("records")
    )


def kickoff_timestamp(game):
    try:
        date = str(game["gameday"])
        time = str(game["gametime"])

        timestamp = pd.Timestamp(
            f"{date} {time}"
        ).tz_localize(
            "America/New_York",
            ambiguous="NaT",
            nonexistent="NaT",
        )

        return timestamp.tz_convert("UTC")

    except Exception:
        return pd.NaT


def save_prediction(
    season,
    week,
    player_id,
    player,
    team,
    game_id,
    market,
    model,
    probability,
    odds=None,
    stake=1.0,
):
    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    schedule = load_schedule(season)

    game = schedule[
        schedule["game_id"] == game_id
    ]

    pregame = False

    if not game.empty:
        kickoff = kickoff_timestamp(
            game.iloc[0]
        )

        pregame = (
            pd.notna(kickoff)
            and pd.Timestamp(timestamp) < kickoff
        )

    identifier = hashlib.sha256(
        (
            f"{season}|{week}|{player_id}|"
            f"{market}|{model}|{timestamp}"
        ).encode()
    ).hexdigest()[:20]

    record = {
        "Prediction ID": identifier,
        "Season": season,
        "Week": week,
        "Player ID": player_id,
        "Player": player,
        "Team": team,
        "Game ID": game_id,
        "Market": market,
        "Model": model,
        "Probability": clamp(probability),
        "Sportsbook Odds": odds,
        "Closing Odds": None,
        "Outcome": "Pending",
        "Recorded At": timestamp,
        "Pregame Verified": bool(pregame),
        "Stake Units": stake,
    }

    st.session_state.predictions.append(record)


def grade_predictions():
    frame = tracker_frame()

    if frame.empty:
        return 0

    graded = 0

    for season in frame["Season"].dropna().unique():

        try:
            season = int(season)

            (
                players,
                schedule,
                pbp,
                plays,
                rosters,
                first,
            ) = season_bundle(season)

        except Exception:
            continue

        finished = completed_games(schedule)

        finished_ids = set(
            finished["game_id"]
        )

        first_map = first.set_index(
            "game_id"
        )["player_id"].to_dict()

        for index, row in frame.iterrows():

            if safe_float(row["Season"]) != season:
                continue

            if row["Outcome"] != "Pending":
                continue

            week = int(row["Week"])
            team = normalize_team(row["Team"])

            game_id = row["Game ID"]

            if pd.isna(game_id):
                game = finished[
                    (finished["week"] == week)
                    & (
                        (finished["home_team"] == team)
                        | (finished["away_team"] == team)
                    )
                ]

                if game.empty:
                    continue

                game_id = game.iloc[0]["game_id"]

            if game_id not in finished_ids:
                continue

            actual = players[
                (players["week"] == week)
                & (players["recent_team"] == team)
            ].copy()

            player_id = row["Player ID"]

            if pd.notna(player_id):
                actual = actual[
                    actual["player_id"] == player_id
                ]
            else:
                actual = actual[
                    actual[
                        "player_display_name"
                    ].map(normalized_name)
                    == normalized_name(
                        row["Player"]
                    )
                ]

            if actual.empty:
                continue

            touchdowns = actual[
                "touchdowns"
            ].sum()

            player_id = actual.iloc[0][
                "player_id"
            ]

            market = row["Market"]

            if market == "First TD":
                if game_id not in set(
                    pbp["game_id"]
                ):
                    continue

                hit = (
                    first_map.get(game_id)
                    == player_id
                )

            elif market == "2+ TD":
                hit = touchdowns >= 2

            elif market == "3+ TD":
                hit = touchdowns >= 3

            else:
                hit = touchdowns >= 1

            frame.at[
                index,
                "Outcome",
            ] = "Scored" if hit else "No TD"

            frame.at[
                index,
                "Player ID",
            ] = player_id

            frame.at[
                index,
                "Game ID",
            ] = game_id

            graded += 1

    update_tracker(frame)

    return graded


def tracker_metrics(frame):
    if frame.empty:
        return

    completed = frame[
        frame["Outcome"].isin(
            ["Scored", "No TD"]
        )
    ].copy()

    columns = st.columns(3)

    columns[0].metric(
        "Total Predictions",
        len(frame),
    )

    columns[1].metric(
        "Completed Predictions",
        len(completed),
    )

    if completed.empty:
        columns[2].metric(
            "Brier Score",
            "Pending",
        )
        return

    completed["Actual"] = (
        completed["Outcome"] == "Scored"
    ).astype(int)

    completed["Probability"] = pd.to_numeric(
        completed["Probability"],
        errors="coerce",
    )

    completed = completed[
        completed["Probability"].between(0, 1)
    ].copy()

    if completed.empty:
        return

    columns[2].metric(
        "Brier Score",
        f'{brier_score(completed["Actual"], completed["Probability"]):.5f}',
    )

    completed["Brier"] = (
        completed["Probability"]
        - completed["Actual"]
    ) ** 2

    performance = completed.groupby(
        ["Model", "Market"],
        dropna=False,
    ).agg(
        Predictions=("Actual", "size"),
        Hit_Rate=("Actual", "mean"),
        Brier=("Brier", "mean"),
    ).reset_index()

    performance["Hit_Rate"] *= 100

    st.subheader("Prediction Performance")

    show_table(performance.round(5))

    completed["Decimal Odds"] = completed[
        "Sportsbook Odds"
    ].map(decimal_odds)

    priced = completed[
        completed["Decimal Odds"].notna()
    ].copy()

    if priced.empty:
        return

    priced["Stake Units"] = pd.to_numeric(
        priced["Stake Units"],
        errors="coerce",
    ).fillna(1).clip(lower=0)

    priced["Net Units"] = np.where(
        priced["Actual"] == 1,
        (
            priced["Decimal Odds"] - 1
        ) * priced["Stake Units"],
        -priced["Stake Units"],
    )

    total_stake = priced["Stake Units"].sum()
    net = priced["Net Units"].sum()

    st.subheader("Hypothetical Recorded-Price Results")

    c1, c2, c3 = st.columns(3)

    c1.metric("Priced Predictions", len(priced))

    c2.metric(
        "Net Units",
        f"{net:+.2f}",
    )

    c3.metric(
        "Hypothetical ROI",
        f"{100 * safe_div(net, total_stake):+.2f}%",
    )

    st.caption(
        "Includes recorded prices, not verified "
        "sportsbook transactions. Settlement rules "
        "and voids require separate verification."
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🏈 TD Edge Analytics")

st.sidebar.caption(
    f"Version {VERSION}"
)

current_year = datetime.now().year

season = st.sidebar.selectbox(
    "NFL Season",
    list(range(current_year, 2017, -1)),
)

page = st.sidebar.radio(
    "Navigation",
    PAGES,
)

st.sidebar.divider()

st.sidebar.caption(
    "Free data provided by nflverse."
)

st.sidebar.caption(
    "Statistical research estimates. "
    "Not guaranteed outcomes."
)

if st.sidebar.button("Refresh NFL Data"):
    st.cache_data.clear()
    st.rerun()

try:
    with st.spinner("Loading NFL research data..."):
        (
            players,
            schedule,
            pbp,
            plays,
            rosters,
            first,
        ) = season_bundle(season)

except Exception as error:
    st.error(
        "NFL data could not be loaded. "
        "Try refreshing or selecting an earlier season."
    )

    st.code(str(error))
    st.stop()

if players.empty:
    st.warning(
        "No player data is available for this season."
    )
    st.stop()

latest_week = int(players["week"].max())

next_week = available_week(
    schedule,
    players,
)

metadata = summarize_players(players)

# ============================================================
# SHARED PAGE CONTROLS
# ============================================================

def prediction_controls(
    market="Anytime TD",
    key="prediction",
):
    c1, c2, c3, c4 = st.columns(4)

    weeks = sorted(
        schedule["week"].unique().tolist()
    )

    week_index = (
        weeks.index(next_week)
        if next_week in weeks
        else len(weeks) - 1
    )

    week = c1.selectbox(
        "NFL Week",
        weeks,
        index=week_index,
        key=f"{key}_week",
    )

    options = [
        "Automatic Market Selection"
    ] + [
        clean_model_name(column)
        for column in market_probability_columns(
            market
        )
    ]

    model_choice = c2.selectbox(
        "Prediction Model",
        options,
        key=f"{key}_model_{market}",
    )

    window = c3.slider(
        "Recent Weeks",
        1,
        10,
        4,
        key=f"{key}_window",
    )

    minimum = c4.slider(
        "Minimum Games",
        1,
        12,
        3,
        key=f"{key}_minimum",
    )

    positions = st.multiselect(
        "Eligible Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"],
        key=f"{key}_positions",
    )

    require_recent = st.checkbox(
        "Exclude players absent from the last two data weeks",
        True,
        key=f"{key}_recent",
    )

    exclude_unavailable = st.checkbox(
        "Exclude known unavailable roster statuses",
        True,
        key=f"{key}_roster",
    )

    live_calibration = st.checkbox(
        "Apply live historical probability calibration",
        False,
        disabled=market == "First TD",
        key=f"{key}_calibration_{market}",
    )

    st.caption(
        "Unknown roster statuses remain eligible. "
        "Prior-week roster information is not an "
        "official game-day active list."
    )

    if live_calibration:
        training = prior_training_data(
            season,
            week,
        )

        if len(training) < 200:
            st.warning(
                "Run Historical Backtesting first "
                "to provide earlier calibration data."
            )

    model = model_choice

    if model_choice == "Automatic Market Selection":
        model = choose_market_model(
            season,
            week,
            market,
        )

    return (
        int(week),
        model,
        window,
        minimum,
        positions,
        require_recent,
        exclude_unavailable,
        live_calibration,
    )


@st.cache_data(ttl=1800, show_spinner=False)
def cached_predictions(
    season,
    week,
    positions,
    minimum,
    window,
    require_recent,
    exclude_unavailable,
):
    bundle = season_bundle(season)

    return generate_predictions(
        *bundle,
        week,
        positions,
        minimum,
        window,
        require_recent,
        exclude_unavailable,
        True,
    )


def prediction_page_data(
    market="Anytime TD",
    key="prediction",
):
    (
        week,
        model,
        window,
        minimum,
        positions,
        require_recent,
        exclude_unavailable,
        live_calibration,
    ) = prediction_controls(
        market,
        key,
    )

    if not positions:
        st.info("Select at least one position.")
        st.stop()

    with st.spinner("Calculating player probabilities..."):
        frame = cached_predictions(
            season,
            week,
            tuple(positions),
            minimum,
            window,
            require_recent,
            exclude_unavailable,
        )

    if frame.empty:
        st.info(
            "No eligible players match these settings."
        )
        st.stop()

    frame = prepare_live_predictions(
        frame,
        season,
        week,
    )

    frame = select_market_probability(
        frame,
        market,
        model,
        season,
        week,
        live_calibration,
    )

    st.caption(
        f"Selected model: {model} | "
        f"Data through Week "
        f"{int(frame['Data Cutoff'].max())}"
    )

    return frame, week, model


def filter_prediction_games(frame, key):
    options = ["All Games"] + sorted(
        frame["Game"].unique().tolist()
    )

    selected = st.selectbox(
        "Filter Game",
        options,
        key=f"{key}_game",
    )

    if selected != "All Games":
        return frame[
            frame["Game"] == selected
        ].copy()

    return frame


def prediction_metrics(frame):
    if frame.empty:
        return

    top = frame.sort_values(
        "Probability",
        ascending=False,
    ).iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Eligible Players",
        len(frame),
    )

    c2.metric(
        "Top Ranked Player",
        top["Player"],
    )

    c3.metric(
        "Highest Probability",
        f'{top["Probability"] * 100:.1f}%',
    )


PREDICTION_COLUMNS = [
    "Rank",
    "Player",
    "Team",
    "Position",
    "Opponent",
    "Probability %",
    "Fair Odds",
    "Games",
    "Touchdowns",
    "Recent Opportunities/Game",
    "Red Zone Opportunities",
    "Goal Line Opportunities",
    "Workload Change %",
    "Defense Factor",
    "Model Agreement",
    "Roster Status",
]


def prediction_table(frame, key):
    available = [
        column
        for column in PREDICTION_COLUMNS
        if column in frame.columns
    ]

    show_table(
        frame[available].round(3),
        f"td_edge_{key}.csv",
        key=f"{key}_export",
    )


def sportsbook_comparison(
    frame,
    market,
    week,
    model,
    key,
):
    st.subheader(
        "Sportsbook Odds Comparison"
    )

    st.caption(
        "Enter American odds manually. "
        "Estimated EV depends on model accuracy "
        "and does not establish profitability."
    )

    limit = st.slider(
        "Players to Display",
        5,
        min(100, max(5, len(frame))),
        min(25, max(5, len(frame))),
        key=f"{key}_limit",
    )

    odds_frame = frame.head(limit)[
        [
            "player_id",
            "Player",
            "Team",
            "Probability",
        ]
    ].copy()

    odds_frame["Sportsbook Odds"] = np.nan

    edited = st.data_editor(
        odds_frame,
        hide_index=True,
        use_container_width=True,
        disabled=[
            "player_id",
            "Player",
            "Team",
            "Probability",
        ],
        column_config={
            "player_id": None,
            "Probability": st.column_config.NumberColumn(
                "Model Probability",
                format="%.4f",
            ),
            "Sportsbook Odds": st.column_config.NumberColumn(
                "Sportsbook Odds",
                step=5,
            ),
        },
        key=f"{key}_editor",
    )

    edited["Implied Probability"] = edited[
        "Sportsbook Odds"
    ].map(implied_probability)

    priced = edited[
        edited["Implied Probability"].notna()
    ].copy()

    if priced.empty:
        return

    priced["Fair Odds"] = priced[
        "Probability"
    ].map(fair_odds)

    priced["Model Probability %"] = (
        priced["Probability"] * 100
    )

    priced["Implied Probability %"] = (
        priced["Implied Probability"] * 100
    )

    priced["Edge (pp)"] = (
        priced["Probability"]
        - priced["Implied Probability"]
    ) * 100

    priced["Estimated EV %"] = [
        100 * expected_value(p, odds)
        for p, odds in zip(
            priced["Probability"],
            priced["Sportsbook Odds"],
        )
    ]

    priced = priced.sort_values(
        "Estimated EV %",
        ascending=False,
    )

    show_table(
        priced[
            [
                "Player",
                "Team",
                "Sportsbook Odds",
                "Fair Odds",
                "Model Probability %",
                "Implied Probability %",
                "Edge (pp)",
                "Estimated EV %",
            ]
        ].round(3),
        "sportsbook_comparison.csv",
        key=f"{key}_odds_export",
    )

    if st.button(
        "Record Priced Predictions",
        key=f"{key}_record",
    ):
        lookup = frame.set_index(
            "player_id"
        )

        for _, row in priced.iterrows():
            original = lookup.loc[
                row["player_id"]
            ]

            save_prediction(
                season,
                week,
                row["player_id"],
                row["Player"],
                row["Team"],
                original["Game ID"],
                market,
                model,
                row["Probability"],
                row["Sportsbook Odds"],
            )

        st.success(
            f"Recorded {len(priced)} predictions."
        )


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown(
        f"""
        <div class="hero">
            <h1>TD Edge Analytics {VERSION}</h1>
            <p>
                Advanced NFL statistical research,
                market-specific modeling, historical
                validation and probability calibration.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("NFL Season", season)

    c2.metric(
        "Latest Data Week",
        latest_week,
    )

    c3.metric(
        "Players Tracked",
        players["player_id"].nunique(),
    )

    c4.metric(
        "Total Touchdowns",
        int(players["touchdowns"].sum()),
    )

    st.subheader(
        "Version 12.0 Research Platform"
    )

    st.markdown(
        """
        - Nine core prediction models
        - Market-specific automatic model selection
        - Historical adaptive model weighting
        - Optional live probability calibration
        - Anytime, first, 2+ and 3+ touchdown models
        - Alternative multiple-touchdown hybrid models
        - Independent chronological holdout testing
        - Historical position baseline benchmarking
        - Calibration reliability intervals
        - Historical sportsbook odds import
        - Closing line analysis
        - Defensive matchup intelligence
        - Team scoring projections
        - Workload trends and breakout research
        - Roster eligibility intelligence
        - Injury redistribution scenarios
        - Bulk prediction recording
        - Pregame timestamp validation
        - Automatic completed-game grading
        - Weekly research report generation
        - Data quality diagnostics
        - CSV prediction backups
        """
    )

    st.subheader(
        "Initial Market Model Defaults"
    )

    defaults = pd.DataFrame([
        {
            "Market": market,
            "Model": model,
        }
        for market, model
        in MARKET_DEFAULTS.items()
    ])

    show_table(defaults)

    st.caption(
        "Defaults are informed by earlier research. "
        "This replacement implementation must be "
        "backtested independently before assuming "
        "the same historical scores."
    )

    st.subheader("Season Touchdown Leaders")

    leaders = metadata.sort_values(
        "Touchdowns",
        ascending=False,
    ).head(20)

    st.bar_chart(
        leaders.set_index("Player")[
            "Touchdowns"
        ]
    )

    show_table(
        leaders[
            [
                "Player",
                "Team",
                "Position",
                "Games",
                "Touchdowns",
                "TD Frequency %",
                "Opportunities/Game",
            ]
        ].round(2)
    )


# ============================================================
# NFL SCHEDULE
# ============================================================

elif page == "NFL Schedule":

    st.title("NFL Schedule")

    week = st.selectbox(
        "NFL Week",
        sorted(schedule["week"].unique()),
        index=min(
            next_week - 1,
            len(schedule["week"].unique()) - 1,
        ),
    )

    frame = schedule[
        schedule["week"] == week
    ].copy()

    columns = [
        "gameday",
        "gametime",
        "away_team",
        "home_team",
        "away_score",
        "home_score",
        "spread_line",
        "total_line",
        "stadium",
        "roof",
        "surface",
        "temp",
        "wind",
    ]

    show_table(
        frame[
            [
                column for column in columns
                if column in frame.columns
            ]
        ],
        "nfl_schedule.csv",
    )


# ============================================================
# TOUCHDOWN ENGINE / MATCHUP RESEARCH / WEEKLY LEADERBOARD
# ============================================================

elif page in [
    "Touchdown Probability Engine",
    "Game Matchup Research",
    "Weekly Leaderboard",
    "Best Value Leaderboard",
]:

    st.title(page)

    market = st.selectbox(
        "Touchdown Market",
        MARKETS,
        key="engine_market",
    )

    frame, week, model = prediction_page_data(
        market,
        "engine",
    )

    if page in [
        "Touchdown Probability Engine",
        "Game Matchup Research",
    ]:
        frame = filter_prediction_games(
            frame,
            "engine",
        )

    teams = st.multiselect(
        "Filter Teams",
        sorted(frame["Team"].unique()),
    )

    if teams:
        frame = frame[
            frame["Team"].isin(teams)
        ].copy()

    prediction_metrics(frame)

    if page == "Best Value Leaderboard":

        sportsbook_comparison(
            frame,
            market,
            week,
            model,
            "value",
        )

    else:

        tabs = st.tabs([
            "All Players",
            "Team Breakdown",
            "Defensive Comparison",
            "Player Breakdown",
            "Model Comparison",
            "Sportsbook Edge",
            "Record Predictions",
        ])

        with tabs[0]:
            prediction_table(
                frame,
                "engine_all",
            )

        with tabs[1]:
            team_summary = frame.groupby(
                "Team",
                as_index=False,
            ).agg(
                Eligible_Players=("Player", "size"),
                Average_Probability=("Probability", "mean"),
                Highest_Probability=("Probability", "max"),
                Expected_Scorers=("Probability", "sum"),
                Projected_Points=("Projected Team Points", "first"),
            )

            team_summary[
                "Average_Probability"
            ] *= 100

            team_summary[
                "Highest_Probability"
            ] *= 100

            show_table(
                team_summary.sort_values(
                    "Expected_Scorers",
                    ascending=False,
                ).round(3)
            )

        with tabs[2]:
            cutoff = int(
                frame["Data Cutoff"].max()
            )

            defense = defensive_report(
                pbp[pbp["week"] <= cutoff],
                plays[plays["week"] <= cutoff],
                summarize_players(
                    players[
                        players["week"] <= cutoff
                    ]
                ),
            )

            if not defense.empty:
                defense = defense[
                    defense["Defense"].isin(
                        frame["Opponent"]
                    )
                ]

            show_table(
                defense.round(3)
            )

        with tabs[3]:
            if not frame.empty:
                selected_player = st.selectbox(
                    "Player",
                    frame["Player"].tolist(),
                    key="engine_player",
                )

                selected = frame[
                    frame["Player"] == selected_player
                ].iloc[0]

                history = players[
                    (
                        players["player_id"]
                        == selected["player_id"]
                    )
                    & (
                        players["week"]
                        < week
                    )
                ]

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Model Probability",
                    f'{selected["Probability"] * 100:.2f}%',
                )

                c2.metric(
                    "Fair Odds",
                    int(selected["Fair Odds"]),
                )

                c3.metric(
                    "Defense Factor",
                    f'{selected["Defense Factor"]:.2f}x',
                )

                st.line_chart(
                    history.set_index("week")[
                        [
                            "opportunities",
                            "carries",
                            "targets",
                        ]
                    ]
                )

                show_table(
                    history[
                        [
                            "week",
                            "recent_team",
                            "touchdowns",
                            "carries",
                            "targets",
                            "opportunities",
                        ]
                    ]
                )

        with tabs[4]:
            columns = [
                "Player",
                "Team",
                "Position",
            ] + MODELS

            result = probability_display(
                frame[columns],
                MODELS,
            )

            show_table(result.round(3))

        with tabs[5]:
            sportsbook_comparison(
                frame,
                market,
                week,
                model,
                "engine_odds",
            )

        with tabs[6]:
            st.caption(
                "Save model probabilities for later "
                "outcome evaluation. Predictions "
                "recorded after kickoff are marked "
                "as retrospective."
            )

            count = st.number_input(
                "Number of Ranked Players to Record",
                min_value=1,
                max_value=max(
                    1,
                    min(100, len(frame)),
                ),
                value=min(10, len(frame)),
            )

            if st.button(
                "Record Selected Predictions"
            ):
                for _, row in frame.head(
                    count
                ).iterrows():

                    save_prediction(
                        season,
                        week,
                        row["player_id"],
                        row["Player"],
                        row["Team"],
                        row["Game ID"],
                        market,
                        model,
                        row["Probability"],
                    )

                st.success(
                    f"Recorded {count} predictions."
                )


# ============================================================
# FIRST TOUCHDOWN
# ============================================================

elif page == "First Touchdown":

    st.title("First Touchdown")

    frame, week, model = prediction_page_data(
        "First TD",
        "first_td",
    )

    st.info(
        "First-touchdown probabilities are allocated "
        "at game level using historical coverage "
        "and relative scoring intensity. Other "
        "scorers and no-touchdown outcomes retain "
        "unallocated probability."
    )

    frame = filter_prediction_games(
        frame,
        "first_td",
    )

    frame["ATD Probability %"] = (
        frame[
            model
            if model in MODELS
            else "Usage Probability"
        ] * 100
    )

    columns = [
        "Player",
        "Team",
        "Opponent",
        "Position",
        "Probability %",
        "Fair Odds",
        "First TD Count",
        "ATD Probability %",
        "Projected Team Points",
        "Roster Status",
    ]

    show_table(
        frame[columns].round(3),
        "first_touchdown_research.csv",
    )

    st.subheader(
        "Game-Level Probability Coverage"
    )

    coverage = frame.groupby(
        "Game",
        as_index=False,
    )["Probability"].sum()

    coverage["Eligible Scorers %"] = (
        coverage["Probability"] * 100
    )

    coverage["Other / No TD %"] = (
        100 - coverage["Eligible Scorers %"]
    )

    show_table(
        coverage.drop(
            columns=["Probability"]
        ).round(3)
    )


# ============================================================
# MULTIPLE TOUCHDOWNS
# ============================================================

elif page == "Multiple Touchdowns":

    st.title("Multiple Touchdowns")

    market = st.selectbox(
        "Touchdown Market",
        ["2+ TD", "3+ TD"],
    )

    frame, week, model = prediction_page_data(
        market,
        "multiple",
    )

    frame = filter_prediction_games(
        frame,
        "multiple",
    )

    base_model = model.replace(
        " Hybrid",
        "",
    )

    if base_model not in MODELS:
        base_model = "Weighted Consensus"

    suffix = (
        " Hybrid"
        if "Hybrid" in model
        else ""
    )

    frame["ATD Probability %"] = (
        frame[base_model] * 100
    )

    frame["2+ TD Probability %"] = (
        frame[
            f"Two::{base_model}{suffix}"
        ] * 100
    )

    frame["3+ TD Probability %"] = (
        frame[
            f"Three::{base_model}{suffix}"
        ] * 100
    )

    frame["2+ TD Fair Odds"] = frame[
        f"Two::{base_model}{suffix}"
    ].map(fair_odds)

    frame["3+ TD Fair Odds"] = frame[
        f"Three::{base_model}{suffix}"
    ].map(fair_odds)

    frame["Historical 2+ TD Rate %"] = (
        frame["Historical 2+ TD Rate"] * 100
    )

    frame["Historical 3+ TD Rate %"] = (
        frame["Historical 3+ TD Rate"] * 100
    )

    st.caption(
        "Multiple-touchdown estimates use Poisson "
        "tails or a hybrid of Poisson and smoothed "
        "historical player scoring frequencies."
    )

    columns = [
        "Player",
        "Team",
        "Opponent",
        "Position",
        "ATD Probability %",
        "2+ TD Probability %",
        "2+ TD Fair Odds",
        "3+ TD Probability %",
        "3+ TD Fair Odds",
        "Historical 2+ TD Rate %",
        "Historical 3+ TD Rate %",
        "Goal Line Opportunities",
        "Roster Status",
    ]

    show_table(
        frame[columns].round(3),
        "multiple_touchdown_research.csv",
    )

    sportsbook_comparison(
        frame,
        market,
        week,
        model,
        "multiple_odds",
    )


# ============================================================
# TEAM SCORING PROJECTIONS
# ============================================================

elif page == "Team Scoring Projections":

    st.title("Team Scoring Projections")

    weeks = sorted(
        schedule["week"].unique()
    )

    week = st.selectbox(
        "NFL Week",
        weeks,
        index=weeks.index(next_week)
        if next_week in weeks
        else 0,
    )

    include_market = st.checkbox(
        "Include Available Market Totals and Spreads",
        False,
    )

    if include_market:
        st.caption(
            "Schedule odds may represent closing "
            "lines rather than timestamped "
            "pregame snapshots."
        )

    frame = team_scoring_projections(
        schedule,
        week,
        include_market,
    )

    if not frame.empty:
        frame = frame.sort_values(
            "Projected Points",
            ascending=False,
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Teams", len(frame))

        c2.metric(
            "Highest Projected Team",
            frame.iloc[0]["Team"],
        )

        c3.metric(
            "Projected Points",
            f'{frame.iloc[0]["Projected Points"]:.1f}',
        )

        show_table(
            frame.round(3),
            "team_scoring_projections.csv",
        )

        st.bar_chart(
            frame.set_index("Team")[
                "Projected Points"
            ]
        )


# ============================================================
# MODEL AGREEMENT
# ============================================================

elif page == "Model Agreement":

    st.title("Model Agreement")

    frame, week, model = prediction_page_data(
        "Anytime TD",
        "agreement",
    )

    st.caption(
        "Agreement measures dispersion between "
        "models. It is not a validated individual "
        "prediction confidence interval."
    )

    selected = st.multiselect(
        "Model Agreement",
        ["High", "Moderate", "Low"],
        default=[
            "High",
            "Moderate",
            "Low",
        ],
    )

    frame = frame[
        frame["Model Agreement"].isin(selected)
    ]

    columns = [
        "Player",
        "Team",
        "Opponent",
        "Position",
    ] + MODELS + [
        "Model Spread",
        "Model Agreement",
        "Roster Status",
    ]

    result = probability_display(
        frame[columns],
        MODELS,
    )

    show_table(
        result.round(3),
        "model_agreement.csv",
    )


# ============================================================
# PLAYER ANALYTICS
# ============================================================

elif page == "Player Analytics":

    st.title("Player Analytics")

    c1, c2, c3 = st.columns(3)

    positions = c1.multiselect(
        "Positions",
        POSITIONS,
        default=POSITIONS[:4],
    )

    teams = c2.multiselect(
        "Teams",
        sorted(metadata["Team"].unique()),
    )

    search = c3.text_input(
        "Search Player"
    )

    minimum = st.slider(
        "Minimum Games",
        1,
        17,
        3,
    )

    frame = metadata[
        metadata["Position"].isin(positions)
        & (metadata["Games"] >= minimum)
    ].copy()

    if teams:
        frame = frame[
            frame["Team"].isin(teams)
        ]

    if search:
        frame = frame[
            frame["Player"].str.contains(
                search,
                case=False,
                regex=False,
                na=False,
            )
        ]

    sort_column = st.selectbox(
        "Sort By",
        [
            "Touchdowns",
            "TD Frequency %",
            "Opportunities/Game",
            "Carries",
            "Targets",
            "Rushing_Yards",
            "Receiving_Yards",
        ],
    )

    frame = frame.sort_values(
        sort_column,
        ascending=False,
    )

    show_table(
        frame.drop(
            columns=["player_id"]
        ).round(3),
        "player_analytics.csv",
    )

    if not frame.empty:
        selected = st.selectbox(
            "Player Detail",
            frame["Player"].tolist(),
        )

        player_id = frame[
            frame["Player"] == selected
        ].iloc[0]["player_id"]

        history = players[
            players["player_id"] == player_id
        ]

        st.line_chart(
            history.set_index("week")[
                [
                    "carries",
                    "targets",
                    "opportunities",
                ]
            ]
        )

        st.bar_chart(
            history.set_index("week")[
                "touchdowns"
            ]
        )


# ============================================================
# RECENT PERFORMANCE
# ============================================================

elif page == "Recent Performance":

    st.title("Recent Performance")

    window = st.slider(
        "Recent Weeks",
        1,
        10,
        4,
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=POSITIONS[:4],
    )

    recent = players[
        (
            players["week"]
            >= latest_week - window + 1
        )
        & players["position"].isin(positions)
    ]

    frame = summarize_players(recent)

    if not frame.empty:
        frame = frame.sort_values(
            "Touchdowns",
            ascending=False,
        )

        show_table(
            frame.drop(
                columns=["player_id"]
            ).round(3),
            "recent_performance.csv",
        )


# ============================================================
# RED ZONE REPORT
# ============================================================

elif page == "Red Zone Report":

    st.title("Red Zone Report")

    window = st.slider(
        "Weeks to Analyze",
        1,
        latest_week,
        min(4, latest_week),
    )

    recent = plays[
        plays["week"] >= latest_week - window + 1
    ]

    frame = red_zone_report(
        recent,
        metadata,
    )

    if not frame.empty:

        positions = st.multiselect(
            "Positions",
            POSITIONS,
            default=POSITIONS[:4],
        )

        frame = frame[
            frame["Position"].isin(positions)
        ]

        teams = st.multiselect(
            "Teams",
            sorted(frame["Team"].unique()),
        )

        if teams:
            frame = frame[
                frame["Team"].isin(teams)
            ]

        sort_column = st.selectbox(
            "Sort By",
            [
                "Red_Zone_Opportunities",
                "Goal_Line_Opportunities",
                "Red_Zone_Carries",
                "Red_Zone_Targets",
                "Goal_Line_Carries",
                "Goal_Line_Targets",
                "Touchdowns",
            ],
        )

        frame = frame.sort_values(
            sort_column,
            ascending=False,
        )

        show_table(
            frame.drop(
                columns=["player_id"]
            ),
            "red_zone_report.csv",
        )


# ============================================================
# DEFENSIVE MATCHUPS
# ============================================================

elif page == "Defensive Matchups":

    st.title("Defensive Matchups")

    window = st.slider(
        "Weeks to Analyze",
        1,
        latest_week,
        latest_week,
    )

    start = latest_week - window + 1

    frame = defensive_report(
        pbp[pbp["week"] >= start],
        plays[plays["week"] >= start],
        metadata,
    )

    if not frame.empty:

        positions = st.multiselect(
            "Positions",
            POSITIONS,
            default=POSITIONS[:4],
        )

        frame = frame[
            frame["Position"].isin(positions)
        ]

        defenses = st.multiselect(
            "Defenses",
            sorted(frame["Defense"].unique()),
        )

        if defenses:
            frame = frame[
                frame["Defense"].isin(defenses)
            ]

        st.caption(
            "A indicates a relatively favorable "
            "scoring matchup based on historical "
            "touchdowns allowed to the position."
        )

        show_table(
            frame.sort_values(
                "TDs/Game",
                ascending=False,
            ).round(3),
            "defensive_matchups.csv",
        )


# ============================================================
# TEAM OPPORTUNITY SHARE
# ============================================================

elif page == "Team Opportunity Share":

    st.title("Team Opportunity Share")

    window = st.slider(
        "Recent Weeks",
        1,
        latest_week,
        min(4, latest_week),
    )

    recent = plays[
        plays["week"] >= latest_week - window + 1
    ]

    frame = red_zone_report(
        recent,
        metadata,
    )

    if not frame.empty:

        for numerator, label in [
            (
                "Opportunities",
                "Opportunity Share %",
            ),
            (
                "Red_Zone_Opportunities",
                "Red Zone Share %",
            ),
            (
                "Goal_Line_Opportunities",
                "Goal Line Share %",
            ),
        ]:
            totals = frame.groupby(
                "Team"
            )[numerator].transform("sum")

            frame[label] = (
                100
                * frame[numerator]
                / totals.replace(0, np.nan)
            ).fillna(0)

        team = st.selectbox(
            "Team",
            ["All Teams"]
            + sorted(frame["Team"].unique()),
        )

        if team != "All Teams":
            frame = frame[
                frame["Team"] == team
            ]

        show_table(
            frame.sort_values(
                "Opportunity Share %",
                ascending=False,
            ).drop(
                columns=["player_id"]
            ).round(3),
            "team_opportunity_share.csv",
        )


# ============================================================
# WORKLOAD TRENDS / BREAKOUT DETECTOR
# ============================================================

elif page in [
    "Workload Trends",
    "Breakout Detector",
]:

    st.title(page)

    frame, week, model = prediction_page_data(
        "Anytime TD",
        "workload",
    )

    frame["Workload Trend"] = pd.cut(
        frame["Workload Change %"],
        bins=[
            -np.inf,
            -25,
            -10,
            10,
            25,
            np.inf,
        ],
        labels=[
            "Strong Decline",
            "Declining",
            "Stable",
            "Increasing",
            "Strong Increase",
        ],
    )

    frame["Breakout Research Score"] = (
        frame["Workload Change %"].clip(-50, 100)
        * 0.30
        + frame["Red Zone Share %"] * 0.30
        + frame["Goal Line Share %"] * 0.25
        + frame["Probability %"] * 0.15
    )

    if page == "Breakout Detector":

        minimum_change = st.slider(
            "Minimum Workload Increase %",
            0,
            100,
            10,
        )

        frame = frame[
            frame["Workload Change %"]
            >= minimum_change
        ]

        frame = frame.sort_values(
            "Breakout Research Score",
            ascending=False,
        )

        st.caption(
            "The breakout score is an exploratory "
            "ranking heuristic, not a calibrated "
            "touchdown probability."
        )

    else:
        frame = frame.sort_values(
            "Workload Change %",
            ascending=False,
        )

    columns = [
        "Player",
        "Team",
        "Opponent",
        "Position",
        "Season Opportunities/Game",
        "Recent Opportunities/Game",
        "Workload Change %",
        "Workload Trend",
        "Red Zone Share %",
        "Goal Line Share %",
        "Probability %",
        "Breakout Research Score",
    ]

    show_table(
        frame[columns].round(3),
        "workload_research.csv",
    )


# ============================================================
# ATD CALCULATOR
# ============================================================

elif page == "ATD Calculator":

    st.title("Touchdown Probability Calculator")

    c1, c2 = st.columns(2)

    probability = c1.number_input(
        "Estimated Probability (%)",
        min_value=0.01,
        max_value=99.99,
        value=30.0,
        step=0.5,
    ) / 100

    odds = c2.number_input(
        "American Odds",
        value=200,
        step=5,
    )

    implied = implied_probability(odds)

    if pd.isna(implied):
        st.warning(
            "American odds must be at least +100 "
            "or at most -100."
        )

    else:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Fair Odds",
            fair_odds(probability),
        )

        c2.metric(
            "Implied Probability",
            f"{implied * 100:.2f}%",
        )

        c3.metric(
            "Probability Difference",
            f"{(probability - implied) * 100:+.2f} pp",
        )

        c4.metric(
            "Estimated EV",
            f"{expected_value(probability, odds) * 100:+.2f}%",
        )

        st.caption(
            "Expected value is conditional on the "
            "estimated probability being accurate."
        )

    st.subheader(
        "Poisson Multiple-Touchdown Estimates"
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "2+ TD Probability",
        f"{poisson_tail(probability, 2) * 100:.2f}%",
    )

    c2.metric(
        "3+ TD Probability",
        f"{poisson_tail(probability, 3) * 100:.2f}%",
    )


# ============================================================
# HISTORICAL BACKTESTING
# ============================================================

elif page == "Historical Backtesting":

    st.title("Historical Backtesting")

    st.caption(
        "Chronological walk-forward evaluation. "
        "Predictions use earlier weeks only. "
        "Adaptive training uses earlier evaluated "
        "observations."
    )

    seasons = st.multiselect(
        "Seasons to Test",
        list(range(current_year, 2017, -1)),
        default=list(
            range(
                current_year,
                current_year - 3,
                -1,
            )
        ),
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=POSITIONS[:4],
    )

    population = st.selectbox(
        "Evaluation Population",
        [
            "Pregame Eligible Players",
            "Observed Participants",
        ],
    )

    st.caption(
        "Pregame eligibility is estimated from "
        "prior participation and prior-week "
        "rosters. Missing player statistics count "
        "as no touchdown in that population. "
        "This is not sportsbook settlement logic."
    )

    c1, c2 = st.columns(2)

    minimum = c1.slider(
        "Minimum Prior Games",
        1,
        10,
        3,
    )

    window = c2.slider(
        "Recent Window",
        1,
        10,
        4,
    )

    require_recent = st.checkbox(
        "Require Recent Participation",
        True,
    )

    if st.button(
        "Run Multi-Season Backtest",
        type="primary",
    ):

        if not seasons or not positions:
            st.warning(
                "Select seasons and positions."
            )

        else:
            parts = []
            failures = []

            progress = st.progress(0)

            for index, test_season in enumerate(
                sorted(seasons)
            ):
                with st.spinner(
                    f"Evaluating {test_season}..."
                ):
                    try:
                        result = raw_backtest(
                            test_season,
                            tuple(positions),
                            minimum,
                            window,
                            require_recent,
                            population,
                        )

                        if not result.empty:
                            parts.append(result)

                    except Exception as error:
                        failures.append(
                            f"{test_season}: {error}"
                        )

                progress.progress(
                    (index + 1) / len(seasons)
                )

            if failures:
                st.warning(
                    "Some seasons could not be loaded."
                )

                st.write(failures)

            if parts:
                raw = pd.concat(
                    parts,
                    ignore_index=True,
                )

                with st.spinner(
                    "Training adaptive models chronologically..."
                ):
                    result = walk_forward_training(
                        raw
                    )

                st.session_state.backtest_data = (
                    result
                )

                st.session_state.backtest_settings = {
                    "seasons": sorted(seasons),
                    "positions": positions,
                    "minimum": minimum,
                    "window": window,
                    "population": population,
                    "require_recent": require_recent,
                }

            else:
                st.warning(
                    "No historical observations "
                    "were generated."
                )

    data = st.session_state.backtest_data

    if not data.empty:

        st.caption(
            "Displayed settings: "
            + json.dumps(
                st.session_state.get(
                    "backtest_settings",
                    {},
                )
            )
        )

        market = st.selectbox(
            "Evaluation Market",
            MARKETS,
        )

        minimum_training = st.checkbox(
            "Require at least 200 earlier training observations",
            True,
        )

        evaluation = data.copy()

        if minimum_training:
            evaluation = evaluation[
                evaluation[
                    "Earlier Training Observations"
                ] >= 200
            ]

        if evaluation.empty:
            st.warning(
                "Insufficient observations."
            )

        else:
            results = evaluate_models(
                evaluation,
                market,
            )

            if not results.empty:

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Observations",
                    f"{len(evaluation):,}",
                )

                c2.metric(
                    "Best Model",
                    results.iloc[0]["Model"],
                )

                c3.metric(
                    "Best Brier Score",
                    f'{results.iloc[0]["Brier Score"]:.5f}',
                )

                st.subheader(
                    "Overall Model Leaderboard"
                )

                show_table(
                    results.round(5),
                    "model_leaderboard.csv",
                )

                st.bar_chart(
                    results.set_index("Model")[
                        "Brier Score"
                    ]
                )

                st.subheader(
                    "Season-by-Season Results"
                )

                season_results = []

                for test_season, group in evaluation.groupby(
                    "Season"
                ):
                    table = evaluate_models(
                        group,
                        market,
                    )

                    table.insert(
                        0,
                        "Season",
                        test_season,
                    )

                    season_results.append(table)

                show_table(
                    pd.concat(
                        season_results,
                        ignore_index=True,
                    ).round(5)
                )

                st.subheader(
                    "Probability Reliability"
                )

                selected = st.selectbox(
                    "Reliability Model",
                    results["Model"].tolist(),
                )

                column = market_column(
                    market,
                    selected,
                )

                reliability = reliability_table(
                    evaluation,
                    column,
                    actual_column_for_market(
                        market
                    ),
                    10,
                )

                show_table(
                    reliability.round(4)
                )

                st.caption(
                    "Intervals describe historical "
                    "observed rates within probability "
                    "bands, not individual player "
                    "prediction uncertainty."
                )

                st.subheader(
                    "Baseline Comparison"
                )

                actual = evaluation[
                    actual_column_for_market(market)
                ]

                if market == "Anytime TD":
                    baseline = evaluation[
                        "Historical Position Baseline"
                    ]

                    baseline_brier = brier_score(
                        actual,
                        baseline,
                    )

                    best_brier = results.iloc[0][
                        "Brier Score"
                    ]

                    skill = 1 - safe_div(
                        best_brier,
                        baseline_brier,
                        1,
                    )

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Historical Position Baseline",
                        f"{baseline_brier:.5f}",
                    )

                    c2.metric(
                        "Brier Skill Score",
                        f"{skill * 100:.2f}%",
                    )

                else:
                    st.caption(
                        "A market-specific historical "
                        "baseline is required for "
                        "comparable skill estimates."
                    )

                st.subheader(
                    "Historical Observation Export"
                )

                export_csv(
                    evaluation,
                    "td_edge_historical_observations.csv",
                    key="historical_export",
                )


# ============================================================
# CALIBRATION LAB
# ============================================================

elif page == "Calibration Lab":

    st.title("Calibration Lab")

    data = st.session_state.backtest_data

    if data.empty:
        st.info(
            "Run Historical Backtesting first."
        )

    else:

        market = st.selectbox(
            "Market",
            MARKETS,
        )

        columns = market_probability_columns(
            market
        )

        selected_column = st.selectbox(
            "Model",
            columns,
            format_func=clean_model_name,
        )

        position_specific = st.checkbox(
            "Use Position-Specific Calibration",
            True,
        )

        bins = st.slider(
            "Calibration Bins",
            5,
            20,
            10,
        )

        actual_column = actual_column_for_market(
            market
        )

        if st.button(
            "Run Walk-Forward Calibration",
            type="primary",
        ):
            prior = []
            results = []

            for (_, _), group in data.groupby(
                ["Season", "Week"],
                sort=True,
            ):
                group = group.copy()

                training = (
                    pd.concat(
                        prior,
                        ignore_index=True,
                    )
                    if prior
                    else pd.DataFrame()
                )

                if len(training) >= 200:

                    calibration = fit_calibration(
                        training,
                        selected_column,
                        actual_column,
                        bins,
                        position_specific,
                    )

                    group["Raw"] = group[
                        selected_column
                    ]

                    group["Calibrated"] = (
                        apply_calibration(
                            group,
                            selected_column,
                            calibration,
                            bins,
                        )
                    )

                    results.append(group)

                prior.append(group)

            if results:
                result = pd.concat(
                    results,
                    ignore_index=True,
                )

                st.session_state.calibration_result = (
                    result
                )

                st.session_state.calibration_settings = {
                    "market": market,
                    "model": selected_column,
                    "actual": actual_column,
                    "bins": bins,
                }

        result = st.session_state.get(
            "calibration_result",
            pd.DataFrame(),
        )

        if not result.empty:

            settings = st.session_state[
                "calibration_settings"
            ]

            actual = result[
                settings["actual"]
            ]

            raw_brier = brier_score(
                actual,
                result["Raw"],
            )

            calibrated_brier = brier_score(
                actual,
                result["Calibrated"],
            )

            raw_log = log_loss(
                actual,
                result["Raw"],
            )

            calibrated_log = log_loss(
                actual,
                result["Calibrated"],
            )

            st.caption(
                f"Displayed model: "
                f"{clean_model_name(settings['model'])}"
                f" | {settings['market']}"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Raw Brier",
                f"{raw_brier:.5f}",
            )

            c2.metric(
                "Calibrated Brier",
                f"{calibrated_brier:.5f}",
            )

            c3.metric(
                "Test Observations",
                len(result),
            )

            c1, c2 = st.columns(2)

            c1.metric(
                "Raw Log Loss",
                f"{raw_log:.5f}",
            )

            c2.metric(
                "Calibrated Log Loss",
                f"{calibrated_log:.5f}",
            )

            if (
                calibrated_brier < raw_brier
                and calibrated_log < raw_log
            ):
                st.success(
                    "Calibration improved both "
                    "historical evaluation metrics."
                )

            else:
                st.warning(
                    "Calibration did not improve "
                    "both evaluation metrics."
                )

            if settings["market"] == "First TD":
                st.warning(
                    "Individual first-touchdown "
                    "calibration does not preserve "
                    "game-level probability totals. "
                    "It is not applied automatically "
                    "to live first-touchdown estimates."
                )

            reliability = reliability_table(
                result,
                "Calibrated",
                settings["actual"],
                settings["bins"],
            )

            st.subheader(
                "Calibrated Probability Reliability"
            )

            show_table(
                reliability.round(4),
                "calibration_reliability.csv",
            )

            st.line_chart(
                reliability.set_index(
                    "Probability Band"
                )[
                    [
                        "Predicted %",
                        "Actual %",
                    ]
                ]
            )


# ============================================================
# POSITION MODEL ANALYSIS
# ============================================================

elif page == "Position Model Analysis":

    st.title(
        "Position-Specific Model Analysis"
    )

    data = st.session_state.backtest_data

    if data.empty:
        st.info(
            "Run Historical Backtesting first."
        )

    else:

        market = st.selectbox(
            "Evaluation Market",
            MARKETS,
        )

        data = data[
            data[
                "Earlier Training Observations"
            ] >= 200
        ]

        tables = []

        for position, group in data.groupby(
            "Position"
        ):
            table = evaluate_models(
                group,
                market,
            )

            if not table.empty:
                table.insert(
                    0,
                    "Position",
                    position,
                )

                tables.append(table)

        if tables:
            result = pd.concat(
                tables,
                ignore_index=True,
            )

            best = result.sort_values(
                "Brier Score"
            ).groupby(
                "Position",
                as_index=False,
            ).head(1)

            st.subheader(
                "Best Model by Position"
            )

            show_table(best.round(5))

            st.subheader(
                "All Position Model Results"
            )

            show_table(
                result.round(5),
                "position_model_analysis.csv",
            )

            chart = result.pivot(
                index="Position",
                columns="Model",
                values="Brier Score",
            )

            st.bar_chart(chart)


# ============================================================
# INDEPENDENT HOLDOUT TEST
# ============================================================

elif page == "Independent Holdout Test":

    st.title(
        "Independent Chronological Holdout Test"
    )

    data = st.session_state.backtest_data

    if data.empty:
        st.info(
            "Run a multi-season historical "
            "backtest first."
        )

    else:

        seasons = sorted(
            data["Season"].unique()
        )

        if len(seasons) < 2:
            st.warning(
                "At least two seasons are required."
            )

        else:
            holdout_season = st.selectbox(
                "Holdout Season",
                seasons[1:],
                index=len(seasons) - 2,
            )

            market = st.selectbox(
                "Evaluation Market",
                MARKETS,
            )

            training = data[
                data["Season"] < holdout_season
            ].copy()

            testing = data[
                data["Season"] == holdout_season
            ].copy()

            st.caption(
                "Model selection is based exclusively "
                "on seasons before the holdout season. "
                "The holdout is chronological, but "
                "cannot be considered untouched if "
                "its results influenced earlier "
                "model development."
            )

            if (
                len(training) < 200
                or testing.empty
            ):
                st.warning(
                    "Insufficient training or "
                    "holdout observations."
                )

            else:

                training_results = evaluate_models(
                    training,
                    market,
                )

                selected = training_results.iloc[0][
                    "Model"
                ]

                column = market_column(
                    market,
                    selected,
                )

                actual_column = (
                    actual_column_for_market(
                        market
                    )
                )

                actual = testing[actual_column]

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Training Observations",
                    len(training),
                )

                c2.metric(
                    "Holdout Observations",
                    len(testing),
                )

                c3.metric(
                    "Training-Selected Model",
                    selected,
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Holdout Brier",
                    f"{brier_score(actual, testing[column]):.5f}",
                )

                c2.metric(
                    "Holdout Log Loss",
                    f"{log_loss(actual, testing[column]):.5f}",
                )

                c3.metric(
                    "Positive Outcomes",
                    int(actual.sum()),
                )

                st.subheader(
                    "Training Model Leaderboard"
                )

                show_table(
                    training_results.round(5)
                )

                st.subheader(
                    "Holdout Model Results"
                )

                show_table(
                    evaluate_models(
                        testing,
                        market,
                    ).round(5),
                    "holdout_results.csv",
                )

                if market != "First TD":

                    calibration = fit_calibration(
                        training,
                        column,
                        actual_column,
                        10,
                        True,
                    )

                    calibrated = apply_calibration(
                        testing,
                        column,
                        calibration,
                    )

                    st.subheader(
                        "Frozen Historical Calibration"
                    )

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Raw Holdout Brier",
                        f"{brier_score(actual, testing[column]):.5f}",
                    )

                    c2.metric(
                        "Calibrated Holdout Brier",
                        f"{brier_score(actual, calibrated):.5f}",
                    )


# ============================================================
# HISTORICAL ODDS RESEARCH
# ============================================================

elif page == "Historical Odds Research":

    st.title(
        "Historical Sportsbook Odds Research"
    )

    st.caption(
        "Import your own timestamped historical "
        "sportsbook prices. No paid odds API is "
        "required. This application does not "
        "supply a historical sportsbook odds feed."
    )

    template = pd.DataFrame(
        columns=[
            "Season",
            "Week",
            "Player",
            "Team",
            "Market",
            "Sportsbook Odds",
            "Odds Timestamp",
        ]
    )

    st.download_button(
        "Download Historical Odds CSV Template",
        template.to_csv(index=False),
        "historical_odds_template.csv",
        "text/csv",
    )

    upload = st.file_uploader(
        "Import Historical Odds",
        type=["csv"],
    )

    data = st.session_state.backtest_data

    if upload is not None:

        if data.empty:
            st.warning(
                "Run Historical Backtesting first."
            )

        else:
            odds = pd.read_csv(upload)

            required = set(template.columns)

            if not required.issubset(
                odds.columns
            ):
                st.error(
                    "Missing required columns: "
                    + ", ".join(
                        sorted(
                            required - set(
                                odds.columns
                            )
                        )
                    )
                )

            else:
                odds["Season"] = pd.to_numeric(
                    odds["Season"],
                    errors="coerce",
                )

                odds["Week"] = pd.to_numeric(
                    odds["Week"],
                    errors="coerce",
                )

                odds["Team"] = odds[
                    "Team"
                ].map(normalize_team)

                odds["Player Key"] = odds[
                    "Player"
                ].map(normalized_name)

                odds["Odds Timestamp"] = (
                    pd.to_datetime(
                        odds["Odds Timestamp"],
                        utc=True,
                        errors="coerce",
                    )
                )

                odds["Implied Probability"] = odds[
                    "Sportsbook Odds"
                ].map(implied_probability)

                odds = odds.dropna(
                    subset=[
                        "Season",
                        "Week",
                        "Odds Timestamp",
                        "Implied Probability",
                    ]
                )

                market = st.selectbox(
                    "Market",
                    MARKETS,
                )

                available_models = [
                    clean_model_name(column)
                    for column
                    in market_probability_columns(
                        market
                    )
                ]

                model = st.selectbox(
                    "Model",
                    available_models,
                )

                column = market_column(
                    market,
                    model,
                )

                actual_column = (
                    actual_column_for_market(
                        market
                    )
                )

                historical = data.copy()

                historical["Player Key"] = (
                    historical["Player"].map(
                        normalized_name
                    )
                )

                historical = historical[
                    [
                        "Season",
                        "Week",
                        "Player Key",
                        "Team",
                        "Game ID",
                        column,
                        actual_column,
                    ]
                ].drop_duplicates(
                    [
                        "Season",
                        "Week",
                        "Player Key",
                        "Team",
                    ]
                )

                matched = odds[
                    odds["Market"] == market
                ].merge(
                    historical,
                    on=[
                        "Season",
                        "Week",
                        "Player Key",
                        "Team",
                    ],
                    how="inner",
                )

                kickoff_map = {}

                for test_season in matched[
                    "Season"
                ].unique():

                    games = load_schedule(
                        int(test_season)
                    )

                    for _, game in games.iterrows():
                        kickoff_map[
                            game["game_id"]
                        ] = kickoff_timestamp(game)

                matched["Kickoff"] = matched[
                    "Game ID"
                ].map(kickoff_map)

                matched = matched[
                    matched["Kickoff"].notna()
                    & (
                        matched["Odds Timestamp"]
                        < matched["Kickoff"]
                    )
                ].copy()

                matched = matched.sort_values(
                    "Odds Timestamp"
                ).drop_duplicates(
                    [
                        "Season",
                        "Week",
                        "Player Key",
                        "Team",
                        "Market",
                    ],
                    keep="last",
                )

                if matched.empty:
                    st.warning(
                        "No valid pregame odds "
                        "matched historical predictions."
                    )

                else:
                    matched["Probability"] = (
                        matched[column]
                    )

                    matched["Edge (pp)"] = (
                        matched["Probability"]
                        - matched[
                            "Implied Probability"
                        ]
                    ) * 100

                    matched["Estimated EV %"] = [
                        100 * expected_value(
                            p,
                            price,
                        )
                        for p, price in zip(
                            matched["Probability"],
                            matched["Sportsbook Odds"],
                        )
                    ]

                    matched["Decimal Odds"] = (
                        matched["Sportsbook Odds"]
                        .map(decimal_odds)
                    )

                    matched["Hypothetical Net Units"] = (
                        np.where(
                            matched[actual_column] == 1,
                            matched["Decimal Odds"] - 1,
                            -1,
                        )
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Matched Observations",
                        len(matched),
                    )

                    c2.metric(
                        "Model Brier",
                        f'{brier_score(matched[actual_column], matched["Probability"]):.5f}',
                    )

                    c3.metric(
                        "Market Implied Brier",
                        f'{brier_score(matched[actual_column], matched["Implied Probability"]):.5f}',
                    )

                    st.caption(
                        "Imported odds timestamps "
                        "are user-supplied and not "
                        "independently verified. "
                        "Historical model selection, "
                        "market margin and void rules "
                        "can affect results."
                    )

                    show_table(
                        matched.round(5),
                        "historical_odds_results.csv",
                    )


# ============================================================
# INJURY IMPACT
# ============================================================

elif page == "Injury Impact":

    st.title(
        "Injury and Opportunity Redistribution"
    )

    frame, week, model = prediction_page_data(
        "Anytime TD",
        "injury",
    )

    team = st.selectbox(
        "Team",
        sorted(frame["Team"].unique()),
    )

    team_frame = frame[
        frame["Team"] == team
    ].copy()

    unavailable = st.selectbox(
        "Unavailable or Limited Player",
        team_frame["Player"].tolist(),
    )

    reduction = st.slider(
        "Estimated Workload Reduction %",
        0,
        100,
        100,
    )

    source = team_frame[
        team_frame["Player"] == unavailable
    ].iloc[0]

    remaining = team_frame[
        team_frame["Player"] != unavailable
    ].copy()

    recipients = st.multiselect(
        "Potential Opportunity Recipients",
        remaining["Player"].tolist(),
    )

    removed_carries = (
        source["Recent Carries/Game"]
        * reduction / 100
    )

    removed_targets = (
        source["Recent Targets/Game"]
        * reduction / 100
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Potential Carries Redistributed",
        f"{removed_carries:.2f}",
    )

    c2.metric(
        "Potential Targets Redistributed",
        f"{removed_targets:.2f}",
    )

    st.caption(
        "Scenario assumptions are manual. "
        "Redistribution is not an official injury "
        "report or a validated causal estimate."
    )

    allocation = []

    for index, player in enumerate(recipients):

        row = remaining[
            remaining["Player"] == player
        ].iloc[0]

        c1, c2 = st.columns(2)

        carry_share = c1.slider(
            f"{player}: Carry Allocation %",
            0,
            100,
            0,
            key=f"injury_carry_{index}",
        )

        target_share = c2.slider(
            f"{player}: Target Allocation %",
            0,
            100,
            0,
            key=f"injury_target_{index}",
        )

        allocation.append(
            (
                row,
                carry_share,
                target_share,
            )
        )

    if (
        sum(item[1] for item in allocation) > 100
        or sum(item[2] for item in allocation) > 100
    ):
        st.error(
            "Total allocation cannot exceed 100% "
            "for either carries or targets."
        )

    else:
        records = []

        for row, carry_share, target_share in allocation:

            added_carries = (
                removed_carries
                * carry_share / 100
            )

            added_targets = (
                removed_targets
                * target_share / 100
            )

            base_usage = max(
                1.0,
                row["Recent Opportunities/Game"],
            )

            multiplier = (
                1
                + (
                    added_carries
                    + added_targets
                ) / base_usage
            )

            original = row["Probability"]

            adjusted = (
                1 - math.exp(
                    math.log(
                        1 - clamp(original)
                    ) * multiplier
                )
            )

            records.append({
                "Player": row["Player"],
                "Original Probability %": (
                    original * 100
                ),
                "Added Carries": added_carries,
                "Added Targets": added_targets,
                "Adjusted Probability %": (
                    adjusted * 100
                ),
                "Probability Change (pp)": (
                    (adjusted - original) * 100
                ),
                "Adjusted Fair Odds": fair_odds(
                    adjusted
                ),
            })

        if records:
            show_table(
                pd.DataFrame(
                    records
                ).round(3),
                "injury_redistribution.csv",
            )


# ============================================================
# ROSTER INTELLIGENCE
# ============================================================

elif page == "Roster Intelligence":

    st.title("Roster Intelligence")

    week = st.number_input(
        "Target Week",
        min_value=1,
        max_value=18,
        value=next_week,
    )

    snapshot = roster_snapshot(
        rosters,
        week,
        historical=True,
    )

    prior = players[
        players["week"] < week
    ]

    frame = summarize_players(prior)

    if not frame.empty:

        frame["Roster Status"] = frame[
            "player_id"
        ].map(
            lambda player_id: roster_status(
                snapshot,
                player_id,
            )
        )

        frame["Roster Team"] = frame[
            "player_id"
        ].map(
            lambda player_id: snapshot.get(
                player_id,
                {},
            ).get("team", "UNKNOWN")
        )

        frame["Known Unavailable"] = frame[
            "Roster Status"
        ].map(is_unavailable)

        frame["Recently Observed"] = (
            frame["Last_Week"] >= week - 2
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Players",
            len(frame),
        )

        c2.metric(
            "Known Unavailable",
            int(
                frame[
                    "Known Unavailable"
                ].sum()
            ),
        )

        c3.metric(
            "Unknown Status",
            int(
                (
                    frame["Roster Status"]
                    == "UNKNOWN"
                ).sum()
            ),
        )

        teams = st.multiselect(
            "Teams",
            sorted(frame["Team"].unique()),
        )

        if teams:
            frame = frame[
                frame["Team"].isin(teams)
            ]

        status_filter = st.multiselect(
            "Roster Status",
            sorted(
                frame[
                    "Roster Status"
                ].unique()
            ),
        )

        if status_filter:
            frame = frame[
                frame["Roster Status"].isin(
                    status_filter
                )
            ]

        show_table(
            frame[
                [
                    "Player",
                    "Team",
                    "Roster Team",
                    "Position",
                    "Games",
                    "Last_Week",
                    "Roster Status",
                    "Known Unavailable",
                    "Recently Observed",
                ]
            ],
            "roster_intelligence.csv",
        )

    st.caption(
        "Roster status reflects available "
        "historical snapshots, not live official "
        "injury reports or final active lists."
    )


# ============================================================
# WEEKLY RESEARCH REPORT
# ============================================================

elif page == "Weekly Research Report":

    st.title("Weekly Research Report")

    frame, week, model = prediction_page_data(
        "Anytime TD",
        "weekly_report",
    )

    report_sections = []

    st.subheader(
        f"Week {week} Anytime Touchdown Research"
    )

    top = frame.head(20)

    prediction_table(
        top,
        "weekly_report_atd",
    )

    report_sections.append(
        top.assign(
            Market="Anytime TD",
            Research_Model=model,
        )
    )

    for market in [
        "First TD",
        "2+ TD",
        "3+ TD",
    ]:

        selected = choose_market_model(
            season,
            week,
            market,
        )

        working = frame.drop(
            columns=["Rank"],
            errors="ignore",
        )

        market_frame = select_market_probability(
            working,
            market,
            selected,
            season,
            week,
            False,
        )

        st.subheader(
            f"{market} Research"
        )

        st.caption(
            f"Model: {selected}"
        )

        top = market_frame.head(15)

        prediction_table(
            top,
            f"report_{market}",
        )

        report_sections.append(
            top.assign(
                Market=market,
                Research_Model=selected,
            )
        )

    st.subheader(
        "Largest Workload Increases"
    )

    trends = frame.sort_values(
        "Workload Change %",
        ascending=False,
    ).head(15)

    show_table(
        trends[
            [
                "Player",
                "Team",
                "Position",
                "Recent Opportunities/Game",
                "Workload Change %",
                "Probability %",
            ]
        ].round(3)
    )

    combined = pd.concat(
        report_sections,
        ignore_index=True,
    )

    export_csv(
        combined,
        f"weekly_research_{season}_week_{week}.csv",
        key="weekly_report_complete",
    )


# ============================================================
# PERFORMANCE TRACKER
# ============================================================

elif page == "Performance Tracker":

    st.title("Performance Tracker")

    st.caption(
        "Session-based prediction storage with CSV "
        "backups. Predictions are not permanently "
        "stored in the cloud by default."
    )

    upload = st.file_uploader(
        "Import Saved Predictions",
        type=["csv"],
    )

    if upload is not None:

        if st.button(
            "Import Prediction Backup"
        ):
            imported = pd.read_csv(upload)

            required = {
                "Season",
                "Week",
                "Player",
                "Team",
                "Market",
                "Probability",
                "Outcome",
            }

            if not required.issubset(
                imported.columns
            ):
                st.error(
                    "The CSV does not contain "
                    "the required tracker columns."
                )

            else:
                for column in TRACKER_COLUMNS:
                    if column not in imported.columns:
                        imported[column] = None

                imported["Pregame Verified"] = False

                for index, row in imported.iterrows():
                    if pd.isna(
                        row["Prediction ID"]
                    ):
                        imported.at[
                            index,
                            "Prediction ID",
                        ] = hashlib.sha256(
                            (
                                str(row.to_dict())
                                + str(index)
                            ).encode()
                        ).hexdigest()[:20]

                combined = pd.concat(
                    [
                        tracker_frame(),
                        imported[TRACKER_COLUMNS],
                    ],
                    ignore_index=True,
                ).drop_duplicates(
                    "Prediction ID",
                    keep="last",
                )

                update_tracker(combined)

                st.success(
                    "Prediction backup imported."
                )

    st.subheader("Record a Prediction")

    with st.form("record_prediction"):

        c1, c2, c3 = st.columns(3)

        selected_player = c1.selectbox(
            "Player",
            metadata["Player"].sort_values().tolist(),
        )

        player_row = metadata[
            metadata["Player"] == selected_player
        ].iloc[0]

        week = c2.number_input(
            "Week",
            min_value=1,
            max_value=18,
            value=next_week,
        )

        market = c3.selectbox(
            "Market",
            MARKETS,
        )

        team = c1.text_input(
            "Team",
            value=player_row["Team"],
        )

        model = c2.selectbox(
            "Model",
            MODELS + [
                "Weighted Consensus Hybrid",
                "Adaptive Calibrated Hybrid",
                "Manual Estimate",
            ],
        )

        probability = c3.number_input(
            "Probability (%)",
            min_value=0.01,
            max_value=99.99,
            value=30.0,
        ) / 100

        odds = c3.number_input(
            "Sportsbook Odds",
            value=200,
            step=5,
        )

        submitted = st.form_submit_button(
            "Save Prediction"
        )

        if submitted:

            team = normalize_team(team)

            game = schedule[
                (schedule["week"] == week)
                & (
                    (schedule["home_team"] == team)
                    | (schedule["away_team"] == team)
                )
            ]

            if game.empty:
                st.error(
                    "No scheduled game was found "
                    "for that team and week."
                )

            elif pd.isna(
                implied_probability(odds)
            ):
                st.error(
                    "Enter valid American odds."
                )

            else:
                save_prediction(
                    season,
                    int(week),
                    player_row["player_id"],
                    selected_player,
                    team,
                    game.iloc[0]["game_id"],
                    market,
                    model,
                    probability,
                    odds,
                )

                st.success(
                    "Prediction saved."
                )

    frame = tracker_frame()

    if not frame.empty:

        if st.button(
            "Automatically Grade Completed Games",
            type="primary",
        ):
            count = grade_predictions()

            st.success(
                f"Graded {count} pending predictions."
            )

            frame = tracker_frame()

        edited = st.data_editor(
            frame,
            hide_index=True,
            use_container_width=True,
            num_rows="dynamic",
            disabled=[
                "Prediction ID",
                "Recorded At",
                "Pregame Verified",
            ],
            column_config={
                "Outcome": st.column_config.SelectboxColumn(
                    "Outcome",
                    options=[
                        "Pending",
                        "Scored",
                        "No TD",
                        "Void",
                    ],
                ),
                "Probability": st.column_config.NumberColumn(
                    "Probability",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.4f",
                ),
                "Sportsbook Odds": st.column_config.NumberColumn(
                    "Sportsbook Odds",
                ),
                "Closing Odds": st.column_config.NumberColumn(
                    "Closing Odds",
                ),
            },
            key="tracker_editor",
        )

        if st.button(
            "Save Tracker Changes"
        ):
            edited["Pregame Verified"] = False

            update_tracker(edited)

            st.success(
                "Tracker changes saved. Edited "
                "records are no longer classified "
                "as verified pregame predictions."
            )

            frame = tracker_frame()

        pregame_only = st.checkbox(
            "Show Only Verified Pregame Predictions",
            False,
        )

        evaluation = frame.copy()

        if pregame_only:
            evaluation = evaluation[
                evaluation[
                    "Pregame Verified"
                ].astype(str).str.lower()
                == "true"
            ]

        tracker_metrics(evaluation)

        st.download_button(
            "Download Prediction Backup",
            frame.to_csv(index=False),
            "td_edge_predictions.csv",
            "text/csv",
        )

        st.warning(
            "Download a CSV backup before closing "
            "the session. Session storage may "
            "be lost when Streamlit restarts."
        )

        confirm = st.checkbox(
            "Confirm clearing all saved predictions"
        )

        if st.button(
            "Clear Prediction Tracker",
            disabled=not confirm,
        ):
            st.session_state.predictions = []
            st.rerun()

    else:
        st.info(
            "No saved predictions yet."
        )


# ============================================================
# CLOSING LINE ANALYSIS
# ============================================================

elif page == "Closing Line Analysis":

    st.title("Closing Line Analysis")

    frame = tracker_frame()

    st.caption(
        "Closing odds must be entered manually "
        "in the Performance Tracker. This page "
        "does not retrieve live sportsbook prices."
    )

    if frame.empty:
        st.info(
            "Record predictions in the "
            "Performance Tracker first."
        )

    else:
        frame["Entry Decimal"] = frame[
            "Sportsbook Odds"
        ].map(decimal_odds)

        frame["Closing Decimal"] = frame[
            "Closing Odds"
        ].map(decimal_odds)

        frame = frame.dropna(
            subset=[
                "Entry Decimal",
                "Closing Decimal",
            ]
        ).copy()

        if frame.empty:
            st.info(
                "No predictions contain both "
                "entry and closing prices."
            )

        else:
            frame["Entry Implied %"] = (
                100 / frame["Entry Decimal"]
            )

            frame["Closing Implied %"] = (
                100 / frame["Closing Decimal"]
            )

            frame["Closing Line Difference (pp)"] = (
                frame["Closing Implied %"]
                - frame["Entry Implied %"]
            )

            frame["Price Improvement %"] = (
                (
                    frame["Entry Decimal"]
                    / frame["Closing Decimal"]
                ) - 1
            ) * 100

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Matched Prices",
                len(frame),
            )

            c2.metric(
                "Average Price Improvement",
                f'{frame["Price Improvement %"].mean():+.2f}%',
            )

            c3.metric(
                "Positive Price Improvement",
                f'{100 * (frame["Price Improvement %"] > 0).mean():.1f}%',
            )

            show_table(
                frame[
                    [
                        "Season",
                        "Week",
                        "Player",
                        "Market",
                        "Sportsbook Odds",
                        "Closing Odds",
                        "Entry Implied %",
                        "Closing Implied %",
                        "Closing Line Difference (pp)",
                        "Price Improvement %",
                        "Pregame Verified",
                    ]
                ].round(4),
                "closing_line_analysis.csv",
            )

            st.caption(
                "Price improvement is not proof "
                "of predictive skill or profitability. "
                "Prices and timestamps require "
                "independent verification."
            )


# ============================================================
# DATA QUALITY CENTER
# ============================================================

elif page == "Data Quality Center":

    st.title("Data Quality Center")

    schedule_completed = completed_games(
        schedule
    )

    pbp_games = set(
        pbp["game_id"].unique()
    )

    schedule_games = set(
        schedule_completed["game_id"].unique()
    )

    missing_games = (
        schedule_games - pbp_games
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Player Records",
        len(players),
    )

    c2.metric(
        "Play-by-Play Records",
        len(pbp),
    )

    c3.metric(
        "Opportunity Records",
        len(plays),
    )

    c4.metric(
        "Roster Records",
        len(rosters),
    )

    diagnostics = pd.DataFrame([
        {
            "Check": "Player data available",
            "Result": not players.empty,
            "Details": (
                f"Latest week: "
                f"{players['week'].max()}"
            ),
        },
        {
            "Check": "Play-by-play data available",
            "Result": not pbp.empty,
            "Details": (
                f"Latest week: "
                f"{pbp['week'].max()}"
            ),
        },
        {
            "Check": "Completed games covered by play-by-play",
            "Result": len(missing_games) == 0,
            "Details": (
                f"{len(missing_games)} missing games"
            ),
        },
        {
            "Check": "Roster data available",
            "Result": not rosters.empty,
            "Details": (
                "Weekly snapshots available"
                if "week" in rosters.columns
                else "Weekly snapshots unavailable"
            ),
        },
        {
            "Check": "First-touchdown records available",
            "Result": not first.empty,
            "Details": (
                f"{len(first)} games with "
                "identified touchdown events"
            ),
        },
        {
            "Check": "Historical model training loaded",
            "Result": not st.session_state[
                "backtest_data"
            ].empty,
            "Details": (
                f"{len(st.session_state['backtest_data'])}"
                " observations"
            ),
        },
        {
            "Check": "Permanent cloud storage",
            "Result": False,
            "Details": (
                "CSV backups required"
            ),
        },
        {
            "Check": "Automated sportsbook odds feed",
            "Result": False,
            "Details": (
                "Manual odds entry or CSV import"
            ),
        },
    ])

    show_table(diagnostics)

    if missing_games:
        st.subheader(
            "Completed Games Missing Play-by-Play"
        )

        st.write(
            sorted(missing_games)
        )

    st.subheader(
        "Weekly Data Coverage"
    )

    player_counts = players.groupby(
        "week"
    ).agg(
        Player_Records=("player_id", "size"),
        Players=("player_id", "nunique"),
        Touchdowns=("touchdowns", "sum"),
    )

    play_counts = pbp.groupby(
        "week"
    ).agg(
        Plays=("game_id", "size"),
        Games=("game_id", "nunique"),
    )

    coverage = player_counts.join(
        play_counts,
        how="outer",
    ).reset_index()

    show_table(
        coverage,
        "data_quality_coverage.csv",
    )

    st.subheader(
        "Data Source Information"
    )

    st.write(
        {
            "Player Statistics": (
                f"stats_player_week_{season}.parquet"
            ),
            "Play-by-Play": (
                f"play_by_play_{season}.parquet"
            ),
            "Schedule": SCHEDULE_URL,
            "Roster Source": (
                rosters["source_file"].iloc[0]
                if (
                    not rosters.empty
                    and "source_file"
                    in rosters.columns
                )
                else "Unavailable"
            ),
            "Cache Duration": "1 hour",
            "Latest Player Week": latest_week,
            "Version": VERSION,
        }
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    f"TD Edge Analytics | Version {VERSION} | "
    "Advanced NFL Statistical Research | "
    "Data provided by nflverse | "
    "Experimental models require independent validation."
)
