import math
import hashlib
from datetime import datetime, timezone
from io import BytesIO

import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False


# ============================================================
# TD EDGE ANALYTICS 20.0
# ============================================================

VERSION = "20.0"

BASE_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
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

CORE_MODELS = [
    "Season Probability",
    "Recent Probability",
    "Usage Probability",
    "V7 Probability",
    "Workload Model",
    "Weighted Consensus",
]

MODELS = CORE_MODELS + [
    "Logistic Regression",
    "Gradient Boosting",
    "Machine Learning Ensemble",
    "Adaptive Consensus",
    "Calibrated Consensus",
]

DEFAULT_MODELS = {
    "Anytime TD": "Workload Model",
    "First TD": "Weighted Consensus",
    "2+ TD": "Weighted Consensus",
    "3+ TD": "Weighted Consensus",
}

FEATURES = [
    "Games",
    "Season TD Rate",
    "Recent TD Rate",
    "Carries Per Game",
    "Targets Per Game",
    "Recent Carries Per Game",
    "Recent Targets Per Game",
    "Red Zone Per Game",
    "Goal Line Per Game",
    "Recent Red Zone Per Game",
    "Recent Goal Line Per Game",
    "Opportunity Share",
    "Red Zone Share",
    "Goal Line Share",
    "Defense Factor",
    "Expected TDs",
    "Projected Team Points",
    "Historical 2TD Rate",
    "Historical 3TD Rate",
    "Historical First TD Rate",
    "QB",
    "RB",
    "WR",
    "TE",
    "FB",
]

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
    "Confidence Grades",
    "Game Simulation Lab",
    "Player Analytics",
    "Recent Performance",
    "Red Zone Report",
    "Defensive Matchups",
    "Team Opportunity Share",
    "Workload Trends",
    "Breakout Detector",
    "ATD Calculator",
    "Historical Backtesting",
    "Machine Learning Lab",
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
    page_title="TD Edge Analytics 20.0",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(120deg,#101827,#203c60);
        padding: 30px;
        border-radius: 12px;
        color: white;
        margin-bottom: 22px;
    }
    .hero h1 {
        color: white;
        margin: 0;
        font-size: 36px;
    }
    .hero p {
        color: #dbeafe;
        margin-top: 15px;
    }
    [data-testid="stMetric"] {
        border: 1px solid #9ca3af;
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

def clip_probability(p):
    return np.clip(p, 0.000001, 0.999999)


def fair_odds(p):
    p = float(clip_probability(p))

    if p >= 0.5:
        return int(round(-100 * p / (1 - p)))

    return int(round(100 * (1 - p) / p))


def implied_probability(odds):
    try:
        odds = float(odds)
    except (ValueError, TypeError):
        return np.nan

    if not np.isfinite(odds) or abs(odds) < 100:
        return np.nan

    if odds < 0:
        return abs(odds) / (abs(odds) + 100)

    return 100 / (odds + 100)


def decimal_odds(odds):
    p = implied_probability(odds)

    if not np.isfinite(p):
        return np.nan

    return 1 / p


def expected_value(probability, odds):
    decimal = decimal_odds(odds)

    if not np.isfinite(decimal):
        return np.nan

    return probability * decimal - 1


def poisson_tail(probability, count):
    probability = clip_probability(probability)

    lam = -np.log1p(-probability)

    cumulative = np.zeros_like(lam, dtype=float)

    for k in range(count):
        cumulative += np.exp(-lam) * lam ** k / math.factorial(k)

    return np.clip(1 - cumulative, 0, 1)


def safe_divide(a, b):
    return a / b if b else 0.0


def normalize_team(team):
    aliases = {
        "JAC": "JAX",
        "LA": "LAR",
        "STL": "LAR",
        "OAK": "LV",
        "SD": "LAC",
        "WSH": "WAS",
    }

    team = str(team).upper()

    return aliases.get(team, team)


def download_csv(df, filename, key=None):
    st.download_button(
        "Export CSV",
        df.to_csv(index=False).encode("utf-8"),
        filename,
        "text/csv",
        key=key,
    )


def display_table(df, height=None):
    if df is None or df.empty:
        st.info("No matching records.")
        return

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        height=height if isinstance(height, int) and height > 0 else 500,
    )


def numeric_columns(df, columns):
    for column in columns:
        if column not in df.columns:
            df[column] = 0

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        ).fillna(0)

    return df


def probability_column(market, model):
    return f"{market} | {model}"


def actual_column(market):
    return f"Actual | {market}"


def market_count(market):
    if market == "2+ TD":
        return 2

    if market == "3+ TD":
        return 3

    return 1


def model_metrics(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)

    valid = np.isfinite(y) & np.isfinite(p)

    y = y[valid]
    p = clip_probability(p[valid])

    if not len(y):
        return {
            "Brier Score": np.nan,
            "Log Loss": np.nan,
            "Average Prediction %": np.nan,
            "Actual TD Rate %": np.nan,
            "Bias (pp)": np.nan,
            "Observations": 0,
            "Positive Outcomes": 0,
        }

    return {
        "Brier Score": np.mean((p - y) ** 2),
        "Log Loss": -np.mean(
            y * np.log(p)
            + (1 - y) * np.log(1 - p)
        ),
        "Average Prediction %": p.mean() * 100,
        "Actual TD Rate %": y.mean() * 100,
        "Bias (pp)": (p.mean() - y.mean()) * 100,
        "Observations": len(y),
        "Positive Outcomes": int(y.sum()),
    }


def wilson_interval(successes, total):
    if total <= 0:
        return np.nan, np.nan

    z = 1.96
    p = successes / total

    denominator = 1 + z * z / total

    center = (
        p + z * z / (2 * total)
    ) / denominator

    margin = (
        z
        * math.sqrt(
            p * (1 - p) / total
            + z * z / (4 * total * total)
        )
        / denominator
    )

    return (
        max(0, center - margin),
        min(1, center + margin),
    )


# ============================================================
# FREE NFL DATA
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def download_parquet(path, columns=None):
    response = requests.get(
        BASE_URL + path,
        timeout=180,
    )

    response.raise_for_status()

    df = pd.read_parquet(
        BytesIO(response.content)
    )

    if columns:
        available = [
            c for c in columns
            if c in df.columns
        ]

        df = df[available].copy()

    return df


@st.cache_data(ttl=3600, show_spinner=False)
def load_players(season):
    df = download_parquet(
        f"stats_player/stats_player_week_{season}.parquet"
    )

    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"].copy()

    if "recent_team" not in df.columns:
        if "team" in df.columns:
            df["recent_team"] = df["team"]
        else:
            raise ValueError("Player team column unavailable.")

    if "player_display_name" not in df.columns:
        df["player_display_name"] = df.get(
            "player_name",
            df["player_id"],
        )

    df["recent_team"] = (
        df["recent_team"].map(normalize_team)
    )

    df = df[df["position"].isin(POSITIONS)].copy()

    df = numeric_columns(
        df,
        [
            "week",
            "carries",
            "targets",
            "receptions",
            "rushing_yards",
            "receiving_yards",
            "rushing_tds",
            "receiving_tds",
        ],
    )

    df["Touchdowns"] = (
        df["rushing_tds"]
        + df["receiving_tds"]
    )

    df["Scored"] = (
        df["Touchdowns"] > 0
    ).astype(int)

    df["Opportunities"] = (
        df["carries"]
        + df["targets"]
    )

    df["week"] = df["week"].astype(int)

    return df.sort_values(
        ["week", "player_id"]
    ).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule(season):
    response = requests.get(
        SCHEDULE_URL,
        timeout=60,
    )

    response.raise_for_status()

    df = pd.read_csv(
        BytesIO(response.content)
    )

    df = df[
        (df["season"] == season)
        & (df["game_type"] == "REG")
    ].copy()

    for column in ["home_team", "away_team"]:
        df[column] = df[column].map(normalize_team)

    if "gametime" not in df.columns:
        df["gametime"] = ""

    date_text = (
        df["gameday"].astype(str)
        + " "
        + df["gametime"].fillna("").astype(str)
    )

    kickoff = pd.to_datetime(
        date_text,
        errors="coerce",
    )

    try:
        df["Kickoff UTC"] = (
            kickoff.dt.tz_localize(
                "America/New_York",
                ambiguous="NaT",
                nonexistent="NaT",
            )
            .dt.tz_convert("UTC")
        )
    except Exception:
        df["Kickoff UTC"] = pd.NaT

    return df.sort_values(
        ["week", "gameday", "gametime"]
    ).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_pbp(season):
    columns = [
        "game_id",
        "play_id",
        "week",
        "season_type",
        "posteam",
        "defteam",
        "yardline_100",
        "play_type",
        "rush_attempt",
        "pass_attempt",
        "rusher_player_id",
        "receiver_player_id",
        "td_player_id",
        "touchdown",
        "rush_touchdown",
        "pass_touchdown",
        "return_touchdown",
        "no_play",
        "qtr",
        "game_seconds_remaining",
    ]

    df = download_parquet(
        f"pbp/play_by_play_{season}.parquet",
        columns,
    )

    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"].copy()

    df = numeric_columns(
        df,
        [
            "week",
            "play_id",
            "rush_attempt",
            "pass_attempt",
            "touchdown",
            "rush_touchdown",
            "pass_touchdown",
            "return_touchdown",
            "no_play",
        ],
    )

    df = df[df["no_play"] == 0].copy()

    for column in ["posteam", "defteam"]:
        if column in df.columns:
            df[column] = df[column].map(
                lambda x: normalize_team(x)
                if pd.notna(x)
                else x
            )

    df["week"] = df["week"].astype(int)

    return df


@st.cache_data(ttl=3600, show_spinner=False)
def load_rosters(season):
    paths = [
        f"weekly_rosters/roster_weekly_{season}.parquet",
        f"rosters/roster_weekly_{season}.parquet",
    ]

    for path in paths:
        try:
            df = download_parquet(path)

            if "week" not in df.columns:
                continue

            if "gsis_id" in df.columns:
                df["player_id"] = df["gsis_id"]

            elif "player_id" not in df.columns:
                continue

            if "team" in df.columns:
                df["team"] = df["team"].map(
                    normalize_team
                )

            if "status" not in df.columns:
                df["status"] = "UNKNOWN"

            df["week"] = pd.to_numeric(
                df["week"],
                errors="coerce",
            )

            df["source_file"] = path

            return df

        except Exception:
            continue

    return pd.DataFrame(
        columns=[
            "player_id",
            "team",
            "week",
            "status",
            "source_file",
        ]
    )


@st.cache_data(ttl=3600, show_spinner=False)
def build_opportunities(season):
    pbp = load_pbp(season)

    common = [
        "game_id",
        "week",
        "posteam",
        "defteam",
        "yardline_100",
    ]

    rush = pbp[
        (pbp["rush_attempt"] == 1)
        & pbp["rusher_player_id"].notna()
    ].copy()

    rush["player_id"] = rush["rusher_player_id"]
    rush["Carry"] = 1
    rush["Target"] = 0
    rush["TD"] = rush["rush_touchdown"]
    rush["Type"] = "Carry"

    receiving = pbp[
        (pbp["pass_attempt"] == 1)
        & pbp["receiver_player_id"].notna()
    ].copy()

    receiving["player_id"] = receiving[
        "receiver_player_id"
    ]

    receiving["Carry"] = 0
    receiving["Target"] = 1
    receiving["TD"] = receiving["pass_touchdown"]
    receiving["Type"] = "Target"

    columns = common + [
        "player_id",
        "Carry",
        "Target",
        "TD",
        "Type",
    ]

    df = pd.concat(
        [
            rush[columns],
            receiving[columns],
        ],
        ignore_index=True,
    )

    df["yardline_100"] = pd.to_numeric(
        df["yardline_100"],
        errors="coerce",
    )

    df["Opportunity"] = 1

    df["Red Zone"] = df[
        "yardline_100"
    ].between(1, 20).astype(int)

    df["Goal Line"] = df[
        "yardline_100"
    ].between(1, 5).astype(int)

    df["Zone"] = np.select(
        [
            df["Goal Line"] == 1,
            df["Red Zone"] == 1,
        ],
        [
            "Goal Line",
            "Red Zone",
        ],
        default="Outside",
    )

    df["Red Zone Carry"] = (
        df["Red Zone"] * df["Carry"]
    )

    df["Red Zone Target"] = (
        df["Red Zone"] * df["Target"]
    )

    df["Goal Line Carry"] = (
        df["Goal Line"] * df["Carry"]
    )

    df["Goal Line Target"] = (
        df["Goal Line"] * df["Target"]
    )

    return df


@st.cache_data(ttl=3600, show_spinner=False)
def first_touchdowns(season):
    pbp = load_pbp(season)

    touchdowns = pbp[
        pbp["touchdown"] == 1
    ].sort_values(
        ["game_id", "play_id"]
    ).copy()

    touchdowns = touchdowns.drop_duplicates(
        "game_id",
        keep="first",
    )

    if "td_player_id" not in touchdowns.columns:
        touchdowns["td_player_id"] = None

    touchdowns["First Scorer"] = touchdowns[
        "td_player_id"
    ]

    rushing = (
        touchdowns["First Scorer"].isna()
        & (touchdowns["rush_touchdown"] == 1)
    )

    touchdowns.loc[
        rushing,
        "First Scorer",
    ] = touchdowns.loc[
        rushing,
        "rusher_player_id",
    ]

    receiving = (
        touchdowns["First Scorer"].isna()
        & (touchdowns["pass_touchdown"] == 1)
    )

    touchdowns.loc[
        receiving,
        "First Scorer",
    ] = touchdowns.loc[
        receiving,
        "receiver_player_id",
    ]

    return touchdowns[
        [
            "game_id",
            "week",
            "First Scorer",
        ]
    ].copy()


# ============================================================
# PLAYER AND TEAM SUMMARIES
# ============================================================

def summarize_players(df):
    if df.empty:
        return pd.DataFrame()

    df = df.sort_values("week")

    summary = df.groupby("player_id").agg(
        Player=("player_display_name", "last"),
        Team=("recent_team", "last"),
        Position=("position", "last"),
        Games=("week", "nunique"),
        Last_Week=("week", "max"),
        Touchdowns=("Touchdowns", "sum"),
        TD_Games=("Scored", "sum"),
        Carries=("carries", "sum"),
        Targets=("targets", "sum"),
        Opportunities=("Opportunities", "sum"),
        Rushing_Yards=("rushing_yards", "sum"),
        Receiving_Yards=("receiving_yards", "sum"),
    ).reset_index()

    summary["TD Rate %"] = (
        100
        * summary["TD_Games"]
        / summary["Games"]
    )

    summary["Carries/Game"] = (
        summary["Carries"]
        / summary["Games"]
    )

    summary["Targets/Game"] = (
        summary["Targets"]
        / summary["Games"]
    )

    summary["Opportunities/Game"] = (
        summary["Opportunities"]
        / summary["Games"]
    )

    return summary


def completed_schedule(schedule, cutoff=None):
    df = schedule[
        schedule["home_score"].notna()
        & schedule["away_score"].notna()
    ].copy()

    if cutoff is not None:
        df = df[df["week"] <= cutoff]

    return df


def team_scoring_history(schedule, cutoff):
    df = completed_schedule(
        schedule,
        cutoff,
    )

    home = pd.DataFrame({
        "Team": df["home_team"],
        "Opponent": df["away_team"],
        "Points": df["home_score"],
        "Allowed": df["away_score"],
        "Week": df["week"],
    })

    away = pd.DataFrame({
        "Team": df["away_team"],
        "Opponent": df["home_team"],
        "Points": df["away_score"],
        "Allowed": df["home_score"],
        "Week": df["week"],
    })

    return pd.concat(
        [home, away],
        ignore_index=True,
    )


def projected_team_points(
    scoring,
    team,
    opponent,
    cutoff,
    home=False,
):
    if scoring.empty:
        return 22.0

    league = float(scoring["Points"].mean())

    offense = scoring[
        scoring["Team"] == team
    ]

    defense = scoring[
        scoring["Team"] == opponent
    ]

    off = (
        offense["Points"].sum()
        + 4 * league
    ) / (len(offense) + 4)

    allowed = (
        defense["Allowed"].sum()
        + 4 * league
    ) / (len(defense) + 4)

    recent = offense[
        offense["Week"] >= cutoff - 3
    ]

    recent_off = (
        recent["Points"].sum()
        + 4 * off
    ) / (len(recent) + 4)

    estimate = (
        0.40 * off
        + 0.25 * recent_off
        + 0.35 * allowed
    )

    estimate += 0.8 if home else -0.8

    return float(np.clip(estimate, 8, 42))


def roster_snapshot(rosters, cutoff):
    if rosters.empty:
        return {}

    available = rosters[
        rosters["week"] <= cutoff
    ].copy()

    available = available.sort_values(
        "week"
    ).drop_duplicates(
        "player_id",
        keep="last",
    )

    return available.set_index(
        "player_id"
    ).to_dict("index")


def is_unavailable(status):
    status = str(status).upper()

    unavailable = {
        "RES",
        "IR",
        "PUP",
        "NFI",
        "SUS",
        "SUSP",
        "INA",
        "RET",
        "CUT",
        "UFA",
        "OUT",
        "RESERVE",
    }

    return status in unavailable


# ============================================================
# FEATURE ENGINEERING
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def build_week_features(
    season,
    week,
    window=4,
    minimum=3,
    positions=tuple(POSITIONS),
    require_recent=True,
    roster_filter=True,
):
    players = load_players(season)
    schedule = load_schedule(season)
    opportunities = build_opportunities(season)
    pbp = load_pbp(season)
    rosters = load_rosters(season)
    first = first_touchdowns(season)

    cutoff = min(
        week - 1,
        int(players["week"].max()),
        int(pbp["week"].max()),
    )

    if cutoff < 1:
        return pd.DataFrame()

    history = players[
        players["week"] <= cutoff
    ].copy()

    recent = history[
        history["week"] >= cutoff - window + 1
    ].copy()

    plays = opportunities[
        opportunities["week"] <= cutoff
    ].copy()

    recent_plays = plays[
        plays["week"] >= cutoff - window + 1
    ].copy()

    first_history = first[
        first["week"] <= cutoff
    ]

    summary = summarize_players(history)

    if summary.empty:
        return pd.DataFrame()

    metadata = summary[
        [
            "player_id",
            "Position",
        ]
    ]

    tagged = plays.merge(
        metadata,
        on="player_id",
        how="left",
    )

    position_conversion = tagged.groupby(
        ["Position", "Zone", "Type"]
    ).agg(
        TD=("TD", "sum"),
        N=("Opportunity", "sum"),
    ).to_dict("index")

    global_conversion = plays.groupby(
        ["Zone", "Type"]
    ).agg(
        TD=("TD", "sum"),
        N=("Opportunity", "sum"),
    ).to_dict("index")

    defense_games = pbp[
        pbp["week"] <= cutoff
    ].groupby(
        "defteam"
    )["game_id"].nunique().to_dict()

    defense_td = tagged.groupby(
        ["defteam", "Position"]
    )["TD"].sum().to_dict()

    league_td = tagged.groupby(
        "Position"
    )["TD"].sum().to_dict()

    total_defense_games = sum(
        defense_games.values()
    )

    recent_team_totals = recent_plays.groupby(
        "posteam"
    )[
        [
            "Opportunity",
            "Red Zone",
            "Goal Line",
        ]
    ].sum().to_dict("index")

    history_groups = {
        k: v for k, v in history.groupby("player_id")
    }

    recent_groups = {
        k: v for k, v in recent.groupby("player_id")
    }

    play_groups = {
        k: v for k, v in plays.groupby("player_id")
    }

    recent_play_groups = {
        k: v for k, v in recent_plays.groupby("player_id")
    }

    season_zone_counts = plays.groupby(
        ["player_id", "Zone", "Type"]
    )["Opportunity"].sum().to_dict()

    recent_zone_counts = recent_plays.groupby(
        ["player_id", "Zone", "Type"]
    )["Opportunity"].sum().to_dict()

    first_counts = first_history[
        "First Scorer"
    ].value_counts().to_dict()

    scoring = team_scoring_history(
        schedule,
        cutoff,
    )

    roster = roster_snapshot(
        rosters,
        cutoff,
    )

    games = schedule[
        schedule["week"] == week
    ].copy()

    team_matchups = {}

    for _, game in games.iterrows():
        home = game["home_team"]
        away = game["away_team"]

        team_matchups[home] = (
            away,
            True,
            game["game_id"],
        )

        team_matchups[away] = (
            home,
            False,
            game["game_id"],
        )

    position_rates = history.groupby(
        "position"
    )["Scored"].mean().to_dict()

    results = []

    for _, player in summary.iterrows():
        pid = player["player_id"]
        position = player["Position"]

        if position not in positions:
            continue

        games_played = int(player["Games"])

        if games_played < minimum:
            continue

        if (
            require_recent
            and player["Last_Week"] < cutoff - 1
        ):
            continue

        roster_row = roster.get(pid, {})

        status = roster_row.get(
            "status",
            "UNKNOWN",
        )

        roster_week = roster_row.get(
            "week",
            0,
        )

        team = player["Team"]

        if (
            pd.notna(roster_week)
            and roster_week >= cutoff - 1
        ):
            roster_team = roster_row.get("team")

            if pd.notna(roster_team):
                team = normalize_team(roster_team)

            if (
                roster_filter
                and is_unavailable(status)
            ):
                continue
        else:
            status = "UNKNOWN"

        if team not in team_matchups:
            continue

        opponent, home, game_id = team_matchups[team]

        h = history_groups[pid]

        r = recent_groups.get(
            pid,
            history.iloc[0:0],
        )

        p = play_groups.get(
            pid,
            plays.iloc[0:0],
        )

        rp = recent_play_groups.get(
            pid,
            recent_plays.iloc[0:0],
        )

        recent_games = int(r["week"].nunique())

        prior = float(
            position_rates.get(position, 0.15)
        )

        season_rate = (
            h["Scored"].sum()
            + 4 * prior
        ) / (games_played + 4)

        recent_rate = (
            r["Scored"].sum()
            + 4 * season_rate
        ) / (recent_games + 4)

        season_carries = (
            h["carries"].sum() / games_played
        )

        season_targets = (
            h["targets"].sum() / games_played
        )

        recent_carries = (
            r["carries"].sum()
            + 3 * season_carries
        ) / (recent_games + 3)

        recent_targets = (
            r["targets"].sum()
            + 3 * season_targets
        ) / (recent_games + 3)

        league_position_td = safe_divide(
            league_td.get(position, 0),
            total_defense_games,
        )

        opponent_games = defense_games.get(
            opponent,
            0,
        )

        opponent_td = defense_td.get(
            (opponent, position),
            0,
        )

        opponent_rate = (
            opponent_td
            + 6 * league_position_td
        ) / (opponent_games + 6)

        defense_factor = (
            opponent_rate / league_position_td
            if league_position_td > 0
            else 1.0
        )

        defense_factor = float(
            np.clip(defense_factor, 0.75, 1.25)
        )

        expected_tds = 0.0

        defaults = {
            "Outside": 0.015,
            "Red Zone": 0.08,
            "Goal Line": 0.30,
        }

        for zone in defaults:
            for kind in ["Carry", "Target"]:
                g = global_conversion.get(
                    (zone, kind),
                    {"TD": 0, "N": 0},
                )

                global_rate = (
                    g["TD"]
                    + 30 * defaults[zone]
                ) / (g["N"] + 30)

                pos = position_conversion.get(
                    (position, zone, kind),
                    {"TD": 0, "N": 0},
                )

                conversion = (
                    pos["TD"]
                    + 30 * global_rate
                ) / (pos["N"] + 30)

                season_usage = (
                    season_zone_counts.get(
                        (pid, zone, kind),
                        0,
                    )
                    / games_played
                )

                recent_usage = (
                    recent_zone_counts.get(
                        (pid, zone, kind),
                        0,
                    )
                    + 3 * season_usage
                ) / (recent_games + 3)

                forecast_usage = (
                    0.55 * season_usage
                    + 0.45 * recent_usage
                )

                expected_tds += (
                    forecast_usage * conversion
                )

        expected_tds *= defense_factor

        team_points = projected_team_points(
            scoring,
            team,
            opponent,
            cutoff,
            home,
        )

        expected_tds *= float(
            np.clip(
                team_points / 22.0,
                0.80,
                1.20,
            )
        )

        team_recent = recent_team_totals.get(
            team,
            {},
        )

        player_team_recent = rp[
            rp["posteam"] == team
        ]

        opportunity_share = safe_divide(
            player_team_recent["Opportunity"].sum(),
            team_recent.get("Opportunity", 0),
        )

        rz_share = safe_divide(
            player_team_recent["Red Zone"].sum(),
            team_recent.get("Red Zone", 0),
        )

        gl_share = safe_divide(
            player_team_recent["Goal Line"].sum(),
            team_recent.get("Goal Line", 0),
        )

        usage_probability = (
            1 - math.exp(-expected_tds)
            if len(p)
            else season_rate
        )

        legacy = (
            0.65 * season_rate
            + 0.35 * recent_rate
        )

        v7_weight = (
            0.45 * games_played
            / (games_played + 4)
        )

        v7 = (
            (1 - v7_weight) * season_rate
            + v7_weight * usage_probability
        )

        season_workload = (
            season_carries + season_targets
        )

        recent_workload = (
            recent_carries + recent_targets
        )

        workload_factor = (
            recent_workload + 2
        ) / (season_workload + 2)

        workload_factor = float(
            np.clip(workload_factor, 0.70, 1.35)
        )

        workload_lambda = (
            -math.log(
                1 - float(clip_probability(v7))
            )
            * workload_factor
        )

        workload = (
            1 - math.exp(-workload_lambda)
        )

        weighted = (
            0.15 * season_rate
            + 0.10 * legacy
            + 0.35 * usage_probability
            + 0.15 * v7
            + 0.25 * workload
        )

        first_count = int(
            first_counts.get(pid, 0)
        )

        row = {
            "Season": season,
            "Week": week,
            "Data Cutoff": cutoff,
            "game_id": game_id,
            "player_id": pid,
            "Player": player["Player"],
            "Team": team,
            "Opponent": opponent,
            "Position": position,
            "Roster Status": status,
            "Games": games_played,
            "Recent Games": recent_games,
            "Touchdowns": h["Touchdowns"].sum(),
            "Season TD Rate": season_rate,
            "Recent TD Rate": recent_rate,
            "Carries Per Game": season_carries,
            "Targets Per Game": season_targets,
            "Recent Carries Per Game": recent_carries,
            "Recent Targets Per Game": recent_targets,
            "Projected Carries": (
                0.45 * season_carries
                + 0.55 * recent_carries
            ),
            "Projected Targets": (
                0.45 * season_targets
                + 0.55 * recent_targets
            ),
            "Red Zone Per Game": (
                p["Red Zone"].sum()
                / games_played
            ),
            "Goal Line Per Game": (
                p["Goal Line"].sum()
                / games_played
            ),
            "Recent Red Zone Per Game": safe_divide(
                rp["Red Zone"].sum(),
                recent_games,
            ),
            "Recent Goal Line Per Game": safe_divide(
                rp["Goal Line"].sum(),
                recent_games,
            ),
            "Red Zone Opportunities": (
                rp["Red Zone"].sum()
            ),
            "Goal Line Opportunities": (
                rp["Goal Line"].sum()
            ),
            "Opportunity Share": opportunity_share,
            "Red Zone Share": rz_share,
            "Goal Line Share": gl_share,
            "Defense Factor": defense_factor,
            "Opponent Position TDs/Game": opponent_rate,
            "Expected TDs": expected_tds,
            "Projected Team Points": team_points,
            "Historical 2TD Rate": (
                (h["Touchdowns"] >= 2).sum()
                / games_played
            ),
            "Historical 3TD Rate": (
                (h["Touchdowns"] >= 3).sum()
                / games_played
            ),
            "Historical First TD Rate": (
                first_count / games_played
            ),
            "First TD Count": first_count,
            "Workload Change %": (
                (workload_factor - 1) * 100
            ),
            "Season Probability": season_rate,
            "Recent Probability": legacy,
            "Usage Probability": usage_probability,
            "V7 Probability": v7,
            "Workload Model": workload,
            "Weighted Consensus": weighted,
        }

        for pos in POSITIONS:
            row[pos] = int(position == pos)

        results.append(row)

    df = pd.DataFrame(results)

    if df.empty:
        return df

    for model in CORE_MODELS:
        df[model] = clip_probability(
            df[model].astype(float)
        )

    return df


# ============================================================
# MARKET PROBABILITIES
# ============================================================

def normalize_first_td(df, values, coverage=0.85):
    values = np.maximum(
        np.asarray(values, dtype=float),
        0,
    )

    series = pd.Series(
        values,
        index=df.index,
    )

    total = series.groupby(
        df["game_id"]
    ).transform("sum")

    result = np.where(
        total > 0,
        series / total * coverage,
        0,
    )

    return np.asarray(result)


def create_market_probabilities(df, models):
    df = df.copy()

    if df.empty:
        return df

    for model in models:
        if model not in df.columns:
            continue

        p = clip_probability(
            df[model].to_numpy(dtype=float)
        )

        df[
            probability_column(
                "Anytime TD",
                model,
            )
        ] = p

        first_weight = (
            -np.log1p(-p)
            * (
                1
                + 0.20
                * df[
                    "Historical First TD Rate"
                ].to_numpy()
            )
        )

        df[
            probability_column(
                "First TD",
                model,
            )
        ] = normalize_first_td(
            df,
            first_weight,
        )

        for market, count, historical in [
            (
                "2+ TD",
                2,
                "Historical 2TD Rate",
            ),
            (
                "3+ TD",
                3,
                "Historical 3TD Rate",
            ),
        ]:
            poisson = poisson_tail(
                p,
                count,
            )

            games = df["Games"].to_numpy()

            historical_rate = df[
                historical
            ].to_numpy()

            empirical_weight = (
                0.30 * games
                / (games + 8)
            )

            hybrid = (
                (1 - empirical_weight) * poisson
                + empirical_weight * historical_rate
            )

            df[
                probability_column(
                    market,
                    model,
                )
            ] = np.minimum(
                hybrid,
                p,
            )

            df[
                probability_column(
                    market,
                    model + " Poisson",
                )
            ] = np.minimum(
                poisson,
                p,
            )

        p2 = probability_column(
            "2+ TD",
            model,
        )

        p3 = probability_column(
            "3+ TD",
            model,
        )

        df[p3] = np.minimum(
            df[p3],
            df[p2],
        )

    return df


def attach_actual_outcomes(df, season, week):
    if df.empty:
        return df

    players = load_players(season)

    actual = players[
        players["week"] == week
    ].groupby(
        "player_id"
    )["Touchdowns"].sum()

    first = first_touchdowns(season)

    first = first[
        first["week"] == week
    ].set_index("game_id")["First Scorer"]

    df = df.copy()

    df["Actual Touchdowns"] = (
        df["player_id"]
        .map(actual)
        .fillna(0)
    )

    df["Actual Participation"] = (
        df["player_id"].isin(actual.index)
    )

    df[actual_column("Anytime TD")] = (
        df["Actual Touchdowns"] >= 1
    ).astype(int)

    df[actual_column("2+ TD")] = (
        df["Actual Touchdowns"] >= 2
    ).astype(int)

    df[actual_column("3+ TD")] = (
        df["Actual Touchdowns"] >= 3
    ).astype(int)

    df[actual_column("First TD")] = (
        df["player_id"]
        == df["game_id"].map(first)
    ).astype(int)

    return df


# ============================================================
# HISTORICAL DATASET
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def build_historical_dataset(
    seasons,
    window=4,
    minimum=3,
    positions=tuple(POSITIONS),
    require_recent=True,
    roster_filter=True,
    participants_only=False,
):
    frames = []

    for season in sorted(seasons):
        players = load_players(season)
        schedule = load_schedule(season)
        pbp = load_pbp(season)

        latest = min(
            int(players["week"].max()),
            int(pbp["week"].max()),
        )

        complete = completed_schedule(
            schedule
        )

        for week in range(
            minimum + 1,
            latest + 1,
        ):
            scheduled_games = schedule[
                schedule["week"] == week
            ]

            completed_games = complete[
                complete["week"] == week
            ]

            if (
                scheduled_games.empty
                or len(scheduled_games)
                != len(completed_games)
            ):
                continue

            df = build_week_features(
                season,
                week,
                window,
                minimum,
                positions,
                require_recent,
                roster_filter,
            )

            if df.empty:
                continue

            df = create_market_probabilities(
                df,
                CORE_MODELS,
            )

            df = attach_actual_outcomes(
                df,
                season,
                week,
            )

            if participants_only:
                df = df[
                    df["Actual Participation"]
                ].copy()

            if not df.empty:
                frames.append(df)

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True,
    ).sort_values(
        ["Season", "Week", "game_id", "player_id"]
    ).reset_index(drop=True)


# ============================================================
# MACHINE LEARNING
# ============================================================

def feature_matrix(df):
    return (
        df.reindex(
            columns=FEATURES,
            fill_value=0,
        )
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .fillna(0)
        .astype(float)
    )


def fit_ml_models(train, market):
    if not ML_AVAILABLE:
        return {}

    target = actual_column(market)

    if (
        len(train) < 500
        or target not in train.columns
    ):
        return {}

    y = train[target].astype(int)

    if y.nunique() < 2 or y.sum() < 20:
        return {}

    X = feature_matrix(train)

    fitted = {}

    try:
        logistic = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=0.35,
                max_iter=1000,
                random_state=42,
            ),
        )

        logistic.fit(X, y)

        fitted["Logistic Regression"] = logistic

    except Exception:
        pass

    try:
        gradient = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=40,
            l2_regularization=3.0,
            random_state=42,
            early_stopping=False,
        )

        gradient.fit(X, y)

        fitted["Gradient Boosting"] = gradient

    except Exception:
        pass

    return fitted


def apply_ml_models(df, fitted, market):
    df = df.copy()

    predictions = []

    for name, model in fitted.items():
        try:
            p = model.predict_proba(
                feature_matrix(df)
            )[:, 1]

            p = clip_probability(p)

            if market == "First TD":
                total = pd.Series(
                    p,
                    index=df.index,
                ).groupby(
                    df["game_id"]
                ).transform("sum")

                p = p / np.maximum(
                    1.0,
                    total,
                )

            df[
                probability_column(
                    market,
                    name,
                )
            ] = p

            predictions.append(p)

        except Exception:
            continue

    if predictions:
        consensus = df[
            probability_column(
                market,
                "Weighted Consensus",
            )
        ].to_numpy()

        ml_mean = np.mean(
            predictions,
            axis=0,
        )

        df[
            probability_column(
                market,
                "Machine Learning Ensemble",
            )
        ] = (
            0.65 * ml_mean
            + 0.35 * consensus
        )

    return df


# ============================================================
# ADAPTIVE WEIGHTING
# ============================================================

def available_models(df, market):
    prefix = market + " | "

    return [
        c[len(prefix):]
        for c in df.columns
        if c.startswith(prefix)
        and df[c].notna().any()
    ]


def model_leaderboard(df, market, models=None):
    target = actual_column(market)

    if df.empty or target not in df.columns:
        return pd.DataFrame()

    if models is None:
        models = available_models(
            df,
            market,
        )

    columns = [
        probability_column(market, model)
        for model in models
        if probability_column(
            market,
            model,
        ) in df.columns
    ]

    if not columns:
        return pd.DataFrame()

    comparable = df.dropna(
        subset=[target] + columns
    )

    if comparable.empty:
        return pd.DataFrame()

    rows = []

    for model in models:
        column = probability_column(
            market,
            model,
        )

        if column not in comparable.columns:
            continue

        metrics = model_metrics(
            comparable[target],
            comparable[column],
        )

        rows.append({
            "Model": model,
            **metrics,
        })

    return pd.DataFrame(rows).sort_values(
        "Brier Score"
    ).reset_index(drop=True)


def adaptive_weights(train, market):
    models = [
        m for m in CORE_MODELS
        if probability_column(
            market,
            m,
        ) in train.columns
    ]

    if not models:
        return {}

    if len(train) < 200:
        return {
            model: 1 / len(models)
            for model in models
        }

    target = actual_column(market)

    losses = []

    for model in models:
        p = train[
            probability_column(
                market,
                model,
            )
        ]

        loss = np.mean(
            (p - train[target]) ** 2
        )

        losses.append(loss)

    losses = np.asarray(losses)

    weights = np.exp(
        -35 * (losses - losses.min())
    )

    weights /= weights.sum()

    return dict(zip(models, weights))


def apply_adaptive_model(df, train, market):
    df = df.copy()

    weights = adaptive_weights(
        train,
        market,
    )

    if not weights:
        return df

    result = np.zeros(
        len(df),
        dtype=float,
    )

    for model, weight in weights.items():
        result += (
            weight
            * df[
                probability_column(
                    market,
                    model,
                )
            ].to_numpy()
        )

    df[
        probability_column(
            market,
            "Adaptive Consensus",
        )
    ] = clip_probability(result)

    return df


# ============================================================
# PROBABILITY CALIBRATION
# ============================================================

def calibrate_probabilities(
    train,
    test,
    market,
    model,
    bins=10,
    position_specific=True,
):
    column = probability_column(
        market,
        model,
    )

    target = actual_column(market)

    raw = test[column].to_numpy(
        dtype=float
    )

    if (
        len(train) < 200
        or column not in train.columns
        or target not in train.columns
    ):
        return raw

    train = train.dropna(
        subset=[column, target]
    ).copy()

    if len(train) < 200:
        return raw

    edges = np.linspace(
        0,
        1,
        bins + 1,
    )

    train["_bin"] = np.clip(
        np.digitize(
            train[column],
            edges,
        ) - 1,
        0,
        bins - 1,
    )

    test_bins = np.clip(
        np.digitize(
            raw,
            edges,
        ) - 1,
        0,
        bins - 1,
    )

    global_groups = {
        k: v
        for k, v in train.groupby("_bin")
    }

    position_groups = {
        k: v
        for k, v in train.groupby(
            ["Position", "_bin"]
        )
    }

    result = []

    for i, p in enumerate(raw):
        b = test_bins[i]

        global_group = global_groups.get(b)

        calibrated = p

        if global_group is not None:
            n = len(global_group)

            calibrated = (
                global_group[target].sum()
                + 100 * p
            ) / (n + 100)

        if position_specific:
            position = test.iloc[i]["Position"]

            group = position_groups.get(
                (position, b)
            )

            if group is not None:
                calibrated = (
                    group[target].sum()
                    + 100 * calibrated
                ) / (len(group) + 100)

        result.append(calibrated)

    result = clip_probability(
        np.asarray(result)
    )

    if market == "First TD":
        total = pd.Series(
            result,
            index=test.index,
        ).groupby(
            test["game_id"]
        ).transform("sum")

        result = result / np.maximum(
            1,
            total,
        )

    return result


def reliability_table(df, probability, actual, bins=10):
    data = df[
        [probability, actual]
    ].dropna().copy()

    data["Probability Band"] = pd.cut(
        data[probability],
        bins=np.linspace(
            0,
            1,
            bins + 1,
        ),
        include_lowest=True,
    )

    rows = []

    for band, group in data.groupby(
        "Probability Band",
        observed=True,
    ):
        n = len(group)

        predicted = group[
            probability
        ].mean()

        observed = group[
            actual
        ].mean()

        lower, upper = wilson_interval(
            group[actual].sum(),
            n,
        )

        rows.append({
            "Probability Band": str(band),
            "Observations": n,
            "Predicted %": predicted * 100,
            "Actual %": observed * 100,
            "Actual Lower 95%": lower * 100,
            "Actual Upper 95%": upper * 100,
            "Calibration Error (pp)": (
                predicted - observed
            ) * 100,
        })

    return pd.DataFrame(rows)


# ============================================================
# WALK-FORWARD VALIDATION
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def walk_forward_evaluation(
    seasons,
    window,
    minimum,
    positions,
    require_recent,
    roster_filter,
    participants_only,
    use_ml,
):
    raw = build_historical_dataset(
        seasons,
        window,
        minimum,
        positions,
        require_recent,
        roster_filter,
        participants_only,
    )

    if raw.empty:
        return raw

    evaluated = []
    training_frames = []

    for (_, _), block in raw.groupby(
        ["Season", "Week"],
        sort=True,
    ):
        block = block.copy()

        train = (
            pd.concat(
                training_frames,
                ignore_index=True,
            )
            if training_frames
            else raw.iloc[0:0].copy()
        )

        block["Training Observations"] = len(train)

        for market in MARKETS:
            block = apply_adaptive_model(
                block,
                train,
                market,
            )

            if use_ml:
                fitted = fit_ml_models(
                    train,
                    market,
                )

                block = apply_ml_models(
                    block,
                    fitted,
                    market,
                )

            calibrated = calibrate_probabilities(
                train,
                block,
                market,
                "Weighted Consensus",
                bins=10,
                position_specific=True,
            )

            block[
                probability_column(
                    market,
                    "Calibrated Consensus",
                )
            ] = calibrated

            baseline = []

            target = actual_column(market)

            if len(train):
                global_rate = train[target].mean()
            else:
                global_rate = {
                    "Anytime TD": 0.17,
                    "First TD": 0.04,
                    "2+ TD": 0.03,
                    "3+ TD": 0.004,
                }[market]

            for position in block["Position"]:
                subset = train[
                    train["Position"] == position
                ]

                rate = (
                    subset[target].sum()
                    + 100 * global_rate
                ) / (len(subset) + 100)

                baseline.append(rate)

            block[
                probability_column(
                    market,
                    "Historical Position Baseline",
                )
            ] = baseline

        evaluated.append(block)

        training_frames.append(block)

    return pd.concat(
        evaluated,
        ignore_index=True,
    )


# ============================================================
# LIVE PREDICTION PIPELINE
# ============================================================

def earlier_training_data(season, week):
    historical = st.session_state.get(
        "backtest",
        pd.DataFrame(),
    )

    if historical.empty:
        return historical

    return historical[
        (historical["Season"] < season)
        | (
            (historical["Season"] == season)
            & (historical["Week"] < week)
        )
    ].copy()


def choose_model(train, market):
    if train.empty:
        return DEFAULT_MODELS[market]

    eligible = [
        model
        for model in available_models(
            train,
            market,
        )
        if model != "Historical Position Baseline"
        and train[
            probability_column(
                market,
                model,
            )
        ].notna().sum() >= 500
    ]

    leaderboard = model_leaderboard(
        train,
        market,
        eligible,
    )

    if leaderboard.empty:
        return DEFAULT_MODELS[market]

    return leaderboard.iloc[0]["Model"]


def live_predictions(
    season,
    week,
    window,
    minimum,
    positions,
    require_recent,
    roster_filter,
    use_ml=False,
):
    df = build_week_features(
        season,
        week,
        window,
        minimum,
        tuple(positions),
        require_recent,
        roster_filter,
    )

    if df.empty:
        return df

    df = create_market_probabilities(
        df,
        CORE_MODELS,
    )

    train = earlier_training_data(
        season,
        week,
    )

    for market in MARKETS:
        df = apply_adaptive_model(
            df,
            train,
            market,
        )

        if use_ml and not train.empty:
            fitted = fit_ml_models(
                train,
                market,
            )

            df = apply_ml_models(
                df,
                fitted,
                market,
            )

        df[
            probability_column(
                market,
                "Calibrated Consensus",
            )
        ] = calibrate_probabilities(
            train,
            df,
            market,
            "Weighted Consensus",
        )

    return df


# ============================================================
# CONFIDENCE AND MODEL AGREEMENT
# ============================================================

def add_confidence(df, market, model):
    df = df.copy()

    columns = [
        probability_column(market, m)
        for m in CORE_MODELS
        if probability_column(
            market,
            m,
        ) in df.columns
    ]

    df["Model Mean"] = df[
        columns
    ].mean(axis=1)

    df["Model Spread (pp)"] = (
        df[columns].max(axis=1)
        - df[columns].min(axis=1)
    ) * 100

    df["Model Standard Deviation"] = (
        df[columns].std(axis=1)
    )

    sample_score = np.minimum(
        df["Games"] / 12,
        1,
    )

    recent_score = np.minimum(
        df["Recent Games"] / 4,
        1,
    )

    agreement_score = np.clip(
        1 - df["Model Spread (pp)"] / 30,
        0,
        1,
    )

    roster_score = np.where(
        df["Roster Status"].isin(
            ["ACT", "ACTIVE"]
        ),
        1,
        0.65,
    )

    score = (
        0.35 * sample_score
        + 0.20 * recent_score
        + 0.35 * agreement_score
        + 0.10 * roster_score
    )

    df["Research Confidence"] = score * 100

    df["Confidence Grade"] = np.select(
        [
            score >= 0.85,
            score >= 0.70,
            score >= 0.55,
        ],
        [
            "A",
            "B",
            "C",
        ],
        default="D",
    )

    df["Probability"] = df[
        probability_column(
            market,
            model,
        )
    ]

    df["Probability %"] = (
        df["Probability"] * 100
    )

    df["Fair Odds"] = df[
        "Probability"
    ].map(fair_odds)

    return df


# ============================================================
# SIMULATION ENGINE
# ============================================================

def simulate_game(
    df,
    model,
    simulations=10000,
    volatility=0.20,
    seed=42,
):
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    rng = np.random.default_rng(seed)

    df = df.reset_index(drop=True).copy()

    p = clip_probability(
        df[
            probability_column(
                "Anytime TD",
                model,
            )
        ].to_numpy()
    )

    lambdas = -np.log1p(-p)

    n = len(df)

    game_factor = rng.lognormal(
        mean=-(volatility ** 2) / 2,
        sigma=volatility,
        size=simulations,
    )

    team_factors = {}

    for team in df["Team"].unique():
        team_factors[team] = rng.lognormal(
            mean=-0.02,
            sigma=0.20,
            size=simulations,
        )

    counts = np.zeros(
        (simulations, n),
        dtype=np.int16,
    )

    rates = np.zeros(
        (simulations, n),
        dtype=float,
    )

    for i, row in df.iterrows():
        rates[:, i] = (
            lambdas[i]
            * game_factor
            * team_factors[row["Team"]]
        )

        counts[:, i] = rng.poisson(
            rates[:, i]
        )

    total = counts.sum(axis=1)

    first_index = np.full(
        simulations,
        -1,
        dtype=int,
    )

    for s in range(simulations):
        if total[s] > 0:
            probabilities = (
                counts[s] / total[s]
            )

            first_index[s] = rng.choice(
                n,
                p=probabilities,
            )

    rows = []

    for i, row in df.iterrows():
        atd = np.mean(
            counts[:, i] >= 1
        )

        first = np.mean(
            first_index == i
        )

        two = np.mean(
            counts[:, i] >= 2
        )

        three = np.mean(
            counts[:, i] >= 3
        )

        rows.append({
            "Player": row["Player"],
            "Team": row["Team"],
            "Position": row["Position"],
            "Simulated ATD %": atd * 100,
            "Simulated First TD %": first * 100,
            "Simulated 2+ TD %": two * 100,
            "Simulated 3+ TD %": three * 100,
            "Expected TDs": counts[:, i].mean(),
            "ATD Fair Odds": fair_odds(atd),
        })

    results = pd.DataFrame(rows)

    pair_rows = []

    top = np.argsort(-p)[:10]

    for a in range(len(top)):
        for b in range(a + 1, len(top)):
            i = top[a]
            j = top[b]

            both = np.mean(
                (counts[:, i] >= 1)
                & (counts[:, j] >= 1)
            )

            independent = (
                np.mean(counts[:, i] >= 1)
                * np.mean(counts[:, j] >= 1)
            )

            pair_rows.append({
                "Player 1": df.iloc[i]["Player"],
                "Player 2": df.iloc[j]["Player"],
                "Joint TD Probability %": both * 100,
                "Independent Estimate %": (
                    independent * 100
                ),
                "Difference (pp)": (
                    both - independent
                ) * 100,
            })

    pairs = pd.DataFrame(pair_rows)

    return results, pairs


# ============================================================
# INJURY REDISTRIBUTION
# ============================================================

def redistribute_injury(
    df,
    unavailable_ids,
    redistribution=0.75,
):
    df = df.copy()

    df["Adjusted Expected TDs"] = df[
        "Expected TDs"
    ].astype(float)

    for team in df["Team"].unique():
        team_mask = df["Team"] == team

        injured = (
            team_mask
            & df["player_id"].isin(
                unavailable_ids
            )
        )

        remaining = (
            team_mask
            & ~df["player_id"].isin(
                unavailable_ids
            )
        )

        lost = df.loc[
            injured,
            "Expected TDs",
        ].sum()

        df.loc[
            injured,
            "Adjusted Expected TDs",
        ] = 0

        weights = (
            df.loc[
                remaining,
                "Projected Carries",
            ]
            + df.loc[
                remaining,
                "Projected Targets",
            ]
            + 0.1
        )

        if weights.sum() > 0:
            weights /= weights.sum()

            df.loc[
                remaining,
                "Adjusted Expected TDs",
            ] += (
                lost
                * redistribution
                * weights
            )

    df["Original ATD %"] = (
        1 - np.exp(
            -df["Expected TDs"]
        )
    ) * 100

    df["Adjusted ATD %"] = (
        1 - np.exp(
            -df["Adjusted Expected TDs"]
        )
    ) * 100

    df["Change (pp)"] = (
        df["Adjusted ATD %"]
        - df["Original ATD %"]
    )

    return df


# ============================================================
# SESSION STATE
# ============================================================

if "predictions" not in st.session_state:
    st.session_state.predictions = []

if "backtest" not in st.session_state:
    st.session_state.backtest = pd.DataFrame()

if "backtest_settings" not in st.session_state:
    st.session_state.backtest_settings = {}

if "historical_odds" not in st.session_state:
    st.session_state.historical_odds = pd.DataFrame()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🏈 TD Edge Analytics")

st.sidebar.caption(
    f"Version {VERSION}"
)

current_year = datetime.now(
    timezone.utc
).year

seasons = list(
    range(current_year, 2015, -1)
)

season = st.sidebar.selectbox(
    "NFL Season",
    seasons,
)

page = st.sidebar.radio(
    "Navigation",
    PAGES,
)

st.sidebar.divider()

st.sidebar.caption(
    "Free NFL data: nflverse"
)

st.sidebar.caption(
    "Experimental statistical research. "
    "Probabilities are not guaranteed outcomes."
)

if not ML_AVAILABLE:
    st.sidebar.warning(
        "Machine learning unavailable. "
        "Add scikit-learn to requirements.txt."
    )

if st.sidebar.button("Refresh NFL Data"):
    st.cache_data.clear()

    st.session_state.backtest = pd.DataFrame()

    st.rerun()


# ============================================================
# INITIAL DATA
# ============================================================

try:
    with st.spinner("Loading NFL data..."):
        players = load_players(season)
        schedule = load_schedule(season)

except Exception as exc:
    st.error(
        f"Unable to load NFL data: {exc}"
    )

    st.stop()

if players.empty or schedule.empty:
    st.warning(
        "No data available for this season."
    )

    st.stop()

latest_week = int(
    players["week"].max()
)

summary = summarize_players(players)

upcoming = schedule[
    schedule["home_score"].isna()
    | schedule["away_score"].isna()
]

default_week = (
    int(upcoming["week"].min())
    if not upcoming.empty
    else int(schedule["week"].max())
)


# ============================================================
# SHARED PREDICTION CONTROLS
# ============================================================

def prediction_controls(
    default_market="Anytime TD",
    show_market=True,
    key="prediction",
):
    a, b, c = st.columns(3)

    weeks = sorted(
        schedule["week"].unique()
    )

    week = a.selectbox(
        "NFL Week",
        weeks,
        index=weeks.index(default_week),
        key=key + "_week",
    )

    window = b.slider(
        "Recent Weeks",
        2,
        8,
        4,
        key=key + "_window",
    )

    minimum = c.slider(
        "Minimum Prior Games",
        1,
        10,
        3,
        key=key + "_minimum",
    )

    positions = st.multiselect(
        "Eligible Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"],
        key=key + "_positions",
    )

    if not positions:
        st.warning(
            "Select at least one position."
        )

        st.stop()

    recent = st.checkbox(
        "Require recent participation",
        value=True,
        key=key + "_recent",
    )

    roster = st.checkbox(
        "Exclude known unavailable roster statuses",
        value=True,
        key=key + "_roster",
    )

    use_ml = st.checkbox(
        "Enable machine learning",
        value=False,
        disabled=not ML_AVAILABLE,
        key=key + "_ml",
    )

    market = default_market

    if show_market:
        market = st.selectbox(
            "Touchdown Market",
            MARKETS,
            index=MARKETS.index(
                default_market
            ),
            key=key + "_market",
        )

    try:
        with st.spinner(
            "Generating player projections..."
        ):
            df = live_predictions(
                season,
                week,
                window,
                minimum,
                positions,
                recent,
                roster,
                use_ml,
            )

    except Exception as exc:
        st.error(
            f"Prediction data unavailable: {exc}"
        )

        st.stop()

    if df.empty:
        st.info(
            "No eligible player projections."
        )

        st.stop()

    options = available_models(
        df,
        market,
    )

    selected = st.selectbox(
        "Prediction Model",
        ["Automatic Market Selection"] + options,
        key=key + "_model",
    )

    train = earlier_training_data(
        season,
        week,
    )

    if selected == "Automatic Market Selection":
        model = choose_model(
            train,
            market,
        )

        if model not in options:
            model = DEFAULT_MODELS[market]

        if model not in options:
            model = options[0]

        st.caption(
            f"Selected model: {model}"
        )

    else:
        model = selected

    if train.empty:
        st.caption(
            "Run Historical Backtesting to enable "
            "historically trained model selection, "
            "adaptive weights and calibration."
        )

    st.caption(
        "Roster information may be delayed. "
        "Unknown statuses remain eligible. "
        "Confirm official game-day availability."
    )

    df = add_confidence(
        df,
        market,
        model,
    )

    return (
        df,
        week,
        market,
        model,
    )


def game_filter(df, key):
    labels = (
        df["Team"]
        + " vs "
        + df["Opponent"]
    )

    games = sorted(
        df["game_id"].unique()
    )

    label_map = {}

    for game_id in games:
        group = df[
            df["game_id"] == game_id
        ]

        first = group.iloc[0]

        label_map[game_id] = (
            f"{first['Team']} vs "
            f"{first['Opponent']}"
        )

    selected = st.selectbox(
        "Filter Game",
        ["All Games"] + games,
        format_func=lambda x: (
            label_map.get(x, x)
        ),
        key=key,
    )

    if selected != "All Games":
        return df[
            df["game_id"] == selected
        ].copy()

    return df.copy()


def standard_prediction_table(df):
    columns = [
        "Player",
        "Team",
        "Opponent",
        "Position",
        "Probability %",
        "Fair Odds",
        "Confidence Grade",
        "Research Confidence",
        "Projected Carries",
        "Projected Targets",
        "Goal Line Opportunities",
        "Red Zone Opportunities",
        "Roster Status",
    ]

    result = df.sort_values(
        "Probability",
        ascending=False,
    )[columns].copy()

    return result.round(2)


# ============================================================
# PREDICTION TRACKING UTILITIES
# ============================================================

def prediction_record(
    row,
    week,
    market,
    model,
    odds=np.nan,
):
    game = schedule[
        schedule["game_id"] == row["game_id"]
    ]

    kickoff = (
        game.iloc[0]["Kickoff UTC"]
        if not game.empty
        else pd.NaT
    )

    now = pd.Timestamp.now(
        tz="UTC"
    )

    pregame = bool(
        pd.notna(kickoff)
        and now < kickoff
    )

    identity = (
        f"{season}|{week}|"
        f"{row['player_id']}|"
        f"{market}|{model}"
    )

    prediction_id = hashlib.sha256(
        identity.encode()
    ).hexdigest()[:20]

    return {
        "Prediction ID": prediction_id,
        "Season": season,
        "Week": int(week),
        "game_id": row["game_id"],
        "player_id": row["player_id"],
        "Player": row["Player"],
        "Team": row["Team"],
        "Model": model,
        "Market": market,
        "Probability": float(
            row["Probability"]
        ),
        "Sportsbook Odds": odds,
        "Closing Odds": np.nan,
        "Outcome": "Pending",
        "Recorded At": now.isoformat(),
        "Kickoff UTC": (
            kickoff.isoformat()
            if pd.notna(kickoff)
            else ""
        ),
        "Pregame Verified": pregame,
        "Version": VERSION,
    }


def save_predictions(records):
    existing = {
        record.get("Prediction ID")
        for record in st.session_state.predictions
    }

    added = 0

    for record in records:
        if record["Prediction ID"] not in existing:
            st.session_state.predictions.append(
                record
            )

            existing.add(
                record["Prediction ID"]
            )

            added += 1

    return added


def grade_predictions(records):
    graded = 0

    for record in records:
        if record.get("Outcome") != "Pending":
            continue

        try:
            yr = int(record["Season"])
            wk = int(record["Week"])

            games = load_schedule(yr)

            game = games[
                games["game_id"]
                == record["game_id"]
            ]

            if game.empty:
                continue

            game = game.iloc[0]

            if (
                pd.isna(game["home_score"])
                or pd.isna(game["away_score"])
            ):
                continue

            stats = load_players(yr)

            if stats["week"].max() < wk:
                continue

            actual = stats[
                (stats["week"] == wk)
                & (
                    stats["player_id"]
                    == record["player_id"]
                )
            ]

            if actual.empty:
                record["Outcome"] = (
                    "Review Participation"
                )

                continue

            market = record["Market"]

            if market == "First TD":
                first = first_touchdowns(yr)

                first = first[
                    first["game_id"]
                    == record["game_id"]
                ]

                if first.empty:
                    game_pbp = load_pbp(yr)

                    game_pbp = game_pbp[
                        game_pbp["game_id"]
                        == record["game_id"]
                    ]

                    if game_pbp.empty:
                        continue

                    scored = False

                else:
                    scorer = first.iloc[0][
                        "First Scorer"
                    ]

                    if pd.isna(scorer):
                        record["Outcome"] = (
                            "Review Scorer"
                        )

                        continue

                    scored = (
                        scorer
                        == record["player_id"]
                    )

            else:
                scored = (
                    actual["Touchdowns"].sum()
                    >= market_count(market)
                )

            record["Outcome"] = (
                "Scored"
                if scored
                else "Did Not Score"
            )

            graded += 1

        except Exception:
            continue

    return graded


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
            machine learning, simulation,
            market modeling and prediction validation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "NFL Season",
        season,
    )

    b.metric(
        "Latest Data Week",
        latest_week,
    )

    c.metric(
        "Players Tracked",
        len(summary),
    )

    d.metric(
        "Total Touchdowns",
        int(players["Touchdowns"].sum()),
    )

    st.subheader(
        "Version 20.0 Research Platform"
    )

    st.markdown(
        """
        - Statistical touchdown probability models
        - Logistic regression and gradient boosting
        - Machine learning ensemble
        - Chronological walk-forward validation
        - Market-specific automatic model selection
        - Adaptive model weighting
        - Position-specific probability calibration
        - Anytime, first, 2+ and 3+ touchdown research
        - Monte Carlo game simulations
        - Joint touchdown probability research
        - Workload and opportunity forecasting
        - Defensive matchup intelligence
        - Injury redistribution scenarios
        - Roster eligibility filtering
        - Research confidence grades
        - Historical odds imports
        - Closing line analysis
        - Pregame prediction timestamp verification
        - Bulk prediction recording
        - Automatic completed-game grading
        - CSV prediction backups
        - Data quality monitoring
        """
    )

    st.subheader(
        "Season Touchdown Leaders"
    )

    leaders = summary.sort_values(
        "Touchdowns",
        ascending=False,
    ).head(20)

    st.bar_chart(
        leaders.set_index(
            "Player"
        )["Touchdowns"]
    )

    display_table(
        leaders[
            [
                "Player",
                "Team",
                "Position",
                "Games",
                "Touchdowns",
                "TD Rate %",
                "Opportunities/Game",
            ]
        ].round(2)
    )

    st.subheader(
        "Historical Model Status"
    )

    if st.session_state.backtest.empty:
        st.info(
            "Run Historical Backtesting to train "
            "and evaluate the advanced models."
        )

    else:
        rows = []

        for market in MARKETS:
            leaderboard = model_leaderboard(
                st.session_state.backtest,
                market,
            )

            if not leaderboard.empty:
                best = leaderboard.iloc[0]

                rows.append({
                    "Market": market,
                    "Best Historical Model": best["Model"],
                    "Brier Score": best["Brier Score"],
                    "Observations": best["Observations"],
                })

        display_table(
            pd.DataFrame(rows)
        )


# ============================================================
# NFL SCHEDULE
# ============================================================

elif page == "NFL Schedule":
    st.title("NFL Schedule")

    week = st.selectbox(
        "Week",
        sorted(schedule["week"].unique()),
        index=list(
            sorted(schedule["week"].unique())
        ).index(default_week),
    )

    games = schedule[
        schedule["week"] == week
    ].copy()

    columns = [
        "gameday",
        "gametime",
        "away_team",
        "home_team",
        "away_score",
        "home_score",
        "stadium",
    ]

    display_table(
        games[
            [
                c for c in columns
                if c in games.columns
            ]
        ]
    )


# ============================================================
# TOUCHDOWN ENGINE AND WEEKLY LEADERBOARD
# ============================================================

elif page in [
    "Touchdown Probability Engine",
    "Game Matchup Research",
    "Weekly Leaderboard",
    "Confidence Grades",
    "Model Agreement",
    "Weekly Research Report",
]:
    st.title(page)

    df, week, market, model = (
        prediction_controls(
            key="main_engine"
        )
    )

    df = game_filter(
        df,
        "main_game_filter",
    )

    df = df.sort_values(
        "Probability",
        ascending=False,
    )

    if df.empty:
        st.stop()

    a, b, c = st.columns(3)

    a.metric(
        "Eligible Players",
        len(df),
    )

    b.metric(
        "Top Ranked Player",
        df.iloc[0]["Player"],
    )

    c.metric(
        "Highest Probability",
        f"{df.iloc[0]['Probability %']:.2f}%",
    )

    if page == "Model Agreement":
        columns = [
            "Player",
            "Team",
            "Position",
            "Model Spread (pp)",
            "Confidence Grade",
        ]

        result = df[columns].copy()

        for name in CORE_MODELS:
            column = probability_column(
                market,
                name,
            )

            result[name] = (
                df[column] * 100
            )

        display_table(
            result.round(2)
        )

    elif page == "Confidence Grades":
        st.caption(
            "Confidence grades measure data coverage, "
            "recent participation and model agreement. "
            "They are not calibrated probabilities "
            "of prediction correctness."
        )

        grade = st.multiselect(
            "Confidence Grade",
            ["A", "B", "C", "D"],
            default=["A", "B", "C", "D"],
        )

        result = df[
            df["Confidence Grade"].isin(grade)
        ]

        display_table(
            standard_prediction_table(result)
        )

    elif page == "Game Matchup Research":
        st.subheader(
            "Player Touchdown Projections"
        )

        display_table(
            standard_prediction_table(df)
        )

        st.subheader(
            "Team Scoring Projections"
        )

        display_table(
            df.groupby(
                ["Team", "Opponent"]
            ).agg(
                Projected_Points=(
                    "Projected Team Points",
                    "first",
                ),
                Expected_Player_TDs=(
                    "Expected TDs",
                    "sum",
                ),
            ).reset_index().round(2)
        )

    else:
        limit = st.slider(
            "Players to Display",
            10,
            200,
            50,
        )

        result = df.head(limit)

        display_table(
            standard_prediction_table(result)
        )

        st.bar_chart(
            result.head(15).set_index(
                "Player"
            )["Probability %"]
        )

    st.subheader(
        "Record Pregame Predictions"
    )

    count = st.number_input(
        "Number of Top Players to Record",
        min_value=1,
        max_value=min(100, len(df)),
        value=min(10, len(df)),
    )

    if st.button(
        "Record Predictions",
        type="primary",
    ):
        records = [
            prediction_record(
                row,
                week,
                market,
                model,
            )
            for _, row in df.head(count).iterrows()
        ]

        pregame_records = [
            record
            for record in records
            if record["Pregame Verified"]
        ]

        added = save_predictions(
            pregame_records
        )

        st.success(
            f"Recorded {added} new pregame predictions."
        )

        if len(pregame_records) < len(records):
            st.warning(
                "Predictions with elapsed or unknown "
                "kickoff times were not recorded."
            )

    download_csv(
        df,
        f"td_edge_{season}_week_{week}.csv",
    )


# ============================================================
# SPORTSBOOK VALUE RESEARCH
# ============================================================

elif page == "Best Value Leaderboard":
    st.title("Best Value Leaderboard")

    df, week, market, model = (
        prediction_controls(
            key="value"
        )
    )

    df = game_filter(
        df,
        "value_game",
    )

    df = df.sort_values(
        "Probability",
        ascending=False,
    )

    st.caption(
        "Enter actual American odds manually. "
        "Estimated edge depends on model accuracy "
        "and is not proof of profitability."
    )

    editable = df[
        [
            "player_id",
            "Player",
            "Team",
            "Probability",
        ]
    ].copy()

    editable["Sportsbook Odds"] = np.nan

    edited = st.data_editor(
        editable,
        disabled=[
            "player_id",
            "Player",
            "Team",
            "Probability",
        ],
        column_config={
            "player_id": None,
            "Probability": st.column_config.NumberColumn(
                format="%.4f"
            ),
            "Sportsbook Odds": st.column_config.NumberColumn(
                step=1
            ),
        },
        hide_index=True,
        use_container_width=True,
        key=f"value_editor_{season}_{week}_{market}_{model}",
    )

    edited["Implied Probability"] = edited[
        "Sportsbook Odds"
    ].map(implied_probability)

    result = edited.dropna(
        subset=["Implied Probability"]
    ).copy()

    if not result.empty:
        result["Fair Odds"] = result[
            "Probability"
        ].map(fair_odds)

        result["Model Probability %"] = (
            result["Probability"] * 100
        )

        result["Implied Probability %"] = (
            result["Implied Probability"] * 100
        )

        result["Edge (pp)"] = (
            result["Probability"]
            - result["Implied Probability"]
        ) * 100

        result["Estimated EV %"] = [
            expected_value(p, odds) * 100
            for p, odds in zip(
                result["Probability"],
                result["Sportsbook Odds"],
            )
        ]

        result = result.sort_values(
            "Estimated EV %",
            ascending=False,
        )

        display_table(
            result[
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
            ].round(2)
        )

        if st.button(
            "Record Entered Odds and Predictions"
        ):
            records = []

            for _, row in result.iterrows():
                original = df[
                    df["player_id"]
                    == row["player_id"]
                ].iloc[0]

                record = prediction_record(
                    original,
                    week,
                    market,
                    model,
                    row["Sportsbook Odds"],
                )

                if record["Pregame Verified"]:
                    records.append(record)

            added = save_predictions(records)

            st.success(
                f"Recorded {added} new predictions."
            )

        download_csv(
            result,
            "sportsbook_value_research.csv",
        )


# ============================================================
# FIRST TOUCHDOWN
# ============================================================

elif page == "First Touchdown":
    st.title("First Touchdown")

    df, week, market, model = (
        prediction_controls(
            default_market="First TD",
            show_market=False,
            key="first",
        )
    )

    st.warning(
        "First-touchdown probabilities are experimental. "
        "Core models allocate 85% of game probability "
        "to eligible players. The remaining probability "
        "represents excluded scorers or no touchdown."
    )

    df = game_filter(
        df,
        "first_game",
    )

    result = df[
        [
            "Player",
            "Team",
            "Opponent",
            "Position",
            "Probability %",
            "Fair Odds",
            "First TD Count",
            "Projected Team Points",
            "Confidence Grade",
            "Roster Status",
        ]
    ].sort_values(
        "Probability %",
        ascending=False,
    )

    display_table(
        result.round(2)
    )

    download_csv(
        result,
        "first_touchdown_research.csv",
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

    df, week, market, model = (
        prediction_controls(
            default_market=market,
            show_market=False,
            key="multiple",
        )
    )

    df = game_filter(
        df,
        "multiple_game",
    )

    st.caption(
        "Core hybrid estimates combine a Poisson "
        "touchdown-count model with historical "
        "multiple-touchdown frequency."
    )

    columns = [
        "Player",
        "Team",
        "Opponent",
        "Position",
        "Probability %",
        "Fair Odds",
        "Historical 2TD Rate",
        "Historical 3TD Rate",
        "Goal Line Opportunities",
        "Confidence Grade",
    ]

    result = df.sort_values(
        "Probability",
        ascending=False,
    )[columns].copy()

    result["Historical 2TD Rate"] *= 100
    result["Historical 3TD Rate"] *= 100

    display_table(
        result.round(2)
    )

    download_csv(
        result,
        "multiple_touchdown_research.csv",
    )


# ============================================================
# TEAM SCORING
# ============================================================

elif page == "Team Scoring Projections":
    st.title("Team Scoring Projections")

    week = st.selectbox(
        "NFL Week",
        sorted(schedule["week"].unique()),
        index=list(
            sorted(schedule["week"].unique())
        ).index(default_week),
    )

    cutoff = min(
        week - 1,
        latest_week,
    )

    scoring = team_scoring_history(
        schedule,
        cutoff,
    )

    games = schedule[
        schedule["week"] == week
    ]

    rows = []

    for _, game in games.iterrows():
        home = game["home_team"]
        away = game["away_team"]

        hp = projected_team_points(
            scoring,
            home,
            away,
            cutoff,
            True,
        )

        ap = projected_team_points(
            scoring,
            away,
            home,
            cutoff,
            False,
        )

        rows.append({
            "Away Team": away,
            "Home Team": home,
            "Projected Away Points": ap,
            "Projected Home Points": hp,
            "Projected Total": hp + ap,
            "Projected Home Margin": hp - ap,
        })

    result = pd.DataFrame(rows)

    display_table(
        result.round(2)
    )

    st.caption(
        "Team scoring projections use historical "
        "offense and defense scoring averages. "
        "They do not incorporate live market totals."
    )


# ============================================================
# MONTE CARLO SIMULATION LAB
# ============================================================

elif page == "Game Simulation Lab":
    st.title("Game Simulation Lab")

    df, week, market, model = (
        prediction_controls(
            default_market="Anytime TD",
            show_market=False,
            key="simulation",
        )
    )

    games = sorted(
        df["game_id"].unique()
    )

    game = st.selectbox(
        "Select Game",
        games,
    )

    selected = df[
        df["game_id"] == game
    ].copy()

    simulations = st.select_slider(
        "Number of Simulations",
        options=[
            1000,
            5000,
            10000,
            25000,
            50000,
        ],
        value=10000,
    )

    volatility = st.slider(
        "Shared Game Volatility",
        0.0,
        0.5,
        0.2,
        0.05,
    )

    st.caption(
        "Simulations use player touchdown intensities "
        "with shared game and team scoring factors. "
        "They do not simulate individual drives, "
        "clock management or possession sequences."
    )

    if st.button(
        "Run Game Simulations",
        type="primary",
    ):
        with st.spinner(
            "Running Monte Carlo simulations..."
        ):
            results, pairs = simulate_game(
                selected,
                model,
                simulations,
                volatility,
            )

        st.session_state.simulation_results = results

        st.session_state.simulation_pairs = pairs

        st.session_state.simulation_settings = (
            season,
            week,
            game,
            model,
            simulations,
            volatility,
        )

    if "simulation_results" in st.session_state:
        st.caption(
            str(
                st.session_state.simulation_settings
            )
        )

        st.subheader(
            "Simulated Player Outcomes"
        )

        display_table(
            st.session_state.simulation_results
            .sort_values(
                "Simulated ATD %",
                ascending=False,
            )
            .round(2)
        )

        st.subheader(
            "Joint Touchdown Probability Research"
        )

        st.caption(
            "Joint estimates reflect the assumed "
            "simulation correlation structure, "
            "which has not been independently validated."
        )

        display_table(
            st.session_state.simulation_pairs
            .sort_values(
                "Joint TD Probability %",
                ascending=False,
            )
            .round(2)
        )


# ============================================================
# PLAYER ANALYTICS
# ============================================================

elif page in [
    "Player Analytics",
    "Recent Performance",
]:
    st.title(page)

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"],
    )

    teams = st.multiselect(
        "Teams",
        sorted(summary["Team"].unique()),
    )

    search = st.text_input(
        "Search Player"
    )

    source = players.copy()

    if page == "Recent Performance":
        window = st.slider(
            "Recent Weeks",
            1,
            10,
            4,
        )

        source = source[
            source["week"] >= latest_week - window + 1
        ]

    result = summarize_players(source)

    if result.empty:
        st.stop()

    result = result[
        result["Position"].isin(positions)
    ]

    if teams:
        result = result[
            result["Team"].isin(teams)
        ]

    if search:
        result = result[
            result["Player"].str.contains(
                search,
                case=False,
                regex=False,
                na=False,
            )
        ]

    minimum = st.slider(
        "Minimum Games",
        1,
        10,
        1,
    )

    result = result[
        result["Games"] >= minimum
    ]

    sort_by = st.selectbox(
        "Sort By",
        [
            "Touchdowns",
            "TD Rate %",
            "Carries/Game",
            "Targets/Game",
            "Opportunities/Game",
        ],
    )

    result = result.sort_values(
        sort_by,
        ascending=False,
    )

    display_table(
        result.round(2)
    )

    if not result.empty:
        selected = st.selectbox(
            "Player Game Log",
            result["player_id"],
            format_func=lambda pid: (
                result.loc[
                    result["player_id"] == pid,
                    "Player",
                ].iloc[0]
            ),
        )

        log = players[
            players["player_id"] == selected
        ].sort_values("week")

        display_table(
            log[
                [
                    "week",
                    "recent_team",
                    "carries",
                    "targets",
                    "rushing_yards",
                    "receiving_yards",
                    "Touchdowns",
                ]
            ]
        )

        st.line_chart(
            log.set_index("week")[
                [
                    "carries",
                    "targets",
                ]
            ]
        )

    download_csv(
        result,
        "player_analytics.csv",
    )


# ============================================================
# RED ZONE REPORT
# ============================================================

elif page == "Red Zone Report":
    st.title("Red Zone Report")

    with st.spinner(
        "Loading red-zone data..."
    ):
        opportunities = build_opportunities(
            season
        )

    window = st.slider(
        "Weeks Included",
        1,
        latest_week,
        latest_week,
    ) if latest_week > 1 else 1

    df = opportunities[
        opportunities["week"] >= latest_week - window + 1
    ]

    result = df.groupby(
        "player_id"
    ).agg(
        Opportunities=("Opportunity", "sum"),
        Red_Zone_Opportunities=("Red Zone", "sum"),
        Goal_Line_Opportunities=("Goal Line", "sum"),
        Red_Zone_Carries=("Red Zone Carry", "sum"),
        Red_Zone_Targets=("Red Zone Target", "sum"),
        Goal_Line_Carries=("Goal Line Carry", "sum"),
        Goal_Line_Targets=("Goal Line Target", "sum"),
        Touchdowns=("TD", "sum"),
    ).reset_index()

    result = result.merge(
        summary[
            [
                "player_id",
                "Player",
                "Team",
                "Position",
            ]
        ],
        on="player_id",
        how="left",
    )

    sort_by = st.selectbox(
        "Sort By",
        [
            "Red_Zone_Opportunities",
            "Goal_Line_Opportunities",
            "Red_Zone_Carries",
            "Red_Zone_Targets",
            "Goal_Line_Carries",
            "Goal_Line_Targets",
        ],
    )

    result = result.sort_values(
        sort_by,
        ascending=False,
    )

    display_table(
        result[
            [
                "Player",
                "Team",
                "Position",
                "Opportunities",
                "Red_Zone_Opportunities",
                "Goal_Line_Opportunities",
                "Red_Zone_Carries",
                "Red_Zone_Targets",
                "Goal_Line_Carries",
                "Goal_Line_Targets",
                "Touchdowns",
            ]
        ]
    )

    download_csv(
        result,
        "red_zone_report.csv",
    )


# ============================================================
# DEFENSIVE MATCHUPS
# ============================================================

elif page == "Defensive Matchups":
    st.title("Defensive Matchups")

    opportunities = build_opportunities(
        season
    )

    pbp = load_pbp(season)

    window = st.slider(
        "Recent Weeks",
        1,
        latest_week,
        latest_week,
    ) if latest_week > 1 else 1

    cutoff = latest_week - window + 1

    position = st.selectbox(
        "Position",
        POSITIONS,
        index=1,
    )

    metadata = summary[
        [
            "player_id",
            "Position",
        ]
    ]

    df = opportunities[
        opportunities["week"] >= cutoff
    ].merge(
        metadata,
        on="player_id",
        how="left",
    )

    df = df[
        df["Position"] == position
    ]

    games = pbp[
        pbp["week"] >= cutoff
    ].groupby(
        "defteam"
    )["game_id"].nunique()

    result = df.groupby(
        "defteam"
    ).agg(
        TDs_Allowed=("TD", "sum"),
        Opportunities_Allowed=("Opportunity", "sum"),
        Red_Zone_Allowed=("Red Zone", "sum"),
        Goal_Line_Allowed=("Goal Line", "sum"),
    ).reindex(
        games.index,
        fill_value=0,
    ).reset_index()

    result["Games"] = result[
        "defteam"
    ].map(games)

    result["TDs Allowed/Game"] = (
        result["TDs_Allowed"]
        / result["Games"]
    )

    result["Red Zone/Game"] = (
        result["Red_Zone_Allowed"]
        / result["Games"]
    )

    result["Goal Line/Game"] = (
        result["Goal_Line_Allowed"]
        / result["Games"]
    )

    result["Matchup Percentile"] = (
        result["TDs Allowed/Game"]
        .rank(pct=True)
        * 100
    )

    result["Matchup Grade"] = np.select(
        [
            result["Matchup Percentile"] >= 80,
            result["Matchup Percentile"] >= 60,
            result["Matchup Percentile"] >= 40,
            result["Matchup Percentile"] >= 20,
        ],
        ["A", "B", "C", "D"],
        default="F",
    )

    result = result.sort_values(
        "TDs Allowed/Game",
        ascending=False,
    )

    st.caption(
        "An A matchup grade indicates historically "
        "higher touchdown allowance to the selected "
        "position, not a guaranteed favorable outcome."
    )

    display_table(
        result.round(2)
    )

    st.bar_chart(
        result.set_index(
            "defteam"
        )["TDs Allowed/Game"]
    )


# ============================================================
# OPPORTUNITY SHARE AND WORKLOAD
# ============================================================

elif page in [
    "Team Opportunity Share",
    "Workload Trends",
    "Breakout Detector",
]:
    st.title(page)

    df, week, market, model = (
        prediction_controls(
            default_market="Anytime TD",
            show_market=False,
            key="workload",
        )
    )

    df = game_filter(
        df,
        "workload_game",
    )

    result = df.copy()

    for column in [
        "Opportunity Share",
        "Red Zone Share",
        "Goal Line Share",
    ]:
        result[column + " %"] = (
            result[column] * 100
        )

    result["Projected Opportunities"] = (
        result["Projected Carries"]
        + result["Projected Targets"]
    )

    result["Season Opportunities/Game"] = (
        result["Carries Per Game"]
        + result["Targets Per Game"]
    )

    result["Recent Opportunities/Game"] = (
        result["Recent Carries Per Game"]
        + result["Recent Targets Per Game"]
    )

    result["Breakout Research Score"] = (
        0.40
        * np.clip(
            result["Workload Change %"],
            -50,
            50,
        )
        + 0.25
        * result["Red Zone Share %"]
        + 0.20
        * result["Goal Line Share %"]
        + 0.15
        * result["Probability %"]
    )

    columns = [
        "Player",
        "Team",
        "Position",
        "Season Opportunities/Game",
        "Recent Opportunities/Game",
        "Projected Opportunities",
        "Workload Change %",
        "Opportunity Share %",
        "Red Zone Share %",
        "Goal Line Share %",
        "Probability %",
    ]

    if page == "Breakout Detector":
        columns.append(
            "Breakout Research Score"
        )

        result = result.sort_values(
            "Breakout Research Score",
            ascending=False,
        )

        st.caption(
            "The breakout score is a descriptive "
            "research heuristic, not a validated "
            "probability of future breakout performance."
        )

    elif page == "Workload Trends":
        result = result.sort_values(
            "Workload Change %",
            ascending=False,
        )

    else:
        result = result.sort_values(
            "Opportunity Share %",
            ascending=False,
        )

    display_table(
        result[columns].round(2)
    )

    download_csv(
        result,
        "workload_research.csv",
    )


# ============================================================
# ATD CALCULATOR
# ============================================================

elif page == "ATD Calculator":
    st.title("ATD Calculator")

    probability = st.slider(
        "Estimated Touchdown Probability (%)",
        1.0,
        99.0,
        40.0,
        0.5,
    ) / 100

    odds = st.number_input(
        "American Odds",
        value=150,
        step=10,
    )

    implied = implied_probability(odds)

    a, b, c = st.columns(3)

    a.metric(
        "Model Probability",
        f"{probability * 100:.2f}%",
    )

    b.metric(
        "Fair Odds",
        f"{fair_odds(probability):+d}",
    )

    c.metric(
        "Implied Probability",
        (
            f"{implied * 100:.2f}%"
            if np.isfinite(implied)
            else "Invalid odds"
        ),
    )

    if np.isfinite(implied):
        a, b = st.columns(2)

        a.metric(
            "Probability Difference",
            f"{(probability-implied)*100:.2f} pp",
        )

        b.metric(
            "Estimated Expected Value",
            f"{expected_value(probability, odds)*100:.2f}%",
        )

    st.subheader(
        "Poisson Multiple-TD Estimates"
    )

    a, b = st.columns(2)

    a.metric(
        "2+ Touchdowns",
        f"{float(poisson_tail(probability,2))*100:.2f}%",
    )

    b.metric(
        "3+ Touchdowns",
        f"{float(poisson_tail(probability,3))*100:.2f}%",
    )


# ============================================================
# HISTORICAL BACKTESTING
# ============================================================

elif page == "Historical Backtesting":
    st.title("Historical Backtesting")

    st.caption(
        "Chronological evaluation. Every weekly feature "
        "set uses earlier weeks only. Machine learning, "
        "adaptive weights and calibration use earlier "
        "evaluated observations."
    )

    selected_seasons = st.multiselect(
        "Seasons to Test",
        seasons,
        default=seasons[:3],
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"],
    )

    population = st.selectbox(
        "Evaluation Population",
        [
            "Pregame Eligible Players",
            "Actual Participants Only",
        ],
    )

    a, b = st.columns(2)

    minimum = a.slider(
        "Minimum Prior Games",
        1,
        10,
        3,
    )

    window = b.slider(
        "Recent Window",
        2,
        8,
        4,
    )

    require_recent = st.checkbox(
        "Require Recent Participation",
        value=True,
    )

    roster_filter = st.checkbox(
        "Use Prior-Week Roster Eligibility",
        value=True,
    )

    use_ml = st.checkbox(
        "Include Machine Learning Models",
        value=False,
        disabled=not ML_AVAILABLE,
    )

    st.caption(
        "Machine learning increases processing time. "
        "Start with two or three seasons on free hosting."
    )

    if st.button(
        "Run Multi-Season Backtest",
        type="primary",
    ):
        if not selected_seasons or not positions:
            st.error(
                "Select seasons and positions."
            )

        else:
            try:
                with st.spinner(
                    "Building chronological datasets "
                    "and evaluating models..."
                ):
                    result = walk_forward_evaluation(
                        tuple(sorted(selected_seasons)),
                        window,
                        minimum,
                        tuple(positions),
                        require_recent,
                        roster_filter,
                        population
                        == "Actual Participants Only",
                        use_ml,
                    )

                st.session_state.backtest = result

                st.session_state.backtest_settings = {
                    "Seasons": sorted(
                        selected_seasons
                    ),
                    "Positions": positions,
                    "Minimum Games": minimum,
                    "Recent Window": window,
                    "Population": population,
                    "Machine Learning": use_ml,
                }

            except Exception as exc:
                st.error(
                    f"Backtest failed: {exc}"
                )

    data = st.session_state.backtest

    if data.empty:
        st.info(
            "Run the multi-season backtest."
        )

    else:
        st.caption(
            str(
                st.session_state.backtest_settings
            )
        )

        market = st.selectbox(
            "Evaluation Market",
            MARKETS,
        )

        minimum_training = st.checkbox(
            "Require at least 500 earlier observations",
            value=True,
        )

        evaluated = data.copy()

        if minimum_training:
            evaluated = evaluated[
                evaluated["Training Observations"] >= 500
            ]

        models = available_models(
            evaluated,
            market,
        )

        selected_models = st.multiselect(
            "Models to Compare",
            models,
            default=models,
        )

        leaderboard = model_leaderboard(
            evaluated,
            market,
            selected_models,
        )

        if leaderboard.empty:
            st.warning(
                "No common evaluation sample for "
                "the selected models. Try fewer models."
            )

        else:
            best = leaderboard.iloc[0]

            a, b, c = st.columns(3)

            a.metric(
                "Comparable Observations",
                int(best["Observations"]),
            )

            b.metric(
                "Best Model",
                best["Model"],
            )

            c.metric(
                "Best Brier Score",
                f"{best['Brier Score']:.5f}",
            )

            st.subheader(
                "Overall Model Leaderboard"
            )

            display_table(
                leaderboard.round(5)
            )

            st.bar_chart(
                leaderboard.set_index(
                    "Model"
                )["Brier Score"]
            )

            st.subheader(
                "Results by Season"
            )

            season_rows = []

            for yr, group in evaluated.groupby(
                "Season"
            ):
                scores = model_leaderboard(
                    group,
                    market,
                    selected_models,
                )

                if not scores.empty:
                    scores.insert(
                        0,
                        "Season",
                        yr,
                    )

                    season_rows.append(scores)

            if season_rows:
                display_table(
                    pd.concat(
                        season_rows,
                        ignore_index=True,
                    ).round(5)
                )

        st.caption(
            "Pregame eligibility is estimated from "
            "historical participation and roster records. "
            "Missing player statistics count as zero "
            "touchdowns in that evaluation population. "
            "This differs from sportsbook void rules."
        )

        download_csv(
            data,
            "td_edge_20_backtest.csv",
        )


# ============================================================
# MACHINE LEARNING LAB
# ============================================================

elif page == "Machine Learning Lab":
    st.title("Machine Learning Lab")

    if not ML_AVAILABLE:
        st.warning(
            "Add scikit-learn to requirements.txt "
            "to enable this page."
        )

        st.stop()

    data = st.session_state.backtest

    if data.empty:
        st.info(
            "Run Historical Backtesting first, "
            "with machine learning enabled."
        )

        st.stop()

    market = st.selectbox(
        "Evaluation Market",
        MARKETS,
    )

    models = [
        "Logistic Regression",
        "Gradient Boosting",
        "Machine Learning Ensemble",
        "Weighted Consensus",
        "Workload Model",
        "Historical Position Baseline",
    ]

    available = [
        m for m in models
        if probability_column(
            market,
            m,
        ) in data.columns
    ]

    if not any(
        m in available
        for m in [
            "Logistic Regression",
            "Gradient Boosting",
        ]
    ):
        st.info(
            "Run a backtest with "
            "Include Machine Learning Models checked."
        )

        st.stop()

    leaderboard = model_leaderboard(
        data,
        market,
        available,
    )

    st.subheader(
        "Out-of-Sample Machine Learning Results"
    )

    display_table(
        leaderboard.round(5)
    )

    if not leaderboard.empty:
        st.bar_chart(
            leaderboard.set_index(
                "Model"
            )["Brier Score"]
        )

    holdout = st.selectbox(
        "Diagnostic Holdout Season",
        sorted(
            data["Season"].unique()
        ),
        index=len(
            data["Season"].unique()
        ) - 1,
    )

    train = data[
        data["Season"] < holdout
    ]

    test = data[
        data["Season"] == holdout
    ]

    if len(train) >= 500 and not test.empty:
        fitted = fit_ml_models(
            train,
            market,
        )

        logistic = fitted.get(
            "Logistic Regression"
        )

        if logistic is not None:
            coefficients = logistic.named_steps[
                "logisticregression"
            ].coef_[0]

            importance = pd.DataFrame({
                "Feature": FEATURES,
                "Standardized Coefficient": coefficients,
                "Absolute Coefficient": np.abs(
                    coefficients
                ),
            }).sort_values(
                "Absolute Coefficient",
                ascending=False,
            )

            st.subheader(
                "Logistic Regression Diagnostics"
            )

            display_table(
                importance.round(5)
            )

            st.caption(
                "Coefficients describe associations "
                "within the fitted model. They do not "
                "establish causal relationships."
            )

        frozen = apply_ml_models(
            test,
            fitted,
            market,
        )

        rows = []

        for model in fitted:
            column = probability_column(
                market,
                model,
            )

            rows.append({
                "Model": model,
                **model_metrics(
                    frozen[actual_column(market)],
                    frozen[column],
                ),
            })

        st.subheader(
            "Frozen Prior-Season Model Test"
        )

        display_table(
            pd.DataFrame(rows).round(5)
        )


# ============================================================
# CALIBRATION LAB
# ============================================================

elif page == "Calibration Lab":
    st.title("Calibration Lab")

    data = st.session_state.backtest

    if data.empty:
        st.info(
            "Run Historical Backtesting first."
        )

        st.stop()

    market = st.selectbox(
        "Market",
        MARKETS,
    )

    model = st.selectbox(
        "Model",
        available_models(
            data,
            market,
        ),
    )

    position_specific = st.checkbox(
        "Position-Specific Calibration",
        value=True,
    )

    bins = st.slider(
        "Calibration Bins",
        5,
        20,
        10,
    )

    if st.button(
        "Run Walk-Forward Calibration",
        type="primary",
    ):
        frames = []
        prior = []

        column = probability_column(
            market,
            model,
        )

        valid = data.dropna(
            subset=[column]
        )

        for (_, _), block in valid.groupby(
            ["Season", "Week"],
            sort=True,
        ):
            train = (
                pd.concat(
                    prior,
                    ignore_index=True,
                )
                if prior
                else valid.iloc[0:0]
            )

            if len(train) >= 200:
                block = block.copy()

                block["Calibrated"] = (
                    calibrate_probabilities(
                        train,
                        block,
                        market,
                        model,
                        bins,
                        position_specific,
                    )
                )

                frames.append(block)

            prior.append(block)

        if frames:
            result = pd.concat(
                frames,
                ignore_index=True,
            )

            st.session_state.calibration_result = result

            st.session_state.calibration_market = market

            st.session_state.calibration_model = model

    if "calibration_result" in st.session_state:
        result = st.session_state.calibration_result

        selected_market = (
            st.session_state.calibration_market
        )

        selected_model = (
            st.session_state.calibration_model
        )

        column = probability_column(
            selected_market,
            selected_model,
        )

        target = actual_column(
            selected_market
        )

        raw = model_metrics(
            result[target],
            result[column],
        )

        calibrated = model_metrics(
            result[target],
            result["Calibrated"],
        )

        st.caption(
            f"{selected_market} — {selected_model}"
        )

        a, b, c = st.columns(3)

        a.metric(
            "Raw Brier",
            f"{raw['Brier Score']:.5f}",
        )

        b.metric(
            "Calibrated Brier",
            f"{calibrated['Brier Score']:.5f}",
        )

        c.metric(
            "Observations",
            calibrated["Observations"],
        )

        a, b = st.columns(2)

        a.metric(
            "Raw Log Loss",
            f"{raw['Log Loss']:.5f}",
        )

        b.metric(
            "Calibrated Log Loss",
            f"{calibrated['Log Loss']:.5f}",
        )

        reliability = reliability_table(
            result,
            "Calibrated",
            target,
            bins,
        )

        st.subheader(
            "Calibrated Probability Reliability"
        )

        display_table(
            reliability.round(3)
        )

        if not reliability.empty:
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

    data = st.session_state.backtest

    if data.empty:
        st.info(
            "Run Historical Backtesting first."
        )

        st.stop()

    market = st.selectbox(
        "Market",
        MARKETS,
    )

    rows = []

    for position, group in data.groupby(
        "Position"
    ):
        scores = model_leaderboard(
            group,
            market,
        )

        if not scores.empty:
            scores.insert(
                0,
                "Position",
                position,
            )

            rows.append(scores)

    if rows:
        result = pd.concat(
            rows,
            ignore_index=True,
        )

        best = result.sort_values(
            "Brier Score"
        ).drop_duplicates(
            "Position"
        )

        st.subheader(
            "Best Historical Model by Position"
        )

        display_table(
            best.round(5)
        )

        st.subheader(
            "All Position Model Results"
        )

        display_table(
            result.round(5)
        )


# ============================================================
# INDEPENDENT CHRONOLOGICAL HOLDOUT
# ============================================================

elif page == "Independent Holdout Test":
    st.title(
        "Independent Chronological Holdout Test"
    )

    data = st.session_state.backtest

    if data.empty:
        st.info(
            "Run Historical Backtesting first."
        )

        st.stop()

    years = sorted(
        data["Season"].unique()
    )

    if len(years) < 2:
        st.warning(
            "At least two seasons are required."
        )

        st.stop()

    holdout = st.selectbox(
        "Holdout Season",
        years[1:],
        index=len(years) - 2,
    )

    market = st.selectbox(
        "Evaluation Market",
        MARKETS,
    )

    train = data[
        data["Season"] < holdout
    ].copy()

    test = data[
        data["Season"] == holdout
    ].copy()

    eligible_models = [
        model
        for model in available_models(
            train,
            market,
        )
        if model != "Historical Position Baseline"
        and train[
            probability_column(
                market,
                model,
            )
        ].notna().sum() >= 200
    ]

    leaderboard = model_leaderboard(
        train,
        market,
        eligible_models,
    )

    if leaderboard.empty:
        st.warning(
            "Insufficient comparable training data."
        )

        st.stop()

    model = leaderboard.iloc[0]["Model"]

    column = probability_column(
        market,
        model,
    )

    target = actual_column(market)

    test = test.dropna(
        subset=[column, target]
    )

    if test.empty:
        st.warning(
            "Selected model has no holdout predictions."
        )

        st.stop()

    metrics = model_metrics(
        test[target],
        test[column],
    )

    historical_rate = train[
        target
    ].mean()

    baseline = np.full(
        len(test),
        historical_rate,
    )

    baseline_metrics = model_metrics(
        test[target],
        baseline,
    )

    skill = (
        1
        - metrics["Brier Score"]
        / baseline_metrics["Brier Score"]
        if baseline_metrics["Brier Score"] > 0
        else np.nan
    )

    st.caption(
        "Model selection uses earlier seasons only. "
        "Weekly adaptive predictions may update "
        "using earlier holdout weeks. Previously "
        "examined seasons are not genuinely untouched "
        "research holdouts."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Training Observations",
        len(train),
    )

    b.metric(
        "Holdout Observations",
        len(test),
    )

    c.metric(
        "Training-Selected Model",
        model,
    )

    a, b, c = st.columns(3)

    a.metric(
        "Holdout Brier",
        f"{metrics['Brier Score']:.5f}",
    )

    b.metric(
        "Holdout Log Loss",
        f"{metrics['Log Loss']:.5f}",
    )

    c.metric(
        "Positive Outcomes",
        metrics["Positive Outcomes"],
    )

    a, b, c = st.columns(3)

    a.metric(
        "Historical Baseline Brier",
        f"{baseline_metrics['Brier Score']:.5f}",
    )

    b.metric(
        "Brier Skill Score",
        f"{skill*100:.2f}%",
    )

    c.metric(
        "Holdout Bias",
        f"{metrics['Bias (pp)']:.2f} pp",
    )

    if metrics["Positive Outcomes"] < 50:
        st.warning(
            "This market has few positive outcomes. "
            "Performance estimates are highly uncertain."
        )

    st.subheader(
        "Training Model Leaderboard"
    )

    display_table(
        leaderboard.round(5)
    )

    st.subheader(
        "Holdout Reliability"
    )

    display_table(
        reliability_table(
            test,
            column,
            target,
        ).round(3)
    )

    st.subheader(
        "Frozen Prior-Season Calibration Test"
    )

    calibrated = calibrate_probabilities(
        train,
        test,
        market,
        model,
    )

    calibrated_metrics = model_metrics(
        test[target],
        calibrated,
    )

    display_table(
        pd.DataFrame([
            {
                "Method": "Original",
                **metrics,
            },
            {
                "Method": "Prior-Season Calibration",
                **calibrated_metrics,
            },
            {
                "Method": "Constant Historical Baseline",
                **baseline_metrics,
            },
        ]).round(5)
    )


# ============================================================
# HISTORICAL SPORTSBOOK ODDS
# ============================================================

elif page == "Historical Odds Research":
    st.title("Historical Odds Research")

    st.caption(
        "Import actual historical sportsbook prices. "
        "This platform does not invent historical odds."
    )

    template = pd.DataFrame(
        columns=[
            "Season",
            "Week",
            "player_id",
            "Market",
            "Sportsbook Odds",
            "Closing Odds",
            "Odds Timestamp",
        ]
    )

    st.download_button(
        "Download CSV Template",
        template.to_csv(
            index=False
        ).encode(),
        "historical_odds_template.csv",
        "text/csv",
    )

    uploaded = st.file_uploader(
        "Upload Historical Odds CSV",
        type=["csv"],
    )

    if uploaded is not None:
        try:
            odds = pd.read_csv(uploaded)

            required = {
                "Season",
                "Week",
                "player_id",
                "Market",
                "Sportsbook Odds",
            }

            missing = required - set(
                odds.columns
            )

            if missing:
                st.error(
                    "Missing columns: "
                    + ", ".join(sorted(missing))
                )

            else:
                st.session_state.historical_odds = odds

        except Exception as exc:
            st.error(str(exc))

    odds = st.session_state.historical_odds

    data = st.session_state.backtest

    if odds.empty:
        st.info(
            "Upload historical odds to continue."
        )

    elif data.empty:
        st.info(
            "Run Historical Backtesting first."
        )

    else:
        market = st.selectbox(
            "Market",
            MARKETS,
        )

        model = st.selectbox(
            "Model",
            available_models(
                data,
                market,
            ),
        )

        selected_odds = odds[
            odds["Market"] == market
        ].copy()

        selected_odds["Season"] = pd.to_numeric(
            selected_odds["Season"],
            errors="coerce",
        )

        selected_odds["Week"] = pd.to_numeric(
            selected_odds["Week"],
            errors="coerce",
        )

        selected_odds["Implied Probability"] = (
            selected_odds["Sportsbook Odds"]
            .map(implied_probability)
        )

        selected_odds = selected_odds.dropna(
            subset=[
                "Season",
                "Week",
                "Implied Probability",
            ]
        )

        column = probability_column(
            market,
            model,
        )

        target = actual_column(market)

        merged = selected_odds.merge(
            data[
                [
                    "Season",
                    "Week",
                    "player_id",
                    "Player",
                    "game_id",
                    "Actual Participation",
                    column,
                    target,
                ]
            ],
            on=[
                "Season",
                "Week",
                "player_id",
            ],
            how="inner",
        )

        merged = merged.dropna(
            subset=[column]
        )

        if "Odds Timestamp" in merged.columns:
            merged["Odds Timestamp"] = pd.to_datetime(
                merged["Odds Timestamp"],
                utc=True,
                errors="coerce",
            )

            schedule_frames = []

            for yr in merged["Season"].unique():
                schedule_frames.append(
                    load_schedule(int(yr))[
                        [
                            "game_id",
                            "Kickoff UTC",
                        ]
                    ]
                )

            if schedule_frames:
                kickoff_data = pd.concat(
                    schedule_frames,
                    ignore_index=True,
                ).drop_duplicates("game_id")

                merged = merged.merge(
                    kickoff_data,
                    on="game_id",
                    how="left",
                )

                merged["Pregame Odds Verified"] = (
                    merged["Odds Timestamp"]
                    < merged["Kickoff UTC"]
                )

        else:
            merged["Pregame Odds Verified"] = False

        verified_only = st.checkbox(
            "Require Verified Pregame Odds",
            value=True,
        )

        if verified_only:
            merged = merged[
                merged["Pregame Odds Verified"]
            ]

        merged = merged[
            merged["Actual Participation"]
        ].copy()

        if merged.empty:
            st.warning(
                "No matching eligible historical prices."
            )

            st.stop()

        merged["Probability"] = merged[column]

        merged["Edge (pp)"] = (
            merged["Probability"]
            - merged["Implied Probability"]
        ) * 100

        merged["Estimated EV %"] = [
            expected_value(p, odds) * 100
            for p, odds in zip(
                merged["Probability"],
                merged["Sportsbook Odds"],
            )
        ]

        threshold = st.slider(
            "Research Edge Threshold (pp)",
            0.0,
            25.0,
            5.0,
            0.5,
        )

        sample = merged[
            merged["Edge (pp)"] >= threshold
        ].copy()

        if "Odds Timestamp" in sample.columns:
            sample = sample.sort_values(
                "Odds Timestamp"
            )

        sample = sample.drop_duplicates(
            [
                "Season",
                "Week",
                "player_id",
                "Market",
            ],
            keep="first",
        )

        sample["Hypothetical Return"] = [
            decimal_odds(odds) - 1
            if actual == 1
            else -1
            for odds, actual in zip(
                sample["Sportsbook Odds"],
                sample[target],
            )
        ]

        a, b, c = st.columns(3)

        a.metric(
            "Matched Observations",
            len(merged),
        )

        b.metric(
            "Filtered Observations",
            len(sample),
        )

        c.metric(
            "Hypothetical Flat-Stake ROI",
            (
                f"{sample['Hypothetical Return'].mean()*100:.2f}%"
                if len(sample)
                else "N/A"
            ),
        )

        st.warning(
            "Historical threshold research is exploratory. "
            "Changing models or thresholds after viewing "
            "results can create selection bias. "
            "Sportsbook-specific settlement rules "
            "are not reproduced."
        )

        display_table(
            sample.round(4)
        )

        download_csv(
            sample,
            "historical_odds_results.csv",
        )


# ============================================================
# INJURY IMPACT
# ============================================================

elif page == "Injury Impact":
    st.title("Injury Impact and Redistribution")

    df, week, market, model = (
        prediction_controls(
            default_market="Anytime TD",
            show_market=False,
            key="injury",
        )
    )

    team = st.selectbox(
        "Team",
        sorted(df["Team"].unique()),
    )

    selected = df[
        df["Team"] == team
    ].copy()

    unavailable = st.multiselect(
        "Players Assumed Unavailable",
        selected["player_id"].tolist(),
        format_func=lambda pid: (
            selected.loc[
                selected["player_id"] == pid,
                "Player",
            ].iloc[0]
        ),
    )

    redistribution = st.slider(
        "Redistributed Touchdown Intensity (%)",
        0,
        100,
        75,
    ) / 100

    result = redistribute_injury(
        selected,
        unavailable,
        redistribution,
    )

    st.caption(
        "This is a manual scenario analysis. "
        "It redistributes estimated touchdown "
        "intensity, not verified coaching decisions "
        "or actual replacement-player workload."
    )

    display_table(
        result[
            [
                "Player",
                "Position",
                "Original ATD %",
                "Adjusted ATD %",
                "Change (pp)",
                "Expected TDs",
                "Adjusted Expected TDs",
            ]
        ].sort_values(
            "Adjusted ATD %",
            ascending=False,
        ).round(2)
    )


# ============================================================
# ROSTER INTELLIGENCE
# ============================================================

elif page == "Roster Intelligence":
    st.title("Roster Intelligence")

    rosters = load_rosters(season)

    if rosters.empty:
        st.warning(
            "Weekly roster data is unavailable. "
            "The prediction engine will use historical "
            "participation with unknown roster statuses."
        )

        st.stop()

    week = st.selectbox(
        "Roster Week",
        sorted(
            rosters["week"].dropna().unique()
        ),
        index=len(
            rosters["week"].dropna().unique()
        ) - 1,
    )

    result = rosters[
        rosters["week"] == week
    ].copy()

    if "team" in result.columns:
        team = st.selectbox(
            "Team",
            ["All Teams"]
            + sorted(
                result["team"].dropna().unique()
            ),
        )

        if team != "All Teams":
            result = result[
                result["team"] == team
            ]

    result["Known Unavailable"] = (
        result["status"].map(is_unavailable)
    )

    columns = [
        "full_name",
        "player_name",
        "team",
        "position",
        "depth_chart_position",
        "status",
        "Known Unavailable",
        "week",
    ]

    display_table(
        result[
            [
                c for c in columns
                if c in result.columns
            ]
        ]
    )

    st.caption(
        "Weekly roster records are not live injury "
        "reports or official game-day inactive lists."
    )


# ============================================================
# PERFORMANCE TRACKER
# ============================================================

elif page == "Performance Tracker":
    st.title("Performance Tracker")

    st.caption(
        "Record predictions before kickoff using the "
        "prediction engine or odds comparison page. "
        "Session storage is temporary; export backups."
    )

    backup = st.file_uploader(
        "Restore Prediction Backup",
        type=["csv"],
    )

    if backup is not None:
        if st.button(
            "Import Prediction Backup"
        ):
            try:
                imported = pd.read_csv(backup)

                required = {
                    "Prediction ID",
                    "Season",
                    "Week",
                    "player_id",
                    "game_id",
                    "Player",
                    "Market",
                    "Model",
                    "Probability",
                    "Outcome",
                }

                missing = required - set(
                    imported.columns
                )

                if missing:
                    st.error(
                        "Missing backup columns: "
                        + ", ".join(sorted(missing))
                    )

                else:
                    imported["Probability"] = (
                        pd.to_numeric(
                            imported["Probability"],
                            errors="coerce",
                        )
                    )

                    imported = imported[
                        imported["Probability"].between(
                            0,
                            1,
                        )
                    ]

                    records = imported.to_dict(
                        "records"
                    )

                    added = save_predictions(
                        records
                    )

                    st.success(
                        f"Imported {added} records."
                    )

            except Exception as exc:
                st.error(str(exc))

    if st.button(
        "Automatically Grade Completed Games",
        type="primary",
    ):
        graded = grade_predictions(
            st.session_state.predictions
        )

        st.success(
            f"Graded {graded} pending predictions."
        )

    if not st.session_state.predictions:
        st.info(
            "No recorded predictions yet."
        )

        st.stop()

    tracker = pd.DataFrame(
        st.session_state.predictions
    )

    editable = st.data_editor(
        tracker,
        disabled=[
            "Prediction ID",
            "Season",
            "Week",
            "game_id",
            "player_id",
            "Player",
            "Team",
            "Model",
            "Market",
            "Probability",
            "Recorded At",
            "Kickoff UTC",
            "Pregame Verified",
            "Version",
        ],
        column_config={
            "Outcome": st.column_config.SelectboxColumn(
                options=[
                    "Pending",
                    "Scored",
                    "Did Not Score",
                    "Void",
                    "Review Participation",
                    "Review Scorer",
                ]
            )
        },
        hide_index=True,
        use_container_width=True,
    )

    if st.button(
        "Save Tracker Changes"
    ):
        st.session_state.predictions = (
            editable.to_dict("records")
        )

        st.rerun()

    verified = tracker[
        "Pregame Verified"
    ].astype(str).str.lower().isin(
        ["true", "1"]
    ) if "Pregame Verified" in tracker.columns else (
        pd.Series(
            False,
            index=tracker.index,
        )
    )

    verified_only = st.checkbox(
        "Evaluate Verified Pregame Predictions Only",
        value=True,
    )

    evaluation = (
        tracker[verified].copy()
        if verified_only
        else tracker.copy()
    )

    completed = evaluation[
        evaluation["Outcome"].isin(
            [
                "Scored",
                "Did Not Score",
            ]
        )
    ].copy()

    completed["Actual"] = (
        completed["Outcome"] == "Scored"
    ).astype(int)

    a, b, c = st.columns(3)

    a.metric(
        "Total Predictions",
        len(tracker),
    )

    b.metric(
        "Completed Evaluation Records",
        len(completed),
    )

    if not completed.empty:
        metrics = model_metrics(
            completed["Actual"],
            completed["Probability"],
        )

        c.metric(
            "Brier Score",
            f"{metrics['Brier Score']:.5f}",
        )

        rows = []

        for (model, market), group in completed.groupby(
            ["Model", "Market"]
        ):
            rows.append({
                "Model": model,
                "Market": market,
                **model_metrics(
                    group["Actual"],
                    group["Probability"],
                ),
            })

        st.subheader(
            "Prediction Performance"
        )

        display_table(
            pd.DataFrame(rows).round(5)
        )

        if "Sportsbook Odds" in completed.columns:
            completed["Decimal Odds"] = completed[
                "Sportsbook Odds"
            ].map(decimal_odds)

            priced = completed.dropna(
                subset=["Decimal Odds"]
            ).copy()

            if not priced.empty:
                priced["Hypothetical Return"] = (
                    np.where(
                        priced["Actual"] == 1,
                        priced["Decimal Odds"] - 1,
                        -1,
                    )
                )

                st.subheader(
                    "Hypothetical Flat-Stake Results"
                )

                a, b = st.columns(2)

                a.metric(
                    "Priced Predictions",
                    len(priced),
                )

                b.metric(
                    "Hypothetical ROI",
                    f"{priced['Hypothetical Return'].mean()*100:.2f}%",
                )

    else:
        c.metric(
            "Brier Score",
            "Pending",
        )

    st.warning(
        "Export your prediction backup before closing "
        "the session. Session state is not permanent "
        "cloud storage. Imported timestamps and manual "
        "outcomes are not independently authenticated."
    )

    download_csv(
        tracker,
        "td_edge_20_prediction_backup.csv",
    )

    confirm = st.checkbox(
        "Confirm Clearing All Predictions"
    )

    if st.button(
        "Clear Prediction Tracker",
        disabled=not confirm,
    ):
        st.session_state.predictions = []

        st.rerun()


# ============================================================
# CLOSING LINE ANALYSIS
# ============================================================

elif page == "Closing Line Analysis":
    st.title("Closing Line Analysis")

    tracker = pd.DataFrame(
        st.session_state.predictions
    )

    if tracker.empty:
        st.info(
            "Record predictions and enter closing "
            "prices in the Performance Tracker."
        )

        st.stop()

    required = [
        "Sportsbook Odds",
        "Closing Odds",
    ]

    if not all(
        c in tracker.columns
        for c in required
    ):
        st.info(
            "Opening and closing odds are required."
        )

        st.stop()

    tracker["Opening Implied"] = tracker[
        "Sportsbook Odds"
    ].map(implied_probability)

    tracker["Closing Implied"] = tracker[
        "Closing Odds"
    ].map(implied_probability)

    result = tracker.dropna(
        subset=[
            "Opening Implied",
            "Closing Implied",
        ]
    ).copy()

    if result.empty:
        st.info(
            "No paired opening and closing prices."
        )

        st.stop()

    result["Closing Line Movement (pp)"] = (
        result["Closing Implied"]
        - result["Opening Implied"]
    ) * 100

    result["Closing Price Relative Value %"] = [
        (
            decimal_odds(opening)
            / decimal_odds(closing)
            - 1
        ) * 100
        for opening, closing in zip(
            result["Sportsbook Odds"],
            result["Closing Odds"],
        )
    ]

    a, b, c = st.columns(3)

    a.metric(
        "Paired Prices",
        len(result),
    )

    b.metric(
        "Average Closing Movement",
        f"{result['Closing Line Movement (pp)'].mean():.2f} pp",
    )

    c.metric(
        "Positive Price Movement",
        f"{(result['Closing Line Movement (pp)']>0).mean()*100:.1f}%",
    )

    display_table(
        result[
            [
                "Player",
                "Market",
                "Sportsbook Odds",
                "Closing Odds",
                "Closing Line Movement (pp)",
                "Closing Price Relative Value %",
            ]
        ].round(3)
    )

    st.caption(
        "Closing price movement is descriptive. "
        "Prices should refer to the same sportsbook "
        "market and settlement terms. Raw implied "
        "probabilities include bookmaker margin."
    )


# ============================================================
# DATA QUALITY CENTER
# ============================================================

elif page == "Data Quality Center":
    st.title("Data Quality Center")

    checks = []

    checks.append({
        "Dataset": "Weekly Player Statistics",
        "Status": "Available",
        "Rows": len(players),
        "Latest Week": latest_week,
    })

    checks.append({
        "Dataset": "NFL Schedule",
        "Status": "Available",
        "Rows": len(schedule),
        "Latest Week": schedule["week"].max(),
    })

    try:
        pbp = load_pbp(season)

        checks.append({
            "Dataset": "Play-by-Play",
            "Status": "Available",
            "Rows": len(pbp),
            "Latest Week": pbp["week"].max(),
        })

        opportunities = build_opportunities(
            season
        )

        checks.append({
            "Dataset": "Player Opportunities",
            "Status": "Available",
            "Rows": len(opportunities),
            "Latest Week": opportunities["week"].max(),
        })

        first = first_touchdowns(season)

        checks.append({
            "Dataset": "First Touchdown Records",
            "Status": "Available",
            "Rows": len(first),
            "Latest Week": first["week"].max(),
        })

        missing_first = int(
            first["First Scorer"].isna().sum()
        )

        st.metric(
            "Unidentified First TD Scorers",
            missing_first,
        )

    except Exception as exc:
        checks.append({
            "Dataset": "Play-by-Play",
            "Status": str(exc),
            "Rows": 0,
            "Latest Week": np.nan,
        })

    rosters = load_rosters(season)

    checks.append({
        "Dataset": "Weekly Rosters",
        "Status": (
            "Available"
            if not rosters.empty
            else "Unavailable"
        ),
        "Rows": len(rosters),
        "Latest Week": (
            rosters["week"].max()
            if not rosters.empty
            else np.nan
        ),
    })

    checks.append({
        "Dataset": "Machine Learning",
        "Status": (
            "Installed"
            if ML_AVAILABLE
            else "Not Installed"
        ),
        "Rows": np.nan,
        "Latest Week": np.nan,
    })

    display_table(
        pd.DataFrame(checks)
    )

    st.subheader(
        "Data Integrity Checks"
    )

    duplicates = players.duplicated(
        [
            "player_id",
            "week",
        ]
    ).sum()

    a, b, c = st.columns(3)

    a.metric(
        "Duplicate Player-Week Rows",
        int(duplicates),
    )

    b.metric(
        "Missing Player IDs",
        int(
            players["player_id"].isna().sum()
        ),
    )

    c.metric(
        "Completed Games",
        len(
            completed_schedule(schedule)
        ),
    )

    st.subheader(
        "Source Configuration"
    )

    st.json({
        "Version": VERSION,
        "Player Statistics": (
            f"stats_player_week_{season}.parquet"
        ),
        "Play-by-Play": (
            f"play_by_play_{season}.parquet"
        ),
        "Schedule": SCHEDULE_URL,
        "Roster Source": (
            rosters["source_file"].iloc[0]
            if not rosters.empty
            else "Unavailable"
        ),
        "Cache Duration": "1 hour",
        "Latest Player Data Week": latest_week,
        "Machine Learning Available": ML_AVAILABLE,
        "Live Sportsbook API": False,
        "Live Injury API": False,
        "Permanent Cloud Database": False,
    })

    st.subheader(
        "Research Limitations"
    )

    st.markdown(
        """
        - NFL data may be delayed or revised.
        - Roster records may not reflect game-day availability.
        - Touchdown statistics focus on rushing and receiving scores.
        - First-touchdown coverage depends on scorer identification.
        - Historical backtests are not guaranteed future performance.
        - Simulation correlation assumptions require further validation.
        - Confidence grades are descriptive research scores.
        - Historical odds must be supplied by the user.
        - Prediction backups are required for durable storage.
        - No model establishes profitability without appropriate
          prospective testing and verified market prices.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    f"TD Edge Analytics | Version {VERSION} | "
    "Advanced NFL Statistical Research | "
    "Data provided by nflverse | "
    "Experimental probability estimates require validation."
)
