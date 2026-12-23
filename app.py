
import streamlit as st
import pandas as pd
import numpy as np
import requests
import math
import json
from io import BytesIO
from datetime import datetime, timezone

# ============================================================
# TD EDGE ANALYTICS 11.0
# ADVANCED RESEARCH EDITION
# ============================================================

VERSION = "11.0"
BASE = "https://github.com/nflverse/nflverse-data/releases/download/"
SCHEDULE_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"

POSITIONS = ["QB", "RB", "WR", "TE", "FB"]

MODELS = [
    "Adaptive Calibrated",
    "Adaptive Consensus",
    "Weighted Consensus",
    "Consensus Probability",
    "Usage Probability",
    "V7 Probability",
    "V6 Probability",
    "Season Probability",
    "Workload Model"
]

BASE_MODELS = [
    "Weighted Consensus",
    "Consensus Probability",
    "Usage Probability",
    "V7 Probability",
    "V6 Probability",
    "Season Probability",
    "Workload Model"
]

MARKETS = [
    "Anytime TD",
    "First TD",
    "2+ TD",
    "3+ TD"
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
    "Injury Impact",
    "Roster Intelligence",
    "Weekly Research Report",
    "Performance Tracker"
]

st.set_page_config(
    page_title="TD Edge Analytics",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .hero {
        background: linear-gradient(120deg,#101827,#203c60);
        padding: 28px;
        border-radius: 14px;
        color: white;
        margin-bottom: 22px;
    }
    .hero h1 {
        color: white;
        margin-bottom: 8px;
    }
    .hero p {
        color: #d5e4f7;
    }
    [data-testid="stMetric"] {
        border: 1px solid #a0a7b2;
        border-radius: 12px;
        padding: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ============================================================
# SESSION STATE
# ============================================================

if "predictions" not in st.session_state:
    st.session_state.predictions = []

if "backtest_results" not in st.session_state:
    st.session_state.backtest_results = pd.DataFrame()

if "backtest_settings" not in st.session_state:
    st.session_state.backtest_settings = {}

# ============================================================
# GENERAL UTILITIES
# ============================================================

def clip_probability(p):
    return float(np.clip(p, 0.0001, 0.9999))


def fair_odds(p):
    p = clip_probability(p)
    if p >= 0.5:
        return int(round(-100 * p / (1 - p)))
    return int(round(100 * (1 - p) / p))


def implied_probability(odds):
    try:
        odds = float(odds)
        if abs(odds) < 100:
            return np.nan
        if odds < 0:
            return abs(odds) / (abs(odds) + 100)
        return 100 / (odds + 100)
    except Exception:
        return np.nan


def profit_multiplier(odds):
    odds = float(odds)
    if abs(odds) < 100:
        return np.nan
    if odds > 0:
        return odds / 100
    return 100 / abs(odds)


def expected_value(p, odds):
    payout = profit_multiplier(odds)
    return p * payout - (1 - p)


def poisson_tail(p, threshold):
    p = clip_probability(p)
    lam = -math.log(1 - p)
    cumulative = sum(
        math.exp(-lam) * lam ** k / math.factorial(k)
        for k in range(threshold)
    )
    return float(np.clip(1 - cumulative, 0, 1))


def log_loss(y, p):
    p = np.clip(np.asarray(p, dtype=float), 0.0001, 0.9999)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1-y) * np.log(1-p)))


def normalize_name(name):
    return "".join(
        c for c in str(name).lower()
        if c.isalnum()
    )


def normalize_team(team):
    aliases = {
        "JAC": "JAX",
        "LA": "LAR",
        "STL": "LAR",
        "OAK": "LV",
        "SD": "LAC",
        "WSH": "WAS"
    }
    team = str(team).upper()
    return aliases.get(team, team)


def numeric(df, columns):
    for col in columns:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).fillna(0)
    return df


def show_table(df, height=550):
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        height=height
    )


def export_csv(df, filename, key):
    st.download_button(
        "Export CSV",
        df.to_csv(index=False).encode("utf-8"),
        filename,
        "text/csv",
        key=key
    )


def percentage_table(df, columns):
    result = df.copy()
    for col in columns:
        if col in result.columns:
            result[col] = (result[col] * 100).round(2)
    return result


# ============================================================
# DATA DOWNLOADS
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def download_parquet(path):
    response = requests.get(
        BASE + path,
        timeout=120
    )
    response.raise_for_status()
    return pd.read_parquet(BytesIO(response.content))


@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule(season):
    df = pd.read_csv(SCHEDULE_URL, low_memory=False)

    df = df[
        (df["season"] == season) &
        (df["game_type"] == "REG")
    ].copy()

    for col in ["home_team", "away_team"]:
        df[col] = df[col].map(normalize_team)

    return df.sort_values(
        ["week", "gameday"]
    ).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_players(season):

    df = download_parquet(
        f"stats_player/stats_player_week_{season}.parquet"
    )

    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"].copy()

    if "recent_team" in df.columns:
        df["team"] = df["recent_team"]
    elif "team" not in df.columns:
        raise ValueError("Player team column unavailable.")

    if "player_display_name" not in df.columns:
        df["player_display_name"] = df.get(
            "player_name",
            df["player_id"]
        )

    df["team"] = df["team"].map(normalize_team)

    df = df[
        df["position"].isin(POSITIONS)
    ].copy()

    df = numeric(
        df,
        [
            "week",
            "carries",
            "targets",
            "receptions",
            "rushing_yards",
            "receiving_yards",
            "rushing_tds",
            "receiving_tds"
        ]
    )

    df["touchdowns"] = (
        df["rushing_tds"] +
        df["receiving_tds"]
    )

    df["scored_td"] = (
        df["touchdowns"] >= 1
    ).astype(int)

    df["scored_2"] = (
        df["touchdowns"] >= 2
    ).astype(int)

    df["scored_3"] = (
        df["touchdowns"] >= 3
    ).astype(int)

    df["opportunities"] = (
        df["carries"] +
        df["targets"]
    )

    return df.sort_values("week").reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_pbp(season):

    df = download_parquet(
        f"pbp/play_by_play_{season}.parquet"
    )

    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"].copy()

    wanted = [
        "game_id",
        "week",
        "play_id",
        "posteam",
        "defteam",
        "yardline_100",
        "play_type",
        "rusher_player_id",
        "receiver_player_id",
        "rush_attempt",
        "pass_attempt",
        "rush_touchdown",
        "pass_touchdown",
        "touchdown",
        "td_player_id",
        "td_player_name",
        "no_play",
        "qtr",
        "game_seconds_remaining"
    ]

    df = df[
        [c for c in wanted if c in df.columns]
    ].copy()

    for col in ["posteam", "defteam"]:
        df[col] = df[col].map(normalize_team)

    if "no_play" in df.columns:
        df = df[df["no_play"].fillna(0) != 1]

    return df.reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_rosters(season):

    paths = [
        f"weekly_rosters/roster_weekly_{season}.parquet",
        f"rosters/roster_{season}.parquet"
    ]

    for path in paths:
        try:
            df = download_parquet(path)

            if "team" in df.columns:
                df["team"] = df["team"].map(normalize_team)

            return df, path

        except Exception:
            continue

    return pd.DataFrame(), "Unavailable"


# ============================================================
# PLAY-BY-PLAY PROCESSING
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def build_opportunities(season):

    pbp = load_pbp(season)

    frames = []

    for kind, attempt, player, td in [
        (
            "Carry",
            "rush_attempt",
            "rusher_player_id",
            "rush_touchdown"
        ),
        (
            "Target",
            "pass_attempt",
            "receiver_player_id",
            "pass_touchdown"
        )
    ]:

        if not all(
            c in pbp.columns
            for c in [attempt, player, td]
        ):
            continue

        part = pbp[
            (pbp[attempt] == 1) &
            pbp[player].notna()
        ].copy()

        part["player_id"] = part[player]
        part["kind"] = kind
        part["td"] = part[td].fillna(0)
        part["opportunity"] = 1

        part["red_zone"] = (
            part["yardline_100"].between(1, 20)
        ).astype(int)

        part["goal_line"] = (
            part["yardline_100"].between(1, 5)
        ).astype(int)

        part["zone"] = np.select(
            [
                part["goal_line"] == 1,
                part["red_zone"] == 1
            ],
            ["Goal Line", "Red Zone"],
            default="Outside"
        )

        frames.append(
            part[
                [
                    "player_id",
                    "game_id",
                    "week",
                    "posteam",
                    "defteam",
                    "kind",
                    "zone",
                    "td",
                    "opportunity",
                    "red_zone",
                    "goal_line"
                ]
            ]
        )

    if not frames:
        return pd.DataFrame(
            columns=[
                "player_id",
                "game_id",
                "week",
                "posteam",
                "defteam",
                "kind",
                "zone",
                "td",
                "opportunity",
                "red_zone",
                "goal_line"
            ]
        )

    return pd.concat(
        frames,
        ignore_index=True
    )


@st.cache_data(ttl=3600, show_spinner=False)
def first_touchdowns(season):

    pbp = load_pbp(season)

    if "touchdown" not in pbp.columns:
        return pd.DataFrame(
            columns=[
                "game_id",
                "week",
                "player_id"
            ]
        )

    td = pbp[
        pbp["touchdown"] == 1
    ].copy()

    td = td.sort_values(
        ["game_id", "play_id"]
    )

    td = td.drop_duplicates(
        "game_id",
        keep="first"
    )

    if "td_player_id" in td.columns:
        td["player_id"] = td["td_player_id"]
    else:
        td["player_id"] = None

    return td[
        ["game_id", "week", "player_id"]
    ]


# ============================================================
# ROSTER ELIGIBILITY
# ============================================================

UNAVAILABLE_STATUSES = {
    "RES",
    "IR",
    "PUP",
    "NFI",
    "CUT",
    "RET",
    "SUS",
    "SUSP",
    "EXE",
    "DEV",
    "INA"
}


def roster_snapshot(season, week, historical=False):

    roster, source = load_rosters(season)

    if roster.empty:
        return roster, source

    roster = roster.copy()

    if "week" in roster.columns:

        roster["week"] = pd.to_numeric(
            roster["week"],
            errors="coerce"
        )

        cutoff = week - 1 if historical else week

        roster = roster[
            roster["week"] <= cutoff
        ].copy()

        if roster.empty:
            return roster, source

        if historical and "weekly_rosters/" not in source:
            return pd.DataFrame(), (
                "Historical weekly roster unavailable"
            )

        roster = roster.sort_values("week")

    elif historical:
        return pd.DataFrame(), (
            "Undated roster excluded from historical test"
        )

    id_col = next(
        (
            c for c in [
                "gsis_id",
                "player_id",
                "gsis_player_id"
            ]
            if c in roster.columns
        ),
        None
    )

    if id_col:
        roster = roster[
            roster[id_col].notna()
        ].copy()

        roster = roster.drop_duplicates(
            id_col,
            keep="last"
        )

        roster["player_id"] = roster[id_col]

    return roster, source


def roster_lookup(season, week, historical=False):

    roster, source = roster_snapshot(
        season,
        week,
        historical
    )

    result = {}

    if (
        not roster.empty and
        "player_id" in roster.columns
    ):
        for row in roster.to_dict("records"):
            result[row["player_id"]] = {
                "status": str(
                    row.get("status", "Unknown")
                ).upper(),
                "team": row.get("team")
            }

    return result, source


# ============================================================
# PLAYER SUMMARIES
# ============================================================

def summarize_players(history):

    if history.empty:
        return pd.DataFrame()

    history = history.sort_values("week")

    summary = history.groupby(
        "player_id",
        as_index=False
    ).agg(
        Player=("player_display_name", "last"),
        Team=("team", "last"),
        Position=("position", "last"),
        Games=("week", "nunique"),
        Last_Week=("week", "max"),
        Touchdowns=("touchdowns", "sum"),
        TD_Games=("scored_td", "sum"),
        Two_TD_Games=("scored_2", "sum"),
        Three_TD_Games=("scored_3", "sum"),
        Carries=("carries", "sum"),
        Targets=("targets", "sum"),
        Opportunities=("opportunities", "sum")
    )

    summary["TD Frequency %"] = (
        100 * summary["TD_Games"] /
        summary["Games"]
    )

    summary["Opportunities/Game"] = (
        summary["Opportunities"] /
        summary["Games"]
    )

    return summary


# ============================================================
# TEAM SCORING PROJECTIONS
# ============================================================

def team_projections(schedule, week, use_market=True):

    prior = schedule[
        (schedule["week"] < week) &
        schedule["home_score"].notna() &
        schedule["away_score"].notna()
    ]

    current = schedule[
        schedule["week"] == week
    ]

    home = prior[
        ["home_team", "home_score", "away_score"]
    ].copy()

    home.columns = [
        "Team", "Points", "Allowed"
    ]

    away = prior[
        ["away_team", "away_score", "home_score"]
    ].copy()

    away.columns = [
        "Team", "Points", "Allowed"
    ]

    hist = pd.concat(
        [home, away],
        ignore_index=True
    )

    league_mean = (
        hist["Points"].mean()
        if not hist.empty else 22.5
    )

    stats = hist.groupby("Team").agg(
        Points=("Points", "mean"),
        Allowed=("Allowed", "mean")
    ).to_dict("index")

    rows = []

    for game in current.to_dict("records"):

        home_team = game["home_team"]
        away_team = game["away_team"]

        total = game.get("total_line", np.nan)
        spread = game.get("spread_line", np.nan)

        for team, opponent, location in [
            (home_team, away_team, "Home"),
            (away_team, home_team, "Away")
        ]:

            own = stats.get(
                team,
                {
                    "Points": league_mean,
                    "Allowed": league_mean
                }
            )

            opp = stats.get(
                opponent,
                {
                    "Points": league_mean,
                    "Allowed": league_mean
                }
            )

            historical = (
                own["Points"] * 0.6 +
                opp["Allowed"] * 0.4
            )

            market = np.nan

            if (
                use_market and
                pd.notna(total) and
                pd.notna(spread)
            ):
                sign = 1 if location == "Home" else -1
                market = (total + sign * spread) / 2

            projection = (
                historical * 0.45 + market * 0.55
                if pd.notna(market)
                else historical
            )

            rows.append({
                "Team": team,
                "Opponent": opponent,
                "Location": location,
                "Historical Points/Game": own["Points"],
                "Points Allowed/Game": own["Allowed"],
                "Opponent Points Allowed/Game": opp["Allowed"],
                "Market Implied Points": market,
                "Projected Points": projection,
                "Game Total": total,
                "Spread": spread,
                "Source": (
                    "Market + Historical"
                    if pd.notna(market)
                    else "Historical"
                )
            })

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            "Projected Points",
            ascending=False
        )

    return result


# ============================================================
# CORE PREDICTION CONTEXT
# ============================================================

def make_context(history, plays, pbp, window):

    cutoff = int(history["week"].max())

    plays = plays[
        plays["week"] <= cutoff
    ].copy()

    pbp = pbp[
        pbp["week"] <= cutoff
    ].copy()

    recent = history[
        history["week"] > cutoff - window
    ].copy()

    recent_plays = plays[
        plays["week"] > cutoff - window
    ].copy()

    summary = summarize_players(history)

    metadata = summary[
        ["player_id", "Position"]
    ]

    tagged = plays.merge(
        metadata,
        on="player_id",
        how="left"
    )

    conversion = tagged.groupby(
        ["Position", "zone", "kind"]
    )["td"].agg(["sum", "count"]).to_dict("index")

    global_conversion = plays.groupby(
        ["zone", "kind"]
    )["td"].agg(["sum", "count"]).to_dict("index")

    defense_games = pbp[
        pbp["defteam"].notna()
    ].groupby("defteam")["game_id"].nunique().to_dict()

    defense_tds = tagged.groupby(
        ["defteam", "Position"]
    )["td"].sum().to_dict()

    league_tds = tagged.groupby(
        "Position"
    )["td"].sum().to_dict()

    team_recent = recent_plays.groupby(
        "posteam"
    )[
        ["opportunity", "red_zone", "goal_line"]
    ].sum().to_dict("index")

    return {
        "cutoff": cutoff,
        "window": window,
        "summary": summary,
        "history": {
            k: v for k, v in history.groupby("player_id")
        },
        "recent": {
            k: v for k, v in recent.groupby("player_id")
        },
        "plays": {
            k: v for k, v in plays.groupby("player_id")
        },
        "recent_plays": {
            k: v for k, v in recent_plays.groupby("player_id")
        },
        "conversion": conversion,
        "global_conversion": global_conversion,
        "defense_games": defense_games,
        "defense_tds": defense_tds,
        "league_tds": league_tds,
        "team_recent": team_recent
    }


def conversion_rate(context, position, zone, kind):

    default = {
        "Outside": 0.015,
        "Red Zone": 0.08,
        "Goal Line": 0.30
    }[zone]

    global_stats = context[
        "global_conversion"
    ].get(
        (zone, kind),
        {"sum": 0, "count": 0}
    )

    global_rate = (
        global_stats["sum"] + 30 * default
    ) / (
        global_stats["count"] + 30
    )

    position_stats = context[
        "conversion"
    ].get(
        (position, zone, kind),
        {"sum": 0, "count": 0}
    )

    return (
        position_stats["sum"] + 30 * global_rate
    ) / (
        position_stats["count"] + 30
    )


# ============================================================
# INDIVIDUAL PLAYER MODELS
# ============================================================

def predict_player(context, player_id, opponent):

    hist = context["history"].get(player_id)

    if hist is None or hist.empty:
        return None

    recent = context["recent"].get(
        player_id,
        hist.iloc[0:0]
    )

    plays = context["plays"].get(
        player_id,
        pd.DataFrame()
    )

    recent_plays = context["recent_plays"].get(
        player_id,
        pd.DataFrame()
    )

    latest = hist.iloc[-1]

    name = latest["player_display_name"]
    team = latest["team"]
    position = latest["position"]

    games = hist["week"].nunique()
    recent_games = recent["week"].nunique()

    td_games = hist["scored_td"].sum()
    recent_td_games = recent["scored_td"].sum()

    baseline = (
        td_games + 1
    ) / (
        games + 4
    )

    recent_rate = (
        recent_td_games + 4 * baseline
    ) / (
        recent_games + 4
    )

    v6 = (
        0.65 * baseline +
        0.35 * recent_rate
    )

    expected_tds = 0

    for zone in [
        "Outside",
        "Red Zone",
        "Goal Line"
    ]:

        for kind in ["Carry", "Target"]:

            season_count = 0
            recent_count = 0

            if not plays.empty:
                season_count = len(
                    plays[
                        (plays["zone"] == zone) &
                        (plays["kind"] == kind)
                    ]
                )

            if not recent_plays.empty:
                recent_count = len(
                    recent_plays[
                        (recent_plays["zone"] == zone) &
                        (recent_plays["kind"] == kind)
                    ]
                )

            season_usage = season_count / max(games, 1)

            recent_usage = (
                recent_count + 4 * season_usage
            ) / (
                recent_games + 4
            )

            projected_usage = (
                season_usage * 0.60 +
                recent_usage * 0.40
            )

            expected_tds += (
                projected_usage *
                conversion_rate(
                    context,
                    position,
                    zone,
                    kind
                )
            )

    total_defense_games = sum(
        context["defense_games"].values()
    )

    league_rate = (
        context["league_tds"].get(position, 0) /
        max(total_defense_games, 1)
    )

    opponent_games = context[
        "defense_games"
    ].get(opponent, 0)

    opponent_tds = context[
        "defense_tds"
    ].get((opponent, position), 0)

    opponent_rate = (
        opponent_tds + 6 * league_rate
    ) / (
        opponent_games + 6
    )

    defense_factor = (
        np.clip(
            opponent_rate / league_rate,
            0.75,
            1.25
        )
        if league_rate > 0 else 1
    )

    expected_tds *= defense_factor

    usage = (
        1 - math.exp(-expected_tds)
        if not plays.empty
        else baseline
    )

    rz = 0
    goal = 0
    recent_opps = 0

    if not recent_plays.empty:

        own = recent_plays[
            recent_plays["posteam"] == team
        ]

        rz = int(own["red_zone"].sum())
        goal = int(own["goal_line"].sum())
        recent_opps = len(own)

    totals = context["team_recent"].get(
        team,
        {
            "opportunity": 0,
            "red_zone": 0,
            "goal_line": 0
        }
    )

    opportunity_share = (
        recent_opps /
        max(totals["opportunity"], 1)
    )

    rz_share = (
        rz /
        max(totals["red_zone"], 1)
    )

    goal_share = (
        goal /
        max(totals["goal_line"], 1)
    )

    share_factor = np.clip(
        1 + 0.15 * (
            rz_share - opportunity_share
        ),
        0.90,
        1.10
    )

    usage = clip_probability(
        usage * share_factor
    )

    v7_weight = (
        0.45 * games / (games + 4)
        if not plays.empty else 0
    )

    v7 = (
        baseline * (1 - v7_weight) +
        usage * v7_weight
    )

    season_opps = (
        hist["opportunities"].sum() /
        max(games, 1)
    )

    recent_opps_game = (
        recent["opportunities"].sum() /
        max(recent_games, 1)
    )

    workload_change = (
        recent_opps_game / season_opps - 1
        if season_opps > 0 else 0
    )

    workload_factor = np.clip(
        1 + workload_change * 0.35,
        0.70,
        1.30
    )

    workload_model = (
        1 - math.exp(
            math.log(1 - clip_probability(v7)) *
            workload_factor
        )
    )

    consensus = np.mean(
        [baseline, v6, v7, usage]
    )

    weighted = (
        0.50 * usage +
        0.30 * v7 +
        0.10 * v6 +
        0.10 * baseline
    )

    model_values = [
        baseline,
        v6,
        v7,
        usage,
        workload_model
    ]

    spread = max(model_values) - min(model_values)

    agreement = (
        "High" if spread <= 0.05
        else "Moderate" if spread <= 0.12
        else "Low"
    )

    return {
        "player_id": player_id,
        "Player": name,
        "Team": team,
        "Position": position,
        "Opponent": opponent,
        "Games": int(games),
        "Last Week": int(hist["week"].max()),
        "Touchdowns": int(hist["touchdowns"].sum()),
        "Recent Games": int(recent_games),
        "Season Probability": clip_probability(baseline),
        "V6 Probability": clip_probability(v6),
        "V7 Probability": clip_probability(v7),
        "Usage Probability": clip_probability(usage),
        "Consensus Probability": clip_probability(consensus),
        "Weighted Consensus": clip_probability(weighted),
        "Workload Model": clip_probability(workload_model),
        "Adaptive Consensus": clip_probability(weighted),
        "Adaptive Calibrated": clip_probability(weighted),
        "TD Frequency %": 100 * td_games / max(games, 1),
        "Recent TD Frequency %": (
            100 * recent_td_games / max(recent_games, 1)
        ),
        "Season Opportunities/Game": season_opps,
        "Recent Opportunities/Game": recent_opps_game,
        "Recent Carries/Game": (
            recent["carries"].sum() / max(recent_games, 1)
        ),
        "Recent Targets/Game": (
            recent["targets"].sum() / max(recent_games, 1)
        ),
        "Workload Change %": 100 * workload_change,
        "Red Zone Opportunities": rz,
        "Goal Line Opportunities": goal,
        "Opportunity Share %": 100 * opportunity_share,
        "Red Zone Share %": 100 * rz_share,
        "Goal Line Share %": 100 * goal_share,
        "Defense Factor": float(defense_factor),
        "Opponent Position TDs/Game": opponent_rate,
        "Expected TDs": expected_tds,
        "Model Spread": spread,
        "Model Agreement": agreement,
        "Historical 2+ TD Rate %": (
            100 * hist["scored_2"].mean()
        ),
        "Historical 3+ TD Rate %": (
            100 * hist["scored_3"].mean()
        )
    }


# ============================================================
# ADAPTIVE WEIGHTING
# ============================================================

def learn_weights(training):

    if training.empty or len(training) < 200:
        return {
            "Weighted Consensus": 1.0
        }

    scores = {}

    for model in BASE_MODELS:

        if model not in training.columns:
            continue

        valid = training[
            ["Actual", model]
        ].dropna()

        if len(valid) < 100:
            continue

        scores[model] = float(
            np.mean(
                (valid[model] - valid["Actual"]) ** 2
            )
        )

    if not scores:
        return {
            "Weighted Consensus": 1.0
        }

    best = min(scores.values())

    weights = {
        model: math.exp(
            -80 * (score - best)
        )
        for model, score in scores.items()
    }

    total = sum(weights.values())

    return {
        model: weight / total
        for model, weight in weights.items()
    }


def apply_adaptive(df, training):

    df = df.copy()

    if df.empty:
        return df

    global_weights = learn_weights(training)

    df["Adaptive Consensus"] = sum(
        df[model] * weight
        for model, weight in global_weights.items()
    )

    if not training.empty:

        for position in df["Position"].unique():

            sample = training[
                training["Position"] == position
            ]

            if len(sample) < 300:
                continue

            weights = learn_weights(sample)

            mask = df["Position"] == position

            position_estimate = sum(
                df.loc[mask, model] * weight
                for model, weight in weights.items()
            )

            df.loc[mask, "Adaptive Consensus"] = (
                0.5 * df.loc[mask, "Adaptive Consensus"] +
                0.5 * position_estimate
            )

    df["Adaptive Calibrated"] = df[
        "Adaptive Consensus"
    ]

    return df


# ============================================================
# PROBABILITY CALIBRATION
# ============================================================

def calibrate_value(
    probability,
    training,
    model,
    actual_col="Actual",
    position=None,
    bins=10
):

    p = clip_probability(probability)

    if training.empty:
        return p

    if model not in training.columns:
        return p

    if actual_col not in training.columns:
        return p

    data = training[
        [model, actual_col, "Position"]
    ].dropna()

    if len(data) < 200:
        return p

    low = math.floor(p * bins) / bins
    high = min(1, low + 1 / bins)

    band = data[
        (data[model] >= low) &
        (data[model] < high)
    ]

    if len(band) >= 30:

        global_adjusted = (
            band[actual_col].sum() + 50 * p
        ) / (
            len(band) + 50
        )

    else:

        global_adjusted = p

    if position is not None:

        position_band = band[
            band["Position"] == position
        ]

        if len(position_band) >= 30:

            global_adjusted = (
                position_band[actual_col].sum() +
                60 * global_adjusted
            ) / (
                len(position_band) + 60
            )

    return clip_probability(global_adjusted)


def apply_calibration(df, training):

    df = df.copy()

    if df.empty:
        return df

    df["Adaptive Calibrated"] = [
        calibrate_value(
            row["Adaptive Consensus"],
            training,
            "Adaptive Consensus",
            position=row["Position"]
        )
        for row in df.to_dict("records")
    ]

    return df


# ============================================================
# WEEKLY PREDICTION ENGINE
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def raw_week_predictions(
    season,
    week,
    window=4,
    minimum=3,
    require_recent=True,
    roster_filter=True,
    historical=False
):

    players = load_players(season)
    schedule = load_schedule(season)
    pbp = load_pbp(season)
    plays = build_opportunities(season)

    history = players[
        players["week"] < week
    ].copy()

    if history.empty:
        return pd.DataFrame()

    cutoff = int(history["week"].max())

    context = make_context(
        history,
        plays,
        pbp,
        window
    )

    games = schedule[
        schedule["week"] == week
    ]

    opponents = {}
    game_ids = {}

    for game in games.to_dict("records"):

        home = game["home_team"]
        away = game["away_team"]

        opponents[home] = away
        opponents[away] = home

        game_ids[home] = game["game_id"]
        game_ids[away] = game["game_id"]

    rosters, source = roster_lookup(
        season,
        week,
        historical
    )

    rows = []

    for player in context["summary"].to_dict("records"):

        if player["Games"] < minimum:
            continue

        if (
            require_recent and
            player["Last_Week"] < cutoff - 1
        ):
            continue

        pid = player["player_id"]

        roster = rosters.get(
            pid,
            {
                "status": "UNKNOWN",
                "team": None
            }
        )

        status = roster["status"]

        if (
            roster_filter and
            status in UNAVAILABLE_STATUSES
        ):
            continue

        team = player["Team"]

        roster_team = roster.get("team")

        if (
            roster_team in opponents and
            status == "ACT"
        ):
            team = roster_team

        if team not in opponents:
            continue

        row = predict_player(
            context,
            pid,
            opponents[team]
        )

        if row is None:
            continue

        row["Team"] = team
        row["Roster Status"] = status
        row["Game ID"] = game_ids[team]
        row["Season"] = season
        row["Week"] = week

        rows.append(row)

    result = pd.DataFrame(rows)

    if result.empty:
        return result

    projections = team_projections(
        schedule,
        week,
        use_market=not historical
    )

    if not projections.empty:

        points = projections.set_index(
            "Team"
        )["Projected Points"].to_dict()

        result["Projected Team Points"] = (
            result["Team"].map(points).fillna(22.5)
        )

    else:

        result["Projected Team Points"] = 22.5

    first = first_touchdowns(season)

    first = first[
        first["week"] < week
    ]

    counts = first.groupby(
        "player_id"
    ).size().to_dict()

    result["First TD Count"] = (
        result["player_id"].map(counts).fillna(0)
    )

    result["Roster Source"] = source

    return result


# ============================================================
# FIRST AND MULTIPLE TOUCHDOWN MODELS
# ============================================================

def add_market_probabilities(
    df,
    model,
    first_coverage=0.85
):

    df = df.copy()

    if df.empty:
        return df

    df["ATD"] = df[model].clip(
        0.0001,
        0.9999
    )

    df["2+ TD"] = df["ATD"].map(
        lambda p: poisson_tail(p, 2)
    )

    df["3+ TD"] = df["ATD"].map(
        lambda p: poisson_tail(p, 3)
    )

    # Alternative multi-touchdown estimate.
    # Historical conditional frequency is shrunk
    # toward the Poisson estimate.

    observed_atd = (
        df["TD Frequency %"] / 100
    )

    for threshold in [2, 3]:

        market = f"{threshold}+ TD"

        historical = (
            df[f"Historical {threshold}+ TD Rate %"] / 100
        )

        conditional = np.divide(
            historical,
            observed_atd,
            out=np.zeros(len(df)),
            where=observed_atd > 0
        )

        alternative = df["ATD"] * conditional

        td_games = (
            observed_atd * df["Games"]
        )

        weight = (
            td_games / (td_games + 15)
        )

        df[market + " Hybrid"] = (
            df[market] * (1 - weight) +
            alternative * weight
        ).clip(0, 1)

    df["3+ TD Hybrid"] = np.minimum(
        df["3+ TD Hybrid"],
        df["2+ TD Hybrid"]
    )

    # First touchdown scoring intensity.

    intensity = -np.log(
        1 - df["ATD"]
    )

    first_rate = (
        df["First TD Count"] + 0.5
    ) / (
        df["Games"] + 8
    )

    team_factor = (
        df["Projected Team Points"] / 22.5
    ).clip(0.65, 1.45)

    df["First Weight"] = (
        0.75 * intensity +
        0.25 * first_rate * 4
    ) * team_factor

    denominator = df.groupby(
        "Game ID"
    )["First Weight"].transform("sum")

    df["First TD"] = (
        first_coverage *
        df["First Weight"] /
        denominator.replace(0, np.nan)
    ).fillna(0)

    # A first touchdown is also an anytime touchdown.

    df["First TD"] = np.minimum(
        df["First TD"],
        df["ATD"]
    )

    return df


# ============================================================
# HISTORICAL BACKTESTING
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def season_backtest(
    season,
    positions,
    minimum,
    window,
    require_recent,
    population
):

    players = load_players(season)
    schedule = load_schedule(season)

    first = first_touchdowns(season)

    first_lookup = first.set_index(
        "game_id"
    )["player_id"].to_dict()

    completed = schedule[
        schedule["home_score"].notna() &
        schedule["away_score"].notna()
    ]

    completed_ids = set(
        completed["game_id"]
    )

    all_results = []

    last_week = int(players["week"].max())

    for week in range(2, last_week + 1):

        predicted = raw_week_predictions(
            season,
            week,
            window,
            minimum,
            require_recent,
            True,
            True
        )

        if predicted.empty:
            continue

        predicted = predicted[
            predicted["Game ID"].isin(completed_ids)
        ].copy()

        if predicted.empty:
            continue

        actual = players[
            players["week"] == week
        ].groupby("player_id")[
            "touchdowns"
        ].sum().to_dict()

        predicted["Participated"] = (
            predicted["player_id"].isin(actual)
        )

        predicted["Actual TDs"] = (
            predicted["player_id"].map(actual).fillna(0)
        )

        predicted["Actual"] = (
            predicted["Actual TDs"] >= 1
        ).astype(int)

        predicted["Actual 2+"] = (
            predicted["Actual TDs"] >= 2
        ).astype(int)

        predicted["Actual 3+"] = (
            predicted["Actual TDs"] >= 3
        ).astype(int)

        predicted["Actual First"] = [
            int(
                first_lookup.get(game_id) == pid
            )
            for game_id, pid in zip(
                predicted["Game ID"],
                predicted["player_id"]
            )
        ]

        predicted["Fixed Probability"] = 0.25

        predicted["Evaluation Eligible"] = (
            predicted["Position"].isin(positions)
        )

        if population == "Recorded Participants":

            predicted["Evaluation Eligible"] &= (
                predicted["Participated"]
            )

        all_results.append(predicted)

    if not all_results:
        return pd.DataFrame()

    return pd.concat(
        all_results,
        ignore_index=True
    )


def walk_forward_models(raw):

    if raw.empty:
        return raw

    raw = raw.sort_values(
        ["Season", "Week"]
    ).copy()

    previous = []
    completed = []

    for _, current in raw.groupby(
        ["Season", "Week"],
        sort=True
    ):

        training = (
            pd.concat(previous, ignore_index=True)
            if previous else pd.DataFrame()
        )

        if not training.empty:
            training = training[
                training["Evaluation Eligible"]
            ]

        current = apply_adaptive(
            current,
            training
        )

        current = apply_calibration(
            current,
            training
        )

        current["Calibration Training Rows"] = len(
            training
        )

        # Learn the historical share of first TDs
        # captured by the modeled player population.

        coverage = 0.85

        if not training.empty:

            prior_games = training.groupby(
                "Game ID"
            )["Actual First"].sum()

            coverage = (
                prior_games.clip(0, 1).sum() + 17
            ) / (
                len(prior_games) + 20
            )

            coverage = float(
                np.clip(coverage, 0.05, 0.99)
            )

        for model in MODELS:

            market_df = add_market_probabilities(
                current,
                model,
                coverage
            )

            for market in [
                "First TD",
                "2+ TD",
                "3+ TD",
                "2+ TD Hybrid",
                "3+ TD Hybrid"
            ]:

                current[
                    model + " | " + market
                ] = market_df[market]

        completed.append(current)
        previous.append(current)

    return pd.concat(
        completed,
        ignore_index=True
    )


@st.cache_data(ttl=3600, show_spinner=False)
def automatic_training(
    season,
    week,
    window,
    minimum,
    require_recent
):

    frames = []

    for year in [season - 2, season - 1, season]:

        if year < 2018:
            continue

        try:

            data = season_backtest(
                year,
                tuple(POSITIONS),
                minimum,
                window,
                require_recent,
                "Pregame Eligible Players"
            )

            if data.empty:
                continue

            if year == season:

                data = data[
                    data["Week"] < week
                ]

            if not data.empty:
                frames.append(data)

        except Exception:
            continue

    if not frames:
        return pd.DataFrame()

    raw = pd.concat(
        frames,
        ignore_index=True
    )

    trained = walk_forward_models(raw)

    return trained[
        trained["Evaluation Eligible"]
    ].copy()


# ============================================================
# LIVE WEEKLY MODEL
# ============================================================

def weekly_predictions(
    season,
    week,
    model,
    window,
    minimum,
    require_recent,
    roster_filter
):

    latest_week = int(
        load_players(season)["week"].max()
    )

    historical = week <= latest_week

    df = raw_week_predictions(
        season,
        week,
        window,
        minimum,
        require_recent,
        roster_filter,
        historical
    )

    if df.empty:
        return df

    training = pd.DataFrame()

    if model in [
        "Adaptive Consensus",
        "Adaptive Calibrated"
    ]:

        with st.spinner(
            "Preparing historical model weights and calibration..."
        ):

            training = automatic_training(
                season,
                week,
                window,
                minimum,
                require_recent
            )

        df = apply_adaptive(
            df,
            training
        )

        df = apply_calibration(
            df,
            training
        )

        if training.empty:

            st.warning(
                "Historical training unavailable. "
                "Using weighted consensus fallback."
            )

        else:

            st.caption(
                f"Adaptive training observations: "
                f"{len(training):,}. "
                "Only earlier weeks are included."
            )

    coverage = 0.85

    if not training.empty:

        games = training.groupby(
            "Game ID"
        )["Actual First"].sum()

        coverage = float(
            np.clip(
                (
                    games.clip(0, 1).sum() + 17
                ) / (
                    len(games) + 20
                ),
                0.05,
                0.99
            )
        )

    df = add_market_probabilities(
        df,
        model,
        coverage
    )

    df["Probability %"] = (
        df["ATD"] * 100
    )

    df["Fair Odds"] = df["ATD"].map(
        fair_odds
    )

    df["Matchup Grade"] = np.select(
        [
            df["Defense Factor"] >= 1.15,
            df["Defense Factor"] >= 1.05,
            df["Defense Factor"] >= 0.95,
            df["Defense Factor"] >= 0.85
        ],
        ["A", "B", "C", "D"],
        default="F"
    )

    df["Breakout Score"] = (
        df["ATD"] * 40 +
        df["Workload Change %"].clip(-50, 100) * 0.25 +
        df["Red Zone Share %"] * 0.20 +
        df["Goal Line Share %"] * 0.15
    )

    return df.sort_values(
        "ATD",
        ascending=False
    ).reset_index(drop=True)


# ============================================================
# METRICS AND MODEL EVALUATION
# ============================================================

def market_actual_column(market):

    return {
        "Anytime TD": "Actual",
        "First TD": "Actual First",
        "2+ TD": "Actual 2+",
        "3+ TD": "Actual 3+"
    }[market]


def market_model_column(model, market):

    if market == "Anytime TD":
        return model

    return model + " | " + market


def evaluate_models(df, market="Anytime TD"):

    actual_col = market_actual_column(market)

    rows = []

    models = MODELS.copy()

    if market == "Anytime TD":
        models.append("Fixed Probability")

    for model in models:

        column = market_model_column(
            model,
            market
        )

        if column not in df.columns:
            continue

        valid = df[
            [actual_col, column]
        ].dropna()

        if valid.empty:
            continue

        y = valid[actual_col]
        p = valid[column]

        rows.append({
            "Model": model,
            "Brier Score": np.mean((p - y) ** 2),
            "Log Loss": log_loss(y, p),
            "Average Prediction %": p.mean() * 100,
            "Actual TD Rate %": y.mean() * 100,
            "Bias (pp)": (p.mean() - y.mean()) * 100,
            "Observations": len(valid)
        })

        if market in ["2+ TD", "3+ TD"]:

            hybrid = column + " Hybrid"

            if hybrid in df.columns:

                hp = df[hybrid]

                rows.append({
                    "Model": model + " Hybrid",
                    "Brier Score": np.mean((hp - df[actual_col]) ** 2),
                    "Log Loss": log_loss(df[actual_col], hp),
                    "Average Prediction %": hp.mean() * 100,
                    "Actual TD Rate %": df[actual_col].mean() * 100,
                    "Bias (pp)": (
                        hp.mean() - df[actual_col].mean()
                    ) * 100,
                    "Observations": len(df)
                })

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            "Brier Score"
        ).reset_index(drop=True)

    return result


def reliability_table(df, prediction, actual, bins=10):

    data = df[
        [prediction, actual]
    ].dropna().copy()

    data["Probability Band"] = pd.cut(
        data[prediction],
        bins=np.linspace(0, 1, bins + 1),
        include_lowest=True
    )

    result = data.groupby(
        "Probability Band",
        observed=True
    ).agg(
        Observations=(actual, "size"),
        Predicted=(prediction, "mean"),
        Actual=(actual, "mean")
    ).reset_index()

    result["Probability Band"] = (
        result["Probability Band"].astype(str)
    )

    result["Predicted %"] = (
        result.pop("Predicted") * 100
    )

    result["Actual %"] = (
        result.pop("Actual") * 100
    )

    result["Calibration Error (pp)"] = abs(
        result["Predicted %"] -
        result["Actual %"]
    )

    return result


# ============================================================
# PREDICTION TRACKER
# ============================================================

TRACKER_COLUMNS = [
    "Season",
    "Week",
    "Player",
    "Team",
    "Model",
    "Market",
    "Probability",
    "Sportsbook Odds",
    "Outcome",
    "Recorded At",
    "Pregame Verified",
    "player_id",
    "Game ID"
]


def game_kickoff(game):

    date = game.get("gameday")
    time = game.get("gametime")

    if pd.isna(date) or pd.isna(time):
        return None

    try:

        timestamp = pd.Timestamp(
            f"{date} {time}"
        )

        return timestamp.tz_localize(
            "America/New_York"
        ).tz_convert("UTC")

    except Exception:
        return None


def make_prediction(
    season,
    week,
    player,
    team,
    model,
    market,
    probability,
    odds=None,
    player_id=None,
    game_id=None
):

    schedule = load_schedule(season)

    games = schedule[
        (schedule["week"] == week) &
        (
            (schedule["home_team"] == team) |
            (schedule["away_team"] == team)
        )
    ]

    recorded = datetime.now(
        timezone.utc
    )

    pregame = False

    if not games.empty:

        game = games.iloc[0].to_dict()

        game_id = game.get(
            "game_id",
            game_id
        )

        kickoff = game_kickoff(game)

        if kickoff is not None:

            pregame = (
                pd.Timestamp(recorded) < kickoff and
                pd.isna(game.get("home_score")) and
                pd.isna(game.get("away_score"))
            )

    return {
        "Season": int(season),
        "Week": int(week),
        "Player": player,
        "Team": team,
        "Model": model,
        "Market": market,
        "Probability": float(probability),
        "Sportsbook Odds": odds,
        "Outcome": "Pending",
        "Recorded At": recorded.isoformat(),
        "Pregame Verified": bool(pregame),
        "player_id": player_id,
        "Game ID": game_id
    }


def append_predictions(records):

    existing = st.session_state.predictions

    keys = {
        (
            r.get("Season"),
            r.get("Week"),
            r.get("Player"),
            r.get("Team"),
            r.get("Model"),
            r.get("Market")
        )
        for r in existing
    }

    added = 0

    for record in records:

        key = (
            record["Season"],
            record["Week"],
            record["Player"],
            record["Team"],
            record["Model"],
            record["Market"]
        )

        if key in keys:
            continue

        existing.append(record)
        keys.add(key)
        added += 1

    st.session_state.predictions = existing

    return added


def grade_predictions(records):

    graded = 0

    for record in records:

        if record.get("Outcome") != "Pending":
            continue

        try:

            season = int(record["Season"])
            week = int(record["Week"])

            players = load_players(season)
            schedule = load_schedule(season)

            team = normalize_team(
                record["Team"]
            )

            games = schedule[
                (schedule["week"] == week) &
                (
                    (schedule["home_team"] == team) |
                    (schedule["away_team"] == team)
                ) &
                schedule["home_score"].notna() &
                schedule["away_score"].notna()
            ]

            if games.empty:
                continue

            game_id = games.iloc[0]["game_id"]

            actual = players[
                (players["week"] == week) &
                (players["team"] == team)
            ].copy()

            pid = record.get("player_id")

            if pid and pd.notna(pid):

                actual = actual[
                    actual["player_id"] == pid
                ]

            else:

                actual = actual[
                    actual["player_display_name"].map(
                        normalize_name
                    ) == normalize_name(
                        record["Player"]
                    )
                ]

            if actual.empty:
                continue

            touchdowns = actual["touchdowns"].sum()

            market = record["Market"]

            if market == "Anytime TD":
                success = touchdowns >= 1

            elif market == "2+ TD":
                success = touchdowns >= 2

            elif market == "3+ TD":
                success = touchdowns >= 3

            elif market == "First TD":

                first = first_touchdowns(season)

                first = first[
                    first["game_id"] == game_id
                ]

                if first.empty:

                    pbp = load_pbp(season)

                    if not (
                        pbp["game_id"] == game_id
                    ).any():
                        continue

                    success = False

                else:

                    success = (
                        first.iloc[0]["player_id"] ==
                        actual.iloc[0]["player_id"]
                    )

            else:
                continue

            record["Outcome"] = (
                "Scored" if success else "Did Not Score"
            )

            graded += 1

        except Exception:
            continue

    return records, graded


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🏈 TD Edge Analytics")
st.sidebar.caption(f"Version {VERSION}")

current_year = datetime.now().year

season = st.sidebar.selectbox(
    "NFL Season",
    list(range(current_year, 2017, -1))
)

page = st.sidebar.radio(
    "Navigation",
    PAGES
)

st.sidebar.divider()

st.sidebar.caption(
    "Data source: nflverse"
)

st.sidebar.caption(
    "Statistical research estimates. "
    "Not guaranteed outcomes."
)

if st.sidebar.button("Refresh NFL Data"):

    st.cache_data.clear()
    st.rerun()


# ============================================================
# INITIAL DATA
# ============================================================

try:

    with st.spinner("Loading NFL data..."):

        players = load_players(season)
        schedule = load_schedule(season)

except Exception as error:

    st.error(
        f"Unable to load NFL data: {error}"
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

weeks = sorted(
    schedule["week"].astype(int).unique()
)

upcoming = schedule[
    schedule["home_score"].isna() |
    schedule["away_score"].isna()
]

default_week = (
    int(upcoming["week"].min())
    if not upcoming.empty
    else weeks[-1]
)

summary = summarize_players(players)

# ============================================================
# SHARED PAGE CONTROLS
# ============================================================

def prediction_controls():

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        week = st.selectbox(
            "NFL Week",
            weeks,
            index=weeks.index(default_week)
        )

    with c2:

        model = st.selectbox(
            "Prediction Model",
            MODELS,
            index=2
        )

    with c3:

        window = st.slider(
            "Recent Weeks",
            2, 8, 4
        )

    with c4:

        minimum = st.slider(
            "Minimum Games",
            1, 10, 3
        )

    positions = st.multiselect(
        "Eligible Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"]
    )

    require_recent = st.checkbox(
        "Exclude players absent from the last two data weeks",
        value=True
    )

    roster_filter = st.checkbox(
        "Exclude known unavailable roster statuses",
        value=True
    )

    st.caption(
        "Unknown roster statuses remain eligible. "
        "Official game-day active lists must be confirmed separately."
    )

    return (
        week,
        model,
        window,
        minimum,
        positions,
        require_recent,
        roster_filter
    )


def game_filter(df):

    if df.empty:
        return df

    games = sorted(
        df["Game ID"].unique()
    )

    choice = st.selectbox(
        "Filter Game",
        ["All Games"] + games
    )

    if choice != "All Games":

        df = df[
            df["Game ID"] == choice
        ]

    return df


def odds_comparison(df, market="Anytime TD"):

    st.subheader("Sportsbook Odds Comparison")

    st.caption(
        "Enter American odds manually. "
        "Estimated EV depends on model accuracy "
        "and is not evidence of profitability."
    )

    probability_col = (
        "ATD" if market == "Anytime TD"
        else market
    )

    editable = df[
        [
            "Player",
            "Team",
            probability_col
        ]
    ].copy()

    editable = editable.rename(
        columns={
            probability_col: "Model Probability"
        }
    )

    editable["Sportsbook Odds"] = np.nan

    edited = st.data_editor(
        editable,
        disabled=[
            "Player",
            "Team",
            "Model Probability"
        ],
        column_config={
            "Model Probability": st.column_config.NumberColumn(
                format="%.4f"
            ),
            "Sportsbook Odds": st.column_config.NumberColumn(
                step=1
            )
        },
        hide_index=True,
        use_container_width=True,
        height=450,
        key=f"odds_{page}_{market}"
    )

    valid = edited[
        edited["Sportsbook Odds"].notna()
    ].copy()

    valid = valid[
        valid["Sportsbook Odds"].abs() >= 100
    ]

    if valid.empty:
        return

    valid["Fair Odds"] = valid[
        "Model Probability"
    ].map(fair_odds)

    valid["Implied Probability"] = valid[
        "Sportsbook Odds"
    ].map(implied_probability)

    valid["Edge (pp)"] = 100 * (
        valid["Model Probability"] -
        valid["Implied Probability"]
    )

    valid["Estimated EV %"] = [
        100 * expected_value(p, o)
        for p, o in zip(
            valid["Model Probability"],
            valid["Sportsbook Odds"]
        )
    ]

    valid["Model Probability %"] = (
        valid.pop("Model Probability") * 100
    )

    valid["Implied Probability %"] = (
        valid.pop("Implied Probability") * 100
    )

    valid = valid.sort_values(
        "Estimated EV %",
        ascending=False
    )

    show_table(valid.round(2), height=350)

    export_csv(
        valid,
        "td_edge_odds_comparison.csv",
        f"odds_export_{page}"
    )


def bulk_save(df, week, model, market):

    st.subheader("Bulk Prediction Recording")

    st.caption(
        "Records the displayed model probabilities. "
        "Odds are left blank unless entered separately."
    )

    limit = st.number_input(
        "Number of displayed players to record",
        min_value=1,
        max_value=max(1, len(df)),
        value=min(25, max(1, len(df))),
        key=f"bulk_limit_{page}"
    )

    if st.button(
        "Save Predictions to Tracker",
        key=f"bulk_save_{page}"
    ):

        probability_col = (
            "ATD" if market == "Anytime TD"
            else market
        )

        records = []

        for row in df.head(limit).to_dict("records"):

            records.append(
                make_prediction(
                    season,
                    week,
                    row["Player"],
                    row["Team"],
                    model,
                    market,
                    row[probability_col],
                    None,
                    row["player_id"],
                    row["Game ID"]
                )
            )

        added = append_predictions(records)

        st.success(
            f"Saved {added} new predictions."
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
        adaptive modeling, probability calibration
        and prediction validation.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("NFL Season", season)
    c2.metric("Latest Data Week", latest_week)
    c3.metric("Players Tracked", len(summary))
    c4.metric(
        "Total Touchdowns",
        int(players["touchdowns"].sum())
    )

    st.subheader("Advanced Research Platform")

    st.markdown(
        """
        - Nine selectable prediction models
        - Historical adaptive model weighting
        - Walk-forward probability calibration
        - Position-specific model evaluation
        - Anytime, first, two-plus and three-plus touchdown research
        - Alternative multiple-touchdown models
        - Historical first-touchdown coverage estimation
        - Workload trend and breakout analysis
        - Team scoring projections
        - Defensive matchup grades
        - Roster eligibility filtering
        - Bulk prediction recording
        - Pregame timestamp validation
        - Automatic completed-game grading
        - Manual sportsbook odds comparison
        - CSV prediction backups
        """
    )

    st.subheader("Season Touchdown Leaders")

    leaders = summary.sort_values(
        "Touchdowns",
        ascending=False
    ).head(20)

    st.bar_chart(
        leaders.set_index("Player")["Touchdowns"]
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
                "Opportunities/Game"
            ]
        ].round(2)
    )

    st.info(
        "Weighted Consensus is the default model. "
        "Adaptive Calibrated is experimental and "
        "requires historical training."
    )


# ============================================================
# NFL SCHEDULE
# ============================================================

elif page == "NFL Schedule":

    st.title("NFL Schedule")

    week = st.selectbox(
        "NFL Week",
        weeks,
        index=weeks.index(default_week)
    )

    data = schedule[
        schedule["week"] == week
    ].copy()

    columns = [
        "week",
        "gameday",
        "gametime",
        "away_team",
        "home_team",
        "away_score",
        "home_score",
        "spread_line",
        "total_line",
        "stadium"
    ]

    show_table(
        data[
            [c for c in columns if c in data.columns]
        ]
    )


# ============================================================
# PREDICTION RESEARCH PAGES
# ============================================================

elif page in [
    "Touchdown Probability Engine",
    "Game Matchup Research",
    "Weekly Leaderboard",
    "Best Value Leaderboard",
    "First Touchdown",
    "Multiple Touchdowns",
    "Model Agreement",
    "Workload Trends",
    "Breakout Detector",
    "Weekly Research Report"
]:

    st.title(page)

    (
        week,
        model,
        window,
        minimum,
        positions,
        require_recent,
        roster_filter
    ) = prediction_controls()

    try:

        with st.spinner(
            "Calculating weekly player probabilities..."
        ):

            df = weekly_predictions(
                season,
                week,
                model,
                window,
                minimum,
                require_recent,
                roster_filter
            )

    except Exception as error:

        st.error(
            f"Prediction engine error: {error}"
        )

        st.stop()

    if df.empty:

        st.warning(
            "No eligible players available."
        )

        st.stop()

    df = df[
        df["Position"].isin(positions)
    ].copy()

    if df.empty:

        st.warning(
            "No players match selected positions."
        )

        st.stop()

    if page in [
        "Touchdown Probability Engine",
        "Game Matchup Research",
        "First Touchdown",
        "Multiple Touchdowns"
    ]:

        df = game_filter(df)

    teams = st.multiselect(
        "Filter Teams",
        sorted(df["Team"].unique())
    )

    if teams:

        df = df[
            df["Team"].isin(teams)
        ]

    if df.empty:

        st.warning("No matching players.")

        st.stop()

    df = df.sort_values(
        "ATD",
        ascending=False
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Eligible Players", len(df))

    c2.metric(
        "Top ATD Player",
        df.iloc[0]["Player"]
    )

    c3.metric(
        "Highest ATD Probability",
        f"{df.iloc[0]['ATD']:.1%}"
    )

    common_columns = [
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
        "Matchup Grade",
        "Roster Status"
    ]

    if page == "Best Value Leaderboard":

        market = st.selectbox(
            "Touchdown Market",
            MARKETS
        )

        odds_comparison(df, market)

    elif page == "First Touchdown":

        st.caption(
            "First-touchdown probabilities use relative "
            "scoring intensity, historical first scorers "
            "and team scoring projections. "
            "Unallocated probability represents other "
            "scorers or no touchdown."
        )

        result = df.sort_values(
            "First TD",
            ascending=False
        ).copy()

        result["First TD Fair Odds"] = (
            result["First TD"].map(fair_odds)
        )

        result["First TD Probability %"] = (
            result["First TD"] * 100
        )

        show_table(
            result[
                [
                    "Player",
                    "Team",
                    "Opponent",
                    "Position",
                    "First TD Probability %",
                    "First TD Fair Odds",
                    "First TD Count",
                    "Probability %",
                    "Projected Team Points",
                    "Roster Status"
                ]
            ].round(2)
        )

        odds_comparison(
            result,
            "First TD"
        )

        bulk_save(
            result,
            week,
            model,
            "First TD"
        )

    elif page == "Multiple Touchdowns":

        market = st.selectbox(
            "Touchdown Market",
            ["2+ TD", "3+ TD"]
        )

        method = st.radio(
            "Multiple Touchdown Method",
            [
                "Poisson",
                "Historical Hybrid"
            ],
            horizontal=True
        )

        if method == "Historical Hybrid":

            df["2+ TD"] = df["2+ TD Hybrid"]
            df["3+ TD"] = df["3+ TD Hybrid"]

        result = df.sort_values(
            market,
            ascending=False
        ).copy()

        for name in ["2+ TD", "3+ TD"]:

            result[name + " Fair Odds"] = (
                result[name].map(fair_odds)
            )

            result[name + " Probability %"] = (
                result[name] * 100
            )

        show_table(
            result[
                [
                    "Player",
                    "Team",
                    "Opponent",
                    "Position",
                    "Probability %",
                    "2+ TD Probability %",
                    "2+ TD Fair Odds",
                    "3+ TD Probability %",
                    "3+ TD Fair Odds",
                    "Historical 2+ TD Rate %",
                    "Historical 3+ TD Rate %",
                    "Goal Line Opportunities"
                ]
            ].round(2)
        )

        odds_comparison(
            result,
            market
        )

        bulk_save(
            result,
            week,
            model + " " + method,
            market
        )

    elif page == "Model Agreement":

        agreement = st.multiselect(
            "Model Agreement",
            ["High", "Moderate", "Low"],
            default=[
                "High",
                "Moderate",
                "Low"
            ]
        )

        result = df[
            df["Model Agreement"].isin(agreement)
        ]

        columns = [
            "Player",
            "Team",
            "Opponent",
            "Position"
        ] + BASE_MODELS + [
            "Model Spread",
            "Model Agreement"
        ]

        result = percentage_table(
            result[columns],
            BASE_MODELS + ["Model Spread"]
        )

        st.caption(
            "Agreement is not a validated confidence score."
        )

        show_table(result.round(2))

    elif page == "Workload Trends":

        result = df.sort_values(
            "Workload Change %",
            ascending=False
        )

        show_table(
            result[
                [
                    "Player",
                    "Team",
                    "Position",
                    "Season Opportunities/Game",
                    "Recent Opportunities/Game",
                    "Workload Change %",
                    "Recent Carries/Game",
                    "Recent Targets/Game",
                    "Red Zone Opportunities",
                    "Goal Line Opportunities",
                    "Probability %"
                ]
            ].round(2)
        )

        st.bar_chart(
            result.head(20).set_index(
                "Player"
            )["Workload Change %"]
        )

    elif page == "Breakout Detector":

        max_probability = st.slider(
            "Maximum ATD Probability %",
            10, 100, 50
        )

        min_change = st.slider(
            "Minimum Workload Increase %",
            -20, 100, 10
        )

        result = df[
            (df["Probability %"] <= max_probability) &
            (df["Workload Change %"] >= min_change)
        ].sort_values(
            "Breakout Score",
            ascending=False
        )

        st.caption(
            "Breakout Score is a heuristic research "
            "ranking, not a calibrated probability."
        )

        show_table(
            result[
                [
                    "Player",
                    "Team",
                    "Position",
                    "Opponent",
                    "Probability %",
                    "Fair Odds",
                    "Breakout Score",
                    "Workload Change %",
                    "Red Zone Share %",
                    "Goal Line Share %",
                    "Matchup Grade"
                ]
            ].round(2)
        )

    elif page == "Weekly Research Report":

        st.subheader("Highest ATD Estimates")

        show_table(
            df.head(20)[common_columns].round(2),
            height=350
        )

        st.subheader("Highest First TD Estimates")

        show_table(
            percentage_table(
                df.sort_values(
                    "First TD",
                    ascending=False
                ).head(15)[
                    [
                        "Player",
                        "Team",
                        "First TD",
                        "First TD Count"
                    ]
                ],
                ["First TD"]
            ),
            height=350
        )

        st.subheader("Highest Multiple TD Estimates")

        show_table(
            percentage_table(
                df.sort_values(
                    "2+ TD",
                    ascending=False
                ).head(15)[
                    [
                        "Player",
                        "Team",
                        "2+ TD",
                        "3+ TD"
                    ]
                ],
                ["2+ TD", "3+ TD"]
            ),
            height=350
        )

        st.subheader("Increasing Workloads")

        show_table(
            df.sort_values(
                "Workload Change %",
                ascending=False
            ).head(15)[
                [
                    "Player",
                    "Team",
                    "Workload Change %",
                    "Recent Opportunities/Game"
                ]
            ].round(2),
            height=350
        )

        export_csv(
            df,
            f"weekly_research_{season}_{week}.csv",
            "weekly_research_export"
        )

    else:

        tabs = st.tabs(
            [
                "All Players",
                "Team Breakdown",
                "Defensive Comparison",
                "Player Breakdown",
                "Sportsbook Edge",
                "Save Predictions"
            ]
        )

        with tabs[0]:

            result = df[
                common_columns
            ].copy()

            result.insert(
                0,
                "Rank",
                range(1, len(result) + 1)
            )

            show_table(result.round(2))

            export_csv(
                df,
                f"predictions_{season}_{week}.csv",
                "prediction_export"
            )

            st.bar_chart(
                df.head(20).set_index(
                    "Player"
                )["Probability %"]
            )

        with tabs[1]:

            team = st.selectbox(
                "Select Team",
                sorted(df["Team"].unique())
            )

            show_table(
                df[
                    df["Team"] == team
                ][common_columns].round(2)
            )

        with tabs[2]:

            show_table(
                df[
                    [
                        "Player",
                        "Team",
                        "Opponent",
                        "Position",
                        "Opponent Position TDs/Game",
                        "Defense Factor",
                        "Matchup Grade",
                        "Probability %"
                    ]
                ].round(3)
            )

        with tabs[3]:

            selected = st.selectbox(
                "Select Player",
                df["Player"].tolist()
            )

            row = df[
                df["Player"] == selected
            ].iloc[0]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "ATD Probability",
                f"{row['ATD']:.1%}"
            )

            c2.metric(
                "First TD Probability",
                f"{row['First TD']:.1%}"
            )

            c3.metric(
                "2+ TD Probability",
                f"{row['2+ TD']:.1%}"
            )

            comparison = pd.DataFrame({
                "Model": BASE_MODELS,
                "Probability %": [
                    row[m] * 100
                    for m in BASE_MODELS
                ]
            })

            st.bar_chart(
                comparison.set_index("Model")
            )

            player_history = players[
                (players["player_id"] == row["player_id"]) &
                (players["week"] < week)
            ]

            st.line_chart(
                player_history.set_index("week")[
                    [
                        "opportunities",
                        "touchdowns"
                    ]
                ]
            )

        with tabs[4]:

            odds_comparison(df)

        with tabs[5]:

            bulk_save(
                df,
                week,
                model,
                "Anytime TD"
            )


# ============================================================
# TEAM SCORING PROJECTIONS
# ============================================================

elif page == "Team Scoring Projections":

    st.title("Team Scoring Projections")

    week = st.selectbox(
        "NFL Week",
        weeks,
        index=weeks.index(default_week)
    )

    market = st.checkbox(
        "Include available schedule market lines",
        value=True
    )

    result = team_projections(
        schedule,
        week,
        market
    )

    if not result.empty:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Teams",
            len(result)
        )

        c2.metric(
            "Highest Projected Team",
            result.iloc[0]["Team"]
        )

        c3.metric(
            "Projected Points",
            f"{result.iloc[0]['Projected Points']:.1f}"
        )

        show_table(result.round(2))

        st.bar_chart(
            result.set_index(
                "Team"
            )["Projected Points"]
        )

        export_csv(
            result,
            "team_scoring_projections.csv",
            "team_projection_export"
        )

        st.caption(
            "Schedule market lines may be stale or "
            "historical closing lines. "
            "They are not live sportsbook quotes."
        )


# ============================================================
# PLAYER ANALYTICS
# ============================================================

elif page in [
    "Player Analytics",
    "Recent Performance"
]:

    st.title(page)

    teams = st.multiselect(
        "Teams",
        sorted(players["team"].unique())
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"]
    )

    search = st.text_input(
        "Search Player"
    )

    history = players.copy()

    if page == "Recent Performance":

        window = st.slider(
            "Recent Weeks",
            1, 10, 4
        )

        history = history[
            history["week"] > latest_week - window
        ]

    result = summarize_players(history)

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
                na=False
            )
        ]

    sort_by = st.selectbox(
        "Sort By",
        [
            "Touchdowns",
            "TD Frequency %",
            "Opportunities/Game",
            "Carries",
            "Targets"
        ]
    )

    result = result.sort_values(
        sort_by,
        ascending=False
    )

    show_table(
        result.drop(
            columns=["player_id"]
        ).round(2)
    )

    if not result.empty:

        selected = st.selectbox(
            "Player Detail",
            result["Player"].tolist()
        )

        pid = result[
            result["Player"] == selected
        ].iloc[0]["player_id"]

        detail = players[
            players["player_id"] == pid
        ]

        st.line_chart(
            detail.set_index("week")[
                [
                    "carries",
                    "targets",
                    "touchdowns"
                ]
            ]
        )


# ============================================================
# RED ZONE AND TEAM SHARE
# ============================================================

elif page in [
    "Red Zone Report",
    "Team Opportunity Share",
    "Defensive Matchups"
]:

    st.title(page)

    try:

        plays = build_opportunities(season)

    except Exception as error:

        st.error(str(error))
        st.stop()

    window = st.slider(
        "Weeks Included",
        1,
        max(1, latest_week),
        min(4, latest_week)
    )

    plays = plays[
        plays["week"] > latest_week - window
    ].copy()

    metadata = summary[
        [
            "player_id",
            "Player",
            "Position"
        ]
    ]

    plays = plays.merge(
        metadata,
        on="player_id",
        how="left"
    )

    if page == "Defensive Matchups":

        positions = st.multiselect(
            "Offensive Positions",
            POSITIONS,
            default=["QB", "RB", "WR", "TE"]
        )

        pbp = load_pbp(season)

        pbp = pbp[
            pbp["week"] > latest_week - window
        ]

        game_counts = pbp.groupby(
            "defteam"
        )["game_id"].nunique()

        result = plays[
            plays["Position"].isin(positions)
        ].groupby(
            ["defteam", "Position"]
        ).agg(
            Touchdowns=("td", "sum"),
            Opportunities=("opportunity", "sum"),
            Red_Zone=("red_zone", "sum"),
            Goal_Line=("goal_line", "sum")
        ).reset_index()

        result["Games"] = result[
            "defteam"
        ].map(game_counts)

        result["TDs Allowed/Game"] = (
            result["Touchdowns"] /
            result["Games"]
        )

        result = result.rename(
            columns={
                "defteam": "Defense"
            }
        )

        show_table(
            result.sort_values(
                "TDs Allowed/Game",
                ascending=False
            ).round(2)
        )

    else:

        teams = st.multiselect(
            "Filter Teams",
            sorted(plays["posteam"].unique())
        )

        result = plays.groupby(
            [
                "player_id",
                "Player",
                "Position",
                "posteam"
            ]
        ).agg(
            Opportunities=("opportunity", "sum"),
            Red_Zone_Opportunities=("red_zone", "sum"),
            Goal_Line_Opportunities=("goal_line", "sum"),
            Touchdowns=("td", "sum")
        ).reset_index()

        result = result.rename(
            columns={
                "posteam": "Team"
            }
        )

        if page == "Team Opportunity Share":

            totals = plays.groupby(
                "posteam"
            )[
                [
                    "opportunity",
                    "red_zone",
                    "goal_line"
                ]
            ].sum()

            for col, denominator, label in [
                (
                    "Opportunities",
                    "opportunity",
                    "Opportunity Share %"
                ),
                (
                    "Red_Zone_Opportunities",
                    "red_zone",
                    "Red Zone Share %"
                ),
                (
                    "Goal_Line_Opportunities",
                    "goal_line",
                    "Goal Line Share %"
                )
            ]:

                result[label] = (
                    100 * result[col] /
                    result["Team"].map(
                        totals[denominator]
                    ).replace(0, np.nan)
                ).fillna(0)

            sort_by = "Red Zone Share %"

        else:

            sort_by = "Red_Zone_Opportunities"

        if teams:

            result = result[
                result["Team"].isin(teams)
            ]

        show_table(
            result.drop(
                columns=["player_id"]
            ).sort_values(
                sort_by,
                ascending=False
            ).round(2)
        )


# ============================================================
# ATD CALCULATOR
# ============================================================

elif page == "ATD Calculator":

    st.title("ATD Calculator")

    probability = st.number_input(
        "Estimated Touchdown Probability %",
        min_value=0.01,
        max_value=99.99,
        value=35.0
    ) / 100

    odds = st.number_input(
        "American Sportsbook Odds",
        value=200,
        step=5
    )

    if abs(odds) < 100:

        st.warning(
            "Enter valid American odds."
        )

    else:

        implied = implied_probability(odds)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Fair Odds",
            f"{fair_odds(probability):+d}"
        )

        c2.metric(
            "Implied Probability",
            f"{implied:.2%}"
        )

        c3.metric(
            "Probability Edge",
            f"{100 * (probability-implied):+.2f} pp"
        )

        c4.metric(
            "Estimated EV",
            f"{expected_value(probability, odds):+.2%}"
        )

    st.subheader("Multiple Touchdown Estimates")

    c1, c2 = st.columns(2)

    c1.metric(
        "2+ TD",
        f"{poisson_tail(probability, 2):.2%}"
    )

    c2.metric(
        "3+ TD",
        f"{poisson_tail(probability, 3):.2%}"
    )


# ============================================================
# HISTORICAL BACKTESTING
# ============================================================

elif page == "Historical Backtesting":

    st.title("Historical Backtesting")

    st.caption(
        "Walk-forward evaluation uses earlier weeks "
        "for model inputs, adaptive weighting "
        "and calibration."
    )

    seasons = st.multiselect(
        "Seasons to Test",
        list(range(current_year, 2017, -1)),
        default=[
            season,
            season - 1,
            season - 2
        ]
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"]
    )

    population = st.selectbox(
        "Evaluation Population",
        [
            "Pregame Eligible Players",
            "Recorded Participants"
        ]
    )

    st.caption(
        "Pregame eligibility is reconstructed from "
        "available historical data. Missing player "
        "statistics count as no touchdown. "
        "This is not sportsbook settlement logic."
    )

    c1, c2 = st.columns(2)

    with c1:

        minimum = st.slider(
            "Minimum Prior Games",
            1, 10, 3
        )

    with c2:

        window = st.slider(
            "Recent Window",
            2, 8, 4
        )

    require_recent = st.checkbox(
        "Require Recent Participation",
        value=True
    )

    if st.button(
        "Run Multi-Season Backtest",
        type="primary"
    ):

        frames = []

        progress = st.progress(0)

        for index, year in enumerate(
            sorted(seasons)
        ):

            try:

                with st.spinner(
                    f"Testing {year} NFL season..."
                ):

                    result = season_backtest(
                        year,
                        tuple(positions),
                        minimum,
                        window,
                        require_recent,
                        population
                    )

                    if not result.empty:
                        frames.append(result)

            except Exception as error:

                st.warning(
                    f"{year}: {error}"
                )

            progress.progress(
                (index + 1) / max(len(seasons), 1)
            )

        if frames:

            with st.spinner(
                "Running adaptive walk-forward evaluation..."
            ):

                raw = pd.concat(
                    frames,
                    ignore_index=True
                )

                tested = walk_forward_models(raw)

                tested = tested[
                    tested["Evaluation Eligible"]
                ]

                st.session_state.backtest_results = tested

                st.session_state.backtest_settings = {
                    "seasons": seasons,
                    "positions": positions,
                    "minimum": minimum,
                    "window": window,
                    "population": population,
                    "require_recent": require_recent
                }

    results = st.session_state.backtest_results

    if not results.empty:

        st.caption(
            "Displayed settings: " +
            json.dumps(
                st.session_state.backtest_settings
            )
        )

        market = st.selectbox(
            "Evaluation Market",
            MARKETS
        )

        minimum_training = st.checkbox(
            "Require at least 200 earlier training observations",
            value=True
        )

        evaluation = results.copy()

        if minimum_training:

            evaluation = evaluation[
                evaluation["Calibration Training Rows"] >= 200
            ]

        if evaluation.empty:

            st.warning(
                "Insufficient evaluation observations."
            )

            st.stop()

        leaderboard = evaluate_models(
            evaluation,
            market
        )

        if not leaderboard.empty:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Observations",
                f"{len(evaluation):,}"
            )

            c2.metric(
                "Best Model",
                leaderboard.iloc[0]["Model"]
            )

            c3.metric(
                "Best Brier Score",
                f"{leaderboard.iloc[0]['Brier Score']:.5f}"
            )

            st.subheader(
                "Overall Model Leaderboard"
            )

            show_table(
                leaderboard.round(5),
                height=400
            )

            st.bar_chart(
                leaderboard.set_index(
                    "Model"
                )["Brier Score"]
            )

            st.subheader("Season-by-Season Results")

            frames = []

            for year, group in evaluation.groupby(
                "Season"
            ):

                result = evaluate_models(
                    group,
                    market
                )

                result.insert(
                    0,
                    "Season",
                    year
                )

                frames.append(result)

            show_table(
                pd.concat(
                    frames,
                    ignore_index=True
                ).round(5)
            )

            export_csv(
                evaluation,
                "historical_backtest.csv",
                "historical_backtest_export"
            )

        st.caption(
            "Lower Brier scores and log loss are better. "
            "Repeated model selection on the same seasons "
            "can overfit. Future untouched data is needed "
            "to confirm improvements."
        )

    else:

        st.info(
            "Run a multi-season backtest to begin."
        )


# ============================================================
# CALIBRATION LAB
# ============================================================

elif page == "Calibration Lab":

    st.title("Calibration Lab")

    results = st.session_state.backtest_results

    if results.empty:

        st.info(
            "Run Historical Backtesting first."
        )

    else:

        market = st.selectbox(
            "Market",
            MARKETS
        )

        model = st.selectbox(
            "Model",
            MODELS
        )

        position_specific = st.checkbox(
            "Position-Specific Calibration",
            value=True
        )

        bins = st.slider(
            "Calibration Bins",
            5, 20, 10
        )

        column = market_model_column(
            model,
            market
        )

        actual = market_actual_column(
            market
        )

        if st.button(
            "Run Walk-Forward Calibration",
            type="primary"
        ):

            prior = []
            tested = []

            for _, current in results.groupby(
                ["Season", "Week"],
                sort=True
            ):

                training = (
                    pd.concat(
                        prior,
                        ignore_index=True
                    )
                    if prior else pd.DataFrame()
                )

                current = current.copy()

                if len(training) >= 200:

                    current["Calibrated"] = [
                        calibrate_value(
                            row[column],
                            training,
                            column,
                            actual,
                            row["Position"]
                            if position_specific else None,
                            bins
                        )
                        for row in current.to_dict(
                            "records"
                        )
                    ]

                    tested.append(current)

                prior.append(current)

            if tested:

                calibrated = pd.concat(
                    tested,
                    ignore_index=True
                )

                raw_brier = np.mean(
                    (
                        calibrated[column] -
                        calibrated[actual]
                    ) ** 2
                )

                calibrated_brier = np.mean(
                    (
                        calibrated["Calibrated"] -
                        calibrated[actual]
                    ) ** 2
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Raw Brier",
                    f"{raw_brier:.5f}"
                )

                c2.metric(
                    "Calibrated Brier",
                    f"{calibrated_brier:.5f}"
                )

                c3.metric(
                    "Test Observations",
                    len(calibrated)
                )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Raw Log Loss",
                    f"{log_loss(calibrated[actual], calibrated[column]):.5f}"
                )

                c2.metric(
                    "Calibrated Log Loss",
                    f"{log_loss(calibrated[actual], calibrated['Calibrated']):.5f}"
                )

                reliability = reliability_table(
                    calibrated,
                    "Calibrated",
                    actual,
                    bins
                )

                st.subheader(
                    "Probability Reliability"
                )

                show_table(
                    reliability.round(3)
                )

                st.line_chart(
                    reliability.set_index(
                        "Probability Band"
                    )[
                        [
                            "Predicted %",
                            "Actual %"
                        ]
                    ]
                )

                st.caption(
                    "Calibration Lab settings are "
                    "research-only. The live Adaptive "
                    "Calibrated model uses its own "
                    "fixed calibration procedure. "
                    "Independent first-TD calibration "
                    "does not preserve game-level totals."
                )


# ============================================================
# POSITION MODEL ANALYSIS
# ============================================================

elif page == "Position Model Analysis":

    st.title(
        "Position-Specific Model Analysis"
    )

    results = st.session_state.backtest_results

    if results.empty:

        st.info(
            "Run Historical Backtesting first."
        )

    else:

        market = st.selectbox(
            "Market",
            MARKETS
        )

        frames = []

        for position, group in results.groupby(
            "Position"
        ):

            evaluated = evaluate_models(
                group,
                market
            )

            evaluated.insert(
                0,
                "Position",
                position
            )

            frames.append(evaluated)

        if frames:

            position_results = pd.concat(
                frames,
                ignore_index=True
            )

            best = position_results.sort_values(
                "Brier Score"
            ).drop_duplicates(
                "Position"
            )

            st.subheader(
                "Best Model by Position"
            )

            show_table(
                best.round(5),
                height=260
            )

            st.subheader(
                "All Position Model Results"
            )

            show_table(
                position_results.round(5)
            )

            chart = position_results.pivot(
                index="Position",
                columns="Model",
                values="Brier Score"
            )

            st.bar_chart(
                chart,
                stack=False
            )


# ============================================================
# INJURY IMPACT
# ============================================================

elif page == "Injury Impact":

    st.title("Injury Impact")

    st.caption(
        "Manual workload scenarios. "
        "Not confirmed injury predictions."
    )

    team = st.selectbox(
        "Team",
        sorted(summary["Team"].unique())
    )

    team_players = summary[
        summary["Team"] == team
    ]

    player = st.selectbox(
        "Affected Player",
        team_players["Player"].tolist()
    )

    selected = team_players[
        team_players["Player"] == player
    ].iloc[0]

    baseline = (
        selected["TD_Games"] + 1
    ) / (
        selected["Games"] + 4
    )

    probability = st.number_input(
        "Original TD Probability %",
        0.01,
        99.99,
        float(round(baseline * 100, 2))
    ) / 100

    adjustment = st.slider(
        "Projected Opportunity Change %",
        -100,
        150,
        25
    )

    lam = -math.log(
        1 - probability
    )

    adjusted = 1 - math.exp(
        -lam * (1 + adjustment / 100)
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Original Probability",
        f"{probability:.1%}"
    )

    c2.metric(
        "Adjusted Probability",
        f"{adjusted:.1%}"
    )

    c3.metric(
        "Probability Change",
        f"{100*(adjusted-probability):+.2f} pp"
    )

    st.metric(
        "Adjusted Fair Odds",
        (
            f"{fair_odds(adjusted):+d}"
            if adjusted > 0
            else "Undefined"
        )
    )

    scenarios = pd.DataFrame({
        "Opportunity Change %": range(
            -100, 151, 5
        )
    })

    scenarios["TD Probability %"] = [
        100 * (
            1 - math.exp(
                -lam * (1 + change / 100)
            )
        )
        for change in scenarios[
            "Opportunity Change %"
        ]
    ]

    st.line_chart(
        scenarios.set_index(
            "Opportunity Change %"
        )
    )


# ============================================================
# ROSTER INTELLIGENCE
# ============================================================

elif page == "Roster Intelligence":

    st.title("Roster Intelligence")

    roster, source = roster_snapshot(
        season,
        default_week,
        False
    )

    st.caption(
        f"Source: {source}"
    )

    if roster.empty:

        st.warning(
            "Public roster data unavailable."
        )

    else:

        if "team" in roster.columns:

            team = st.selectbox(
                "Team",
                sorted(
                    roster["team"].dropna().unique()
                )
            )

            roster = roster[
                roster["team"] == team
            ]

        if "status" in roster.columns:

            statuses = st.multiselect(
                "Roster Status",
                sorted(
                    roster["status"].dropna().unique()
                )
            )

            if statuses:

                roster = roster[
                    roster["status"].isin(statuses)
                ]

        columns = [
            "full_name",
            "player_name",
            "position",
            "team",
            "status",
            "week",
            "jersey_number",
            "depth_chart_position"
        ]

        available = [
            c for c in columns
            if c in roster.columns
        ]

        show_table(
            roster[available]
            if available else roster
        )

        st.warning(
            "Roster status is not a confirmed "
            "game-day injury or active report."
        )


# ============================================================
# PERFORMANCE TRACKER
# ============================================================

elif page == "Performance Tracker":

    st.title("Performance Tracker")

    st.caption(
        "Session storage with CSV backups. "
        "Automatic grading uses completed-game data. "
        "Missing player records remain pending."
    )

    uploaded = st.file_uploader(
        "Import Saved Predictions",
        type=["csv"]
    )

    if uploaded is not None:

        if st.button(
            "Import CSV Predictions"
        ):

            try:

                imported = pd.read_csv(
                    uploaded
                )

                required = {
                    "Season",
                    "Week",
                    "Player",
                    "Team",
                    "Model",
                    "Market",
                    "Probability",
                    "Outcome"
                }

                if not required.issubset(
                    imported.columns
                ):

                    st.error(
                        "CSV is missing required columns."
                    )

                else:

                    records = imported.to_dict(
                        "records"
                    )

                    for record in records:

                        record["Pregame Verified"] = False

                        for col in TRACKER_COLUMNS:

                            if col not in record:
                                record[col] = None

                    added = append_predictions(
                        records
                    )

                    st.success(
                        f"Imported {added} predictions. "
                        "Imported timestamps are unverified."
                    )

            except Exception as error:

                st.error(str(error))

    st.subheader(
        "Record a Prediction"
    )

    with st.form("prediction_form"):

        c1, c2, c3 = st.columns(3)

        with c1:

            player = st.text_input(
                "Player"
            )

            team = st.text_input(
                "Team"
            )

        with c2:

            week = st.number_input(
                "Week",
                min_value=1,
                max_value=18,
                value=default_week
            )

            model = st.selectbox(
                "Model",
                MODELS
            )

        with c3:

            market = st.selectbox(
                "Market",
                MARKETS
            )

            probability = st.number_input(
                "Probability %",
                min_value=0.01,
                max_value=99.99,
                value=30.0
            )

            odds = st.number_input(
                "Sportsbook Odds",
                value=200,
                step=5
            )

        save = st.form_submit_button(
            "Save Prediction"
        )

        if save:

            if not player.strip() or not team.strip():

                st.error(
                    "Enter player and team."
                )

            elif abs(odds) < 100:

                st.error(
                    "Invalid American odds."
                )

            else:

                record = make_prediction(
                    season,
                    week,
                    player.strip(),
                    normalize_team(team),
                    model,
                    market,
                    probability / 100,
                    odds
                )

                added = append_predictions(
                    [record]
                )

                if added:

                    st.success(
                        "Prediction saved."
                    )

                    if not record[
                        "Pregame Verified"
                    ]:

                        st.warning(
                            "Recorded after kickoff or "
                            "kickoff could not be verified. "
                            "Excluded from verified "
                            "pregame performance."
                        )

                else:

                    st.info(
                        "Matching prediction already exists."
                    )

    if st.session_state.predictions:

        if st.button(
            "Automatically Grade Completed Games",
            type="primary"
        ):

            with st.spinner(
                "Grading predictions..."
            ):

                records, graded = grade_predictions(
                    st.session_state.predictions
                )

                st.session_state.predictions = records

            st.success(
                f"Graded {graded} pending predictions."
            )

        tracker = pd.DataFrame(
            st.session_state.predictions
        )

        for col in TRACKER_COLUMNS:

            if col not in tracker.columns:
                tracker[col] = None

        display = tracker.drop(
            columns=[
                "player_id",
                "Game ID"
            ]
        )

        show_table(display)

        export_csv(
            tracker,
            "td_edge_predictions_v11.csv",
            "tracker_backup"
        )

        verified_only = st.checkbox(
            "Verified Pregame Predictions Only",
            value=True
        )

        evaluation = tracker.copy()

        if verified_only:

            evaluation = evaluation[
                evaluation["Pregame Verified"] == True
            ]

        completed = evaluation[
            evaluation["Outcome"].isin(
                [
                    "Scored",
                    "Did Not Score"
                ]
            )
        ].copy()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Predictions",
            len(evaluation)
        )

        c2.metric(
            "Completed Predictions",
            len(completed)
        )

        if not completed.empty:

            completed["Actual"] = (
                completed["Outcome"] == "Scored"
            ).astype(int)

            completed["Probability"] = pd.to_numeric(
                completed["Probability"],
                errors="coerce"
            )

            completed = completed[
                completed["Probability"].between(
                    0, 1
                )
            ]

            completed["Brier"] = (
                completed["Probability"] -
                completed["Actual"]
            ) ** 2

            c3.metric(
                "Brier Score",
                f"{completed['Brier'].mean():.5f}"
            )

            st.subheader(
                "Prediction Performance"
            )

            performance = completed.groupby(
                ["Model", "Market"]
            ).agg(
                Predictions=("Actual", "size"),
                Hit_Rate=("Actual", "mean"),
                Brier=("Brier", "mean")
            ).reset_index()

            performance["Hit_Rate"] *= 100

            show_table(
                performance.round(4),
                height=300
            )

            st.subheader(
                "Hypothetical Flat-Stake Results"
            )

            completed["Sportsbook Odds"] = pd.to_numeric(
                completed["Sportsbook Odds"],
                errors="coerce"
            )

            priced = completed[
                completed["Sportsbook Odds"].abs() >= 100
            ].copy()

            if not priced.empty:

                priced["Units"] = [
                    profit_multiplier(odds)
                    if actual == 1 else -1
                    for odds, actual in zip(
                        priced["Sportsbook Odds"],
                        priced["Actual"]
                    )
                ]

                net = priced["Units"].sum()

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Priced Predictions",
                    len(priced)
                )

                c2.metric(
                    "Net Units",
                    f"{net:+.2f}"
                )

                c3.metric(
                    "Hypothetical ROI",
                    f"{net/len(priced):+.2%}"
                )

                priced = priced.sort_values(
                    [
                        "Season",
                        "Week",
                        "Recorded At"
                    ]
                )

                priced["Cumulative Units"] = (
                    priced["Units"].cumsum()
                )

                st.line_chart(
                    priced["Cumulative Units"].reset_index(
                        drop=True
                    )
                )

            st.caption(
                "Hypothetical results exclude sportsbook "
                "void rules, taxes and execution differences. "
                "They do not establish actual profitability."
            )

        else:

            c3.metric(
                "Brier Score",
                "Pending"
            )

        st.subheader(
            "Prediction Storage"
        )

        st.warning(
            "Download a CSV backup before closing "
            "the session. Streamlit session state "
            "is not permanent cloud storage."
        )

        confirm = st.checkbox(
            "Confirm clearing all saved predictions"
        )

        if st.button(
            "Clear Prediction Tracker",
            disabled=not confirm
        ):

            st.session_state.predictions = []
            st.rerun()

    else:

        st.info(
            "No saved predictions yet."
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    f"TD Edge Analytics | Version {VERSION} | "
    "Advanced NFL Statistical Research | "
    "Data provided by nflverse"
)
