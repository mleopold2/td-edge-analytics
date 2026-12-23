import streamlit as st
import pandas as pd
import requests
import pyarrow.parquet as pq
import math
import json
from io import BytesIO
from datetime import datetime

VERSION = "10.0"

BASE = "https://github.com/nflverse/nflverse-data/releases/download/"

POSITIONS = ["QB", "RB", "WR", "TE", "FB"]

MODELS = [
    "Usage Probability",
    "Weighted Consensus",
    "Consensus Probability",
    "V7 Probability",
    "Season Probability",
    "V6 Probability"
]

MARKETS = [
    "Anytime TD",
    "First TD",
    "2+ TD",
    "3+ TD"
]

UNAVAILABLE = {
    "RES", "IR", "PUP", "NFI", "CUT",
    "RET", "SUS", "INA", "DEV", "PS"
}

st.set_page_config(
    page_title="TD Edge Analytics",
    page_icon="🏈",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}
[data-testid="stMetric"] {
    border: 1px solid #64748b;
    padding: 16px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {
    font-size: 30px;
}
.hero {
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(120deg,#0f172a,#1e3a5f);
    color: white;
    margin-bottom: 24px;
}
.hero h1 {
    color: white;
    margin: 0;
}
.hero p {
    color: #cbd5e1;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# GENERAL UTILITIES
# =========================================================

def clamp(value, low=0.01, high=0.99):
    return max(low, min(high, float(value)))


def safe_div(a, b, default=0):
    return a / b if b else default


def normalize_team(team):
    aliases = {
        "LA": "LAR",
        "STL": "LAR",
        "OAK": "LV",
        "SD": "LAC",
        "WSH": "WAS",
        "JAC": "JAX"
    }
    team = str(team).upper().strip()
    return aliases.get(team, team)


def fair_odds(probability):
    p = float(probability)

    if p <= 0 or p >= 1:
        return None

    if p >= 0.5:
        return round(-100 * p / (1 - p))

    return round(100 * (1 - p) / p)


def implied_probability(odds):
    try:
        odds = float(odds)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(odds) or abs(odds) < 100:
        return None

    if odds < 0:
        return abs(odds) / (abs(odds) + 100)

    return 100 / (odds + 100)


def net_payout(odds):
    odds = float(odds)

    if odds < 0:
        return 100 / abs(odds)

    return odds / 100


def expected_value(probability, odds):
    if implied_probability(odds) is None:
        return None

    p = float(probability)

    return p * net_payout(odds) - (1 - p)


def poisson_multiple(probability, count):
    p = clamp(probability, 0.000001, 0.999999)

    lam = -math.log(1 - p)

    cumulative = sum(
        math.exp(-lam) * lam ** k / math.factorial(k)
        for k in range(count)
    )

    return clamp(1 - cumulative, 0, 1)


def adjusted_probability(probability, adjustment):
    p = clamp(probability, 0.000001, 0.999999)

    lam = -math.log(1 - p)

    multiplier = max(0, 1 + adjustment / 100)

    return 1 - math.exp(-lam * multiplier)


def brier_score(actual, predicted):
    return float(((actual - predicted) ** 2).mean())


def log_loss(actual, predicted):
    p = predicted.clip(0.000001, 0.999999)

    losses = [
        -(y * math.log(q) + (1 - y) * math.log(1 - q))
        for y, q in zip(actual, p)
    ]

    return sum(losses) / len(losses) if losses else 0


def export_csv(df, filename, key=None):
    st.download_button(
        "Export CSV",
        df.to_csv(index=False).encode("utf-8"),
        filename,
        "text/csv",
        key=key or filename
    )


def display_table(df):
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


def percent_table(df, columns):
    result = df.copy()

    for col in columns:
        if col in result.columns:
            result[col] = (result[col] * 100).round(2)

    return result


# =========================================================
# NFL DATA
# =========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def download_parquet(path, columns=None):
    response = requests.get(
        BASE + path,
        timeout=120
    )

    response.raise_for_status()

    buffer = BytesIO(response.content)

    if columns:
        available = pq.ParquetFile(buffer).schema_arrow.names

        selected = [
            col for col in columns
            if col in available
        ]

        buffer.seek(0)

        return pq.read_table(
            buffer,
            columns=selected
        ).to_pandas()

    return pq.read_table(buffer).to_pandas()


@st.cache_data(ttl=3600, show_spinner=False)
def load_player_data(season):
    df = download_parquet(
        f"stats_player/stats_player_week_{season}.parquet"
    )

    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"]

    if "player_display_name" not in df.columns:
        df["player_display_name"] = df.get(
            "player_name",
            df["player_id"]
        )

    if "recent_team" not in df.columns:
        df["recent_team"] = df.get("team", "")

    df = df[df["position"].isin(POSITIONS)].copy()

    numeric = [
        "rushing_tds",
        "receiving_tds",
        "carries",
        "targets",
        "receptions",
        "rushing_yards",
        "receiving_yards",
        "week"
    ]

    for col in numeric:
        if col not in df.columns:
            df[col] = 0

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)

    df["recent_team"] = df["recent_team"].map(
        normalize_team
    )

    df["touchdowns"] = (
        df["rushing_tds"] +
        df["receiving_tds"]
    )

    df["scored_td"] = (
        df["touchdowns"] >= 1
    ).astype(int)

    df["scored_2td"] = (
        df["touchdowns"] >= 2
    ).astype(int)

    df["scored_3td"] = (
        df["touchdowns"] >= 3
    ).astype(int)

    df["opportunities"] = (
        df["carries"] + df["targets"]
    )

    return df.sort_values("week").reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule(season):
    url = (
        "https://raw.githubusercontent.com/"
        "nflverse/nfldata/master/data/games.csv"
    )

    response = requests.get(url, timeout=60)

    response.raise_for_status()

    df = pd.read_csv(BytesIO(response.content))

    df = df[
        (df["season"] == season) &
        (df["game_type"] == "REG")
    ].copy()

    for col in ["home_team", "away_team"]:
        df[col] = df[col].map(normalize_team)

    for col in [
        "home_score",
        "away_score",
        "spread_line",
        "total_line"
    ]:
        if col not in df.columns:
            df[col] = float("nan")

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    return df.sort_values(
        ["week", "gameday"]
    ).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_play_data(season):
    columns = [
        "game_id",
        "play_id",
        "game_date",
        "week",
        "season_type",
        "posteam",
        "defteam",
        "yardline_100",
        "play_type",
        "rusher_player_id",
        "receiver_player_id",
        "td_player_id",
        "rush_attempt",
        "pass_attempt",
        "rush_touchdown",
        "pass_touchdown",
        "touchdown",
        "return_touchdown",
        "td_team",
        "qtr",
        "game_seconds_remaining"
    ]

    df = download_parquet(
        f"pbp/play_by_play_{season}.parquet",
        columns
    )

    if "season_type" in df.columns:
        df = df[df["season_type"] == "REG"]

    for col in [
        "rush_attempt",
        "pass_attempt",
        "rush_touchdown",
        "pass_touchdown",
        "touchdown",
        "return_touchdown"
    ]:
        if col not in df.columns:
            df[col] = 0

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)

    for col in [
        "rusher_player_id",
        "receiver_player_id",
        "td_player_id"
    ]:
        if col not in df.columns:
            df[col] = None

    for col in ["posteam", "defteam"]:
        df[col] = df[col].map(normalize_team)

    df["yardline_100"] = pd.to_numeric(
        df["yardline_100"],
        errors="coerce"
    )

    if "play_id" not in df.columns:
        df["play_id"] = range(len(df))

    return df.reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_rosters(season, weekly=False):
    if weekly:
        paths = [
            f"weekly_rosters/roster_weekly_{season}.parquet"
        ]
    else:
        paths = [
            f"weekly_rosters/roster_weekly_{season}.parquet",
            f"rosters/roster_{season}.parquet"
        ]

    for path in paths:
        try:
            df = download_parquet(path)

            if "team" in df.columns:
                df["team"] = df["team"].map(
                    normalize_team
                )

            if "week" in df.columns:
                df["week"] = pd.to_numeric(
                    df["week"],
                    errors="coerce"
                )

            return df, path

        except Exception:
            continue

    return pd.DataFrame(), "Unavailable"


@st.cache_data(ttl=3600, show_spinner=False)
def build_opportunities(season):
    pbp = load_play_data(season)

    rush = pbp[
        (pbp["rush_attempt"] == 1) &
        pbp["rusher_player_id"].notna()
    ].copy()

    rush["player_id"] = rush["rusher_player_id"]
    rush["carry"] = 1
    rush["target"] = 0
    rush["td"] = rush["rush_touchdown"]
    rush["type"] = "Carry"

    receiving = pbp[
        (pbp["pass_attempt"] == 1) &
        pbp["receiver_player_id"].notna()
    ].copy()

    receiving["player_id"] = receiving[
        "receiver_player_id"
    ]

    receiving["carry"] = 0
    receiving["target"] = 1
    receiving["td"] = receiving["pass_touchdown"]
    receiving["type"] = "Target"

    columns = [
        "player_id",
        "game_id",
        "week",
        "posteam",
        "defteam",
        "yardline_100",
        "carry",
        "target",
        "td",
        "type"
    ]

    df = pd.concat(
        [rush[columns], receiving[columns]],
        ignore_index=True
    )

    df["opportunity"] = 1

    df["rz"] = df["yardline_100"].between(
        1, 20
    ).astype(int)

    df["goal"] = df["yardline_100"].between(
        1, 5
    ).astype(int)

    df["zone"] = "Outside Red Zone"

    df.loc[
        df["rz"] == 1,
        "zone"
    ] = "Red Zone"

    df.loc[
        df["goal"] == 1,
        "zone"
    ] = "Goal Line"

    df["rz_carry"] = df["rz"] * df["carry"]
    df["rz_target"] = df["rz"] * df["target"]
    df["goal_carry"] = df["goal"] * df["carry"]
    df["goal_target"] = df["goal"] * df["target"]

    return df


@st.cache_data(ttl=3600, show_spinner=False)
def first_touchdowns(season):
    pbp = load_play_data(season)

    td = pbp[pbp["touchdown"] == 1].copy()

    td = td.sort_values(
        ["game_id", "play_id"]
    )

    td = td.drop_duplicates(
        "game_id",
        keep="first"
    )

    td["first_td_player"] = td["td_player_id"]

    missing = td["first_td_player"].isna()

    td.loc[
        missing & (td["rush_touchdown"] == 1),
        "first_td_player"
    ] = td["rusher_player_id"]

    missing = td["first_td_player"].isna()

    td.loc[
        missing & (td["pass_touchdown"] == 1),
        "first_td_player"
    ] = td["receiver_player_id"]

    return td[
        [
            "game_id",
            "week",
            "first_td_player"
        ]
    ].reset_index(drop=True)


# =========================================================
# PLAYER SUMMARIES
# =========================================================

def summarize_players(df):
    if df.empty:
        return pd.DataFrame()

    df = df.sort_values("week")

    result = df.groupby(
        "player_id",
        as_index=False
    ).agg(
        Player=("player_display_name", "last"),
        Team=("recent_team", "last"),
        Position=("position", "last"),
        Games=("week", "nunique"),
        Touchdowns=("touchdowns", "sum"),
        TD_Games=("scored_td", "sum"),
        Two_TD_Games=("scored_2td", "sum"),
        Three_TD_Games=("scored_3td", "sum"),
        Carries=("carries", "sum"),
        Targets=("targets", "sum"),
        Opportunities=("opportunities", "sum"),
        Last_Week=("week", "max")
    )

    result["TD Frequency %"] = (
        result["TD_Games"] /
        result["Games"] * 100
    ).round(2)

    result["2+ TD Rate %"] = (
        result["Two_TD_Games"] /
        result["Games"] * 100
    ).round(2)

    result["3+ TD Rate %"] = (
        result["Three_TD_Games"] /
        result["Games"] * 100
    ).round(2)

    result["Opportunities/Game"] = (
        result["Opportunities"] /
        result["Games"]
    ).round(2)

    result["Carries/Game"] = (
        result["Carries"] /
        result["Games"]
    ).round(2)

    result["Targets/Game"] = (
        result["Targets"] /
        result["Games"]
    ).round(2)

    return result


def roster_lookup(rosters, week=None):
    if rosters.empty:
        return {}

    df = rosters.copy()

    if week is not None:
        if "week" not in df.columns:
            return {}

        df = df[df["week"] <= week]

    if df.empty:
        return {}

    id_col = None

    for col in ["gsis_id", "player_id"]:
        if col in df.columns:
            id_col = col
            break

    if id_col is None:
        return {}

    if "week" in df.columns:
        df = df.sort_values("week")

    df = df.dropna(subset=[id_col])

    df = df.drop_duplicates(
        id_col,
        keep="last"
    )

    result = {}

    for _, row in df.iterrows():
        status = str(row.get("status", "Unknown"))

        result[str(row[id_col])] = {
            "status": status,
            "team": normalize_team(
                row.get("team", "")
            )
        }

    return result


def current_week(schedule):
    upcoming = schedule[
        schedule["home_score"].isna() |
        schedule["away_score"].isna()
    ]

    if not upcoming.empty:
        return int(upcoming["week"].min())

    if schedule.empty:
        return 1

    return int(schedule["week"].max())


def opponent_map(schedule, week):
    games = schedule[schedule["week"] == week]

    result = {}

    for _, game in games.iterrows():
        home = game["home_team"]
        away = game["away_team"]

        result[home] = away
        result[away] = home

    return result


def game_map(schedule, week):
    result = {}

    for _, row in schedule[
        schedule["week"] == week
    ].iterrows():
        result[row["home_team"]] = row["game_id"]
        result[row["away_team"]] = row["game_id"]

    return result


# =========================================================
# TEAM SCORING MODEL
# =========================================================

def team_scoring_projections(
    schedule,
    week,
    use_market=True
):
    history = schedule[
        (schedule["week"] < week) &
        schedule["home_score"].notna() &
        schedule["away_score"].notna()
    ]

    records = []

    for _, game in history.iterrows():
        records.append({
            "Team": game["home_team"],
            "Points": game["home_score"],
            "Allowed": game["away_score"]
        })

        records.append({
            "Team": game["away_team"],
            "Points": game["away_score"],
            "Allowed": game["home_score"]
        })

    hist = pd.DataFrame(records)

    if hist.empty:
        averages = {}
        league_avg = 22.5
    else:
        averages = hist.groupby("Team")[
            ["Points", "Allowed"]
        ].mean().to_dict("index")

        league_avg = hist["Points"].mean()

    result = []

    games = schedule[schedule["week"] == week]

    for _, game in games.iterrows():
        home = game["home_team"]
        away = game["away_team"]

        total = game.get("total_line")
        spread = game.get("spread_line")

        valid_market = (
            use_market and
            pd.notna(total) and
            pd.notna(spread)
        )

        for team, opponent, home_game in [
            (home, away, True),
            (away, home, False)
        ]:
            offense = averages.get(
                team,
                {}
            ).get("Points", league_avg)

            allowed = averages.get(
                team,
                {}
            ).get("Allowed", league_avg)

            opp_allowed = averages.get(
                opponent,
                {}
            ).get("Allowed", league_avg)

            historical = (
                0.60 * offense +
                0.40 * opp_allowed
            )

            historical += 0.5 if home_game else -0.5

            market_points = None

            if valid_market:
                if home_game:
                    market_points = (total + spread) / 2
                else:
                    market_points = (total - spread) / 2

                projection = (
                    0.60 * market_points +
                    0.40 * historical
                )

                source = "Market + Historical"

            else:
                projection = historical
                source = "Historical"

            result.append({
                "Team": team,
                "Opponent": opponent,
                "Location": "Home" if home_game else "Away",
                "Historical Points/Game": round(offense, 2),
                "Points Allowed/Game": round(allowed, 2),
                "Opponent Points Allowed/Game": round(
                    opp_allowed, 2
                ),
                "Market Implied Points": (
                    round(market_points, 2)
                    if market_points is not None
                    else None
                ),
                "Projected Points": round(projection, 2),
                "Game Total": total if valid_market else None,
                "Spread": spread if valid_market else None,
                "Source": source
            })

    if not result:
        return pd.DataFrame()

    return pd.DataFrame(result).sort_values(
        "Projected Points",
        ascending=False
    )


# =========================================================
# MODEL CONTEXT
# =========================================================

def make_context(
    history,
    pbp,
    plays,
    recent_window,
    cutoff
):
    history = history[
        history["week"] <= cutoff
    ].copy()

    pbp = pbp[
        pbp["week"] <= cutoff
    ].copy()

    plays = plays[
        plays["week"] <= cutoff
    ].copy()

    recent_start = cutoff - recent_window + 1

    recent = history[
        history["week"] >= recent_start
    ]

    recent_plays = plays[
        plays["week"] >= recent_start
    ]

    metadata = summarize_players(history)

    if metadata.empty:
        return None

    tagged = plays.merge(
        metadata[["player_id", "Position"]],
        on="player_id",
        how="left"
    )

    global_conversion = tagged.groupby(
        ["zone", "type"]
    ).agg(
        TD=("td", "sum"),
        N=("opportunity", "sum")
    ).to_dict("index")

    position_conversion = tagged.groupby(
        ["Position", "zone", "type"]
    ).agg(
        TD=("td", "sum"),
        N=("opportunity", "sum")
    ).to_dict("index")

    defense_games = pbp[
        pbp["defteam"].notna()
    ].groupby(
        "defteam"
    )["game_id"].nunique().to_dict()

    defense_tds = tagged.groupby(
        ["defteam", "Position"]
    )["td"].sum().to_dict()

    league_tds = tagged.groupby(
        "Position"
    )["td"].sum().to_dict()

    team_recent = recent_plays.groupby(
        "posteam"
    ).agg(
        opportunities=("opportunity", "sum"),
        red_zone=("rz", "sum"),
        goal_line=("goal", "sum")
    ).to_dict("index")

    player_groups = {
        str(pid): group
        for pid, group in history.groupby("player_id")
    }

    recent_groups = {
        str(pid): group
        for pid, group in recent.groupby("player_id")
    }

    play_groups = {
        str(pid): group
        for pid, group in plays.groupby("player_id")
    }

    recent_play_groups = {
        str(pid): group
        for pid, group in recent_plays.groupby("player_id")
    }

    return {
        "metadata": metadata,
        "players": player_groups,
        "recent": recent_groups,
        "plays": play_groups,
        "recent_plays": recent_play_groups,
        "global_conversion": global_conversion,
        "position_conversion": position_conversion,
        "defense_games": defense_games,
        "defense_tds": defense_tds,
        "league_tds": league_tds,
        "team_recent": team_recent,
        "cutoff": cutoff
    }


def conversion_rate(context, position, zone, kind):
    defaults = {
        "Outside Red Zone": 0.015,
        "Red Zone": 0.08,
        "Goal Line": 0.30
    }

    prior = defaults[zone]

    global_data = context[
        "global_conversion"
    ].get((zone, kind), {})

    global_rate = (
        global_data.get("TD", 0) + 30 * prior
    ) / (
        global_data.get("N", 0) + 30
    )

    position_data = context[
        "position_conversion"
    ].get((position, zone, kind), {})

    rate = (
        position_data.get("TD", 0) +
        30 * global_rate
    ) / (
        position_data.get("N", 0) + 30
    )

    return clamp(rate, 0.0001, 0.95)


# =========================================================
# TOUCHDOWN PREDICTION ENGINE
# =========================================================

def predict_player(
    context,
    player_id,
    opponent,
    team_override=None
):
    pid = str(player_id)

    history = context["players"].get(pid)

    if history is None or history.empty:
        return None

    history = history.sort_values("week")

    latest = history.iloc[-1]

    name = latest["player_display_name"]
    position = latest["position"]

    team = (
        team_override
        if team_override
        else latest["recent_team"]
    )

    games = history["week"].nunique()

    scores = history["scored_td"].sum()

    baseline = (scores + 1) / (games + 4)

    recent = context["recent"].get(
        pid,
        history.iloc[0:0]
    )

    recent_games = recent["week"].nunique()

    recent_scores = recent["scored_td"].sum()

    recent_probability = (
        recent_scores + 4 * baseline
    ) / (
        recent_games + 4
    )

    v6 = (
        0.65 * baseline +
        0.35 * recent_probability
    )

    player_plays = context["plays"].get(
        pid,
        pd.DataFrame()
    )

    recent_plays = context["recent_plays"].get(
        pid,
        pd.DataFrame()
    )

    expected_tds = 0.0

    zones = [
        "Outside Red Zone",
        "Red Zone",
        "Goal Line"
    ]

    if not player_plays.empty:
        season_counts = player_plays.groupby(
            ["zone", "type"]
        ).size().to_dict()

        if recent_plays.empty:
            recent_counts = {}
        else:
            recent_counts = recent_plays.groupby(
                ["zone", "type"]
            ).size().to_dict()

        for zone in zones:
            for kind in ["Carry", "Target"]:
                season_usage = safe_div(
                    season_counts.get((zone, kind), 0),
                    games
                )

                recent_usage = (
                    recent_counts.get((zone, kind), 0) +
                    4 * season_usage
                ) / (
                    recent_games + 4
                )

                projected_usage = (
                    0.60 * season_usage +
                    0.40 * recent_usage
                )

                rate = conversion_rate(
                    context,
                    position,
                    zone,
                    kind
                )

                expected_tds += (
                    projected_usage * rate
                )

    league_games = sum(
        context["defense_games"].values()
    )

    league_rate = safe_div(
        context["league_tds"].get(position, 0),
        league_games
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

    defense_factor = clamp(
        safe_div(
            opponent_rate,
            league_rate,
            1
        ),
        0.75,
        1.25
    )

    expected_tds *= defense_factor

    usage = 1 - math.exp(-expected_tds)

    if player_plays.empty:
        usage = baseline

    if recent_plays.empty:
        rz = 0
        goal = 0
        opportunities = 0
    else:
        current_team_plays = recent_plays[
            recent_plays["posteam"] == team
        ]

        rz = current_team_plays["rz"].sum()
        goal = current_team_plays["goal"].sum()
        opportunities = len(current_team_plays)

    team_data = context["team_recent"].get(
        team,
        {}
    )

    opportunity_share = safe_div(
        opportunities,
        team_data.get("opportunities", 0)
    )

    rz_share = safe_div(
        rz,
        team_data.get("red_zone", 0)
    )

    goal_share = safe_div(
        goal,
        team_data.get("goal_line", 0)
    )

    share_factor = clamp(
        1 + 0.15 * (
            rz_share - opportunity_share
        ),
        0.90,
        1.10
    )

    usage = clamp(usage * share_factor)

    weight = 0.45 * games / (games + 4)

    if player_plays.empty:
        weight = 0

    v7 = clamp(
        (1 - weight) * baseline +
        weight * usage
    )

    consensus = (
        usage + v7 + baseline + v6
    ) / 4

    weighted = (
        0.60 * usage +
        0.25 * v7 +
        0.10 * baseline +
        0.05 * v6
    )

    model_values = [
        usage,
        v7,
        baseline,
        v6
    ]

    spread = (
        max(model_values) -
        min(model_values)
    ) * 100

    if spread <= 5:
        agreement = "High"
    elif spread <= 10:
        agreement = "Moderate"
    else:
        agreement = "Low"

    return {
        "player_id": pid,
        "Player": name,
        "Team": team,
        "Position": position,
        "Opponent": opponent,
        "Games": games,
        "Touchdowns": int(
            history["touchdowns"].sum()
        ),
        "Recent Games": recent_games,
        "Last Week": int(latest["week"]),
        "Usage Probability": usage,
        "Weighted Consensus": clamp(weighted),
        "Consensus Probability": clamp(consensus),
        "V7 Probability": v7,
        "Season Probability": clamp(baseline),
        "V6 Probability": clamp(v6),
        "Model Spread": round(spread, 2),
        "Model Agreement": agreement,
        "Expected TDs": round(expected_tds, 4),
        "Defense Factor": round(defense_factor, 3),
        "Opponent Position TDs/Game": round(
            opponent_rate, 3
        ),
        "Recent Carries/Game": round(
            safe_div(
                recent["carries"].sum(),
                recent_games
            ), 2
        ),
        "Recent Targets/Game": round(
            safe_div(
                recent["targets"].sum(),
                recent_games
            ), 2
        ),
        "Recent Opportunities/Game": round(
            safe_div(
                recent["opportunities"].sum(),
                recent_games
            ), 2
        ),
        "Red Zone Opportunities": int(rz),
        "Goal Line Opportunities": int(goal),
        "Opportunity Share %": round(
            opportunity_share * 100, 2
        ),
        "Red Zone Share %": round(
            rz_share * 100, 2
        ),
        "Goal Line Share %": round(
            goal_share * 100, 2
        ),
        "Historical 2+ TD Rate %": round(
            history["scored_2td"].mean() * 100,
            2
        ),
        "Historical 3+ TD Rate %": round(
            history["scored_3td"].mean() * 100,
            2
        )
    }


def add_market_probabilities(
    predictions,
    first_counts,
    team_points,
    model
):
    if predictions.empty:
        return predictions

    df = predictions.copy()

    df["ATD Probability"] = df[model]

    df["2+ TD Probability"] = df[model].map(
        lambda p: poisson_multiple(p, 2)
    )

    df["3+ TD Probability"] = df[model].map(
        lambda p: poisson_multiple(p, 3)
    )

    df["First TD Count"] = df["player_id"].map(
        first_counts
    ).fillna(0)

    df["Projected Team Points"] = df["Team"].map(
        team_points
    ).fillna(22.5)

    df["First TD Weight"] = (
        df[model] *
        (
            1 +
            0.12 * df["First TD Count"]
        ) *
        (
            df["Projected Team Points"] / 22.5
        )
    )

    total_weight = df.groupby(
        "game_id"
    )["First TD Weight"].transform("sum")

    df["First TD Probability"] = (
        0.85 *
        df["First TD Weight"] /
        total_weight.replace(0, float("nan"))
    ).fillna(0)

    return df


@st.cache_data(ttl=1800, show_spinner=False)
def weekly_predictions(
    season,
    week,
    positions,
    minimum_games,
    recent_window,
    require_recent,
    filter_roster,
    model
):
    players = load_player_data(season)
    schedule = load_schedule(season)
    pbp = load_play_data(season)
    plays = build_opportunities(season)

    cutoff = min(
        week - 1,
        int(players["week"].max()),
        int(pbp["week"].max())
    )

    if cutoff < 1:
        return pd.DataFrame()

    history = players[
        players["week"] <= cutoff
    ]

    context = make_context(
        history,
        pbp,
        plays,
        recent_window,
        cutoff
    )

    if context is None:
        return pd.DataFrame()

    opponents = opponent_map(
        schedule,
        week
    )

    game_ids = game_map(
        schedule,
        week
    )

    rosters, source = load_rosters(season)

    historical_week = (
        week <= int(players["week"].max())
    )

    if historical_week:
        rosters, source = load_rosters(
            season,
            weekly=True
        )

        roster_data = roster_lookup(
            rosters,
            week - 1
        )
    else:
        roster_data = roster_lookup(
            rosters,
            week
        )

    result = []

    for _, row in context[
        "metadata"
    ].iterrows():
        if row["Position"] not in positions:
            continue

        if row["Games"] < minimum_games:
            continue

        if (
            require_recent and
            row["Last_Week"] < cutoff - 1
        ):
            continue

        pid = str(row["player_id"])

        roster = roster_data.get(pid, {})

        status = roster.get(
            "status",
            "Unknown"
        )

        team = roster.get(
            "team",
            row["Team"]
        )

        if team not in opponents:
            team = row["Team"]

        if team not in opponents:
            continue

        if (
            filter_roster and
            status in UNAVAILABLE
        ):
            continue

        prediction = predict_player(
            context,
            pid,
            opponents[team],
            team
        )

        if prediction is None:
            continue

        prediction["Roster Status"] = status

        prediction["game_id"] = game_ids[team]

        prediction["Week"] = week

        prediction["Season"] = season

        result.append(prediction)

    if not result:
        return pd.DataFrame()

    df = pd.DataFrame(result)

    first = first_touchdowns(season)

    first_counts = first[
        first["week"] <= cutoff
    ]["first_td_player"].value_counts().to_dict()

    projections = team_scoring_projections(
        schedule,
        week,
        use_market=not historical_week
    )

    points = (
        projections.set_index(
            "Team"
        )["Projected Points"].to_dict()
        if not projections.empty
        else {}
    )

    df = add_market_probabilities(
        df,
        first_counts,
        points,
        model
    )

    df["Probability"] = df[model]

    df["Fair Odds"] = df["Probability"].map(
        fair_odds
    )

    return df.sort_values(
        "Probability",
        ascending=False
    ).reset_index(drop=True)


# =========================================================
# WALK-FORWARD BACKTESTING
# =========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def run_backtest(
    season,
    positions,
    minimum_games,
    recent_window,
    population,
    require_recent
):
    players = load_player_data(season)
    schedule = load_schedule(season)
    pbp = load_play_data(season)
    plays = build_opportunities(season)
    first = first_touchdowns(season)

    rosters, _ = load_rosters(
        season,
        weekly=True
    )

    completed = schedule[
        schedule["home_score"].notna() &
        schedule["away_score"].notna()
    ]

    latest = min(
        int(players["week"].max()),
        int(pbp["week"].max())
    )

    output = []

    for week in range(2, latest + 1):
        cutoff = week - 1

        history = players[
            players["week"] < week
        ]

        if history.empty:
            continue

        actual = players[
            players["week"] == week
        ]

        actual_groups = actual.groupby(
            "player_id"
        )["touchdowns"].sum().to_dict()

        actual_ids = set(
            actual["player_id"].astype(str)
        )

        context = make_context(
            history,
            pbp,
            plays,
            recent_window,
            cutoff
        )

        if context is None:
            continue

        games = completed[
            completed["week"] == week
        ]

        if games.empty:
            continue

        opponents = opponent_map(
            games,
            week
        )

        game_ids = game_map(
            games,
            week
        )

        roster_data = roster_lookup(
            rosters,
            cutoff
        )

        predictions = []

        for _, row in context[
            "metadata"
        ].iterrows():
            pid = str(row["player_id"])

            if row["Position"] not in positions:
                continue

            if row["Games"] < minimum_games:
                continue

            if (
                require_recent and
                row["Last_Week"] < cutoff - 1
            ):
                continue

            if (
                population == "Actual Participants" and
                pid not in actual_ids
            ):
                continue

            roster = roster_data.get(pid, {})

            status = roster.get(
                "status",
                "Unknown"
            )

            if (
                population == "Pregame Eligible Players" and
                status in UNAVAILABLE
            ):
                continue

            team = roster.get(
                "team",
                row["Team"]
            )

            if team not in opponents:
                team = row["Team"]

            if team not in opponents:
                continue

            prediction = predict_player(
                context,
                pid,
                opponents[team],
                team
            )

            if prediction is None:
                continue

            prediction["game_id"] = game_ids[team]

            predictions.append(prediction)

        if not predictions:
            continue

        df = pd.DataFrame(predictions)

        first_counts = first[
            first["week"] < week
        ]["first_td_player"].value_counts().to_dict()

        team_projection = team_scoring_projections(
            schedule,
            week,
            use_market=False
        )

        points = (
            team_projection.set_index(
                "Team"
            )["Projected Points"].to_dict()
            if not team_projection.empty
            else {}
        )

        df = add_market_probabilities(
            df,
            first_counts,
            points,
            "Usage Probability"
        )

        first_actual = first[
            first["week"] == week
        ].set_index(
            "game_id"
        )["first_td_player"].to_dict()

        for _, row in df.iterrows():
            pid = row["player_id"]

            touchdowns = int(
                actual_groups.get(pid, 0)
            )

            first_player = first_actual.get(
                row["game_id"]
            )

            record = {
                "Season": season,
                "Week": week,
                "game_id": row["game_id"],
                "player_id": pid,
                "Player": row["Player"],
                "Position": row["Position"],
                "Team": row["Team"],
                "Opponent": row["Opponent"],
                "Actual": int(touchdowns >= 1),
                "Actual 2+": int(touchdowns >= 2),
                "Actual 3+": int(touchdowns >= 3),
                "Actual First": int(
                    pid == str(first_player)
                ),
                "Actual TD Count": touchdowns,
                "Fixed Probability": 0.25,
                "First TD Probability": row[
                    "First TD Probability"
                ],
                "2+ TD Probability": row[
                    "2+ TD Probability"
                ],
                "3+ TD Probability": row[
                    "3+ TD Probability"
                ]
            }

            for model in MODELS:
                record[model] = row[model]

            output.append(record)

    return pd.DataFrame(output)


def evaluate_models(df, models, actual_col="Actual"):
    if df.empty:
        return pd.DataFrame()

    records = []

    for model in models:
        if model not in df.columns:
            continue

        sample = df[
            [actual_col, model]
        ].dropna()

        if sample.empty:
            continue

        actual = sample[actual_col]

        predicted = sample[model]

        records.append({
            "Model": model,
            "Brier Score": brier_score(
                actual,
                predicted
            ),
            "Log Loss": log_loss(
                actual,
                predicted
            ),
            "Average Prediction %": (
                predicted.mean() * 100
            ),
            "Actual TD Rate %": (
                actual.mean() * 100
            ),
            "Bias (pp)": (
                predicted.mean() -
                actual.mean()
            ) * 100,
            "Observations": len(sample)
        })

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records).sort_values(
        "Brier Score"
    ).reset_index(drop=True)


# =========================================================
# ADVANCED CALIBRATION
# =========================================================

def fit_calibrator(
    training,
    model,
    actual_col="Actual",
    bins=10,
    strength=100
):
    data = training[
        [model, actual_col]
    ].dropna().copy()

    if data.empty:
        return {}

    data["bin"] = (
        data[model] * bins
    ).astype(int).clip(
        0,
        bins - 1
    )

    result = {}

    for bucket, group in data.groupby("bin"):
        average_prediction = group[model].mean()

        actual_sum = group[actual_col].sum()

        n = len(group)

        calibrated = (
            actual_sum +
            strength * average_prediction
        ) / (
            n + strength
        )

        result[int(bucket)] = {
            "raw": average_prediction,
            "calibrated": calibrated,
            "n": n
        }

    return result


def apply_calibrator(
    probability,
    calibration,
    bins=10
):
    p = clamp(probability)

    bucket = min(
        bins - 1,
        int(p * bins)
    )

    if bucket not in calibration:
        return p

    item = calibration[bucket]

    correction = (
        item["calibrated"] -
        item["raw"]
    )

    return clamp(p + correction)


def walk_forward_calibration(
    df,
    model,
    actual_col="Actual",
    position_specific=True,
    bins=10
):
    if df.empty:
        return pd.DataFrame()

    data = df.sort_values(
        ["Season", "Week"]
    ).copy()

    output = []

    previous = []

    for (_, _), group in data.groupby(
        ["Season", "Week"],
        sort=True
    ):
        group = group.copy()

        if previous:
            training = pd.concat(
                previous,
                ignore_index=True
            )

            if len(training) >= 200:
                global_calibration = fit_calibrator(
                    training,
                    model,
                    actual_col,
                    bins
                )

                position_calibrators = {}

                if position_specific:
                    for position, subset in training.groupby(
                        "Position"
                    ):
                        if len(subset) >= 300:
                            position_calibrators[position] = (
                                fit_calibrator(
                                    subset,
                                    model,
                                    actual_col,
                                    bins
                                )
                            )

                values = []

                for _, row in group.iterrows():
                    calibration = (
                        position_calibrators.get(
                            row["Position"],
                            global_calibration
                        )
                    )

                    values.append(
                        apply_calibrator(
                            row[model],
                            calibration,
                            bins
                        )
                    )

                group["Calibrated Probability"] = values

                output.append(group)

        previous.append(group)

    if not output:
        return pd.DataFrame()

    return pd.concat(
        output,
        ignore_index=True
    )


def calibration_report(
    df,
    model,
    actual_col="Actual"
):
    data = df.copy()

    data["Probability Band"] = pd.cut(
        data[model],
        bins=[
            0, .05, .10, .20, .30,
            .40, .50, .60, .70,
            .80, .90, 1
        ],
        include_lowest=True
    )

    report = data.groupby(
        "Probability Band",
        observed=True
    ).agg(
        Observations=(actual_col, "size"),
        Predicted=(model, "mean"),
        Actual=(actual_col, "mean")
    ).reset_index()

    report["Probability Band"] = report[
        "Probability Band"
    ].astype(str)

    report["Predicted %"] = (
        report["Predicted"] * 100
    ).round(2)

    report["Actual %"] = (
        report["Actual"] * 100
    ).round(2)

    report["Calibration Error (pp)"] = (
        report["Predicted %"] -
        report["Actual %"]
    ).round(2)

    return report.drop(
        columns=["Predicted", "Actual"]
    )


# =========================================================
# REPORTING
# =========================================================

def red_zone_report(players, plays):
    metadata = summarize_players(players)

    if metadata.empty or plays.empty:
        return pd.DataFrame()

    result = plays.groupby(
        ["player_id", "posteam"],
        as_index=False
    ).agg(
        Games=("game_id", "nunique"),
        Opportunities=("opportunity", "sum"),
        Red_Zone_Carries=("rz_carry", "sum"),
        Red_Zone_Targets=("rz_target", "sum"),
        Goal_Line_Carries=("goal_carry", "sum"),
        Goal_Line_Targets=("goal_target", "sum"),
        Red_Zone_Opportunities=("rz", "sum"),
        Goal_Line_Opportunities=("goal", "sum"),
        Touchdowns=("td", "sum")
    )

    result = result.merge(
        metadata[
            ["player_id", "Player", "Position"]
        ],
        on="player_id",
        how="left"
    )

    result = result.rename(
        columns={"posteam": "Team"}
    )

    return result.sort_values(
        "Red_Zone_Opportunities",
        ascending=False
    )


def defensive_report(players, pbp, plays):
    metadata = summarize_players(players)

    tagged = plays.merge(
        metadata[
            ["player_id", "Position"]
        ],
        on="player_id",
        how="left"
    )

    games = pbp.groupby(
        "defteam"
    )["game_id"].nunique()

    result = tagged.groupby(
        ["defteam", "Position"],
        as_index=False
    ).agg(
        Touchdowns=("td", "sum"),
        Opportunities=("opportunity", "sum"),
        Red_Zone_Opportunities=("rz", "sum"),
        Goal_Line_Opportunities=("goal", "sum")
    )

    result["Games"] = result["defteam"].map(games)

    for col in [
        "Touchdowns",
        "Opportunities",
        "Red_Zone_Opportunities",
        "Goal_Line_Opportunities"
    ]:
        result[col + "/Game"] = (
            result[col] /
            result["Games"]
        ).round(2)

    return result.rename(
        columns={"defteam": "Defense"}
    )


def opportunity_share_report(players, plays):
    report = red_zone_report(
        players,
        plays
    )

    if report.empty:
        return report

    for col in [
        "Opportunities",
        "Red_Zone_Opportunities",
        "Goal_Line_Opportunities"
    ]:
        total = report.groupby(
            "Team"
        )[col].transform("sum")

        report[col + " Share %"] = (
            report[col] /
            total.replace(0, float("nan")) *
            100
        ).fillna(0).round(2)

    return report


# =========================================================
# PREDICTION TRACKER
# =========================================================

TRACKER_COLUMNS = [
    "Season",
    "Week",
    "player_id",
    "Player",
    "Team",
    "Model",
    "Market",
    "Probability",
    "Sportsbook Odds",
    "Outcome",
    "Recorded At"
]

if "predictions" not in st.session_state:
    st.session_state.predictions = []


def save_prediction(record):
    existing = st.session_state.predictions

    key = (
        record["Season"],
        record["Week"],
        record["Player"],
        record["Market"],
        record["Model"]
    )

    for item in existing:
        old_key = (
            item.get("Season"),
            item.get("Week"),
            item.get("Player"),
            item.get("Market"),
            item.get("Model")
        )

        if old_key == key:
            return False

    existing.append(record)

    st.session_state.predictions = existing

    return True


def grade_predictions():
    records = st.session_state.predictions

    graded = 0

    season_cache = {}

    for record in records:
        if record.get("Outcome") != "Pending":
            continue

        season = int(record["Season"])
        week = int(record["Week"])

        if season not in season_cache:
            try:
                season_cache[season] = (
                    load_player_data(season),
                    load_schedule(season),
                    first_touchdowns(season)
                )
            except Exception:
                continue

        players, schedule, first = season_cache[
            season
        ]

        team = normalize_team(
            record.get("Team", "")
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

        actual = players[
            (players["week"] == week) &
            (players["recent_team"] == team)
        ]

        pid = str(
            record.get("player_id", "")
        )

        if pid and pid != "nan":
            matched = actual[
                actual["player_id"].astype(str) == pid
            ]
        else:
            matched = actual[
                actual[
                    "player_display_name"
                ].str.lower() ==
                str(record["Player"]).lower()
            ]

        if matched.empty:
            continue

        pid = str(
            matched.iloc[0]["player_id"]
        )

        touchdowns = matched["touchdowns"].sum()

        market = record.get(
            "Market",
            "Anytime TD"
        )

        if market == "Anytime TD":
            success = touchdowns >= 1

        elif market == "2+ TD":
            success = touchdowns >= 2

        elif market == "3+ TD":
            success = touchdowns >= 3

        elif market == "First TD":
            game_id = games.iloc[0]["game_id"]

            first_result = first[
                first["game_id"] == game_id
            ]

            if first_result.empty:
                pbp = load_play_data(season)

                game_plays = pbp[
                    pbp["game_id"] == game_id
                ]

                if game_plays.empty:
                    continue

                if game_plays["touchdown"].sum() > 0:
                    continue

                success = False

            else:
                first_player = first_result.iloc[0][
                    "first_td_player"
                ]

                if pd.isna(first_player):
                    continue

                success = pid == str(first_player)

        else:
            continue

        record["Outcome"] = (
            "Scored" if success else "Did Not Score"
        )

        graded += 1

    st.session_state.predictions = records

    return graded


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🏈 TD Edge Analytics")

st.sidebar.caption(
    f"Version {VERSION}"
)

current_year = datetime.now().year

season_options = list(
    range(current_year, 2017, -1)
)

season = st.sidebar.selectbox(
    "NFL Season",
    season_options
)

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
    "ATD Calculator",
    "Historical Backtesting",
    "Calibration Lab",
    "Position Model Analysis",
    "Injury Impact",
    "Performance Tracker"
]

page = st.sidebar.radio(
    "Navigation",
    PAGES
)

st.sidebar.divider()

st.sidebar.caption(
    "Data source: nflverse"
)

st.sidebar.caption(
    "Historical research and experimental "
    "probability estimates. Not guaranteed outcomes."
)

if st.sidebar.button("Refresh NFL Data"):
    st.cache_data.clear()
    st.rerun()

try:
    with st.spinner("Loading NFL data..."):
        players = load_player_data(season)
        schedule = load_schedule(season)

except Exception as exc:
    st.error(
        f"Unable to load season {season}: {exc}"
    )

    st.info(
        "Select another season or refresh the data."
    )

    st.stop()

if players.empty:
    st.warning("No player data available.")

    st.stop()

latest_week = int(
    players["week"].max()
)

default_week = current_week(schedule)

summary = summarize_players(players)


# =========================================================
# SHARED PREDICTION CONTROLS
# =========================================================

def prediction_controls(prefix):
    c1, c2, c3, c4 = st.columns(4)

    weeks = list(range(1, 19))

    week_index = weeks.index(
        max(1, min(18, default_week))
    )

    week = c1.selectbox(
        "NFL Week",
        weeks,
        index=week_index,
        key=prefix + "_week"
    )

    model = c2.selectbox(
        "Prediction Model",
        MODELS,
        key=prefix + "_model"
    )

    recent_window = c3.slider(
        "Recent Weeks",
        2, 8, 4,
        key=prefix + "_recent"
    )

    minimum_games = c4.slider(
        "Minimum Games",
        1, 10, 3,
        key=prefix + "_minimum"
    )

    positions = st.multiselect(
        "Eligible Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"],
        key=prefix + "_positions"
    )

    require_recent = st.checkbox(
        "Exclude players absent from the last two data weeks",
        value=True,
        key=prefix + "_participation"
    )

    filter_roster = st.checkbox(
        "Exclude known unavailable roster statuses",
        value=True,
        key=prefix + "_roster"
    )

    st.caption(
        "Unknown roster statuses remain eligible. "
        "Confirm official active lists separately."
    )

    if not positions:
        st.warning("Select at least one position.")

        st.stop()

    with st.spinner("Calculating probabilities..."):
        df = weekly_predictions(
            season,
            week,
            tuple(positions),
            minimum_games,
            recent_window,
            require_recent,
            filter_roster,
            model
        )

    if df.empty:
        st.warning(
            "No eligible players for these settings."
        )

        st.stop()

    return df, week, model


def filter_games(df, prefix):
    options = ["All Games"]

    game_labels = {}

    for game_id, group in df.groupby("game_id"):
        teams = sorted(
            set(group["Team"]) |
            set(group["Opponent"])
        )

        label = " vs ".join(teams)

        game_labels[label] = game_id

        options.append(label)

    selected = st.selectbox(
        "Filter Game",
        options,
        key=prefix + "_game"
    )

    if selected != "All Games":
        df = df[
            df["game_id"] ==
            game_labels[selected]
        ]

    return df


def sportsbook_comparison(
    df,
    probability_col,
    prefix
):
    st.subheader("Sportsbook Odds Comparison")

    st.caption(
        "Enter American odds manually. "
        "Positive estimated EV does not establish "
        "actual profitability."
    )

    odds_table = df[
        [
            "player_id",
            "Player",
            "Team",
            probability_col
        ]
    ].copy()

    odds_table = odds_table.rename(
        columns={
            probability_col: "Model Probability"
        }
    )

    odds_table["Sportsbook Odds"] = float("nan")

    edited = st.data_editor(
        odds_table,
        use_container_width=True,
        hide_index=True,
        disabled=[
            "player_id",
            "Player",
            "Team",
            "Model Probability"
        ],
        column_config={
            "player_id": None,
            "Model Probability": (
                st.column_config.NumberColumn(
                    format="%.4f"
                )
            ),
            "Sportsbook Odds": (
                st.column_config.NumberColumn(
                    step=1
                )
            )
        },
        key=prefix + "_odds_editor"
    )

    output = []

    for _, row in edited.iterrows():
        odds = row["Sportsbook Odds"]

        if pd.isna(odds):
            continue

        implied = implied_probability(odds)

        if implied is None:
            continue

        p = row["Model Probability"]

        output.append({
            "Player": row["Player"],
            "Team": row["Team"],
            "Sportsbook Odds": int(odds),
            "Fair Odds": fair_odds(p),
            "Model Probability %": round(
                p * 100, 2
            ),
            "Implied Probability %": round(
                implied * 100, 2
            ),
            "Edge (pp)": round(
                (p - implied) * 100,
                2
            ),
            "Estimated EV %": round(
                expected_value(p, odds) * 100,
                2
            )
        })

    if output:
        result = pd.DataFrame(output).sort_values(
            "Estimated EV %",
            ascending=False
        )

        display_table(result)

        export_csv(
            result,
            "sportsbook_comparison.csv",
            prefix + "_odds_export"
        )

    else:
        st.info(
            "Enter valid sportsbook odds to calculate "
            "implied probabilities and estimated value."
        )


def save_top_predictions(
    df,
    week,
    model,
    market,
    probability_col,
    prefix
):
    count = st.number_input(
        "Number of predictions to record",
        min_value=1,
        max_value=max(
            1,
            min(100, len(df))
        ),
        value=min(10, len(df)),
        key=prefix + "_save_count"
    )

    if st.button(
        "Record Top Predictions",
        key=prefix + "_save_button"
    ):
        added = 0

        ordered = df.sort_values(
            probability_col,
            ascending=False
        ).head(int(count))

        for _, row in ordered.iterrows():
            record = {
                "Season": season,
                "Week": week,
                "player_id": row["player_id"],
                "Player": row["Player"],
                "Team": row["Team"],
                "Model": model,
                "Market": market,
                "Probability": float(
                    row[probability_col]
                ),
                "Sportsbook Odds": None,
                "Outcome": "Pending",
                "Recorded At": datetime.now().isoformat()
            }

            if save_prediction(record):
                added += 1

        st.success(
            f"Recorded {added} new predictions."
        )


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":
    st.markdown("""
    <div class="hero">
        <h1>TD Edge Analytics 10.0</h1>
        <p>
        NFL touchdown research, statistical modeling,
        matchup intelligence and historical validation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("NFL Season", season)

    c2.metric("Latest Data Week", latest_week)

    c3.metric(
        "Players Tracked",
        players["player_id"].nunique()
    )

    c4.metric(
        "Total Touchdowns",
        int(players["touchdowns"].sum())
    )

    st.subheader("Version 10.0 Research Platform")

    st.markdown("""
- Six selectable touchdown prediction models
- Usage-weighted consensus model
- Walk-forward probability calibration
- Position-specific calibration and evaluation
- Anytime, first, 2+ and 3+ touchdown research
- Historical validation for all four touchdown markets
- Team scoring projections
- Defensive matchup adjustments
- Roster eligibility filtering
- Manual sportsbook odds comparison
- Automatic completed-game prediction grading
- CSV prediction backups
    """)

    st.subheader("Season Touchdown Leaders")

    leaders = summary.sort_values(
        "Touchdowns",
        ascending=False
    ).head(20)

    st.bar_chart(
        leaders.set_index("Player")["Touchdowns"]
    )

    display_table(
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
        ]
    )

    st.subheader("Model Development")

    st.info(
        "Usage Probability is the default based on "
        "the previous Version 9.0 backtest. "
        "Weighted Consensus is an experimental "
        "challenger model. Calibration is evaluated "
        "separately before use in live predictions."
    )


# =========================================================
# NFL SCHEDULE
# =========================================================

elif page == "NFL Schedule":
    st.title("NFL Schedule")

    week = st.selectbox(
        "NFL Week",
        list(range(1, 19)),
        index=max(
            0,
            min(17, default_week - 1)
        )
    )

    games = schedule[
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
        "stadium",
        "roof",
        "temp",
        "wind"
    ]

    columns = [
        col for col in columns
        if col in games.columns
    ]

    display_table(games[columns])

    export_csv(
        games[columns],
        "nfl_schedule.csv"
    )


# =========================================================
# MAIN PREDICTION PAGES
# =========================================================

elif page in [
    "Touchdown Probability Engine",
    "Game Matchup Research",
    "Weekly Leaderboard",
    "Best Value Leaderboard"
]:
    st.title(page)

    prefix = page.replace(" ", "_")

    df, week, model = prediction_controls(
        prefix
    )

    if page in [
        "Touchdown Probability Engine",
        "Game Matchup Research"
    ]:
        df = filter_games(
            df,
            prefix
        )

    teams = st.multiselect(
        "Filter Teams",
        sorted(df["Team"].unique()),
        key=prefix + "_teams"
    )

    if teams:
        df = df[df["Team"].isin(teams)]

    df = df.sort_values(
        "Probability",
        ascending=False
    )

    if df.empty:
        st.warning("No matching players.")

        st.stop()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Eligible Players",
        len(df)
    )

    c2.metric(
        "Top Ranked Player",
        df.iloc[0]["Player"]
    )

    c3.metric(
        "Highest Probability",
        f"{df.iloc[0]['Probability'] * 100:.1f}%"
    )

    if page == "Best Value Leaderboard":
        sportsbook_comparison(
            df,
            "Probability",
            prefix
        )

    else:
        tabs = st.tabs([
            "All Players",
            "Team Breakdown",
            "Defensive Comparison",
            "Player Breakdown",
            "Sportsbook Edge",
            "Record Predictions"
        ])

        with tabs[0]:
            shown = df.copy()

            shown["Rank"] = range(
                1,
                len(shown) + 1
            )

            shown = percent_table(
                shown,
                ["Probability"] + MODELS
            )

            columns = [
                "Rank",
                "Player",
                "Team",
                "Position",
                "Opponent",
                "Probability",
                "Fair Odds",
                "Games",
                "Touchdowns",
                "Recent Opportunities/Game",
                "Red Zone Opportunities",
                "Goal Line Opportunities",
                "Roster Status",
                "Model Agreement"
            ] + MODELS

            display_table(shown[columns])

            export_csv(
                shown,
                "weekly_predictions.csv",
                prefix + "_export"
            )

        with tabs[1]:
            team_summary = df.groupby(
                "Team",
                as_index=False
            ).agg(
                Eligible_Players=("Player", "size"),
                Expected_TDs=("Expected TDs", "sum"),
                Average_Probability=("Probability", "mean"),
                Projected_Points=("Projected Team Points", "first")
            )

            team_summary["Average_Probability"] = (
                team_summary["Average_Probability"] *
                100
            ).round(2)

            display_table(
                team_summary.sort_values(
                    "Projected_Points",
                    ascending=False
                )
            )

        with tabs[2]:
            display_table(
                df[
                    [
                        "Player",
                        "Team",
                        "Opponent",
                        "Position",
                        "Defense Factor",
                        "Opponent Position TDs/Game",
                        "Expected TDs"
                    ]
                ]
            )

        with tabs[3]:
            player_names = df["Player"].tolist()

            selected = st.selectbox(
                "Select Player",
                player_names,
                key=prefix + "_player"
            )

            row = df[
                df["Player"] == selected
            ].iloc[0]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "ATD Probability",
                f"{row['Probability'] * 100:.2f}%"
            )

            c2.metric(
                "2+ TD Probability",
                f"{row['2+ TD Probability'] * 100:.2f}%"
            )

            c3.metric(
                "3+ TD Probability",
                f"{row['3+ TD Probability'] * 100:.2f}%"
            )

            comparison = pd.DataFrame({
                "Model": MODELS,
                "Probability %": [
                    row[m] * 100
                    for m in MODELS
                ]
            })

            st.bar_chart(
                comparison.set_index(
                    "Model"
                )["Probability %"]
            )

            history = players[
                (
                    players["player_id"].astype(str) ==
                    row["player_id"]
                ) &
                (players["week"] < week)
            ]

            display_table(
                history[
                    [
                        "week",
                        "recent_team",
                        "touchdowns",
                        "carries",
                        "targets",
                        "opportunities"
                    ]
                ]
            )

        with tabs[4]:
            sportsbook_comparison(
                df,
                "Probability",
                prefix
            )

        with tabs[5]:
            save_top_predictions(
                df,
                week,
                model,
                "Anytime TD",
                "Probability",
                prefix
            )


# =========================================================
# FIRST TOUCHDOWN
# =========================================================

elif page == "First Touchdown":
    st.title("First Touchdown")

    df, week, model = prediction_controls(
        "first_td"
    )

    st.warning(
        "Experimental first-touchdown model. "
        "85% of game-level probability is allocated "
        "to eligible players. The remaining 15% "
        "represents other scorers or no touchdown."
    )

    df = filter_games(
        df,
        "first_td"
    )

    df = df.sort_values(
        "First TD Probability",
        ascending=False
    )

    df["First TD Fair Odds"] = df[
        "First TD Probability"
    ].map(fair_odds)

    shown = percent_table(
        df,
        [
            "First TD Probability",
            "ATD Probability"
        ]
    )

    display_table(
        shown[
            [
                "Player",
                "Team",
                "Opponent",
                "Position",
                "First TD Probability",
                "First TD Fair Odds",
                "First TD Count",
                "ATD Probability",
                "Projected Team Points",
                "Roster Status"
            ]
        ]
    )

    export_csv(
        shown,
        "first_touchdown_predictions.csv"
    )

    with st.expander("Sportsbook Comparison"):
        sportsbook_comparison(
            df,
            "First TD Probability",
            "first_market"
        )

    with st.expander("Record Predictions"):
        save_top_predictions(
            df,
            week,
            model,
            "First TD",
            "First TD Probability",
            "first_market"
        )


# =========================================================
# MULTIPLE TOUCHDOWNS
# =========================================================

elif page == "Multiple Touchdowns":
    st.title("Multiple Touchdowns")

    df, week, model = prediction_controls(
        "multiple"
    )

    st.caption(
        "Poisson-based estimates derived from "
        "anytime touchdown probabilities. "
        "Historical evaluation is available "
        "in Historical Backtesting."
    )

    market = st.selectbox(
        "Touchdown Market",
        ["2+ TD", "3+ TD"]
    )

    probability_col = market + " Probability"

    df = filter_games(
        df,
        "multiple"
    )

    df = df.sort_values(
        probability_col,
        ascending=False
    )

    df["2+ TD Fair Odds"] = df[
        "2+ TD Probability"
    ].map(fair_odds)

    df["3+ TD Fair Odds"] = df[
        "3+ TD Probability"
    ].map(fair_odds)

    shown = percent_table(
        df,
        [
            "ATD Probability",
            "2+ TD Probability",
            "3+ TD Probability"
        ]
    )

    display_table(
        shown[
            [
                "Player",
                "Team",
                "Opponent",
                "Position",
                "ATD Probability",
                "2+ TD Probability",
                "2+ TD Fair Odds",
                "3+ TD Probability",
                "3+ TD Fair Odds",
                "Historical 2+ TD Rate %",
                "Historical 3+ TD Rate %",
                "Goal Line Opportunities",
                "Roster Status"
            ]
        ]
    )

    export_csv(
        shown,
        "multiple_touchdowns.csv"
    )

    with st.expander("Sportsbook Comparison"):
        sportsbook_comparison(
            df,
            probability_col,
            "multiple_market"
        )

    with st.expander("Record Predictions"):
        save_top_predictions(
            df,
            week,
            model,
            market,
            probability_col,
            "multiple_market"
        )


# =========================================================
# TEAM SCORING
# =========================================================

elif page == "Team Scoring Projections":
    st.title("Team Scoring Projections")

    week = st.selectbox(
        "NFL Week",
        list(range(1, 19)),
        index=max(
            0,
            min(17, default_week - 1)
        )
    )

    use_market = st.checkbox(
        "Include available market totals",
        value=True
    )

    result = team_scoring_projections(
        schedule,
        week,
        use_market
    )

    if result.empty:
        st.warning("No scheduled games.")

    else:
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
            result.iloc[0]["Projected Points"]
        )

        st.caption(
            "Historical scoring and available "
            "schedule market lines are blended. "
            "Market lines are not guaranteed live."
        )

        display_table(result)

        st.bar_chart(
            result.set_index(
                "Team"
            )["Projected Points"]
        )

        export_csv(
            result,
            "team_scoring_projections.csv"
        )


# =========================================================
# MODEL AGREEMENT
# =========================================================

elif page == "Model Agreement":
    st.title("Model Agreement")

    df, week, model = prediction_controls(
        "agreement"
    )

    agreement = st.multiselect(
        "Model Agreement",
        ["High", "Moderate", "Low"],
        default=["High", "Moderate", "Low"]
    )

    df = df[
        df["Model Agreement"].isin(agreement)
    ]

    st.caption(
        "Agreement measures model similarity, "
        "not statistically validated confidence."
    )

    shown = percent_table(
        df,
        MODELS
    )

    display_table(
        shown[
            [
                "Player",
                "Team",
                "Opponent",
                "Position"
            ] +
            MODELS +
            [
                "Model Spread",
                "Model Agreement",
                "Roster Status"
            ]
        ]
    )

    export_csv(
        shown,
        "model_agreement.csv"
    )


# =========================================================
# PLAYER ANALYTICS
# =========================================================

elif page in [
    "Player Analytics",
    "Recent Performance"
]:
    st.title(page)

    if page == "Recent Performance":
        window = st.slider(
            "Recent Weeks",
            1, 10, 4
        )

        data = players[
            players["week"] >=
            latest_week - window + 1
        ]

    else:
        data = players

    report = summarize_players(data)

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"]
    )

    teams = st.multiselect(
        "Teams",
        sorted(report["Team"].unique())
    )

    name = st.text_input(
        "Search Player"
    )

    minimum = st.slider(
        "Minimum Games",
        1, 10, 1
    )

    report = report[
        report["Position"].isin(positions) &
        (report["Games"] >= minimum)
    ]

    if teams:
        report = report[
            report["Team"].isin(teams)
        ]

    if name:
        report = report[
            report["Player"].str.contains(
                name,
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
            "2+ TD Rate %",
            "3+ TD Rate %",
            "Carries/Game",
            "Targets/Game"
        ]
    )

    report = report.sort_values(
        sort_by,
        ascending=False
    )

    display_table(
        report.drop(
            columns=["player_id"]
        )
    )

    if not report.empty:
        st.bar_chart(
            report.head(20).set_index(
                "Player"
            )[sort_by]
        )

    export_csv(
        report,
        "player_analytics.csv"
    )


# =========================================================
# RED ZONE
# =========================================================

elif page == "Red Zone Report":
    st.title("Red Zone Report")

    plays = build_opportunities(season)

    window = st.selectbox(
        "Data Window",
        ["Full Season", "Last 2 Weeks",
         "Last 4 Weeks", "Last 6 Weeks"]
    )

    if window != "Full Season":
        n = int(window.split()[1])

        plays = plays[
            plays["week"] >=
            latest_week - n + 1
        ]

    report = red_zone_report(
        players,
        plays
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"]
    )

    report = report[
        report["Position"].isin(positions)
    ]

    teams = st.multiselect(
        "Teams",
        sorted(report["Team"].unique())
    )

    if teams:
        report = report[
            report["Team"].isin(teams)
        ]

    sort_by = st.selectbox(
        "Sort By",
        [
            "Red_Zone_Opportunities",
            "Goal_Line_Opportunities",
            "Red_Zone_Carries",
            "Red_Zone_Targets",
            "Touchdowns"
        ]
    )

    report = report.sort_values(
        sort_by,
        ascending=False
    )

    display_table(report)

    export_csv(
        report,
        "red_zone_report.csv"
    )


# =========================================================
# DEFENSIVE MATCHUPS
# =========================================================

elif page == "Defensive Matchups":
    st.title("Defensive Matchups")

    pbp = load_play_data(season)
    plays = build_opportunities(season)

    window = st.selectbox(
        "Data Window",
        ["Full Season", "Last 4 Weeks",
         "Last 6 Weeks"]
    )

    if window != "Full Season":
        n = int(window.split()[1])

        pbp = pbp[
            pbp["week"] >=
            latest_week - n + 1
        ]

        plays = plays[
            plays["week"] >=
            latest_week - n + 1
        ]

    report = defensive_report(
        players,
        pbp,
        plays
    )

    position = st.selectbox(
        "Position",
        POSITIONS,
        index=1
    )

    report = report[
        report["Position"] == position
    ]

    report = report.sort_values(
        "Touchdowns/Game",
        ascending=False
    )

    display_table(report)

    st.bar_chart(
        report.set_index(
            "Defense"
        )["Touchdowns/Game"]
    )

    export_csv(
        report,
        "defensive_matchups.csv"
    )


# =========================================================
# OPPORTUNITY SHARE
# =========================================================

elif page == "Team Opportunity Share":
    st.title("Team Opportunity Share")

    plays = build_opportunities(season)

    window = st.slider(
        "Recent Weeks",
        1, 18, 4
    )

    plays = plays[
        plays["week"] >=
        latest_week - window + 1
    ]

    report = opportunity_share_report(
        players,
        plays
    )

    if report.empty:
        st.warning("No opportunity data.")

        st.stop()

    team = st.selectbox(
        "Team",
        sorted(report["Team"].unique())
    )

    report = report[
        report["Team"] == team
    ]

    report = report.sort_values(
        "Opportunities Share %",
        ascending=False
    )

    display_table(report)

    st.bar_chart(
        report.set_index(
            "Player"
        )["Opportunities Share %"]
    )

    export_csv(
        report,
        "team_opportunity_share.csv"
    )


# =========================================================
# ATD CALCULATOR
# =========================================================

elif page == "ATD Calculator":
    st.title("Touchdown Probability Calculator")

    c1, c2 = st.columns(2)

    probability = c1.slider(
        "Model Probability (%)",
        1.0, 99.0, 40.0,
        step=0.5
    ) / 100

    odds = c2.number_input(
        "American Sportsbook Odds",
        value=150,
        step=5
    )

    implied = implied_probability(odds)

    if implied is None:
        st.error(
            "Enter American odds of +100 or greater, "
            "or -100 or lower."
        )

    else:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Model Probability",
            f"{probability * 100:.2f}%"
        )

        c2.metric(
            "Fair Odds",
            fair_odds(probability)
        )

        c3.metric(
            "Implied Probability",
            f"{implied * 100:.2f}%"
        )

        c4.metric(
            "Probability Difference",
            f"{(probability - implied) * 100:+.2f} pp"
        )

        st.metric(
            "Estimated EV",
            f"{expected_value(probability, odds) * 100:+.2f}%"
        )

        st.caption(
            "This is a mathematical estimate using "
            "your entered probability, not a guaranteed return."
        )

    st.subheader("Multiple Touchdown Estimates")

    c1, c2 = st.columns(2)

    c1.metric(
        "2+ TD Probability",
        f"{poisson_multiple(probability, 2) * 100:.2f}%"
    )

    c2.metric(
        "3+ TD Probability",
        f"{poisson_multiple(probability, 3) * 100:.2f}%"
    )


# =========================================================
# HISTORICAL BACKTESTING
# =========================================================

elif page == "Historical Backtesting":
    st.title("Historical Backtesting")

    st.caption(
        "Walk-forward evaluation uses only earlier "
        "weeks for model inputs. Lower Brier score "
        "and log loss are better."
    )

    seasons = st.multiselect(
        "Seasons to Test",
        season_options,
        default=[
            s for s in [
                season,
                season - 1,
                season - 2
            ]
            if s in season_options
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
            "Actual Participants"
        ]
    )

    st.caption(
        "Pregame eligibility uses prior participation "
        "and prior-week roster records. Missing player "
        "statistics count as no touchdown. "
        "This is not sportsbook settlement logic."
    )

    c1, c2 = st.columns(2)

    minimum = c1.slider(
        "Minimum Prior Games",
        1, 10, 3
    )

    window = c2.slider(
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
        if not seasons or not positions:
            st.error(
                "Select seasons and positions."
            )

        else:
            progress = st.progress(0)

            results = []

            failures = []

            for i, test_season in enumerate(
                sorted(seasons)
            ):
                try:
                    with st.spinner(
                        f"Testing {test_season}..."
                    ):
                        result = run_backtest(
                            test_season,
                            tuple(positions),
                            minimum,
                            window,
                            population,
                            require_recent
                        )

                    if not result.empty:
                        results.append(result)

                except Exception as exc:
                    failures.append(
                        f"{test_season}: {exc}"
                    )

                progress.progress(
                    (i + 1) / len(seasons)
                )

            if failures:
                st.warning(
                    "Some seasons could not be tested: " +
                    "; ".join(failures)
                )

            if results:
                st.session_state.backtest_results = (
                    pd.concat(
                        results,
                        ignore_index=True
                    )
                )

                st.session_state.backtest_settings = {
                    "seasons": seasons,
                    "positions": positions,
                    "minimum": minimum,
                    "window": window,
                    "population": population,
                    "require_recent": require_recent
                }

            else:
                st.error(
                    "No backtest results available."
                )

    if "backtest_results" in st.session_state:
        results = st.session_state.backtest_results

        settings = st.session_state.get(
            "backtest_settings",
            {}
        )

        st.caption(
            "Displayed test settings: " +
            json.dumps(settings)
        )

        models = MODELS + [
            "Fixed Probability"
        ]

        leaderboard = evaluate_models(
            results,
            models
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Observations",
            f"{len(results):,}"
        )

        c2.metric(
            "Best Model",
            leaderboard.iloc[0]["Model"]
        )

        c3.metric(
            "Best Brier Score",
            f"{leaderboard.iloc[0]['Brier Score']:.4f}"
        )

        st.subheader(
            "Overall Model Leaderboard"
        )

        display_table(
            leaderboard.round(4)
        )

        st.bar_chart(
            leaderboard.set_index(
                "Model"
            )["Brier Score"]
        )

        st.subheader(
            "Season-by-Season Comparison"
        )

        season_reports = []

        for test_season, group in results.groupby(
            "Season"
        ):
            report = evaluate_models(
                group,
                models
            )

            report.insert(
                0,
                "Season",
                test_season
            )

            season_reports.append(report)

        display_table(
            pd.concat(
                season_reports,
                ignore_index=True
            ).round(4)
        )

        st.subheader(
            "First and Multiple Touchdown Backtesting"
        )

        market_results = []

        market_configs = [
            (
                "First TD",
                "First TD Probability",
                "Actual First"
            ),
            (
                "2+ TD",
                "2+ TD Probability",
                "Actual 2+"
            ),
            (
                "3+ TD",
                "3+ TD Probability",
                "Actual 3+"
            )
        ]

        for market, prediction_col, actual_col in (
            market_configs
        ):
            evaluation = evaluate_models(
                results,
                [prediction_col],
                actual_col
            )

            if not evaluation.empty:
                evaluation.insert(
                    0,
                    "Market",
                    market
                )

                market_results.append(
                    evaluation
                )

        if market_results:
            display_table(
                pd.concat(
                    market_results,
                    ignore_index=True
                ).round(4)
            )

        st.caption(
            "These are player-level market evaluations "
            "using Usage Probability as the underlying "
            "ATD model. First-TD outcomes are dependent "
            "within games. Missing first-scorer identities "
            "are not independently verified."
        )

        st.subheader(
            "First Touchdown Game-Level Evaluation"
        )

        game_results = []

        for keys, group in results.groupby(
            ["Season", "Week", "game_id"]
        ):
            probability_sum = group[
                "First TD Probability"
            ].sum()

            other_probability = max(
                0,
                1 - probability_sum
            )

            winners = group[
                group["Actual First"] == 1
            ]

            if winners.empty:
                winner_probability = other_probability
            else:
                winner_probability = winners.iloc[0][
                    "First TD Probability"
                ]

            game_results.append({
                "Season": keys[0],
                "Week": keys[1],
                "game_id": keys[2],
                "Winner Probability": winner_probability,
                "Other Probability": other_probability,
                "Game Log Loss": -math.log(
                    max(
                        0.000001,
                        winner_probability
                    )
                )
            })

        if game_results:
            game_df = pd.DataFrame(
                game_results
            )

            c1, c2 = st.columns(2)

            c1.metric(
                "Games Evaluated",
                len(game_df)
            )

            c2.metric(
                "Game-Level Log Loss",
                f"{game_df['Game Log Loss'].mean():.4f}"
            )

            display_table(
                game_df.head(100)
            )

        st.subheader(
            "Probability Calibration"
        )

        calibration_model = st.selectbox(
            "Model to Evaluate",
            MODELS
        )

        calibration = calibration_report(
            results,
            calibration_model
        )

        display_table(calibration)

        st.line_chart(
            calibration.set_index(
                "Probability Band"
            )[
                ["Predicted %", "Actual %"]
            ]
        )

        export_csv(
            results,
            "historical_backtest_results.csv"
        )


# =========================================================
# CALIBRATION LAB
# =========================================================

elif page == "Calibration Lab":
    st.title("Advanced Calibration Lab")

    st.caption(
        "Calibration is trained only on observations "
        "from earlier weeks and seasons."
    )

    if "backtest_results" not in st.session_state:
        st.info(
            "Run Historical Backtesting first. "
            "Then return to Calibration Lab."
        )

    else:
        results = st.session_state.backtest_results

        market = st.selectbox(
            "Market",
            MARKETS
        )

        if market == "Anytime TD":
            model = st.selectbox(
                "Model",
                MODELS
            )

            actual_col = "Actual"

        elif market == "First TD":
            model = "First TD Probability"
            actual_col = "Actual First"

        elif market == "2+ TD":
            model = "2+ TD Probability"
            actual_col = "Actual 2+"

        else:
            model = "3+ TD Probability"
            actual_col = "Actual 3+"

        position_specific = st.checkbox(
            "Use Position-Specific Calibration",
            value=True
        )

        bins = st.slider(
            "Calibration Bins",
            5, 20, 10
        )

        if st.button(
            "Run Walk-Forward Calibration",
            type="primary"
        ):
            with st.spinner(
                "Training on earlier observations..."
            ):
                calibrated = walk_forward_calibration(
                    results,
                    model,
                    actual_col,
                    position_specific,
                    bins
                )

            st.session_state.calibration_results = (
                calibrated
            )

            st.session_state.calibration_model = model

            st.session_state.calibration_actual = (
                actual_col
            )

        if "calibration_results" in st.session_state:
            calibrated = st.session_state[
                "calibration_results"
            ]

            tested_model = st.session_state[
                "calibration_model"
            ]

            tested_actual = st.session_state[
                "calibration_actual"
            ]

            if calibrated.empty:
                st.warning(
                    "Insufficient historical observations."
                )

            else:
                raw = brier_score(
                    calibrated[tested_actual],
                    calibrated[tested_model]
                )

                corrected = brier_score(
                    calibrated[tested_actual],
                    calibrated[
                        "Calibrated Probability"
                    ]
                )

                raw_log = log_loss(
                    calibrated[tested_actual],
                    calibrated[tested_model]
                )

                calibrated_log = log_loss(
                    calibrated[tested_actual],
                    calibrated[
                        "Calibrated Probability"
                    ]
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Raw Brier",
                    f"{raw:.5f}"
                )

                c2.metric(
                    "Calibrated Brier",
                    f"{corrected:.5f}"
                )

                c3.metric(
                    "Test Observations",
                    len(calibrated)
                )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Raw Log Loss",
                    f"{raw_log:.5f}"
                )

                c2.metric(
                    "Calibrated Log Loss",
                    f"{calibrated_log:.5f}"
                )

                if (
                    corrected < raw and
                    calibrated_log < raw_log
                ):
                    st.success(
                        "Calibration improved both "
                        "metrics in this historical test."
                    )

                else:
                    st.warning(
                        "Calibration did not improve "
                        "both metrics. Retain raw "
                        "predictions pending further testing."
                    )

                st.caption(
                    "Calibration is not automatically "
                    "applied to live predictions. "
                    "Individual first-TD calibration "
                    "does not preserve game-level totals."
                )

                st.subheader(
                    "Calibrated Probability Reliability"
                )

                report = calibration_report(
                    calibrated,
                    "Calibrated Probability",
                    tested_actual
                )

                display_table(report)

                st.line_chart(
                    report.set_index(
                        "Probability Band"
                    )[
                        ["Predicted %", "Actual %"]
                    ]
                )

                export_csv(
                    calibrated,
                    "walk_forward_calibration.csv"
                )


# =========================================================
# POSITION MODEL ANALYSIS
# =========================================================

elif page == "Position Model Analysis":
    st.title("Position-Specific Model Analysis")

    if "backtest_results" not in st.session_state:
        st.info(
            "Run Historical Backtesting first."
        )

    else:
        results = st.session_state.backtest_results

        reports = []

        for position, group in results.groupby(
            "Position"
        ):
            report = evaluate_models(
                group,
                MODELS
            )

            report.insert(
                0,
                "Position",
                position
            )

            reports.append(report)

        if reports:
            combined = pd.concat(
                reports,
                ignore_index=True
            )

            st.subheader(
                "Best Model by Position"
            )

            best = combined.sort_values(
                "Brier Score"
            ).drop_duplicates(
                "Position"
            )

            display_table(
                best.round(4)
            )

            st.subheader(
                "All Position Model Results"
            )

            display_table(
                combined.round(4)
            )

            pivot = combined.pivot(
                index="Position",
                columns="Model",
                values="Brier Score"
            )

            st.bar_chart(pivot)

            st.caption(
                "Best historical models are descriptive "
                "results, not independently validated "
                "future model-selection rules."
            )

            export_csv(
                combined,
                "position_model_analysis.csv"
            )


# =========================================================
# INJURY AND WORKLOAD IMPACT
# =========================================================

elif page == "Injury Impact":
    st.title("Injury & Workload Impact")

    st.caption(
        "Manual workload scenarios. These are not "
        "confirmed injury reports or medical assessments."
    )

    team = st.selectbox(
        "Team",
        sorted(summary["Team"].unique())
    )

    team_players = summary[
        summary["Team"] == team
    ]

    name = st.selectbox(
        "Affected Player",
        team_players["Player"].tolist()
    )

    row = team_players[
        team_players["Player"] == name
    ].iloc[0]

    original = st.number_input(
        "Original TD Probability (%)",
        min_value=0.1,
        max_value=99.9,
        value=float(
            clamp(
                (
                    row["TD_Games"] + 1
                ) / (
                    row["Games"] + 4
                )
            ) * 100
        ),
        step=0.1,
        key=f"injury_probability_{team}_{name}"
    ) / 100

    adjustment = st.slider(
        "Projected Opportunity Change (%)",
        -100,
        200,
        0,
        step=5
    )

    adjusted = adjusted_probability(
        original,
        adjustment
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Original Probability",
        f"{original * 100:.2f}%"
    )

    c2.metric(
        "Adjusted Probability",
        f"{adjusted * 100:.2f}%"
    )

    c3.metric(
        "Probability Change",
        f"{(adjusted - original) * 100:+.2f} pp"
    )

    st.metric(
        "Adjusted Fair Odds",
        fair_odds(adjusted) or "N/A"
    )

    curve = pd.DataFrame({
        "Workload Change %": list(
            range(-100, 201, 10)
        )
    })

    curve["TD Probability %"] = curve[
        "Workload Change %"
    ].map(
        lambda change: adjusted_probability(
            original,
            change
        ) * 100
    )

    st.line_chart(
        curve.set_index(
            "Workload Change %"
        )
    )

    st.subheader(
        "Team Workload Redistribution"
    )

    scenario = team_players[
        [
            "Player",
            "Position",
            "Opportunities/Game",
            "TD Frequency %"
        ]
    ].copy()

    scenario["Opportunity Change %"] = 0.0

    scenario = st.data_editor(
        scenario,
        use_container_width=True,
        hide_index=True,
        disabled=[
            "Player",
            "Position",
            "Opportunities/Game",
            "TD Frequency %"
        ]
    )

    scenario["Adjusted Opportunities/Game"] = (
        scenario["Opportunities/Game"] *
        (
            1 +
            scenario["Opportunity Change %"] / 100
        ).clip(lower=0)
    ).round(2)

    scenario["Adjusted TD Probability %"] = [
        round(
            adjusted_probability(
                clamp(p / 100),
                change
            ) * 100,
            2
        )
        for p, change in zip(
            scenario["TD Frequency %"],
            scenario["Opportunity Change %"]
        )
    ]

    display_table(scenario)

    st.caption(
        "Redistribution is manually specified and "
        "does not automatically conserve team opportunities."
    )

    st.subheader("Public Roster Lookup")

    if st.button(
        "Check Available nflverse Roster Data"
    ):
        rosters, source = load_rosters(season)

        st.caption(
            f"Source: {source}"
        )

        if rosters.empty:
            st.warning(
                "Roster data unavailable."
            )

        else:
            if "week" in rosters.columns:
                rosters = rosters[
                    rosters["week"] ==
                    rosters["week"].max()
                ]

            if "team" in rosters.columns:
                rosters = rosters[
                    rosters["team"] == team
                ]

            columns = [
                col for col in [
                    "full_name",
                    "player_name",
                    "position",
                    "team",
                    "status",
                    "week"
                ]
                if col in rosters.columns
            ]

            display_table(
                rosters[columns]
            )

            st.warning(
                "Roster records may be outdated. "
                "Confirm game-day availability separately."
            )


# =========================================================
# PERFORMANCE TRACKER
# =========================================================

elif page == "Performance Tracker":
    st.title("Performance Tracker")

    st.caption(
        "Session storage with CSV backups. "
        "Missing player records remain pending. "
        "Export your records before ending the session."
    )

    uploaded = st.file_uploader(
        "Import Saved Predictions",
        type=["csv"]
    )

    if uploaded is not None:
        if st.button(
            "Import Prediction Records"
        ):
            try:
                imported = pd.read_csv(uploaded)

                required = [
                    "Season",
                    "Week",
                    "Player",
                    "Team",
                    "Model",
                    "Probability",
                    "Outcome"
                ]

                if not all(
                    col in imported.columns
                    for col in required
                ):
                    st.error(
                        "CSV is missing required columns."
                    )

                else:
                    added = 0

                    for _, row in imported.iterrows():
                        record = row.to_dict()

                        record["Season"] = int(
                            record["Season"]
                        )

                        record["Week"] = int(
                            record["Week"]
                        )

                        record["Probability"] = float(
                            record["Probability"]
                        )

                        if not (
                            0 <= record["Probability"] <= 1
                        ):
                            continue

                        record.setdefault(
                            "Market",
                            "Anytime TD"
                        )

                        record.setdefault(
                            "player_id",
                            ""
                        )

                        record.setdefault(
                            "Recorded At",
                            ""
                        )

                        if save_prediction(record):
                            added += 1

                    st.success(
                        f"Imported {added} predictions."
                    )

            except Exception as exc:
                st.error(
                    f"Import failed: {exc}"
                )

    with st.form("record_prediction"):
        st.subheader("Record a Prediction")

        c1, c2, c3 = st.columns(3)

        player_name = c1.text_input(
            "Player"
        )

        team = c1.text_input(
            "Team"
        )

        week = c2.number_input(
            "Week",
            min_value=1,
            max_value=18,
            value=max(
                1,
                min(18, default_week)
            )
        )

        model = c2.selectbox(
            "Model",
            MODELS
        )

        market = c3.selectbox(
            "Market",
            MARKETS
        )

        probability = c3.number_input(
            "Probability (%)",
            min_value=0.0,
            max_value=100.0,
            value=30.0
        )

        odds = c3.number_input(
            "Sportsbook Odds",
            value=200,
            step=5
        )

        submitted = st.form_submit_button(
            "Save Prediction"
        )

        if submitted:
            if not player_name.strip() or not team.strip():
                st.error(
                    "Enter player and team."
                )

            elif implied_probability(odds) is None:
                st.error(
                    "Enter valid American odds."
                )

            else:
                matches = summary[
                    summary["Player"].str.lower() ==
                    player_name.strip().lower()
                ]

                pid = ""

                if len(matches) == 1:
                    pid = str(
                        matches.iloc[0]["player_id"]
                    )

                record = {
                    "Season": season,
                    "Week": int(week),
                    "player_id": pid,
                    "Player": player_name.strip(),
                    "Team": normalize_team(team),
                    "Model": model,
                    "Market": market,
                    "Probability": probability / 100,
                    "Sportsbook Odds": odds,
                    "Outcome": "Pending",
                    "Recorded At": datetime.now().isoformat()
                }

                if save_prediction(record):
                    st.success(
                        "Prediction saved."
                    )

                else:
                    st.warning(
                        "This prediction already exists."
                    )

    if st.session_state.predictions:
        if st.button(
            "Automatically Grade Completed Games",
            type="primary"
        ):
            with st.spinner(
                "Checking completed game statistics..."
            ):
                graded = grade_predictions()

            st.session_state.grade_message = (
                f"Graded {graded} pending predictions."
            )

        if "grade_message" in st.session_state:
            st.success(
                st.session_state.grade_message
            )

        tracker = pd.DataFrame(
            st.session_state.predictions
        )

        for col in TRACKER_COLUMNS:
            if col not in tracker.columns:
                tracker[col] = None

        tracker = tracker[
            TRACKER_COLUMNS
        ]

        tracker["Sportsbook Odds"] = pd.to_numeric(
            tracker["Sportsbook Odds"],
            errors="coerce"
        )

        edited = st.data_editor(
            tracker,
            use_container_width=True,
            hide_index=True,
            num_rows="dynamic",
            column_config={
                "player_id": None,
                "Probability": (
                    st.column_config.NumberColumn(
                        min_value=0.0,
                        max_value=1.0,
                        format="%.4f"
                    )
                ),
                "Outcome": (
                    st.column_config.SelectboxColumn(
                        options=[
                            "Pending",
                            "Scored",
                            "Did Not Score",
                            "Void"
                        ]
                    )
                )
            },
            key="tracker_editor_" + str(
                hash(
                    tracker.to_csv(index=False)
                )
            )
        )

        if st.button(
            "Save Tracker Changes"
        ):
            edited = edited.dropna(
                subset=[
                    "Player",
                    "Season",
                    "Week",
                    "Probability"
                ]
            )

            st.session_state.predictions = (
                edited.to_dict("records")
            )

            st.rerun()

        completed = tracker[
            tracker["Outcome"].isin(
                [
                    "Scored",
                    "Did Not Score"
                ]
            )
        ].copy()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Predictions",
            len(tracker)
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

            completed = completed.dropna(
                subset=["Probability"]
            )

            completed["Squared Error"] = (
                completed["Actual"] -
                completed["Probability"]
            ) ** 2

            if not completed.empty:
                c3.metric(
                    "Brier Score",
                    f"{completed['Squared Error'].mean():.4f}"
                )

                st.subheader(
                    "Prediction Performance"
                )

                performance = completed.groupby(
                    ["Model", "Market"],
                    as_index=False
                ).agg(
                    Predictions=("Actual", "size"),
                    Hit_Rate=("Actual", "mean"),
                    Brier=("Squared Error", "mean")
                )

                performance["Hit_Rate"] = (
                    performance["Hit_Rate"] * 100
                ).round(2)

                display_table(
                    performance.round(4)
                )

                st.subheader(
                    "Hypothetical Flat-Stake Results"
                )

                priced = completed[
                    completed[
                        "Sportsbook Odds"
                    ].map(
                        lambda x: (
                            implied_probability(x)
                            is not None
                        )
                    )
                ].copy()

                if not priced.empty:
                    priced["Net Units"] = [
                        net_payout(odds)
                        if actual == 1
                        else -1
                        for actual, odds in zip(
                            priced["Actual"],
                            priced["Sportsbook Odds"]
                        )
                    ]

                    units = priced["Net Units"].sum()

                    roi = (
                        units / len(priced) * 100
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Priced Predictions",
                        len(priced)
                    )

                    c2.metric(
                        "Net Units",
                        f"{units:+.2f}"
                    )

                    c3.metric(
                        "Hypothetical ROI",
                        f"{roi:+.2f}%"
                    )

                    priced = priced.sort_values(
                        ["Season", "Week"]
                    )

                    priced["Cumulative Units"] = priced[
                        "Net Units"
                    ].cumsum()

                    st.line_chart(
                        priced[
                            "Cumulative Units"
                        ].reset_index(drop=True)
                    )

                st.caption(
                    "Historical or manually entered "
                    "predictions are not proof of "
                    "prospective profitability."
                )

        st.download_button(
            "Download Saved Predictions",
            tracker.to_csv(
                index=False
            ).encode("utf-8"),
            "td_edge_predictions.csv",
            "text/csv"
        )

        confirm = st.checkbox(
            "Confirm clearing all saved predictions"
        )

        if st.button(
            "Clear Prediction Tracker",
            disabled=not confirm
        ):
            st.session_state.predictions = []

            st.session_state.pop(
                "grade_message",
                None
            )

            st.rerun()

    else:
        st.info(
            "No saved predictions yet."
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    f"TD Edge Analytics | Version {VERSION} | "
    "NFL statistical research platform | "
    "Data provided by nflverse"
)
