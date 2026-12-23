
import streamlit as st
import pandas as pd
import requests
import pyarrow.parquet as pq
import math
from io import BytesIO
from datetime import datetime

VERSION = "9.0"
BASE = "https://github.com/nflverse/nflverse-data/releases/download/"
POSITIONS = ["QB", "RB", "WR", "TE", "FB"]
MODELS = [
    "V7 Probability",
    "Usage Probability",
    "Season Probability",
    "V6 Probability"
]

st.set_page_config(
    page_title="TD Edge Analytics",
    page_icon="🏈",
    layout="wide"
)

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
[data-testid="stMetric"] {
    border: 1px solid #64748b;
    padding: 16px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def download_data(path, columns=None):
    response = requests.get(BASE + path, timeout=120)
    response.raise_for_status()
    return pq.read_table(
        BytesIO(response.content),
        columns=columns
    ).to_pandas()


@st.cache_data(ttl=3600, show_spinner=False)
def load_players(season):
    df = download_data(
        f"stats_player/stats_player_week_{season}.parquet"
    )

    if "season_type" in df:
        df = df[df["season_type"] == "REG"].copy()

    df = df[df["position"].isin(POSITIONS)].copy()

    if "team" not in df and "recent_team" in df:
        df["team"] = df["recent_team"]

    if "player_display_name" not in df:
        df["player_display_name"] = df["player_name"]

    numeric = [
        "rushing_tds", "receiving_tds", "carries",
        "targets", "receptions", "rushing_yards",
        "receiving_yards"
    ]

    for col in numeric:
        if col not in df:
            df[col] = 0

        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).fillna(0)

    df["touchdowns"] = (
        df["rushing_tds"] + df["receiving_tds"]
    )

    df["scored_td"] = (
        df["touchdowns"] > 0
    ).astype(int)

    df["scored_two"] = (
        df["touchdowns"] >= 2
    ).astype(int)

    df["opportunities"] = (
        df["carries"] + df["targets"]
    )

    return df.sort_values("week").reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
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

    return df.sort_values(["week", "gameday"])


@st.cache_data(ttl=3600, show_spinner=False)
def load_pbp(season):
    columns = [
        "game_id", "play_id", "week",
        "season_type", "posteam", "defteam",
        "yardline_100", "play_type",
        "rusher_player_id", "receiver_player_id",
        "rush_attempt", "pass_attempt",
        "rush_touchdown", "pass_touchdown",
        "touchdown"
    ]

    df = download_data(
        f"pbp/play_by_play_{season}.parquet",
        columns
    )

    return df[df["season_type"] == "REG"].copy()


@st.cache_data(ttl=3600, show_spinner=False)
def load_rosters(season):
    paths = [
        f"rosters/roster_{season}.parquet",
        f"weekly_rosters/roster_weekly_{season}.parquet"
    ]

    for path in paths:
        try:
            df = download_data(path)

            if df.empty:
                continue

            if "gsis_id" in df:
                df["player_id"] = df["gsis_id"]

            if "team" not in df and "recent_team" in df:
                df["team"] = df["recent_team"]

            if "status" not in df:
                df["status"] = "UNKNOWN"

            if "week" in df:
                df["week"] = pd.to_numeric(
                    df["week"], errors="coerce"
                )

            return df, path

        except Exception:
            continue

    return pd.DataFrame(), None


def roster_snapshot(rosters, week):
    if rosters.empty:
        return pd.DataFrame()

    if "player_id" not in rosters:
        return pd.DataFrame()

    df = rosters.copy()

    if "week" in df:
        df = df[df["week"] <= week]

        if df.empty:
            return df

        latest = df["week"].max()
        df = df[df["week"] == latest]

    df = df.dropna(subset=["player_id"])

    return df.drop_duplicates(
        "player_id", keep="last"
    )


def roster_status_map(rosters, week):
    snapshot = roster_snapshot(rosters, week)

    if snapshot.empty:
        return {}

    return snapshot.set_index(
        "player_id"
    ).to_dict("index")


@st.cache_data(ttl=3600, show_spinner=False)
def build_opportunities(season):
    pbp = load_pbp(season)

    rush = pbp[
        (pbp["rush_attempt"] == 1) &
        pbp["rusher_player_id"].notna()
    ].copy()

    rush["player_id"] = rush["rusher_player_id"]
    rush["kind"] = "Carry"
    rush["td"] = rush["rush_touchdown"].fillna(0)

    rec = pbp[
        (pbp["pass_attempt"] == 1) &
        pbp["receiver_player_id"].notna()
    ].copy()

    rec["player_id"] = rec["receiver_player_id"]
    rec["kind"] = "Target"
    rec["td"] = rec["pass_touchdown"].fillna(0)

    cols = [
        "player_id", "game_id", "play_id",
        "week", "posteam", "defteam",
        "yardline_100", "kind", "td"
    ]

    df = pd.concat(
        [rush[cols], rec[cols]],
        ignore_index=True
    )

    df["opportunity"] = 1
    df["carry"] = (df["kind"] == "Carry").astype(int)
    df["target"] = (df["kind"] == "Target").astype(int)

    df["rz"] = df["yardline_100"].between(
        1, 20
    ).astype(int)

    df["goal"] = df["yardline_100"].between(
        1, 5
    ).astype(int)

    df["zone"] = "Outside Red Zone"
    df.loc[df["rz"] == 1, "zone"] = "Red Zone"
    df.loc[df["goal"] == 1, "zone"] = "Goal Line"

    df["rz_carry"] = df["rz"] * df["carry"]
    df["rz_target"] = df["rz"] * df["target"]
    df["goal_carry"] = df["goal"] * df["carry"]
    df["goal_target"] = df["goal"] * df["target"]

    return df


# =========================================================
# MATHEMATICAL FUNCTIONS
# =========================================================

def clamp(value, low=0.01, high=0.99):
    return max(low, min(high, float(value)))


def safe_div(a, b):
    return float(a) / float(b) if b else 0.0


def fair_odds(p):
    if p <= 0:
        return float("nan")

    p = clamp(p, 0.0001, 0.9999)

    if p >= 0.5:
        return round(-100 * p / (1 - p))

    return round(100 * (1 - p) / p)


def implied_probability(odds):
    try:
        odds = float(odds)
    except (TypeError, ValueError):
        return float("nan")

    if odds >= 100:
        return 100 / (odds + 100)

    if odds <= -100:
        return abs(odds) / (abs(odds) + 100)

    return float("nan")


def decimal_odds(odds):
    p = implied_probability(odds)

    if pd.isna(p) or p <= 0:
        return float("nan")

    return 1 / p


def poisson_at_least_two(lam):
    lam = max(0, float(lam))
    return 1 - math.exp(-lam) * (1 + lam)


def poisson_at_least_three(lam):
    lam = max(0, float(lam))
    return 1 - math.exp(-lam) * (
        1 + lam + lam ** 2 / 2
    )


def probability_to_lambda(p):
    return -math.log(1 - clamp(p))


def numeric_value(value, default=0):
    try:
        value = float(value)

        if math.isnan(value):
            return default

        return value

    except (ValueError, TypeError):
        return default


# =========================================================
# PLAYER AND DEFENSIVE REPORTS
# =========================================================

def summarize_players(df):
    if df.empty:
        return pd.DataFrame()

    result = df.groupby("player_id").agg(
        Player=("player_display_name", "last"),
        Team=("team", "last"),
        Position=("position", "last"),
        Games=("week", "nunique"),
        Touchdowns=("touchdowns", "sum"),
        TD_Games=("scored_td", "sum"),
        Two_TD_Games=("scored_two", "sum"),
        Carries=("carries", "sum"),
        Targets=("targets", "sum"),
        Opportunities=("opportunities", "sum"),
        Rushing_Yards=("rushing_yards", "sum"),
        Receiving_Yards=("receiving_yards", "sum")
    ).reset_index()

    result["TD Frequency %"] = (
        100 * result["TD_Games"] / result["Games"]
    )

    result["2+ TD Frequency %"] = (
        100 * result["Two_TD_Games"] / result["Games"]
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


def red_zone_report(plays, players):
    if plays.empty or players.empty:
        return pd.DataFrame()

    meta = summarize_players(players)

    report = plays.groupby(
        ["player_id", "posteam"]
    ).agg(
        Games=("game_id", "nunique"),
        Opportunities=("opportunity", "sum"),
        Red_Zone_Opportunities=("rz", "sum"),
        Goal_Line_Opportunities=("goal", "sum"),
        Red_Zone_Carries=("rz_carry", "sum"),
        Red_Zone_Targets=("rz_target", "sum"),
        Goal_Line_Carries=("goal_carry", "sum"),
        Goal_Line_Targets=("goal_target", "sum"),
        Touchdowns=("td", "sum")
    ).reset_index()

    report = report.merge(
        meta[["player_id", "Player", "Position"]],
        on="player_id",
        how="left"
    )

    return report.rename(columns={"posteam": "Team"})


def defensive_report(plays, players, pbp):
    if plays.empty or players.empty:
        return pd.DataFrame()

    meta = summarize_players(players)

    tagged = plays.merge(
        meta[["player_id", "Position"]],
        on="player_id",
        how="left"
    )

    games = pbp.groupby(
        "defteam"
    )["game_id"].nunique()

    result = tagged.groupby(
        ["defteam", "Position"]
    ).agg(
        Touchdowns=("td", "sum"),
        Opportunities=("opportunity", "sum"),
        Red_Zone_Opportunities=("rz", "sum"),
        Goal_Line_Opportunities=("goal", "sum")
    ).reset_index()

    result["Games"] = result["defteam"].map(games)

    result["TDs/Game"] = (
        result["Touchdowns"] / result["Games"]
    )

    result["RZ/Game"] = (
        result["Red_Zone_Opportunities"] / result["Games"]
    )

    result["Goal Line/Game"] = (
        result["Goal_Line_Opportunities"] / result["Games"]
    )

    return result.rename(
        columns={"defteam": "Defense"}
    )


# =========================================================
# TEAM SCORING PROJECTIONS
# =========================================================

def team_scoring_projections(schedule, week):
    games = schedule[schedule["week"] == week]
    history = schedule[
        (schedule["week"] < week) &
        schedule["home_score"].notna() &
        schedule["away_score"].notna()
    ]

    rows = []

    for _, game in games.iterrows():
        home = game["home_team"]
        away = game["away_team"]

        total = numeric_value(
            game.get("total_line"), float("nan")
        )

        spread = numeric_value(
            game.get("spread_line"), float("nan")
        )

        market_available = (
            not math.isnan(total) and
            not math.isnan(spread)
        )

        for team, opponent, is_home in [
            (home, away, True),
            (away, home, False)
        ]:
            team_home = history[
                history["home_team"] == team
            ]

            team_away = history[
                history["away_team"] == team
            ]

            scored = pd.concat([
                team_home["home_score"],
                team_away["away_score"]
            ])

            allowed = pd.concat([
                team_home["away_score"],
                team_away["home_score"]
            ])

            opp_home = history[
                history["home_team"] == opponent
            ]

            opp_away = history[
                history["away_team"] == opponent
            ]

            opp_allowed = pd.concat([
                opp_home["away_score"],
                opp_away["home_score"]
            ])

            offense = (
                (scored.sum() + 4 * 22) /
                (len(scored) + 4)
            )

            defense = (
                (opp_allowed.sum() + 4 * 22) /
                (len(opp_allowed) + 4)
            )

            historical_projection = (
                0.60 * offense + 0.40 * defense
            )

            if market_available:
                market_points = (
                    (total + spread) / 2
                    if is_home
                    else (total - spread) / 2
                )

                projected = (
                    0.65 * market_points +
                    0.35 * historical_projection
                )

            else:
                market_points = float("nan")
                projected = historical_projection

            rows.append({
                "Team": team,
                "Opponent": opponent,
                "Location": "Home" if is_home else "Away",
                "Historical Points/Game": offense,
                "Points Allowed/Game": (
                    allowed.mean()
                    if not allowed.empty else 22
                ),
                "Opponent Points Allowed/Game": defense,
                "Market Implied Points": market_points,
                "Projected Points": projected,
                "Game Total": total,
                "Spread": spread,
                "Source": (
                    "Market + Historical"
                    if market_available
                    else "Historical Only"
                )
            })

    return pd.DataFrame(rows)


# =========================================================
# MODEL CONTEXT
# =========================================================

def make_context(history, pbp, plays, window):
    cutoff = int(history["week"].max())
    start = cutoff - window + 1

    plays = plays[
        plays["week"] <= cutoff
    ].copy()

    pbp = pbp[
        pbp["week"] <= cutoff
    ].copy()

    recent = history[
        history["week"] >= start
    ]

    recent_plays = plays[
        plays["week"] >= start
    ]

    meta = summarize_players(history)

    tagged = plays.merge(
        meta[["player_id", "Position"]],
        on="player_id",
        how="left"
    )

    conversion = tagged.groupby(
        ["Position", "zone", "kind"]
    ).agg(
        TD=("td", "sum"),
        N=("opportunity", "sum")
    )

    global_conversion = plays.groupby(
        ["zone", "kind"]
    ).agg(
        TD=("td", "sum"),
        N=("opportunity", "sum")
    )

    first_touchdowns = pbp[
        pbp["touchdown"] == 1
    ].sort_values(
        ["game_id", "play_id"]
    ).drop_duplicates(
        "game_id", keep="first"
    ).copy()

    first_touchdowns["first_player"] = (
        first_touchdowns["rusher_player_id"].where(
            first_touchdowns["rush_touchdown"] == 1,
            first_touchdowns["receiver_player_id"].where(
                first_touchdowns["pass_touchdown"] == 1
            )
        )
    )

    first_counts = first_touchdowns[
        "first_player"
    ].value_counts().to_dict()

    return {
        "meta": meta.set_index("player_id"),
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
        "defense_games": pbp.groupby(
            "defteam"
        )["game_id"].nunique().to_dict(),
        "defense_tds": tagged.groupby(
            ["defteam", "Position"]
        )["td"].sum().to_dict(),
        "league_tds": tagged.groupby(
            "Position"
        )["td"].sum().to_dict(),
        "team_usage": recent_plays.groupby(
            "posteam"
        )[["opportunity", "rz", "goal"]].sum().to_dict("index"),
        "first_counts": first_counts
    }


def conversion_rate(context, position, zone, kind):
    defaults = {
        "Outside Red Zone": 0.015,
        "Red Zone": 0.08,
        "Goal Line": 0.30
    }

    prior = defaults[zone]
    global_key = (zone, kind)

    table = context["global_conversion"]

    if global_key in table.index:
        row = table.loc[global_key]

        prior = (
            row["TD"] + 30 * prior
        ) / (row["N"] + 30)

    key = (position, zone, kind)
    table = context["conversion"]

    if key in table.index:
        row = table.loc[key]

        return (
            row["TD"] + 30 * prior
        ) / (row["N"] + 30)

    return prior


# =========================================================
# TOUCHDOWN PREDICTION ENGINE
# =========================================================

def predict_player(context, player_id, opponent=None):
    if player_id not in context["history"]:
        return None

    h = context["history"][player_id]

    r = context["recent"].get(
        player_id, h.iloc[0:0]
    )

    p = context["plays"].get(
        player_id, pd.DataFrame()
    )

    rp = context["recent_plays"].get(
        player_id, pd.DataFrame()
    )

    last = h.iloc[-1]
    position = last["position"]
    team = last["team"]

    games = int(h["week"].nunique())
    recent_games = int(r["week"].nunique())

    scores = int(h["scored_td"].sum())
    recent_scores = int(r["scored_td"].sum())

    baseline = (scores + 1) / (games + 4)

    recent_prob = (
        recent_scores + 4 * baseline
    ) / (recent_games + 4)

    v6 = 0.65 * baseline + 0.35 * recent_prob

    expected_tds = 0.0

    if not p.empty:
        for zone in [
            "Outside Red Zone",
            "Red Zone",
            "Goal Line"
        ]:
            for kind in ["Carry", "Target"]:
                season_count = len(
                    p[
                        (p["zone"] == zone) &
                        (p["kind"] == kind)
                    ]
                )

                recent_count = 0

                if not rp.empty:
                    recent_count = len(
                        rp[
                            (rp["zone"] == zone) &
                            (rp["kind"] == kind)
                        ]
                    )

                season_usage = safe_div(
                    season_count, games
                )

                recent_usage = (
                    recent_count + 4 * season_usage
                ) / (recent_games + 4)

                projected_usage = (
                    0.60 * season_usage +
                    0.40 * recent_usage
                )

                expected_tds += (
                    projected_usage *
                    conversion_rate(
                        context, position, zone, kind
                    )
                )

    league_games = sum(
        context["defense_games"].values()
    )

    league_rate = safe_div(
        context["league_tds"].get(position, 0),
        league_games
    )

    opp_games = context[
        "defense_games"
    ].get(opponent, 0)

    opp_tds = context[
        "defense_tds"
    ].get((opponent, position), 0)

    opponent_rate = (
        opp_tds + 6 * league_rate
    ) / (opp_games + 6)

    defense_factor = 1.0

    if opponent and league_rate > 0:
        defense_factor = clamp(
            opponent_rate / league_rate,
            0.75, 1.25
        )

    usage = (
        1 - math.exp(
            -expected_tds * defense_factor
        )
        if not p.empty
        else baseline
    )

    rz_count = 0
    goal_count = 0
    opportunity_count = 0

    if not rp.empty:
        team_plays = rp[
            rp["posteam"] == team
        ]

        rz_count = team_plays["rz"].sum()
        goal_count = team_plays["goal"].sum()
        opportunity_count = len(team_plays)

    totals = context["team_usage"].get(team, {})

    opportunity_share = safe_div(
        opportunity_count,
        totals.get("opportunity", 0)
    )

    rz_share = safe_div(
        rz_count, totals.get("rz", 0)
    )

    goal_share = safe_div(
        goal_count, totals.get("goal", 0)
    )

    share_factor = clamp(
        1 + 0.15 * (
            rz_share - opportunity_share
        ),
        0.90, 1.10
    )

    usage = clamp(usage * share_factor)

    weight = 0.45 * games / (games + 4)

    if p.empty:
        weight = 0

    v7 = clamp(
        (1 - weight) * baseline +
        weight * usage
    )

    estimates = [
        v7,
        usage,
        clamp(baseline),
        clamp(v6)
    ]

    consensus = sum(estimates) / len(estimates)

    spread = max(estimates) - min(estimates)

    if spread <= 0.05:
        agreement = "High"
    elif spread <= 0.12:
        agreement = "Moderate"
    else:
        agreement = "Low"

    lam = probability_to_lambda(v7)

    first_count = context[
        "first_counts"
    ].get(player_id, 0)

    first_rate = (
        first_count + 0.25
    ) / (games + 5)

    return {
        "player_id": player_id,
        "Player": last["player_display_name"],
        "Team": team,
        "Position": position,
        "Opponent": opponent,
        "Games": games,
        "Touchdowns": int(h["touchdowns"].sum()),
        "Recent Games": recent_games,
        "Season Probability": clamp(baseline),
        "V6 Probability": clamp(v6),
        "V7 Probability": v7,
        "Usage Probability": usage,
        "Consensus Probability": consensus,
        "Model Spread": spread,
        "Model Agreement": agreement,
        "TD Frequency %": 100 * safe_div(scores, games),
        "Recent TD Frequency %": 100 * safe_div(
            recent_scores, recent_games
        ),
        "Recent Carries/Game": safe_div(
            r["carries"].sum(), recent_games
        ),
        "Recent Targets/Game": safe_div(
            r["targets"].sum(), recent_games
        ),
        "Recent Opportunities/Game": safe_div(
            r["opportunities"].sum(), recent_games
        ),
        "Red Zone Opportunities": int(rz_count),
        "Goal Line Opportunities": int(goal_count),
        "Opportunity Share %": 100 * opportunity_share,
        "Red Zone Share %": 100 * rz_share,
        "Goal Line Share %": 100 * goal_share,
        "Opponent Position TDs/Game": opponent_rate,
        "Defense Factor": defense_factor,
        "Expected TDs": expected_tds * defense_factor,
        "First TD Count": first_count,
        "Historical First TD Rate": first_rate,
        "Historical 2+ TD Rate": safe_div(
            h["scored_two"].sum(), games
        ),
        "2+ TD Probability": poisson_at_least_two(lam),
        "3+ TD Probability": poisson_at_least_three(lam)
    }


def opponent_map(schedule, week):
    games = schedule[
        schedule["week"] == week
    ]

    result = {}

    for _, game in games.iterrows():
        result[game["away_team"]] = game["home_team"]
        result[game["home_team"]] = game["away_team"]

    return result


def eligible_player(
    player_id, history, cutoff,
    minimum, positions, recent_only,
    roster_map, filter_roster
):
    last = history.iloc[-1]

    if last["position"] not in positions:
        return False

    if history["week"].nunique() < minimum:
        return False

    if recent_only and last["week"] < cutoff - 1:
        return False

    if filter_roster:
        roster = roster_map.get(player_id, {})
        status = str(
            roster.get("status", "UNKNOWN")
        ).upper()

        excluded = {
            "CUT", "RET", "RES", "IR",
            "PUP", "NFI", "SUS", "INA",
            "WAIVED", "RELEASED"
        }

        if status in excluded:
            return False

        roster_team = roster.get("team")

        if (
            roster_team and
            pd.notna(roster_team) and
            roster_team != last["team"]
        ):
            return False

    return True


@st.cache_data(ttl=1800, show_spinner=False)
def weekly_predictions(
    season, week, positions,
    minimum, window, recent_only,
    filter_roster
):
    players = load_players(season)
    pbp = load_pbp(season)
    plays = build_opportunities(season)
    schedule = load_schedule(season)

    cutoff = min(
        week - 1,
        int(players["week"].max()),
        int(pbp["week"].max())
    )

    history = players[
        players["week"] <= cutoff
    ]

    if history.empty:
        return pd.DataFrame()

    context = make_context(
        history, pbp, plays, window
    )

    opponents = opponent_map(
        schedule, week
    )

    rosters, source = load_rosters(season)

    roster_map = roster_status_map(
        rosters, week
    )

    projections = team_scoring_projections(
        schedule, week
    )

    team_points = (
        projections.set_index(
            "Team"
        )["Projected Points"].to_dict()
        if not projections.empty else {}
    )

    rows = []

    for player_id, h in context["history"].items():
        last = h.iloc[-1]

        if last["team"] not in opponents:
            continue

        if not eligible_player(
            player_id, h, cutoff,
            minimum, positions, recent_only,
            roster_map, filter_roster
        ):
            continue

        prediction = predict_player(
            context,
            player_id,
            opponents[last["team"]]
        )

        if prediction is None:
            continue

        roster = roster_map.get(player_id, {})

        prediction["Roster Status"] = roster.get(
            "status", "UNKNOWN"
        )

        prediction["Roster Week"] = roster.get(
            "week", float("nan")
        )

        prediction["Projected Team Points"] = team_points.get(
            last["team"], 22.0
        )

        rows.append(prediction)

    df = pd.DataFrame(rows)

    if df.empty:
        return df

    df["Game Key"] = df.apply(
        lambda r: "_".join(
            sorted([r["Team"], r["Opponent"]])
        ),
        axis=1
    )

    return df


# =========================================================
# FIRST AND MULTIPLE TOUCHDOWN MODELS
# =========================================================

def first_td_model(df, model):
    result = df.copy()

    if result.empty:
        return result

    result["Scoring Intensity"] = result[
        model
    ].map(probability_to_lambda)

    result["First TD Weight"] = (
        0.70 * result["Scoring Intensity"] +
        0.30 * result["Historical First TD Rate"] * 4
    )

    team_factor = (
        result["Projected Team Points"] / 22
    ).clip(0.70, 1.35)

    result["First TD Weight"] *= team_factor

    game_totals = result.groupby(
        "Game Key"
    )["First TD Weight"].transform("sum")

    result["First TD Probability"] = (
        0.85 * result["First TD Weight"] /
        game_totals.replace(0, float("nan"))
    ).fillna(0)

    result["First TD Fair Odds"] = result[
        "First TD Probability"
    ].map(fair_odds)

    return result.sort_values(
        "First TD Probability", ascending=False
    )


def multiple_td_model(df, model):
    result = df.copy()

    result["Scoring Intensity"] = result[
        model
    ].map(probability_to_lambda)

    result["2+ TD Probability"] = result[
        "Scoring Intensity"
    ].map(poisson_at_least_two)

    result["3+ TD Probability"] = result[
        "Scoring Intensity"
    ].map(poisson_at_least_three)

    result["2+ TD Fair Odds"] = result[
        "2+ TD Probability"
    ].map(fair_odds)

    result["3+ TD Fair Odds"] = result[
        "3+ TD Probability"
    ].map(fair_odds)

    return result.sort_values(
        "2+ TD Probability", ascending=False
    )


# =========================================================
# HISTORICAL BACKTESTING
# =========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def run_backtest(
    season, positions, minimum,
    window, recent_only, evaluation_mode
):
    players = load_players(season)
    pbp = load_pbp(season)
    plays = build_opportunities(season)
    schedule = load_schedule(season)

    rosters, source = load_rosters(season)

    max_week = min(
        int(players["week"].max()),
        int(pbp["week"].max())
    )

    rows = []

    for week in range(2, max_week + 1):
        history = players[
            players["week"] < week
        ]

        actual = players[
            players["week"] == week
        ]

        if history.empty:
            continue

        completed = schedule[
            (schedule["week"] == week) &
            schedule["home_score"].notna() &
            schedule["away_score"].notna()
        ]

        completed_teams = set(
            completed["home_team"]
        ) | set(completed["away_team"])

        if not completed_teams:
            continue

        actual_map = actual.groupby(
            "player_id"
        )["scored_td"].max().to_dict()

        context = make_context(
            history, pbp, plays, window
        )

        opponents = opponent_map(
            schedule, week
        )

        prior_rosters = (
            roster_status_map(rosters, week - 1)
            if "week" in rosters else {}
        )

        cutoff = int(history["week"].max())

        for pid, h in context["history"].items():
            prior_team = h.iloc[-1]["team"]

            if prior_team not in completed_teams:
                continue

            if prior_team not in opponents:
                continue

            if evaluation_mode == "Observed Participants":
                if pid not in actual_map:
                    continue

                use_roster = False
                use_recent = False

            else:
                use_roster = True
                use_recent = recent_only

            if not eligible_player(
                pid, h, cutoff,
                minimum, positions, use_recent,
                prior_rosters, use_roster
            ):
                continue

            prediction = predict_player(
                context, pid,
                opponents[prior_team]
            )

            if prediction is None:
                continue

            rows.append({
                "Season": season,
                "Week": week,
                "player_id": pid,
                "Player": prediction["Player"],
                "Position": prediction["Position"],
                "Team": prior_team,
                "Opponent": opponents[prior_team],
                "Actual": int(actual_map.get(pid, 0)),
                "Observed Participant": pid in actual_map,
                **{
                    model: prediction[model]
                    for model in MODELS
                },
                "Consensus Probability": prediction[
                    "Consensus Probability"
                ],
                "Fixed Probability": 0.25
            })

    return pd.DataFrame(rows)


def model_metrics(df):
    rows = []

    models = MODELS + [
        "Consensus Probability",
        "Fixed Probability"
    ]

    for model in models:
        if model not in df:
            continue

        p = df[model].clip(
            0.000001, 0.999999
        )

        y = df["Actual"]

        brier = ((p - y) ** 2).mean()

        log_loss = -(
            y * p.map(math.log) +
            (1 - y) * (1 - p).map(math.log)
        ).mean()

        rows.append({
            "Model": model,
            "Brier Score": brier,
            "Log Loss": log_loss,
            "Average Prediction %": 100 * p.mean(),
            "Actual TD Rate %": 100 * y.mean(),
            "Observations": len(df)
        })

    return pd.DataFrame(rows).sort_values(
        "Brier Score"
    )


def calibration_report(df, model):
    temp = df.copy()

    temp["Band"] = pd.cut(
        temp[model],
        bins=[
            0, .1, .2, .3, .4,
            .5, .6, .7, .8, .9, 1
        ],
        include_lowest=True
    )

    report = temp.groupby(
        "Band", observed=True
    ).agg(
        Observations=("Actual", "size"),
        Predicted=(model, "mean"),
        Actual=("Actual", "mean")
    ).reset_index()

    report["Band"] = report["Band"].astype(str)

    report["Predicted"] *= 100
    report["Actual"] *= 100

    report["Calibration Error"] = (
        report["Predicted"] - report["Actual"]
    )

    return report


def fit_calibration(train, model):
    if train.empty:
        return {}

    df = train.copy()

    df["bin"] = (
        df[model] * 10
    ).astype(int).clip(0, 9)

    result = {}

    for bucket, group in df.groupby("bin"):
        result[int(bucket)] = {
            "actual": float(group["Actual"].sum()),
            "count": len(group)
        }

    return result


def apply_calibration(probability, calibration):
    p = clamp(probability)
    bucket = min(9, int(p * 10))

    if bucket not in calibration:
        return p

    row = calibration[bucket]

    if row["count"] < 30:
        return p

    return clamp(
        (row["actual"] + 50 * p) /
        (row["count"] + 50)
    )


def chronological_calibration(df, model):
    output = []

    df = df.sort_values(
        ["Season", "Week"]
    ).copy()

    for (season, week), test in df.groupby(
        ["Season", "Week"], sort=True
    ):
        train = df[
            (df["Season"] < season) |
            (
                (df["Season"] == season) &
                (df["Week"] < week)
            )
        ]

        if len(train) < 200:
            continue

        calibration = fit_calibration(
            train, model
        )

        test = test.copy()

        test["Calibrated Probability"] = test[
            model
        ].map(
            lambda p: apply_calibration(
                p, calibration
            )
        )

        output.append(test)

    if not output:
        return pd.DataFrame()

    return pd.concat(
        output, ignore_index=True
    )


# =========================================================
# DISPLAY UTILITIES
# =========================================================

def show_table(df, filename, key):
    if df.empty:
        st.info("No matching data available.")
        return

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Export CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key
    )


def prediction_display(df, model):
    result = df.copy()

    result["Probability %"] = (
        100 * result[model]
    )

    result["Fair Odds"] = result[
        model
    ].map(fair_odds)

    result = result.sort_values(
        "Probability %", ascending=False
    ).reset_index(drop=True)

    result.insert(
        0, "Rank", result.index + 1
    )

    for col in MODELS + ["Consensus Probability"]:
        if col in result:
            result[col] = (
                result[col] * 100
            ).round(2)

    result["Model Spread"] *= 100

    return result.round(2)


def odds_comparison(df, model, key):
    st.subheader("Sportsbook Odds Comparison")

    st.caption(
        "Enter American odds manually. "
        "Estimated model edge is not proven profitability."
    )

    base = df[
        ["player_id", "Player", "Team", model]
    ].copy()

    base = base.rename(
        columns={model: "Model Probability"}
    )

    base["Sportsbook Odds"] = float("nan")

    edited = st.data_editor(
        base,
        hide_index=True,
        use_container_width=True,
        disabled=[
            "player_id", "Player",
            "Team", "Model Probability"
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
                    help="Enter 150 for +150 or -110 for -110."
                )
            )
        },
        key=key
    )

    edited["Implied Probability"] = edited[
        "Sportsbook Odds"
    ].map(implied_probability)

    edited = edited.dropna(
        subset=["Implied Probability"]
    ).copy()

    if edited.empty:
        st.info("Enter sportsbook odds to calculate edge.")
        return

    edited["Model Probability %"] = (
        100 * edited["Model Probability"]
    )

    edited["Implied Probability %"] = (
        100 * edited["Implied Probability"]
    )

    edited["Edge (percentage points)"] = (
        edited["Model Probability %"] -
        edited["Implied Probability %"]
    )

    edited["Fair Odds"] = edited[
        "Model Probability"
    ].map(fair_odds)

    edited["Estimated EV %"] = 100 * (
        edited["Model Probability"] *
        edited["Sportsbook Odds"].map(decimal_odds) - 1
    )

    columns = [
        "Player", "Team", "Sportsbook Odds",
        "Fair Odds", "Model Probability %",
        "Implied Probability %",
        "Edge (percentage points)",
        "Estimated EV %"
    ]

    show_table(
        edited[columns].sort_values(
            "Estimated EV %", ascending=False
        ).round(2),
        "sportsbook_edge.csv",
        key + "_export"
    )


def player_filters(df, key):
    if df.empty:
        return df

    a, b, c = st.columns(3)

    with a:
        positions = st.multiselect(
            "Positions",
            POSITIONS,
            default=["QB", "RB", "WR", "TE"],
            key=key + "_positions"
        )

    with b:
        teams = st.multiselect(
            "Teams",
            sorted(df["Team"].dropna().unique()),
            key=key + "_teams"
        )

    with c:
        search = st.text_input(
            "Search Player",
            key=key + "_search"
        )

    df = df[
        df["Position"].isin(positions)
    ]

    if teams:
        df = df[df["Team"].isin(teams)]

    if search:
        df = df[
            df["Player"].str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
        ]

    return df


def choose_week(schedule, key):
    weeks = sorted(
        schedule["week"].dropna().astype(int).unique()
    )

    upcoming = schedule[
        schedule["home_score"].isna() |
        schedule["away_score"].isna()
    ]

    default = (
        int(upcoming["week"].min())
        if not upcoming.empty
        else weeks[-1]
    )

    return st.selectbox(
        "NFL Week",
        weeks,
        index=weeks.index(default),
        key=key
    )


def prediction_controls(schedule, key):
    a, b, c, d = st.columns(4)

    with a:
        week = choose_week(
            schedule, key + "_week"
        )

    with b:
        model = st.selectbox(
            "Prediction Model",
            MODELS + ["Consensus Probability"],
            key=key + "_model"
        )

    with c:
        window = st.slider(
            "Recent Weeks",
            2, 8, 4,
            key=key + "_window"
        )

    with d:
        minimum = st.slider(
            "Minimum Games",
            1, 10, 3,
            key=key + "_minimum"
        )

    positions = st.multiselect(
        "Eligible Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"],
        key=key + "_positions"
    )

    recent_only = st.checkbox(
        "Exclude players absent from the last two data weeks",
        value=True,
        key=key + "_recent"
    )

    filter_roster = st.checkbox(
        "Exclude known unavailable roster statuses",
        value=True,
        key=key + "_roster"
    )

    return (
        week, model, window,
        minimum, positions,
        recent_only, filter_roster
    )


# =========================================================
# PREDICTION TRACKER
# =========================================================

TRACKER_COLUMNS = [
    "Season", "Week", "player_id",
    "Player", "Team", "Model", "Market",
    "Probability", "Sportsbook Odds",
    "Outcome"
]

if "tracker_v9" not in st.session_state:
    old_tracker = st.session_state.get(
        "tracker", pd.DataFrame()
    )

    if not old_tracker.empty:
        old_tracker = old_tracker.copy()

        if "player_id" not in old_tracker:
            old_tracker["player_id"] = ""

        if "Market" not in old_tracker:
            old_tracker["Market"] = "Anytime TD"

        st.session_state.tracker_v9 = old_tracker.reindex(
            columns=TRACKER_COLUMNS
        )

    else:
        st.session_state.tracker_v9 = pd.DataFrame(
            columns=TRACKER_COLUMNS
        )


def add_predictions_to_tracker(
    df, season, week, model,
    market="Anytime TD",
    probability_column=None
):
    probability_column = (
        probability_column or model
    )

    rows = pd.DataFrame({
        "Season": season,
        "Week": week,
        "player_id": df["player_id"],
        "Player": df["Player"],
        "Team": df["Team"],
        "Model": model,
        "Market": market,
        "Probability": df[probability_column],
        "Sportsbook Odds": float("nan"),
        "Outcome": "Pending"
    })

    combined = pd.concat(
        [
            st.session_state.tracker_v9,
            rows
        ],
        ignore_index=True
    )

    st.session_state.tracker_v9 = (
        combined.drop_duplicates(
            subset=[
                "Season", "Week", "Player",
                "Team", "Model", "Market"
            ],
            keep="first"
        ).reset_index(drop=True)
    )


def auto_grade_predictions(tracker):
    tracker = tracker.copy()
    graded = 0

    for year in tracker["Season"].dropna().unique():
        try:
            year = int(year)
            players = load_players(year)
            schedule = load_schedule(year)

        except Exception:
            continue

        first_map = None

        indices = tracker[
            (tracker["Season"] == year) &
            (tracker["Outcome"] == "Pending")
        ].index

        for index in indices:
            row = tracker.loc[index]

            week = int(row["Week"])
            team = row["Team"]

            game = schedule[
                (schedule["week"] == week) &
                (
                    (schedule["home_team"] == team) |
                    (schedule["away_team"] == team)
                )
            ]

            if game.empty:
                continue

            if (
                game["home_score"].isna().any() or
                game["away_score"].isna().any()
            ):
                continue

            actual = players[
                (players["week"] == week) &
                (players["team"] == team)
            ]

            pid = row.get("player_id")

            if pd.notna(pid) and str(pid).strip():
                actual = actual[
                    actual["player_id"] == pid
                ]

            else:
                actual = actual[
                    actual["player_display_name"].str.lower() ==
                    str(row["Player"]).lower()
                ]

            if actual.empty:
                continue

            touchdowns = int(
                actual["touchdowns"].sum()
            )

            market = row["Market"]

            if market == "Anytime TD":
                hit = touchdowns >= 1

            elif market == "2+ TD":
                hit = touchdowns >= 2

            elif market == "3+ TD":
                hit = touchdowns >= 3

            elif market == "First TD":
                if first_map is None:
                    try:
                        pbp = load_pbp(year)

                        first = pbp[
                            pbp["touchdown"] == 1
                        ].sort_values(
                            ["game_id", "play_id"]
                        ).drop_duplicates(
                            "game_id", keep="first"
                        )

                        first_map = {}

                        for _, play in first.iterrows():
                            if play["rush_touchdown"] == 1:
                                scorer = play["rusher_player_id"]

                            elif play["pass_touchdown"] == 1:
                                scorer = play["receiver_player_id"]

                            else:
                                scorer = None

                            first_map[
                                play["game_id"]
                            ] = scorer

                    except Exception:
                        first_map = {}

                game_id = game.iloc[0]["game_id"]

                if game_id not in first_map:
                    continue

                scorer = first_map[game_id]

                hit = scorer in set(
                    actual["player_id"]
                )

            else:
                continue

            tracker.at[index, "Outcome"] = (
                "Scored" if hit else "Did Not Score"
            )

            graded += 1

    return tracker, graded


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🏈 TD Edge Analytics")
st.sidebar.caption(f"Version {VERSION}")

current_year = datetime.now().year

season = st.sidebar.selectbox(
    "NFL Season",
    list(range(current_year, 2019, -1))
)

pages = [
    "Dashboard",
    "NFL Schedule",
    "Touchdown Probability Engine",
    "Game Matchup Research",
    "Weekly Leaderboard",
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
    "Injury Impact",
    "Performance Tracker"
]

page = st.sidebar.radio(
    "Navigation", pages
)

st.sidebar.divider()

st.sidebar.caption("Data source: nflverse")
st.sidebar.caption(
    "Historical research and experimental "
    "probability estimates."
)

if st.sidebar.button("Refresh NFL Data"):
    st.cache_data.clear()
    st.rerun()

st.title(page)


# =========================================================
# ATD CALCULATOR
# =========================================================

if page == "ATD Calculator":
    a, b = st.columns(2)

    with a:
        probability = st.slider(
            "Estimated TD Probability (%)",
            1.0, 99.0, 30.0, 0.5
        ) / 100

    with b:
        odds = st.number_input(
            "American Sportsbook Odds",
            value=200,
            step=10
        )

    implied = implied_probability(odds)

    if pd.isna(implied):
        st.error("Enter valid American odds.")

    else:
        a, b, c, d = st.columns(4)

        a.metric(
            "Model Probability",
            f"{probability:.1%}"
        )

        b.metric(
            "Fair Odds",
            f"{fair_odds(probability):+d}"
        )

        c.metric(
            "Implied Probability",
            f"{implied:.1%}"
        )

        d.metric(
            "Probability Edge",
            f"{100 * (probability - implied):+.2f} pp"
        )

        ev = (
            probability * decimal_odds(odds) - 1
        )

        st.metric(
            "Estimated EV", f"{ev:+.2%}"
        )

    st.stop()


# =========================================================
# PERFORMANCE TRACKER PAGE
# =========================================================

if page == "Performance Tracker":
    st.caption(
        "Session storage with CSV backups. "
        "Automatic grading uses completed game statistics. "
        "Missing player records remain pending."
    )

    upload = st.file_uploader(
        "Import Saved Predictions",
        type=["csv"]
    )

    if upload is not None:
        if st.button("Import CSV"):
            try:
                imported = pd.read_csv(upload)

                if "player_id" not in imported:
                    imported["player_id"] = ""

                if "Market" not in imported:
                    imported["Market"] = "Anytime TD"

                missing = set(
                    TRACKER_COLUMNS
                ) - set(imported.columns)

                if missing:
                    st.error(
                        f"Missing columns: {sorted(missing)}"
                    )

                else:
                    imported["Probability"] = pd.to_numeric(
                        imported["Probability"],
                        errors="coerce"
                    )

                    imported["Season"] = pd.to_numeric(
                        imported["Season"],
                        errors="coerce"
                    )

                    imported["Week"] = pd.to_numeric(
                        imported["Week"],
                        errors="coerce"
                    )

                    imported = imported[
                        imported["Probability"].between(0, 1) &
                        imported["Season"].notna() &
                        imported["Week"].between(1, 18)
                    ]

                    combined = pd.concat(
                        [
                            st.session_state.tracker_v9,
                            imported[TRACKER_COLUMNS]
                        ],
                        ignore_index=True
                    )

                    st.session_state.tracker_v9 = (
                        combined.drop_duplicates(
                            subset=[
                                "Season", "Week",
                                "Player", "Team",
                                "Model", "Market"
                            ],
                            keep="last"
                        ).reset_index(drop=True)
                    )

                    st.success("Predictions imported.")

            except Exception as exc:
                st.error(str(exc))

    with st.form("manual_prediction_v9"):
        st.subheader("Record a Prediction")

        a, b, c = st.columns(3)

        with a:
            player = st.text_input("Player")
            team = st.text_input("Team")

        with b:
            week = st.number_input(
                "Week", 1, 18, 16
            )

            model = st.selectbox(
                "Model",
                MODELS + ["Consensus Probability"]
            )

        with c:
            market = st.selectbox(
                "Market",
                [
                    "Anytime TD",
                    "First TD",
                    "2+ TD",
                    "3+ TD"
                ]
            )

            probability = st.number_input(
                "Probability (%)",
                0.0, 100.0, 30.0
            )

            odds = st.number_input(
                "Sportsbook Odds",
                value=200
            )

        submitted = st.form_submit_button(
            "Save Prediction"
        )

        if submitted and player.strip():
            row = pd.DataFrame([{
                "Season": season,
                "Week": week,
                "player_id": "",
                "Player": player.strip(),
                "Team": team.upper(),
                "Model": model,
                "Market": market,
                "Probability": probability / 100,
                "Sportsbook Odds": odds,
                "Outcome": "Pending"
            }])

            st.session_state.tracker_v9 = pd.concat(
                [
                    st.session_state.tracker_v9,
                    row
                ],
                ignore_index=True
            )

            st.success("Prediction saved.")

    tracker = st.session_state.tracker_v9.copy()

    if tracker.empty:
        st.info("No saved predictions yet.")
        st.stop()

    if st.button(
        "Automatically Grade Completed Games",
        type="primary"
    ):
        with st.spinner("Checking actual game results..."):
            tracker, graded = auto_grade_predictions(
                tracker
            )

            st.session_state.tracker_v9 = tracker

        st.success(
            f"Graded {graded} pending predictions."
        )

    edited = st.data_editor(
        tracker,
        use_container_width=True,
        hide_index=True,
        num_rows="dynamic",
        column_config={
            "player_id": None,
            "Outcome": st.column_config.SelectboxColumn(
                options=[
                    "Pending", "Scored",
                    "Did Not Score", "Void"
                ]
            ),
            "Probability": st.column_config.NumberColumn(
                min_value=0.0,
                max_value=1.0,
                format="%.4f"
            )
        },
        key="tracker_editor_v9"
    )

    if st.button("Save Tracker Changes"):
        tracker = edited.copy()
        st.session_state.tracker_v9 = tracker
        st.success("Changes saved.")

    completed = tracker[
        tracker["Outcome"].isin(
            ["Scored", "Did Not Score"]
        )
    ].copy()

    a, b, c = st.columns(3)

    a.metric("Total Predictions", len(tracker))
    b.metric("Completed Predictions", len(completed))

    if not completed.empty:
        completed["Actual"] = (
            completed["Outcome"] == "Scored"
        ).astype(int)

        completed["Probability"] = pd.to_numeric(
            completed["Probability"],
            errors="coerce"
        )

        completed["Squared Error"] = (
            completed["Probability"] -
            completed["Actual"]
        ) ** 2

        c.metric(
            "Brier Score",
            f"{completed['Squared Error'].mean():.4f}"
        )

        report = completed.groupby(
            ["Model", "Market"]
        ).agg(
            Predictions=("Actual", "size"),
            Hit_Rate=("Actual", "mean"),
            Brier=("Squared Error", "mean")
        ).reset_index()

        report["Hit_Rate"] *= 100

        st.subheader("Prediction Performance")
        st.dataframe(
            report.round(4),
            hide_index=True
        )

        priced = completed.copy()

        priced["Decimal Odds"] = priced[
            "Sportsbook Odds"
        ].map(decimal_odds)

        priced = priced.dropna(
            subset=["Decimal Odds"]
        )

        if not priced.empty:
            priced["Hypothetical Units"] = (
                priced["Actual"] *
                priced["Decimal Odds"] - 1
            )

            st.subheader("Hypothetical Flat-Stake Results")

            a, b, c = st.columns(3)

            a.metric(
                "Priced Predictions", len(priced)
            )

            b.metric(
                "Net Units",
                f"{priced['Hypothetical Units'].sum():+.2f}"
            )

            c.metric(
                "Hypothetical ROI",
                f"{priced['Hypothetical Units'].mean():+.2%}"
            )

            st.caption(
                "Assumes one unit per recorded prediction. "
                "Only meaningful if prices and predictions "
                "were recorded before kickoff."
            )

    st.download_button(
        "Download Saved Predictions",
        tracker.to_csv(index=False).encode("utf-8"),
        "td_edge_predictions_v9.csv",
        "text/csv"
    )

    st.stop()


# =========================================================
# HISTORICAL BACKTESTING PAGE
# =========================================================

if page == "Historical Backtesting":
    st.caption(
        "Walk-forward evaluation. Model inputs use prior weeks. "
        "Lower Brier scores and log loss are better."
    )

    years = st.multiselect(
        "Seasons to Test",
        list(range(current_year, 2019, -1)),
        default=[
            current_year,
            current_year - 1,
            current_year - 2
        ]
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"]
    )

    evaluation_mode = st.selectbox(
        "Evaluation Population",
        [
            "Pregame Eligible Players",
            "Observed Participants"
        ]
    )

    st.caption(
        "Pregame eligibility uses prior-week participation "
        "and available prior-week roster records. Missing "
        "player statistics count as no touchdown. This is "
        "not equivalent to sportsbook settlement rules."
    )

    a, b = st.columns(2)

    with a:
        minimum = st.slider(
            "Minimum Prior Games", 1, 10, 3
        )

    with b:
        window = st.slider(
            "Recent Window", 2, 8, 4
        )

    recent_only = st.checkbox(
        "Require Recent Participation",
        value=True
    )

    if st.button(
        "Run Multi-Season Backtest",
        type="primary"
    ):
        results = []
        progress = st.progress(0)

        for index, year in enumerate(sorted(years)):
            try:
                with st.spinner(
                    f"Testing {year} season..."
                ):
                    result = run_backtest(
                        year,
                        tuple(positions),
                        minimum,
                        window,
                        recent_only,
                        evaluation_mode
                    )

                    if not result.empty:
                        results.append(result)

            except Exception as exc:
                st.warning(f"{year}: {exc}")

            progress.progress(
                (index + 1) / max(1, len(years))
            )

        st.session_state.backtest_v9 = (
            pd.concat(results, ignore_index=True)
            if results else pd.DataFrame()
        )

        st.session_state.backtest_mode_v9 = evaluation_mode

    df = st.session_state.get(
        "backtest_v9", pd.DataFrame()
    )

    if df.empty:
        st.info("Run a backtest to see results.")
        st.stop()

    st.caption(
        "Displayed results: " +
        st.session_state.get(
            "backtest_mode_v9", "Unknown"
        )
    )

    metrics = model_metrics(df)

    a, b, c = st.columns(3)

    a.metric("Observations", f"{len(df):,}")
    b.metric("Best Model", metrics.iloc[0]["Model"])

    c.metric(
        "Best Brier Score",
        f"{metrics.iloc[0]['Brier Score']:.4f}"
    )

    st.subheader("Overall Model Leaderboard")

    st.dataframe(
        metrics.round(4),
        hide_index=True
    )

    st.bar_chart(
        metrics.set_index("Model")["Brier Score"]
    )

    st.subheader("Season-by-Season Comparison")

    seasonal = []

    for year, group in df.groupby("Season"):
        result = model_metrics(group)
        result.insert(0, "Season", year)
        seasonal.append(result)

    st.dataframe(
        pd.concat(seasonal).round(4),
        hide_index=True
    )

    st.subheader("Probability Calibration")

    model = st.selectbox(
        "Model to Evaluate",
        MODELS + ["Consensus Probability"]
    )

    calibration = calibration_report(
        df, model
    )

    st.dataframe(
        calibration.round(2),
        hide_index=True
    )

    st.line_chart(
        calibration.set_index(
            "Band"
        )[["Predicted", "Actual"]]
    )

    st.subheader("Out-of-Sample Calibration Test")

    calibrated = chronological_calibration(
        df, model
    )

    if not calibrated.empty:
        raw_brier = (
            (calibrated[model] - calibrated["Actual"]) ** 2
        ).mean()

        adjusted_brier = (
            (
                calibrated["Calibrated Probability"] -
                calibrated["Actual"]
            ) ** 2
        ).mean()

        a, b, c = st.columns(3)

        a.metric(
            "Raw Brier",
            f"{raw_brier:.4f}"
        )

        b.metric(
            "Calibrated Brier",
            f"{adjusted_brier:.4f}"
        )

        c.metric(
            "Test Observations",
            len(calibrated)
        )

        st.caption(
            "Calibration remains experimental and is "
            "not automatically applied to live predictions."
        )

        show_table(
            calibrated.round(5),
            "calibration_v9.csv",
            "calibration_export_v9"
        )

    st.subheader("Weekly Model Performance")

    weekly = df.copy()

    for name in MODELS + ["Consensus Probability"]:
        weekly[name] = (
            weekly[name] - weekly["Actual"]
        ) ** 2

    weekly["Period"] = (
        weekly["Season"].astype(str) +
        " W" +
        weekly["Week"].astype(str).str.zfill(2)
    )

    st.line_chart(
        weekly.groupby("Period")[
            MODELS + ["Consensus Probability"]
        ].mean()
    )

    st.subheader("Performance by Position")

    position_rows = []

    for position, group in df.groupby("Position"):
        result = model_metrics(group)
        result.insert(0, "Position", position)
        position_rows.append(result)

    st.dataframe(
        pd.concat(position_rows).round(4),
        hide_index=True
    )

    show_table(
        df.round(5),
        "historical_backtest_v9.csv",
        "backtest_export_v9"
    )

    st.stop()


# =========================================================
# GENERAL SEASON DATA
# =========================================================

try:
    with st.spinner("Loading NFL season data..."):
        players = load_players(season)
        schedule = load_schedule(season)

    if players.empty or schedule.empty:
        st.warning("No season data available.")
        st.stop()

except Exception as exc:
    st.error(f"Unable to load NFL data: {exc}")
    st.stop()


# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":
    summary = summarize_players(players)

    a, b, c, d = st.columns(4)

    a.metric("NFL Season", season)

    b.metric(
        "Latest Data Week",
        int(players["week"].max())
    )

    c.metric("Players Tracked", len(summary))

    d.metric(
        "Total Touchdowns",
        int(players["touchdowns"].sum())
    )

    st.subheader("Version 9.0 Research Platform")

    st.markdown("""
- Anytime touchdown probability engine
- First touchdown probability estimates
- Two-plus and three-plus touchdown estimates
- Team scoring projections
- Four original models and consensus comparison
- Model agreement analysis
- Automatic roster eligibility filtering
- Automatic grading of completed predictions
- Pregame eligibility backtesting
- Red-zone and goal-line analysis
- Sportsbook odds comparison
- CSV prediction storage and backups
    """)

    st.subheader("Season Touchdown Leaders")

    leaders = summary.sort_values(
        "Touchdowns", ascending=False
    ).head(20)

    st.bar_chart(
        leaders.set_index("Player")["Touchdowns"]
    )

    show_table(
        leaders.round(2),
        "touchdown_leaders_v9.csv",
        "dashboard_export_v9"
    )

    st.warning(
        "Roster status is not confirmed game-day availability. "
        "First and multiple touchdown models are experimental."
    )

    st.stop()


# =========================================================
# NFL SCHEDULE
# =========================================================

if page == "NFL Schedule":
    week = choose_week(
        schedule, "schedule_week_v9"
    )

    columns = [
        "week", "gameday", "gametime",
        "away_team", "home_team",
        "away_score", "home_score",
        "spread_line", "total_line"
    ]

    columns = [
        c for c in columns if c in schedule
    ]

    show_table(
        schedule[
            schedule["week"] == week
        ][columns],
        f"nfl_schedule_{season}_week_{week}.csv",
        "schedule_export_v9"
    )

    st.stop()


# =========================================================
# TEAM SCORING PROJECTIONS PAGE
# =========================================================

if page == "Team Scoring Projections":
    week = choose_week(
        schedule, "team_projection_week"
    )

    projections = team_scoring_projections(
        schedule, week
    )

    if projections.empty:
        st.info("No games available.")
        st.stop()

    projections = projections.sort_values(
        "Projected Points", ascending=False
    )

    a, b, c = st.columns(3)

    a.metric(
        "Teams", len(projections)
    )

    b.metric(
        "Highest Projected Team",
        projections.iloc[0]["Team"]
    )

    c.metric(
        "Projected Points",
        f"{projections.iloc[0]['Projected Points']:.1f}"
    )

    show_table(
        projections.round(2),
        "team_scoring_projections.csv",
        "team_projection_export"
    )

    st.bar_chart(
        projections.set_index(
            "Team"
        )["Projected Points"]
    )

    st.caption(
        "Uses prior-game scoring, opponent points allowed, "
        "and available nflverse spread and total records. "
        "Market lines may be historical or stale. "
        "These projections have not been independently validated."
    )

    st.stop()


# =========================================================
# PREDICTION PAGES
# =========================================================

prediction_pages = [
    "Touchdown Probability Engine",
    "Game Matchup Research",
    "Weekly Leaderboard",
    "First Touchdown",
    "Multiple Touchdowns",
    "Model Agreement"
]

if page in prediction_pages:
    key = page.lower().replace(" ", "_") + "_v9"

    (
        week, model, window,
        minimum, positions,
        recent_only, filter_roster
    ) = prediction_controls(
        schedule, key
    )

    try:
        with st.spinner(
            "Calculating player probabilities..."
        ):
            predictions = weekly_predictions(
                season,
                week,
                tuple(positions),
                minimum,
                window,
                recent_only,
                filter_roster
            )

    except Exception as exc:
        st.error(
            f"Prediction data unavailable: {exc}"
        )
        st.stop()

    if predictions.empty:
        st.info("No eligible players for these settings.")
        st.stop()

    predictions = predictions.sort_values(
        model, ascending=False
    ).reset_index(drop=True)

    games = schedule[
        schedule["week"] == week
    ].copy()

    games["Matchup"] = (
        games["away_team"] +
        " @ " +
        games["home_team"]
    )

    if page in [
        "Touchdown Probability Engine",
        "Game Matchup Research"
    ]:
        matchup = st.selectbox(
            "Select Game",
            games["Matchup"].tolist(),
            key=key + "_game"
        )

        game = games[
            games["Matchup"] == matchup
        ].iloc[0]

        predictions = predictions[
            predictions["Team"].isin([
                game["away_team"],
                game["home_team"]
            ])
        ].copy()

    if predictions.empty:
        st.info("No matching predictions.")
        st.stop()

    st.caption(
        "Roster filtering excludes known unavailable statuses. "
        "Unknown statuses remain eligible. "
        "Confirm official active lists separately."
    )

    if page == "First Touchdown":
        st.warning(
            "Experimental first-touchdown model. "
            "The model allocates 85% of game-level probability "
            "among eligible players, reserving 15% for other "
            "scorers or no touchdown. This assumption is unvalidated."
        )

        first = first_td_model(
            predictions, model
        )

        matchup_options = [
            "All Games"
        ] + games["Matchup"].tolist()

        matchup = st.selectbox(
            "Filter Game",
            matchup_options,
            key=key + "_first_game"
        )

        if matchup != "All Games":
            game = games[
                games["Matchup"] == matchup
            ].iloc[0]

            first = first[
                first["Team"].isin([
                    game["away_team"],
                    game["home_team"]
                ])
            ]

        if first.empty:
            st.info("No eligible players.")
            st.stop()

        display = first.copy()

        display["First TD Probability %"] = (
            100 * display["First TD Probability"]
        )

        display["ATD Probability %"] = (
            100 * display[model]
        )

        columns = [
            "Player", "Team", "Opponent",
            "Position", "First TD Probability %",
            "First TD Fair Odds",
            "First TD Count",
            "ATD Probability %",
            "Projected Team Points",
            "Roster Status"
        ]

        show_table(
            display[columns].round(2),
            "first_touchdown_predictions.csv",
            key + "_export"
        )

        st.bar_chart(
            display.head(15).set_index(
                "Player"
            )["First TD Probability %"]
        )

        count = st.slider(
            "Predictions to Track",
            1, min(30, len(first)),
            min(10, len(first))
        )

        if st.button("Save First TD Predictions"):
            add_predictions_to_tracker(
                first.head(count),
                season, week, model,
                "First TD",
                "First TD Probability"
            )

            st.success("Predictions saved.")

        odds_comparison(
            first,
            "First TD Probability",
            key + "_odds"
        )

        st.stop()

    if page == "Multiple Touchdowns":
        st.warning(
            "Experimental Poisson estimates derived from "
            "the selected anytime touchdown probability. "
            "Multiple-touchdown outcomes have not yet been backtested."
        )

        multiple = multiple_td_model(
            predictions, model
        )

        market = st.selectbox(
            "Touchdown Market",
            ["2+ TD", "3+ TD"]
        )

        probability_column = (
            "2+ TD Probability"
            if market == "2+ TD"
            else "3+ TD Probability"
        )

        multiple = multiple.sort_values(
            probability_column,
            ascending=False
        )

        display = multiple.copy()

        display["ATD Probability %"] = (
            100 * display[model]
        )

        display["2+ TD Probability %"] = (
            100 * display["2+ TD Probability"]
        )

        display["3+ TD Probability %"] = (
            100 * display["3+ TD Probability"]
        )

        display["Historical 2+ TD Rate %"] = (
            100 * display["Historical 2+ TD Rate"]
        )

        columns = [
            "Player", "Team", "Opponent",
            "Position", "ATD Probability %",
            "2+ TD Probability %",
            "2+ TD Fair Odds",
            "3+ TD Probability %",
            "3+ TD Fair Odds",
            "Historical 2+ TD Rate %",
            "Goal Line Opportunities",
            "Roster Status"
        ]

        show_table(
            display[columns].round(2),
            "multiple_touchdown_predictions.csv",
            key + "_export"
        )

        count = st.slider(
            "Predictions to Track",
            1, min(30, len(multiple)),
            min(10, len(multiple))
        )

        if st.button("Save Multiple TD Predictions"):
            add_predictions_to_tracker(
                multiple.head(count),
                season, week, model,
                market, probability_column
            )

            st.success("Predictions saved.")

        odds_comparison(
            multiple,
            probability_column,
            key + "_odds"
        )

        st.stop()

    if page == "Model Agreement":
        st.caption(
            "Agreement measures how closely the four models "
            "estimate a player's probability. It is not "
            "a statistically validated confidence score."
        )

        agreement = st.multiselect(
            "Model Agreement",
            ["High", "Moderate", "Low"],
            default=["High", "Moderate", "Low"]
        )

        result = predictions[
            predictions["Model Agreement"].isin(
                agreement
            )
        ].copy()

        result = result.sort_values(
            "Consensus Probability",
            ascending=False
        )

        display = prediction_display(
            result,
            "Consensus Probability"
        )

        columns = [
            "Player", "Team", "Opponent",
            "Position", "V7 Probability",
            "Usage Probability",
            "Season Probability",
            "V6 Probability",
            "Consensus Probability",
            "Model Spread",
            "Model Agreement",
            "Roster Status"
        ]

        show_table(
            display[columns],
            "model_agreement.csv",
            key + "_export"
        )

        st.stop()

    if page == "Weekly Leaderboard":
        teams = st.multiselect(
            "Filter Teams",
            sorted(predictions["Team"].unique())
        )

        if teams:
            predictions = predictions[
                predictions["Team"].isin(teams)
            ]

    if predictions.empty:
        st.info("No matching players.")
        st.stop()

    a, b, c = st.columns(3)

    a.metric(
        "Eligible Players",
        len(predictions)
    )

    b.metric(
        "Top Ranked Player",
        predictions.iloc[0]["Player"]
    )

    c.metric(
        "Highest Probability",
        f"{predictions.iloc[0][model]:.1%}"
    )

    display = prediction_display(
        predictions, model
    )

    main_columns = [
        "Rank", "Player", "Team",
        "Position", "Opponent",
        "Probability %", "Fair Odds",
        "Games", "Touchdowns",
        "Recent Opportunities/Game",
        "Red Zone Opportunities",
        "Goal Line Opportunities",
        "V7 Probability",
        "Usage Probability",
        "Season Probability",
        "V6 Probability",
        "Consensus Probability",
        "Model Agreement",
        "Projected Team Points",
        "Roster Status"
    ]

    tabs = st.tabs([
        "All Players",
        "Team Breakdown",
        "Defensive Comparison",
        "Player Breakdown",
        "Sportsbook Edge"
    ])

    with tabs[0]:
        show_table(
            display[main_columns],
            f"predictions_{season}_week_{week}.csv",
            key + "_export"
        )

        st.bar_chart(
            display.head(15).set_index(
                "Player"
            )["Probability %"]
        )

        count = st.slider(
            "Number of Predictions to Track",
            1, min(50, len(predictions)),
            min(10, len(predictions)),
            key=key + "_track_count"
        )

        if st.button(
            "Save Top Predictions to Tracker",
            key=key + "_save"
        ):
            add_predictions_to_tracker(
                predictions.head(count),
                season, week, model
            )

            st.success(
                "Predictions added to Performance Tracker."
            )

    with tabs[1]:
        for team, group in display.groupby("Team"):
            st.subheader(team)

            st.dataframe(
                group[main_columns],
                hide_index=True,
                use_container_width=True
            )

    with tabs[2]:
        columns = [
            "Player", "Team", "Position",
            "Opponent",
            "Opponent Position TDs/Game",
            "Defense Factor",
            "Expected TDs",
            "Probability %"
        ]

        st.dataframe(
            display[columns],
            hide_index=True,
            use_container_width=True
        )

    with tabs[3]:
        selected = st.selectbox(
            "Select Player",
            predictions["player_id"].tolist(),
            format_func=lambda pid: predictions.loc[
                predictions["player_id"] == pid,
                "Player"
            ].iloc[0],
            key=key + "_player"
        )

        row = predictions[
            predictions["player_id"] == selected
        ].iloc[0]

        a, b, c, d = st.columns(4)

        a.metric(
            "TD Probability",
            f"{row[model]:.1%}"
        )

        b.metric(
            "Fair Odds",
            f"{fair_odds(row[model]):+d}"
        )

        c.metric(
            "Season TD Rate",
            f"{row['TD Frequency %']:.1f}%"
        )

        d.metric(
            "Recent TD Rate",
            f"{row['Recent TD Frequency %']:.1f}%"
        )

        st.write(
            "Roster Status:",
            row["Roster Status"]
        )

        comparison = pd.DataFrame({
            "Model": MODELS + [
                "Consensus Probability"
            ],
            "Probability %": [
                100 * row[name]
                for name in MODELS + [
                    "Consensus Probability"
                ]
            ]
        })

        st.bar_chart(
            comparison.set_index(
                "Model"
            )["Probability %"]
        )

        history = players[
            (players["player_id"] == selected) &
            (players["week"] < week)
        ]

        columns = [
            "week", "team", "touchdowns",
            "carries", "targets",
            "opportunities", "rushing_yards",
            "receiving_yards"
        ]

        st.dataframe(
            history[columns].sort_values(
                "week", ascending=False
            ),
            hide_index=True
        )

        st.line_chart(
            history.set_index("week")[
                ["carries", "targets", "opportunities"]
            ]
        )

    with tabs[4]:
        odds_comparison(
            predictions,
            model,
            key + "_odds"
        )

    st.stop()


# =========================================================
# PLAYER ANALYTICS
# =========================================================

if page in [
    "Player Analytics",
    "Recent Performance"
]:
    source = players.copy()

    if page == "Recent Performance":
        window = st.slider(
            "Recent Weeks", 2, 10, 4
        )

        cutoff = (
            int(players["week"].max()) -
            window + 1
        )

        source = source[
            source["week"] >= cutoff
        ]

    summary = summarize_players(source)

    summary = player_filters(
        summary, "player_analysis_v9"
    )

    minimum = st.slider(
        "Minimum Games", 1, 10, 1
    )

    summary = summary[
        summary["Games"] >= minimum
    ]

    sort_column = st.selectbox(
        "Rank Players By",
        [
            "Touchdowns",
            "TD Frequency %",
            "2+ TD Frequency %",
            "Opportunities/Game",
            "Carries/Game",
            "Targets/Game",
            "Rushing_Yards",
            "Receiving_Yards"
        ]
    )

    summary = summary.sort_values(
        sort_column,
        ascending=False
    )

    show_table(
        summary.drop(
            columns=["player_id"]
        ).round(2),
        "player_analytics_v9.csv",
        "player_analytics_export_v9"
    )

    if not summary.empty:
        st.bar_chart(
            summary.head(20).set_index(
                "Player"
            )[sort_column]
        )

        selected = st.selectbox(
            "Player Game Log",
            summary["player_id"].tolist(),
            format_func=lambda pid: summary.loc[
                summary["player_id"] == pid,
                "Player"
            ].iloc[0]
        )

        history = players[
            players["player_id"] == selected
        ]

        st.dataframe(
            history[[
                "week", "team",
                "touchdowns", "carries",
                "targets", "opportunities",
                "rushing_yards",
                "receiving_yards"
            ]].sort_values(
                "week", ascending=False
            ),
            hide_index=True
        )

    st.stop()


# =========================================================
# INJURY IMPACT
# =========================================================

if page == "Injury Impact":
    st.caption(
        "Manual workload scenarios. "
        "Not a verified injury prediction."
    )

    summary = summarize_players(players)

    team = st.selectbox(
        "Team",
        sorted(summary["Team"].dropna().unique())
    )

    team_players = summary[
        summary["Team"] == team
    ]

    selected = st.selectbox(
        "Affected Player",
        team_players["player_id"].tolist(),
        format_func=lambda pid: team_players.loc[
            team_players["player_id"] == pid,
            "Player"
        ].iloc[0]
    )

    row = team_players[
        team_players["player_id"] == selected
    ].iloc[0]

    default_probability = (
        row["TD_Games"] + 1
    ) / (row["Games"] + 4)

    original = st.number_input(
        "Original TD Probability (%)",
        min_value=1.0,
        max_value=99.0,
        value=round(
            100 * default_probability, 2
        ),
        key=f"injury_probability_{selected}"
    ) / 100

    adjustment = st.slider(
        "Projected Opportunity Change (%)",
        -100, 150, 25, 5
    )

    multiplier = max(
        0, 1 + adjustment / 100
    )

    intensity = -math.log(
        1 - original
    )

    adjusted = 1 - math.exp(
        -intensity * multiplier
    )

    a, b, c = st.columns(3)

    a.metric(
        "Original Probability",
        f"{original:.1%}"
    )

    b.metric(
        "Adjusted Probability",
        f"{adjusted:.1%}"
    )

    c.metric(
        "Probability Change",
        f"{100 * (adjusted - original):+.2f} pp"
    )

    if adjusted > 0:
        st.metric(
            "Adjusted Fair Odds",
            f"{fair_odds(adjusted):+d}"
        )

    else:
        st.metric(
            "Adjusted Fair Odds", "N/A"
        )

    scenarios = []

    for change in range(-100, 151, 25):
        p = 1 - math.exp(
            -intensity *
            max(0, 1 + change / 100)
        )

        scenarios.append({
            "Opportunity Change %": change,
            "TD Probability %": 100 * p
        })

    st.line_chart(
        pd.DataFrame(scenarios).set_index(
            "Opportunity Change %"
        )
    )

    st.subheader("Public Roster Lookup")

    rosters, source = load_rosters(season)

    if rosters.empty:
        st.warning("Roster data unavailable.")

    else:
        st.caption(f"Source: {source}")

        week = choose_week(
            schedule, "roster_lookup_week"
        )

        roster = roster_snapshot(
            rosters, week
        )

        if "team" in roster:
            roster = roster[
                roster["team"] == team
            ]

        available = [
            col for col in [
                "full_name", "player_name",
                "position", "team",
                "status", "status_description",
                "week"
            ]
            if col in roster
        ]

        if not roster.empty:
            st.dataframe(
                roster[available]
                if available else roster,
                hide_index=True
            )

        else:
            st.info("No matching roster records.")

        st.warning(
            "Roster records do not establish "
            "confirmed game-day availability."
        )

    st.stop()


# =========================================================
# PLAY-BY-PLAY REPORTS
# =========================================================

try:
    with st.spinner("Loading play-by-play data..."):
        pbp = load_pbp(season)
        plays = build_opportunities(season)

except Exception as exc:
    st.error(
        f"Unable to load play-by-play data: {exc}"
    )
    st.stop()


# =========================================================
# RED ZONE REPORT
# =========================================================

if page == "Red Zone Report":
    window = st.selectbox(
        "Data Window",
        [
            "Full Season",
            "Last 3 Weeks",
            "Last 5 Weeks"
        ]
    )

    source = plays.copy()

    if window != "Full Season":
        n = (
            3 if window == "Last 3 Weeks"
            else 5
        )

        cutoff = int(
            plays["week"].max()
        ) - n + 1

        source = source[
            source["week"] >= cutoff
        ]

    report = red_zone_report(
        source, players
    )

    if report.empty:
        st.info("No red-zone data available.")
        st.stop()

    report = player_filters(
        report, "red_zone_v9"
    )

    sort_col = st.selectbox(
        "Rank By",
        [
            "Red_Zone_Opportunities",
            "Goal_Line_Opportunities",
            "Red_Zone_Carries",
            "Red_Zone_Targets",
            "Goal_Line_Carries",
            "Goal_Line_Targets",
            "Touchdowns"
        ]
    )

    report = report.sort_values(
        sort_col, ascending=False
    )

    show_table(
        report.drop(columns=["player_id"]),
        "red_zone_report_v9.csv",
        "red_zone_export_v9"
    )

    if not report.empty:
        st.bar_chart(
            report.head(20).set_index(
                "Player"
            )[sort_col]
        )


# =========================================================
# DEFENSIVE MATCHUPS
# =========================================================

elif page == "Defensive Matchups":
    window = st.selectbox(
        "Data Window",
        [
            "Full Season",
            "Last 3 Weeks",
            "Last 5 Weeks"
        ]
    )

    source = plays.copy()
    defensive_pbp = pbp.copy()

    if window != "Full Season":
        n = (
            3 if window == "Last 3 Weeks"
            else 5
        )

        cutoff = int(
            plays["week"].max()
        ) - n + 1

        source = source[
            source["week"] >= cutoff
        ]

        defensive_pbp = defensive_pbp[
            defensive_pbp["week"] >= cutoff
        ]

    report = defensive_report(
        source, players, defensive_pbp
    )

    if report.empty:
        st.info("No defensive data available.")
        st.stop()

    position = st.selectbox(
        "Position",
        POSITIONS,
        index=1
    )

    report = report[
        report["Position"] == position
    ].sort_values(
        "TDs/Game", ascending=False
    )

    show_table(
        report.round(3),
        "defensive_matchups_v9.csv",
        "defensive_export_v9"
    )

    if not report.empty:
        st.bar_chart(
            report.set_index(
                "Defense"
            )["TDs/Game"]
        )

    st.caption(
        "Higher touchdowns allowed per game indicate "
        "historically more favorable scoring matchups."
    )


# =========================================================
# TEAM OPPORTUNITY SHARE
# =========================================================

elif page == "Team Opportunity Share":
    window = st.slider(
        "Recent Weeks", 2, 10, 4
    )

    cutoff = int(
        plays["week"].max()
    ) - window + 1

    recent = plays[
        plays["week"] >= cutoff
    ]

    report = red_zone_report(
        recent, players
    )

    if report.empty:
        st.info("No opportunity data available.")
        st.stop()

    totals = recent.groupby(
        "posteam"
    ).agg(
        Team_Opportunities=("opportunity", "sum"),
        Team_RZ=("rz", "sum"),
        Team_Goal=("goal", "sum")
    ).reset_index().rename(
        columns={"posteam": "Team"}
    )

    report = report.merge(
        totals,
        on="Team",
        how="left"
    )

    report["Opportunity Share %"] = report.apply(
        lambda r: 100 * safe_div(
            r["Opportunities"],
            r["Team_Opportunities"]
        ),
        axis=1
    )

    report["Red Zone Share %"] = report.apply(
        lambda r: 100 * safe_div(
            r["Red_Zone_Opportunities"],
            r["Team_RZ"]
        ),
        axis=1
    )

    report["Goal Line Share %"] = report.apply(
        lambda r: 100 * safe_div(
            r["Goal_Line_Opportunities"],
            r["Team_Goal"]
        ),
        axis=1
    )

    report = player_filters(
        report, "team_share_v9"
    )

    sort_col = st.selectbox(
        "Rank By",
        [
            "Opportunity Share %",
            "Red Zone Share %",
            "Goal Line Share %"
        ]
    )

    report = report.sort_values(
        sort_col, ascending=False
    )

    columns = [
        "Player", "Team", "Position",
        "Opportunities",
        "Red_Zone_Opportunities",
        "Goal_Line_Opportunities",
        "Opportunity Share %",
        "Red Zone Share %",
        "Goal Line Share %"
    ]

    show_table(
        report[columns].round(2),
        "team_opportunity_share_v9.csv",
        "team_share_export_v9"
    )

    if not report.empty:
        st.bar_chart(
            report.head(20).set_index(
                "Player"
            )[sort_col]
        )


st.divider()

st.caption(
    f"TD Edge Analytics v{VERSION} | "
    "NFL historical data and statistical research"
)
