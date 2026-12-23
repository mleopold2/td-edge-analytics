
import streamlit as st
import pandas as pd
import requests
import pyarrow.parquet as pq
import math
from io import BytesIO
from datetime import datetime

VERSION = "8.0"
BASE = "https://github.com/nflverse/nflverse-data/releases/download/"
POSITIONS = ["QB", "RB", "WR", "TE", "FB"]
MODELS = [
    "V7 Probability",
    "Season Probability",
    "V6 Probability",
    "Usage Probability"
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
    border: 1px solid #334155;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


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
        "rushing_tds", "receiving_tds",
        "carries", "targets", "receptions",
        "rushing_yards", "receiving_yards"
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
    df["scored_td"] = (df["touchdowns"] > 0).astype(int)
    df["opportunities"] = df["carries"] + df["targets"]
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
        "game_id", "week", "season_type",
        "posteam", "defteam", "yardline_100",
        "play_type", "rusher_player_id",
        "receiver_player_id", "rush_attempt",
        "pass_attempt", "rush_touchdown",
        "pass_touchdown"
    ]
    df = download_data(
        f"pbp/play_by_play_{season}.parquet",
        columns
    )
    return df[df["season_type"] == "REG"].copy()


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
        "player_id", "game_id", "week",
        "posteam", "defteam", "yardline_100",
        "kind", "td"
    ]
    df = pd.concat(
        [rush[cols], rec[cols]],
        ignore_index=True
    )

    df["opportunity"] = 1
    df["carry"] = (df["kind"] == "Carry").astype(int)
    df["target"] = (df["kind"] == "Target").astype(int)
    df["rz"] = df["yardline_100"].between(1, 20).astype(int)
    df["goal"] = df["yardline_100"].between(1, 5).astype(int)
    df["zone"] = "Outside Red Zone"
    df.loc[df["rz"] == 1, "zone"] = "Red Zone"
    df.loc[df["goal"] == 1, "zone"] = "Goal Line"

    df["rz_carry"] = df["rz"] * df["carry"]
    df["rz_target"] = df["rz"] * df["target"]
    df["goal_carry"] = df["goal"] * df["carry"]
    df["goal_target"] = df["goal"] * df["target"]
    return df


def clamp(value, low=0.01, high=0.99):
    return max(low, min(high, float(value)))


def safe_div(a, b):
    return float(a) / float(b) if b else 0.0


def fair_odds(p):
    p = clamp(p)
    if p >= 0.5:
        return round(-100 * p / (1 - p))
    return round(100 * (1 - p) / p)


def implied_probability(odds):
    try:
        odds = float(odds)
    except (ValueError, TypeError):
        return float("nan")
    if odds >= 100:
        return 100 / (odds + 100)
    if odds <= -100:
        return abs(odds) / (abs(odds) + 100)
    return float("nan")


def decimal_odds(odds):
    p = implied_probability(odds)
    return 1 / p if pd.notna(p) and p > 0 else float("nan")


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
        Carries=("carries", "sum"),
        Targets=("targets", "sum"),
        Opportunities=("opportunities", "sum"),
        Rushing_Yards=("rushing_yards", "sum"),
        Receiving_Yards=("receiving_yards", "sum")
    ).reset_index()

    result["TD Frequency %"] = (
        100 * result["TD_Games"] / result["Games"]
    )
    result["Opportunities/Game"] = (
        result["Opportunities"] / result["Games"]
    )
    result["Carries/Game"] = result["Carries"] / result["Games"]
    result["Targets/Game"] = result["Targets"] / result["Games"]
    return result


def red_zone_report(plays, players):
    if plays.empty:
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
    report = report.rename(columns={"posteam": "Team"})
    return report


def defensive_report(plays, players, pbp):
    if plays.empty:
        return pd.DataFrame()

    meta = summarize_players(players)
    tagged = plays.merge(
        meta[["player_id", "Position"]],
        on="player_id",
        how="left"
    )
    games = pbp.groupby("defteam")["game_id"].nunique()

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
    return result.rename(columns={"defteam": "Defense"})


def make_context(history, pbp, plays, window):
    cutoff = int(history["week"].max())
    start = cutoff - window + 1

    plays = plays[plays["week"] <= cutoff].copy()
    pbp = pbp[pbp["week"] <= cutoff].copy()

    recent = history[history["week"] >= start]
    recent_plays = plays[plays["week"] >= start]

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
        "team_usage": recent_plays.groupby("posteam")[
            ["opportunity", "rz", "goal"]
        ].sum().to_dict("index")
    }


def conversion_rate(context, position, zone, kind):
    defaults = {
        "Outside Red Zone": 0.015,
        "Red Zone": 0.08,
        "Goal Line": 0.30
    }

    prior = defaults[zone]
    global_key = (zone, kind)
    global_table = context["global_conversion"]

    if global_key in global_table.index:
        row = global_table.loc[global_key]
        prior = (row["TD"] + 30 * prior) / (row["N"] + 30)

    key = (position, zone, kind)
    table = context["conversion"]

    if key in table.index:
        row = table.loc[key]
        return (row["TD"] + 30 * prior) / (row["N"] + 30)

    return prior


def predict_player(context, player_id, opponent=None):
    if player_id not in context["history"]:
        return None

    h = context["history"][player_id]
    r = context["recent"].get(player_id, h.iloc[0:0])
    p = context["plays"].get(player_id, pd.DataFrame())
    rp = context["recent_plays"].get(player_id, pd.DataFrame())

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
            "Outside Red Zone", "Red Zone", "Goal Line"
        ]:
            for kind in ["Carry", "Target"]:
                season_count = len(
                    p[(p["zone"] == zone) & (p["kind"] == kind)]
                )

                recent_count = 0
                if not rp.empty:
                    recent_count = len(
                        rp[
                            (rp["zone"] == zone) &
                            (rp["kind"] == kind)
                        ]
                    )

                season_usage = safe_div(season_count, games)
                recent_usage = (
                    recent_count + 4 * season_usage
                ) / (recent_games + 4)

                projected_usage = (
                    0.60 * season_usage +
                    0.40 * recent_usage
                )

                expected_tds += (
                    projected_usage *
                    conversion_rate(context, position, zone, kind)
                )

    league_games = sum(context["defense_games"].values())
    league_rate = safe_div(
        context["league_tds"].get(position, 0),
        league_games
    )

    opp_games = context["defense_games"].get(opponent, 0)
    opp_tds = context["defense_tds"].get(
        (opponent, position), 0
    )

    opponent_rate = (
        opp_tds + 6 * league_rate
    ) / (opp_games + 6)

    defense_factor = 1.0
    if opponent and league_rate > 0:
        defense_factor = clamp(
            opponent_rate / league_rate, 0.75, 1.25
        )

    usage = (
        1 - math.exp(-expected_tds * defense_factor)
        if not p.empty else baseline
    )

    rz_count = 0
    goal_count = 0
    opportunity_count = 0

    if not rp.empty:
        team_plays = rp[rp["posteam"] == team]
        rz_count = team_plays["rz"].sum()
        goal_count = team_plays["goal"].sum()
        opportunity_count = len(team_plays)

    totals = context["team_usage"].get(team, {})
    opportunity_share = safe_div(
        opportunity_count, totals.get("opportunity", 0)
    )
    rz_share = safe_div(
        rz_count, totals.get("rz", 0)
    )
    goal_share = safe_div(
        goal_count, totals.get("goal", 0)
    )

    share_factor = clamp(
        1 + 0.15 * (rz_share - opportunity_share),
        0.90, 1.10
    )

    usage = clamp(usage * share_factor)
    weight = 0.45 * games / (games + 4)
    if p.empty:
        weight = 0

    v7 = clamp(
        (1 - weight) * baseline + weight * usage
    )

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
        "Expected TDs": expected_tds * defense_factor
    }


def opponent_map(schedule, week):
    games = schedule[schedule["week"] == week]
    result = {}

    for _, game in games.iterrows():
        result[game["away_team"]] = game["home_team"]
        result[game["home_team"]] = game["away_team"]

    return result


@st.cache_data(ttl=1800, show_spinner=False)
def weekly_predictions(
    season, week, positions, minimum, window, recent_only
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

    history = players[players["week"] <= cutoff]
    if history.empty:
        return pd.DataFrame()

    context = make_context(history, pbp, plays, window)
    opponents = opponent_map(schedule, week)
    rows = []

    for player_id, h in context["history"].items():
        last = h.iloc[-1]
        if last["position"] not in positions:
            continue
        if h["week"].nunique() < minimum:
            continue
        if last["team"] not in opponents:
            continue
        if recent_only and last["week"] < cutoff - 1:
            continue

        prediction = predict_player(
            context,
            player_id,
            opponents[last["team"]]
        )
        if prediction:
            rows.append(prediction)

    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, show_spinner=False)
def run_backtest(season, positions, minimum, window):
    players = load_players(season)
    pbp = load_pbp(season)
    plays = build_opportunities(season)
    schedule = load_schedule(season)

    max_week = min(
        int(players["week"].max()),
        int(pbp["week"].max())
    )

    rows = []

    for week in range(2, max_week + 1):
        history = players[players["week"] < week]
        actual = players[
            (players["week"] == week) &
            players["position"].isin(positions)
        ].drop_duplicates("player_id", keep="last")

        if history.empty or actual.empty:
            continue

        context = make_context(
            history, pbp, plays, window
        )
        opponents = opponent_map(schedule, week)

        for _, player in actual.iterrows():
            pid = player["player_id"]
            if pid not in context["history"]:
                continue

            h = context["history"][pid]
            if h["week"].nunique() < minimum:
                continue

            prior_team = h.iloc[-1]["team"]
            if prior_team not in opponents:
                continue

            prediction = predict_player(
                context, pid, opponents[prior_team]
            )

            if prediction is None:
                continue

            rows.append({
                "Season": season,
                "Week": week,
                "Player": prediction["Player"],
                "Position": prediction["Position"],
                "Team": prior_team,
                "Opponent": opponents[prior_team],
                "Actual": int(player["scored_td"]),
                **{
                    model: prediction[model]
                    for model in MODELS
                },
                "Fixed Probability": 0.25
            })

    return pd.DataFrame(rows)


def model_metrics(df):
    rows = []

    for model in MODELS + ["Fixed Probability"]:
        if model not in df:
            continue

        p = df[model].clip(0.000001, 0.999999)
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

    return pd.DataFrame(rows).sort_values("Brier Score")


def calibration_report(df, model):
    temp = df.copy()
    temp["Band"] = pd.cut(
        temp[model],
        bins=[0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1],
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


def fit_calibration(train, model, bins=10):
    if train.empty:
        return {}

    df = train.copy()
    df["bin"] = (
        df[model] * bins
    ).astype(int).clip(0, bins - 1)

    result = {}

    for bucket, group in df.groupby("bin"):
        prior = group[model].mean()
        result[int(bucket)] = {
            "actual": float(group["Actual"].sum()),
            "count": len(group),
            "prior": float(prior)
        }

    return result


def apply_calibration(probability, calibration, bins=10):
    p = clamp(probability)
    bucket = min(bins - 1, int(p * bins))

    if bucket not in calibration:
        return p

    row = calibration[bucket]
    count = row["count"]

    if count < 30:
        return p

    calibrated = (
        row["actual"] + 50 * p
    ) / (count + 50)

    return clamp(calibrated)


def chronological_calibration(df, model):
    output = []
    df = df.sort_values(["Season", "Week"]).copy()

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

        calibration = fit_calibration(train, model)
        test = test.copy()

        test["Calibrated Probability"] = test[model].map(
            lambda p: apply_calibration(p, calibration)
        )
        output.append(test)

    if not output:
        return pd.DataFrame()

    return pd.concat(output, ignore_index=True)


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
    result["Probability %"] = 100 * result[model]
    result["Fair Odds"] = result[model].map(fair_odds)

    result = result.sort_values(
        "Probability %", ascending=False
    ).reset_index(drop=True)

    result.insert(0, "Rank", result.index + 1)

    for col in MODELS:
        result[col] = (result[col] * 100).round(2)

    return result.round(2)


def odds_comparison(df, model, key):
    st.subheader("Sportsbook Odds Comparison")
    st.caption(
        "Enter American odds manually. "
        "Positive model EV does not establish profitability."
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
            "player_id", "Player", "Team",
            "Model Probability"
        ],
        column_config={
            "player_id": None,
            "Model Probability": st.column_config.NumberColumn(
                format="%.4f"
            ),
            "Sportsbook Odds": st.column_config.NumberColumn(
                help="Enter +150 as 150 or -110 as -110."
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
        st.info("Enter valid sportsbook odds to calculate edge.")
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

    cols = [
        "Player", "Team", "Sportsbook Odds",
        "Fair Odds", "Model Probability %",
        "Implied Probability %",
        "Edge (percentage points)", "Estimated EV %"
    ]

    show_table(
        edited[cols].sort_values(
            "Estimated EV %", ascending=False
        ).round(2),
        "odds_comparison.csv",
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
            default=["RB", "WR", "TE", "QB"],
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
            "Search player", key=key + "_search"
        )

    df = df[df["Position"].isin(positions)]

    if teams:
        df = df[df["Team"].isin(teams)]

    if search:
        df = df[
            df["Player"].str.contains(
                search, case=False, na=False, regex=False
            )
        ]

    return df


def choose_week(schedule, key):
    weeks = sorted(schedule["week"].dropna().astype(int).unique())

    upcoming = schedule[
        schedule["home_score"].isna() |
        schedule["away_score"].isna()
    ]

    default = (
        int(upcoming["week"].min())
        if not upcoming.empty else weeks[-1]
    )

    return st.selectbox(
        "NFL Week",
        weeks,
        index=weeks.index(default),
        key=key
    )


def roster_status(season):
    paths = [
        f"rosters/roster_{season}.parquet",
        f"weekly_rosters/roster_weekly_{season}.parquet"
    ]

    for path in paths:
        try:
            roster = download_data(path)
            if not roster.empty:
                return roster, path
        except Exception:
            continue

    return pd.DataFrame(), None


def prediction_controls(schedule, key):
    a, b, c, d = st.columns(4)

    with a:
        week = choose_week(schedule, key + "_week")

    with b:
        model = st.selectbox(
            "Prediction Model",
            MODELS,
            key=key + "_model"
        )

    with c:
        window = st.slider(
            "Recent Weeks", 2, 8, 4,
            key=key + "_window"
        )

    with d:
        minimum = st.slider(
            "Minimum Games", 1, 10, 3,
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

    return week, model, window, minimum, positions, recent_only


TRACKER_COLUMNS = [
    "Season", "Week", "Player", "Team",
    "Model", "Probability", "Sportsbook Odds",
    "Outcome"
]

if "tracker" not in st.session_state:
    st.session_state.tracker = pd.DataFrame(
        columns=TRACKER_COLUMNS
    )


def add_predictions_to_tracker(df, season, week, model):
    rows = pd.DataFrame({
        "Season": season,
        "Week": week,
        "Player": df["Player"],
        "Team": df["Team"],
        "Model": model,
        "Probability": df[model],
        "Sportsbook Odds": float("nan"),
        "Outcome": "Pending"
    })

    combined = pd.concat(
        [st.session_state.tracker, rows],
        ignore_index=True
    )

    st.session_state.tracker = combined.drop_duplicates(
        subset=["Season", "Week", "Player", "Team", "Model"],
        keep="first"
    ).reset_index(drop=True)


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
    "Player Analytics",
    "Recent Performance",
    "Red Zone Report",
    "Defensive Matchups",
    "Team Opportunity Share",
    "ATD Calculator",
    "Historical Backtesting",
    "Injury Impact",
    "Performance Tracker",
    "Weekly Leaderboard"
]

page = st.sidebar.radio("Navigation", pages)

st.sidebar.divider()
st.sidebar.caption("Data: nflverse")
st.sidebar.caption(
    "Research estimates only. "
    "Historical performance does not guarantee future results."
)

st.title(page)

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
        st.error("Enter odds of +100 or higher, or -100 or lower.")
    else:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Model Probability", f"{probability:.1%}")
        c2.metric("Fair Odds", f"{fair_odds(probability):+d}")
        c3.metric("Implied Probability", f"{implied:.1%}")
        c4.metric(
            "Probability Edge",
            f"{100 * (probability - implied):+.2f} pp"
        )

        ev = probability * decimal_odds(odds) - 1
        st.metric("Estimated EV", f"{ev:+.2%}")

    st.stop()


if page == "Performance Tracker":
    st.caption(
        "Predictions are stored for this session. "
        "Export a CSV to retain them across restarts."
    )

    upload = st.file_uploader(
        "Import saved predictions", type=["csv"]
    )

    if upload is not None:
        if st.button("Import CSV"):
            try:
                imported = pd.read_csv(upload)

                missing = set(TRACKER_COLUMNS) - set(imported.columns)

                if missing:
                    st.error(f"Missing columns: {sorted(missing)}")
                else:
                    imported["Probability"] = pd.to_numeric(
                        imported["Probability"], errors="coerce"
                    )

                    imported = imported[
                        imported["Probability"].between(0, 1)
                    ]

                    combined = pd.concat(
                        [
                            st.session_state.tracker,
                            imported[TRACKER_COLUMNS]
                        ],
                        ignore_index=True
                    )

                    st.session_state.tracker = (
                        combined.drop_duplicates(
                            subset=[
                                "Season", "Week", "Player",
                                "Team", "Model"
                            ],
                            keep="last"
                        ).reset_index(drop=True)
                    )
                    st.success("Predictions imported.")

            except Exception as exc:
                st.error(str(exc))

    with st.form("manual_prediction"):
        st.subheader("Record a Prediction")

        a, b, c = st.columns(3)

        with a:
            player = st.text_input("Player")
            team = st.text_input("Team")

        with b:
            week = st.number_input(
                "Week", 1, 18, 16
            )
            model = st.selectbox("Model", MODELS)

        with c:
            probability = st.number_input(
                "Probability (%)",
                0.0, 100.0, 30.0
            )
            odds = st.number_input(
                "Sportsbook Odds",
                value=200
            )

        submitted = st.form_submit_button("Save Prediction")

        if submitted and player.strip():
            row = pd.DataFrame([{
                "Season": season,
                "Week": week,
                "Player": player.strip(),
                "Team": team.upper(),
                "Model": model,
                "Probability": probability / 100,
                "Sportsbook Odds": odds,
                "Outcome": "Pending"
            }])

            st.session_state.tracker = pd.concat(
                [st.session_state.tracker, row],
                ignore_index=True
            )
            st.success("Prediction saved.")

    tracker = st.session_state.tracker.copy()

    if tracker.empty:
        st.info("No saved predictions yet.")
        st.stop()

    edited = st.data_editor(
        tracker,
        use_container_width=True,
        hide_index=True,
        num_rows="dynamic",
        column_config={
            "Outcome": st.column_config.SelectboxColumn(
                options=["Pending", "Scored", "Did Not Score"]
            ),
            "Probability": st.column_config.NumberColumn(
                min_value=0.0,
                max_value=1.0,
                format="%.4f"
            )
        },
        key="tracker_editor"
    )

    if st.button("Save Tracker Changes"):
        st.session_state.tracker = edited.copy()
        st.success("Changes saved.")
        tracker = edited.copy()

    completed = tracker[
        tracker["Outcome"].isin(["Scored", "Did Not Score"])
    ].copy()

    a, b, c = st.columns(3)
    a.metric("Total Predictions", len(tracker))
    b.metric("Completed Predictions", len(completed))

    if not completed.empty:
        completed["Actual"] = (
            completed["Outcome"] == "Scored"
        ).astype(int)

        completed["Probability"] = pd.to_numeric(
            completed["Probability"], errors="coerce"
        )

        brier = (
            (completed["Probability"] - completed["Actual"]) ** 2
        ).mean()

        c.metric("Brier Score", f"{brier:.4f}")

        st.metric(
            "Observed TD Rate",
            f"{completed['Actual'].mean():.1%}"
        )

        completed["Squared Error"] = (
            completed["Probability"] - completed["Actual"]
        ) ** 2

        report = completed.groupby("Model").agg(
            Predictions=("Actual", "size"),
            TD_Rate=("Actual", "mean"),
            Brier=("Squared Error", "mean")
        ).reset_index()

        st.dataframe(report, hide_index=True)

    st.download_button(
        "Download Saved Predictions",
        tracker.to_csv(index=False).encode("utf-8"),
        "td_edge_predictions.csv",
        "text/csv"
    )

    st.stop()


if page == "Historical Backtesting":
    st.caption(
        "Walk-forward testing uses only information available "
        "before each evaluated week. Lower Brier and log loss "
        "are better."
    )

    years = st.multiselect(
        "Seasons to Test",
        list(range(current_year, 2019, -1)),
        default=[
            y for y in [current_year, current_year - 1,
                        current_year - 2]
            if y >= 2020
        ]
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["QB", "RB", "WR", "TE"]
    )

    a, b = st.columns(2)

    with a:
        minimum = st.slider("Minimum Prior Games", 1, 10, 3)

    with b:
        window = st.slider("Recent Window", 2, 8, 4)

    if st.button("Run Multi-Season Backtest", type="primary"):
        results = []
        progress = st.progress(0)

        for index, year in enumerate(sorted(years)):
            try:
                with st.spinner(f"Testing {year} season..."):
                    result = run_backtest(
                        year, tuple(positions), minimum, window
                    )
                    if not result.empty:
                        results.append(result)

            except Exception as exc:
                st.warning(f"{year}: {exc}")

            progress.progress(
                (index + 1) / max(1, len(years))
            )

        st.session_state.backtest_v8 = (
            pd.concat(results, ignore_index=True)
            if results else pd.DataFrame()
        )

    df = st.session_state.get(
        "backtest_v8", pd.DataFrame()
    )

    if df.empty:
        st.info("Select seasons and run the backtest.")
        st.stop()

    st.subheader("Overall Model Leaderboard")

    metrics = model_metrics(df)

    a, b, c = st.columns(3)
    a.metric("Observations", f"{len(df):,}")
    b.metric("Best Model", metrics.iloc[0]["Model"])
    c.metric(
        "Best Brier Score",
        f"{metrics.iloc[0]['Brier Score']:.4f}"
    )

    st.dataframe(metrics.round(4), hide_index=True)

    st.bar_chart(
        metrics.set_index("Model")["Brier Score"]
    )

    st.subheader("Season-by-Season Comparison")

    seasonal = []

    for year, group in df.groupby("Season"):
        result = model_metrics(group)
        result.insert(0, "Season", year)
        seasonal.append(result)

    seasonal = pd.concat(seasonal, ignore_index=True)
    st.dataframe(seasonal.round(4), hide_index=True)

    st.subheader("Probability Calibration")

    model = st.selectbox(
        "Model to Evaluate", MODELS
    )

    calibration = calibration_report(df, model)
    st.dataframe(calibration.round(2), hide_index=True)

    st.line_chart(
        calibration.set_index("Band")[["Predicted", "Actual"]]
    )

    st.subheader("Out-of-Sample Calibration Test")

    calibrated = chronological_calibration(df, model)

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
        a.metric("Raw Brier", f"{raw_brier:.4f}")
        b.metric("Calibrated Brier", f"{adjusted_brier:.4f}")
        c.metric("Test Observations", len(calibrated))

        st.caption(
            "Calibration is trained only on earlier weeks "
            "and seasons. It is not automatically applied "
            "to live predictions."
        )

        show_table(
            calibrated.round(5),
            "calibration_test.csv",
            "calibration_export"
        )

    st.subheader("Weekly Model Performance")

    weekly = df.copy()

    for name in MODELS:
        weekly[name] = (
            weekly[name] - weekly["Actual"]
        ) ** 2

    weekly["Period"] = (
        weekly["Season"].astype(str) +
        " W" +
        weekly["Week"].astype(str).str.zfill(2)
    )

    st.line_chart(
        weekly.groupby("Period")[MODELS].mean()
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
        "multi_season_backtest.csv",
        "backtest_export"
    )

    st.stop()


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


if page == "NFL Schedule":
    week = choose_week(schedule, "schedule_week")

    columns = [
        "week", "gameday", "gametime",
        "away_team", "home_team",
        "away_score", "home_score",
        "spread_line", "total_line"
    ]

    columns = [c for c in columns if c in schedule]

    show_table(
        schedule[schedule["week"] == week][columns],
        f"nfl_schedule_{season}_week_{week}.csv",
        "schedule_export"
    )

    st.stop()


if page == "Dashboard":
    summary = summarize_players(players)
    a, b, c, d = st.columns(4)

    a.metric("NFL Season", season)
    b.metric("Latest Data Week", int(players["week"].max()))
    c.metric("Players Tracked", len(summary))
    d.metric("Total Touchdowns", int(players["touchdowns"].sum()))

    st.subheader("Season Touchdown Leaders")

    leaders = summary.sort_values(
        "Touchdowns", ascending=False
    ).head(20)

    st.bar_chart(leaders.set_index("Player")["Touchdowns"])

    show_table(
        leaders.round(2),
        "touchdown_leaders.csv",
        "dashboard_export"
    )

    st.subheader("Version 8.0 Features")

    st.markdown("""
- Four selectable touchdown prediction models
- League-wide weekly player rankings
- Manual sportsbook odds and estimated edge
- Multi-season walk-forward backtesting
- Historical calibration analysis
- Red-zone and goal-line opportunity reports
- Defensive matchup analysis
- Prediction tracking with CSV import and export
- Manual injury and workload scenario modeling
    """)

    st.info(
        "Player availability is not verified automatically. "
        "Confirm active rosters and injuries before using predictions."
    )

    st.stop()


if page in [
    "Touchdown Probability Engine",
    "Game Matchup Research",
    "Weekly Leaderboard"
]:
    key = page.lower().replace(" ", "_")

    week, model, window, minimum, positions, recent_only = (
        prediction_controls(schedule, key)
    )

    try:
        with st.spinner("Calculating player probabilities..."):
            predictions = weekly_predictions(
                season,
                week,
                tuple(positions),
                minimum,
                window,
                recent_only
            )

    except Exception as exc:
        st.error(f"Prediction data unavailable: {exc}")
        st.stop()

    if predictions.empty:
        st.info("No eligible players for these settings.")
        st.stop()

    predictions = predictions.sort_values(
        model, ascending=False
    ).reset_index(drop=True)

    games = schedule[schedule["week"] == week].copy()

    games["Matchup"] = (
        games["away_team"] + " @ " + games["home_team"]
    )

    if page != "Weekly Leaderboard":
        matchup = st.selectbox(
            "Select Game",
            games["Matchup"].tolist(),
            key=key + "_game"
        )

        game = games[games["Matchup"] == matchup].iloc[0]

        away = game["away_team"]
        home = game["home_team"]

        predictions = predictions[
            predictions["Team"].isin([away, home])
        ].copy()

    else:
        team_filter = st.multiselect(
            "Filter Teams",
            sorted(predictions["Team"].unique())
        )

        if team_filter:
            predictions = predictions[
                predictions["Team"].isin(team_filter)
            ]

    if predictions.empty:
        st.info("No matching player predictions.")
        st.stop()

    st.warning(
        "Predictions use historical team assignments and "
        "recent participation. Current injury and active "
        "roster status are not guaranteed."
    )

    a, b, c = st.columns(3)
    a.metric("Eligible Players", len(predictions))
    b.metric("Top Ranked Player", predictions.iloc[0]["Player"])
    c.metric(
        "Highest Probability",
        f"{predictions.iloc[0][model]:.1%}"
    )

    display = prediction_display(predictions, model)

    main_columns = [
        "Rank", "Player", "Team", "Position", "Opponent",
        "Probability %", "Fair Odds", "Games",
        "Touchdowns", "Recent Opportunities/Game",
        "Red Zone Opportunities", "Goal Line Opportunities",
        "V7 Probability", "Season Probability",
        "V6 Probability", "Usage Probability"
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
            display.head(15).set_index("Player")["Probability %"]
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
                season,
                week,
                model
            )
            st.success("Predictions added to Performance Tracker.")

    with tabs[1]:
        for team, group in display.groupby("Team"):
            st.subheader(team)
            st.dataframe(
                group[main_columns],
                hide_index=True,
                use_container_width=True
            )

    with tabs[2]:
        cols = [
            "Player", "Team", "Position", "Opponent",
            "Opponent Position TDs/Game",
            "Defense Factor", "Expected TDs",
            "Probability %"
        ]

        st.dataframe(
            display[cols],
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Defense Factor above 1.00 indicates a more "
            "favorable historical positional matchup."
        )

    with tabs[3]:
        selected = st.selectbox(
            "Select Player",
            predictions["player_id"].tolist(),
            format_func=lambda pid: predictions.loc[
                predictions["player_id"] == pid, "Player"
            ].iloc[0],
            key=key + "_player"
        )

        row = predictions[
            predictions["player_id"] == selected
        ].iloc[0]

        a, b, c, d = st.columns(4)

        a.metric("TD Probability", f"{row[model]:.1%}")
        b.metric("Fair Odds", f"{fair_odds(row[model]):+d}")
        c.metric("Season TD Rate", f"{row['TD Frequency %']:.1f}%")
        d.metric(
            "Recent TD Rate",
            f"{row['Recent TD Frequency %']:.1f}%"
        )

        comparison = pd.DataFrame({
            "Model": MODELS,
            "Probability %": [
                100 * row[name] for name in MODELS
            ]
        })

        st.bar_chart(
            comparison.set_index("Model")["Probability %"]
        )

        history = players[
            (players["player_id"] == selected) &
            (players["week"] < week)
        ]

        cols = [
            "week", "team", "touchdowns",
            "carries", "targets", "opportunities",
            "rushing_yards", "receiving_yards"
        ]

        st.dataframe(
            history[cols].sort_values("week", ascending=False),
            hide_index=True
        )

        st.line_chart(
            history.set_index("week")[
                ["carries", "targets", "opportunities"]
            ]
        )

    with tabs[4]:
        odds_comparison(
            predictions, model, key + "_odds"
        )

    st.stop()


if page in ["Player Analytics", "Recent Performance"]:
    source = players.copy()

    if page == "Recent Performance":
        window = st.slider("Recent Weeks", 2, 10, 4)
        cutoff = int(players["week"].max()) - window + 1
        source = source[source["week"] >= cutoff]

    summary = summarize_players(source)
    summary = player_filters(summary, "player_analysis")

    minimum = st.slider("Minimum Games", 1, 10, 1)
    summary = summary[summary["Games"] >= minimum]

    sort_column = st.selectbox(
        "Rank Players By",
        [
            "Touchdowns", "TD Frequency %",
            "Opportunities/Game", "Carries/Game",
            "Targets/Game", "Rushing_Yards",
            "Receiving_Yards"
        ]
    )

    summary = summary.sort_values(
        sort_column, ascending=False
    )

    show_table(
        summary.drop(columns=["player_id"]).round(2),
        "player_analytics.csv",
        "player_analytics_export"
    )

    if not summary.empty:
        st.bar_chart(
            summary.head(20).set_index("Player")[sort_column]
        )

        selected = st.selectbox(
            "Player Game Log",
            summary["player_id"].tolist(),
            format_func=lambda pid: summary.loc[
                summary["player_id"] == pid, "Player"
            ].iloc[0]
        )

        history = players[players["player_id"] == selected]

        st.dataframe(
            history[[
                "week", "team", "touchdowns",
                "carries", "targets", "opportunities",
                "rushing_yards", "receiving_yards"
            ]].sort_values("week", ascending=False),
            hide_index=True
        )

    st.stop()


if page == "Injury Impact":
    st.caption(
        "Manual workload scenarios, not confirmed "
        "injury predictions or medical assessments."
    )

    summary = summarize_players(players)

    team = st.selectbox(
        "Team",
        sorted(summary["Team"].dropna().unique())
    )

    team_players = summary[summary["Team"] == team]

    selected = st.selectbox(
        "Affected Player",
        team_players["player_id"].tolist(),
        format_func=lambda pid: team_players.loc[
            team_players["player_id"] == pid, "Player"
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
        value=round(100 * default_probability, 2)
    ) / 100

    adjustment = st.slider(
        "Projected Opportunity Change (%)",
        -100, 150, 25, 5
    )

    multiplier = max(0, 1 + adjustment / 100)
    intensity = -math.log(1 - original)

    adjusted = 1 - math.exp(-intensity * multiplier)

    a, b, c = st.columns(3)
    a.metric("Original Probability", f"{original:.1%}")
    b.metric("Adjusted Probability", f"{adjusted:.1%}")
    c.metric(
        "Probability Change",
        f"{100 * (adjusted - original):+.2f} pp"
    )

    if adjusted > 0:
        st.metric("Adjusted Fair Odds", f"{fair_odds(adjusted):+d}")
    else:
        st.metric("Adjusted Fair Odds", "N/A")

    scenarios = []

    for change in range(-100, 151, 25):
        p = 1 - math.exp(
            -intensity * max(0, 1 + change / 100)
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

    if st.button("Check Available nflverse Roster Data"):
        with st.spinner("Checking public roster files..."):
            roster, source = roster_status(season)

        if roster.empty:
            st.warning(
                "No supported roster file was available. "
                "Check official team injury reports manually."
            )

        else:
            st.caption(f"Source: {source}")

            team_column = next(
                (
                    col for col in ["team", "recent_team"]
                    if col in roster.columns
                ),
                None
            )

            if team_column:
                roster = roster[roster[team_column] == team]

            if "week" in roster and not roster.empty:
                roster = roster[
                    roster["week"] == roster["week"].max()
                ]

            available = [
                col for col in [
                    "full_name", "player_name",
                    "position", "team", "status",
                    "status_description", "week"
                ]
                if col in roster
            ]

            st.dataframe(
                roster[available] if available else roster,
                hide_index=True
            )

            st.warning(
                "Roster records may be outdated and do not "
                "establish confirmed game-day availability."
            )

    st.stop()


try:
    with st.spinner("Loading play-by-play data..."):
        pbp = load_pbp(season)
        plays = build_opportunities(season)

except Exception as exc:
    st.error(f"Unable to load play-by-play data: {exc}")
    st.stop()


if page == "Red Zone Report":
    window = st.selectbox(
        "Data Window",
        ["Full Season", "Last 3 Weeks", "Last 5 Weeks"]
    )

    source = plays.copy()

    if window != "Full Season":
        n = 3 if window == "Last 3 Weeks" else 5
        cutoff = int(plays["week"].max()) - n + 1
        source = source[source["week"] >= cutoff]

    report = red_zone_report(source, players)
    report = player_filters(report, "red_zone")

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
        "red_zone_report.csv",
        "red_zone_export"
    )

    if not report.empty:
        st.bar_chart(
            report.head(20).set_index("Player")[sort_col]
        )


elif page == "Defensive Matchups":
    window = st.selectbox(
        "Data Window",
        ["Full Season", "Last 3 Weeks", "Last 5 Weeks"]
    )

    source = plays.copy()
    defensive_pbp = pbp.copy()

    if window != "Full Season":
        n = 3 if window == "Last 3 Weeks" else 5
        cutoff = int(plays["week"].max()) - n + 1
        source = source[source["week"] >= cutoff]
        defensive_pbp = defensive_pbp[
            defensive_pbp["week"] >= cutoff
        ]

    report = defensive_report(
        source, players, defensive_pbp
    )

    position = st.selectbox("Position", POSITIONS, index=1)

    report = report[
        report["Position"] == position
    ].sort_values("TDs/Game", ascending=False)

    show_table(
        report.round(3),
        "defensive_matchups.csv",
        "defensive_export"
    )

    if not report.empty:
        st.bar_chart(
            report.set_index("Defense")["TDs/Game"]
        )

    st.caption(
        "Higher touchdowns allowed per game indicate "
        "historically more favorable scoring matchups."
    )


elif page == "Team Opportunity Share":
    window = st.slider("Recent Weeks", 2, 10, 4)

    cutoff = int(plays["week"].max()) - window + 1
    recent = plays[plays["week"] >= cutoff]

    report = red_zone_report(recent, players)

    totals = recent.groupby("posteam").agg(
        Team_Opportunities=("opportunity", "sum"),
        Team_RZ=("rz", "sum"),
        Team_Goal=("goal", "sum")
    ).reset_index().rename(columns={"posteam": "Team"})

    report = report.merge(totals, on="Team", how="left")

    report["Opportunity Share %"] = report.apply(
        lambda r: 100 * safe_div(
            r["Opportunities"], r["Team_Opportunities"]
        ),
        axis=1
    )

    report["Red Zone Share %"] = report.apply(
        lambda r: 100 * safe_div(
            r["Red_Zone_Opportunities"], r["Team_RZ"]
        ),
        axis=1
    )

    report["Goal Line Share %"] = report.apply(
        lambda r: 100 * safe_div(
            r["Goal_Line_Opportunities"], r["Team_Goal"]
        ),
        axis=1
    )

    report = player_filters(report, "team_share")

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
        "team_opportunity_share.csv",
        "team_share_export"
    )

    if not report.empty:
        st.bar_chart(
            report.head(20).set_index("Player")[sort_col]
        )


st.divider()
st.caption(
    f"TD Edge Analytics v{VERSION} | "
    "NFL historical data and statistical research"
)
