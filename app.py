
import streamlit as st
import pandas as pd
import requests
import pyarrow.parquet as pq
from io import BytesIO
from datetime import datetime
import math

st.set_page_config(
    page_title="TD Edge Analytics",
    page_icon="🏈",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stMetric"] {
    padding: 18px;
    border: 1px solid #64748b;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("🏈 TD EDGE ANALYTICS")
st.caption("NFL Touchdown Intelligence | Version 7.0")

BASE = (
    "https://github.com/nflverse/"
    "nflverse-data/releases/download/"
)

POSITIONS = ["QB", "RB", "WR", "TE", "FB"]

PAGES = [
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
    "Performance Tracker"
]


@st.cache_data(ttl=3600, show_spinner=False)
def download_data(path, columns=None):
    response = requests.get(BASE + path, timeout=120)
    response.raise_for_status()
    file = pq.ParquetFile(BytesIO(response.content))
    return file.read(columns=columns).to_pandas()


@st.cache_data(ttl=3600, show_spinner=False)
def load_player_data(season):
    df = download_data(
        f"stats_player/stats_player_week_{season}.parquet"
    )

    df = df[
        (df["season_type"] == "REG") &
        (df["position"].isin(POSITIONS))
    ].copy()

    numeric = [
        "rushing_tds", "receiving_tds",
        "carries", "targets", "receptions",
        "rushing_yards", "receiving_yards"
    ]

    for col in numeric:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).fillna(0)

    df["touchdowns"] = (
        df["rushing_tds"] + df["receiving_tds"]
    )

    df["scored_td"] = (
        df["touchdowns"] > 0
    ).astype(int)

    df["opportunities"] = (
        df["carries"] + df["targets"]
    )

    return df.sort_values("week")


@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule(season):
    url = (
        "https://raw.githubusercontent.com/"
        "nflverse/nfldata/master/data/games.csv"
    )

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    schedule = pd.read_csv(BytesIO(response.content))

    schedule = schedule[
        (schedule["season"] == season) &
        (schedule["game_type"] == "REG")
    ].copy()

    return schedule.sort_values(["week", "gameday"])


@st.cache_data(ttl=3600, show_spinner=False)
def load_play_data(season):
    columns = [
        "game_id", "game_date", "week",
        "season_type", "posteam", "defteam",
        "yardline_100", "play_type",
        "rusher_player_id", "receiver_player_id",
        "rush_attempt", "pass_attempt",
        "rush_touchdown", "pass_touchdown"
    ]

    df = download_data(
        f"pbp/play_by_play_{season}.parquet",
        columns
    )

    return df[
        (df["season_type"] == "REG") &
        (df["play_type"].isin(["run", "pass"]))
    ].copy()


@st.cache_data(ttl=3600, show_spinner=False)
def build_opportunities(pbp):
    rush = pbp[
        (pbp["rush_attempt"] == 1) &
        pbp["rusher_player_id"].notna()
    ].copy()

    rush["player_id"] = rush["rusher_player_id"]
    rush["carry"] = 1
    rush["target"] = 0
    rush["td"] = rush["rush_touchdown"].fillna(0)

    rec = pbp[
        (pbp["pass_attempt"] == 1) &
        pbp["receiver_player_id"].notna()
    ].copy()

    rec["player_id"] = rec["receiver_player_id"]
    rec["carry"] = 0
    rec["target"] = 1
    rec["td"] = rec["pass_touchdown"].fillna(0)

    keep = [
        "player_id", "game_id", "week",
        "posteam", "defteam", "yardline_100",
        "carry", "target", "td"
    ]

    plays = pd.concat(
        [rush[keep], rec[keep]],
        ignore_index=True
    )

    plays["opportunity"] = 1

    plays["rz"] = plays["yardline_100"].between(
        1, 20
    ).astype(int)

    plays["goal"] = plays["yardline_100"].between(
        1, 5
    ).astype(int)

    plays["rz_carry"] = (
        plays["rz"] * plays["carry"]
    )

    plays["rz_target"] = (
        plays["rz"] * plays["target"]
    )

    plays["goal_carry"] = (
        plays["goal"] * plays["carry"]
    )

    plays["goal_target"] = (
        plays["goal"] * plays["target"]
    )

    plays["zone"] = "Outside Red Zone"

    plays.loc[
        plays["rz"] == 1, "zone"
    ] = "Red Zone"

    plays.loc[
        plays["goal"] == 1, "zone"
    ] = "Goal Line"

    plays["type"] = "Target"

    plays.loc[
        plays["carry"] == 1, "type"
    ] = "Carry"

    return plays


def show_table(df):
    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True
    )


def download_table(df, name):
    st.download_button(
        "Download Report",
        df.to_csv(index=False),
        file_name=name,
        mime="text/csv",
        key=name
    )


def fair_odds(p):
    p = min(0.99, max(0.01, float(p)))

    if p >= 0.5:
        return round(-100 * p / (1 - p))

    return round(100 * (1 - p) / p)


def season_probability(scores, games):
    return (scores + 1) / (games + 4)


def legacy_probability(scores, games, recent_scores, recent_games):
    baseline = season_probability(scores, games)

    recent = (
        recent_scores + 4 * baseline
    ) / (recent_games + 4)

    return 0.65 * baseline + 0.35 * recent


def summarize_players(data):
    result = data.groupby(
        "player_id", as_index=False
    ).agg(
        Player=("player_display_name", "last"),
        Team=("team", "last"),
        Position=("position", "last"),
        Games=("week", "nunique"),
        Touchdowns=("touchdowns", "sum"),
        TD_Games=("scored_td", "sum"),
        Carries=("carries", "sum"),
        Targets=("targets", "sum"),
        Opportunities=("opportunities", "sum")
    )

    result["TD Frequency %"] = (
        100 * result["TD_Games"] /
        result["Games"]
    ).round(2)

    for col in ["Carries", "Targets", "Opportunities"]:
        result[f"{col}/Game"] = (
            result[col] / result["Games"]
        ).round(2)

    return result


def player_metadata(data):
    return summarize_players(data)[
        ["player_id", "Player", "Team", "Position"]
    ]


def red_zone_report(plays):
    return plays.groupby(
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
    ).rename(columns={"posteam": "Team"})


def defensive_report(plays, pbp, metadata, position="All"):
    merged = plays.merge(
        metadata[["player_id", "Position"]],
        on="player_id",
        how="left"
    )

    if position != "All":
        merged = merged[
            merged["Position"] == position
        ]

    games = pbp.groupby(
        "defteam"
    )["game_id"].nunique().rename(
        "Games"
    ).reset_index()

    defense = merged.groupby(
        "defteam", as_index=False
    ).agg(
        Touchdowns_Allowed=("td", "sum"),
        Opportunities_Allowed=("opportunity", "sum"),
        Red_Zone_Allowed=("rz", "sum"),
        Goal_Line_Allowed=("goal", "sum")
    )

    defense = games.merge(
        defense, on="defteam", how="left"
    ).fillna(0)

    defense["TDs Allowed/Game"] = (
        defense["Touchdowns_Allowed"] /
        defense["Games"]
    ).round(3)

    defense["Red Zone Allowed/Game"] = (
        defense["Red_Zone_Allowed"] /
        defense["Games"]
    ).round(2)

    return defense.rename(
        columns={"defteam": "Defense"}
    ).sort_values(
        "TDs Allowed/Game", ascending=False
    )


def choose_week(schedule):
    weeks = sorted(schedule["week"].unique())

    upcoming = schedule[
        schedule["home_score"].isna() |
        schedule["away_score"].isna()
    ]

    default = (
        upcoming["week"].min()
        if not upcoming.empty
        else weeks[-1]
    )

    return st.selectbox(
        "Select NFL Week",
        weeks,
        index=weeks.index(default)
    )


def position_filter():
    return st.multiselect(
        "Positions",
        POSITIONS,
        default=["RB", "WR", "TE"]
    )


def make_model_context(history, pbp, plays, window):
    cutoff = int(history["week"].max())

    history = history[
        history["week"] <= cutoff
    ]

    pbp = pbp[
        pbp["week"] <= cutoff
    ]

    plays = plays[
        plays["week"] <= cutoff
    ]

    start = cutoff - window + 1

    recent_history = history[
        history["week"] >= start
    ]

    recent_plays = plays[
        plays["week"] >= start
    ]

    metadata = player_metadata(history)

    tagged = plays.merge(
        metadata[["player_id", "Position"]],
        on="player_id",
        how="left"
    )

    conversion = tagged.groupby(
        ["Position", "zone", "type"]
    ).agg(
        TD=("td", "sum"),
        N=("opportunity", "sum")
    )

    global_conversion = tagged.groupby(
        ["zone", "type"]
    ).agg(
        TD=("td", "sum"),
        N=("opportunity", "sum")
    )

    player_groups = {
        pid: group
        for pid, group in history.groupby("player_id")
    }

    recent_groups = {
        pid: group
        for pid, group in recent_history.groupby("player_id")
    }

    play_groups = {
        pid: group
        for pid, group in plays.groupby("player_id")
    }

    recent_play_groups = {
        pid: group
        for pid, group in recent_plays.groupby("player_id")
    }

    defense_games = pbp.groupby(
        "defteam"
    )["game_id"].nunique().to_dict()

    defense_tds = tagged.groupby(
        ["defteam", "Position"]
    )["td"].sum().to_dict()

    league_tds = tagged.groupby(
        "Position"
    )["td"].sum().to_dict()

    team_opportunities = recent_plays.groupby(
        "posteam"
    )["opportunity"].sum().to_dict()

    team_red_zone = recent_plays.groupby(
        "posteam"
    )["rz"].sum().to_dict()

    team_goal_line = recent_plays.groupby(
        "posteam"
    )["goal"].sum().to_dict()

    return {
        "cutoff": cutoff,
        "start": start,
        "players": player_groups,
        "recent": recent_groups,
        "plays": play_groups,
        "recent_plays": recent_play_groups,
        "conversion": conversion,
        "global_conversion": global_conversion,
        "defense_games": defense_games,
        "defense_tds": defense_tds,
        "league_tds": league_tds,
        "team_opportunities": team_opportunities,
        "team_red_zone": team_red_zone,
        "team_goal_line": team_goal_line
    }


def conversion_rate(context, position, zone, kind):
    default_rates = {
        "Outside Red Zone": 0.015,
        "Red Zone": 0.08,
        "Goal Line": 0.30
    }

    fallback = default_rates[zone]

    global_rates = context["global_conversion"]

    if (zone, kind) in global_rates.index:
        row = global_rates.loc[(zone, kind)]

        fallback = (
            row["TD"] + 30 * fallback
        ) / (row["N"] + 30)

    rates = context["conversion"]

    key = (position, zone, kind)

    if key not in rates.index:
        return fallback

    row = rates.loc[key]

    return (
        row["TD"] + 30 * fallback
    ) / (row["N"] + 30)


def predict_player(context, player_id, opponent):
    history = context["players"].get(player_id)

    if history is None or history.empty:
        return None

    recent = context["recent"].get(
        player_id, history.iloc[0:0]
    )

    last = history.iloc[-1]

    position = last["position"]
    team = last["team"]

    games = int(history["week"].nunique())
    scores = int(history["scored_td"].sum())

    recent_games = int(recent["week"].nunique())
    recent_scores = int(recent["scored_td"].sum())

    baseline = season_probability(scores, games)

    legacy = legacy_probability(
        scores, games,
        recent_scores, recent_games
    )

    player_plays = context["plays"].get(
        player_id, pd.DataFrame()
    )

    recent_plays = context["recent_plays"].get(
        player_id, pd.DataFrame()
    )

    expected_tds = 0.0

    if not player_plays.empty:
        for zone in [
            "Outside Red Zone",
            "Red Zone",
            "Goal Line"
        ]:
            for kind in ["Carry", "Target"]:
                season_count = len(
                    player_plays[
                        (player_plays["zone"] == zone) &
                        (player_plays["type"] == kind)
                    ]
                )

                recent_count = 0

                if not recent_plays.empty:
                    recent_count = len(
                        recent_plays[
                            (recent_plays["zone"] == zone) &
                            (recent_plays["type"] == kind)
                        ]
                    )

                season_usage = season_count / max(games, 1)

                recent_usage = (
                    recent_count + 4 * season_usage
                ) / (recent_games + 4)

                projected_usage = (
                    0.60 * season_usage +
                    0.40 * recent_usage
                )

                rate = conversion_rate(
                    context, position, zone, kind
                )

                expected_tds += projected_usage * rate

    defense_games = context["defense_games"]

    total_defense_games = sum(
        defense_games.values()
    )

    league_rate = context["league_tds"].get(
        position, 0
    ) / max(total_defense_games, 1)

    opponent_games = defense_games.get(
        opponent, 0
    )

    opponent_tds = context["defense_tds"].get(
        (opponent, position), 0
    )

    opponent_rate = (
        opponent_tds + 6 * league_rate
    ) / (opponent_games + 6)

    defense_factor = 1.0

    if league_rate > 0:
        defense_factor = min(
            1.25,
            max(
                0.75,
                opponent_rate / league_rate
            )
        )

    usage_probability = 1 - math.exp(
        -expected_tds * defense_factor
    )

    if player_plays.empty:
        usage_probability = baseline

    if not recent_plays.empty:
        team_recent = recent_plays[
            recent_plays["posteam"] == team
        ]

        rz_count = int(team_recent["rz"].sum())
        goal_count = int(team_recent["goal"].sum())
        opportunities = len(team_recent)
    else:
        rz_count = 0
        goal_count = 0
        opportunities = 0

    team_total = context["team_opportunities"].get(
        team, 0
    )

    team_rz = context["team_red_zone"].get(
        team, 0
    )

    team_goal = context["team_goal_line"].get(
        team, 0
    )

    opportunity_share = (
        opportunities / max(team_total, 1)
    )

    rz_share = rz_count / max(team_rz, 1)

    goal_share = goal_count / max(team_goal, 1)

    share_factor = min(
        1.10,
        max(
            0.90,
            1 + 0.15 * (
                rz_share - opportunity_share
            )
        )
    )

    usage_probability = min(
        0.99,
        usage_probability * share_factor
    )

    usage_weight = (
        0.45 * games / (games + 4)
    )

    if player_plays.empty:
        usage_weight = 0

    candidate = (
        (1 - usage_weight) * baseline +
        usage_weight * usage_probability
    )

    candidate = min(
        0.99, max(0.01, candidate)
    )

    return {
        "player_id": player_id,
        "Player": last["player_display_name"],
        "Team": team,
        "Position": position,
        "Opponent": opponent,
        "Games": games,
        "Touchdowns": int(history["touchdowns"].sum()),
        "Recent Games": recent_games,
        "Season Probability": baseline,
        "V6 Probability": legacy,
        "Usage Probability": usage_probability,
        "V7 Probability": candidate,
        "TD Frequency %": round(
            100 * scores / games, 2
        ),
        "Recent TD Frequency %": round(
            100 * recent_scores / max(recent_games, 1),
            2
        ),
        "Recent Carries/Game": round(
            recent["carries"].sum() /
            max(recent_games, 1), 2
        ),
        "Recent Targets/Game": round(
            recent["targets"].sum() /
            max(recent_games, 1), 2
        ),
        "Recent Opportunities/Game": round(
            recent["opportunities"].sum() /
            max(recent_games, 1), 2
        ),
        "Red Zone Opportunities": rz_count,
        "Goal Line Opportunities": goal_count,
        "Opportunity Share %": round(
            opportunity_share * 100, 2
        ),
        "Red Zone Share %": round(
            rz_share * 100, 2
        ),
        "Goal Line Share %": round(
            goal_share * 100, 2
        ),
        "Opponent Position TDs/Game": round(
            opponent_rate, 3
        ),
        "Defense Factor": round(
            defense_factor, 3
        ),
        "Expected TDs": round(
            expected_tds * defense_factor, 3
        )
    }


@st.cache_data(ttl=3600, show_spinner=False)
def run_backtest(season, positions, minimum, window):
    df = load_player_data(season)
    pbp = load_play_data(season)
    plays = build_opportunities(pbp)
    schedule = load_schedule(season)

    records = []

    latest = min(
        int(df["week"].max()),
        int(pbp["week"].max())
    )

    for week in sorted(df["week"].unique()):
        if week <= 1 or week > latest:
            continue

        prior = df[df["week"] < week]

        prior_pbp = pbp[
            pbp["week"] < week
        ]

        prior_plays = plays[
            plays["week"] < week
        ]

        if prior.empty or prior_pbp.empty:
            continue

        cutoff = min(
            int(prior["week"].max()),
            int(prior_pbp["week"].max())
        )

        prior = prior[
            prior["week"] <= cutoff
        ]

        context = make_model_context(
            prior,
            prior_pbp,
            prior_plays,
            window
        )

        opponents = {}

        week_schedule = schedule[
            schedule["week"] == week
        ]

        for _, game in week_schedule.iterrows():
            opponents[game["home_team"]] = (
                game["away_team"]
            )

            opponents[game["away_team"]] = (
                game["home_team"]
            )

        actual = df[
            (df["week"] == week) &
            (df["position"].isin(positions))
        ].drop_duplicates("player_id")

        for _, row in actual.iterrows():
            pid = row["player_id"]

            player_prior = context["players"].get(pid)

            if player_prior is None:
                continue

            if player_prior["week"].nunique() < minimum:
                continue

            prior_team = player_prior.iloc[-1]["team"]

            opponent = opponents.get(prior_team)

            if opponent is None:
                continue

            prediction = predict_player(
                context, pid, opponent
            )

            if prediction is None:
                continue

            records.append({
                "Player": prediction["Player"],
                "Position": prediction["Position"],
                "Team": prior_team,
                "Opponent": opponent,
                "Week": week,
                "Actual": int(row["scored_td"]),
                "Season": prediction["Season Probability"],
                "V6": prediction["V6 Probability"],
                "V7": prediction["V7 Probability"],
                "Usage": prediction["Usage Probability"],
                "Fixed": 0.25
            })

    return pd.DataFrame(records)


st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select a page", PAGES
)

today = datetime.now()

current_season = (
    today.year - 1
    if today.month <= 7
    else today.year
)

season = st.sidebar.selectbox(
    "NFL Season",
    list(range(current_season, 2019, -1))
)

if st.sidebar.button("Refresh NFL Data"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.caption("Data source: NFLverse")
st.sidebar.caption("No paid APIs connected.")

if page == "NFL Schedule":
    st.header(f"{season} NFL Schedule")

    try:
        schedule = load_schedule(season)
    except Exception as error:
        st.error(str(error))
        st.stop()

    if schedule.empty:
        st.warning("No schedule available.")
        st.stop()

    week = choose_week(schedule)

    games = schedule[
        schedule["week"] == week
    ]

    columns = [
        "week", "gameday", "gametime",
        "away_team", "home_team",
        "away_score", "home_score"
    ]

    show_table(games[columns])

    download_table(
        games[columns],
        f"schedule_{season}_{week}.csv"
    )

    st.stop()


if page == "ATD Calculator":
    st.header("Anytime Touchdown Calculator")

    odds = st.number_input(
        "American Odds",
        min_value=-10000,
        max_value=10000,
        value=200,
        step=25
    )

    if -100 < odds < 100:
        st.warning("Enter valid American odds.")
        st.stop()

    p = st.slider(
        "Hypothetical TD Probability (%)",
        0.0, 100.0, 25.0, 0.5
    ) / 100

    if odds > 0:
        implied = 100 / (odds + 100)
        payout = odds / 100
    else:
        implied = abs(odds) / (abs(odds) + 100)
        payout = 100 / abs(odds)

    ev = p * payout - (1 - p)

    a, b, c = st.columns(3)

    a.metric(
        "Break-Even Probability",
        f"{implied * 100:.2f}%"
    )

    b.metric(
        "Probability Difference",
        f"{(p - implied) * 100:+.2f} pp"
    )

    c.metric(
        "Hypothetical Expected Return",
        f"{ev * 100:+.2f}%"
    )

    st.warning(
        "Hypothetical calculations do not establish "
        "betting profitability."
    )

    st.stop()


if page == "Injury Impact":
    st.header("Injury Impact")

    st.info(
        "Automatic injury and active-roster verification "
        "is not connected."
    )

    player = st.text_input("Player Name")

    original = st.slider(
        "Original Estimated Probability (%)",
        0.0, 100.0, 30.0
    )

    adjustment = st.slider(
        "Hypothetical Opportunity Adjustment (%)",
        -100, 100, 0
    )

    p = min(original / 100, 0.999)

    expected = -math.log(1 - p)

    adjusted = 1 - math.exp(
        -expected * (1 + adjustment / 100)
    )

    st.metric(
        "Hypothetical Adjusted Probability",
        f"{adjusted * 100:.2f}%"
    )

    st.caption(
        "Manual scenario analysis only. "
        "This does not verify injury reports."
    )

    st.stop()


if page == "Performance Tracker":
    st.header("Performance Tracker")

    st.caption(
        "Track predictions and actual results manually. "
        "Export your records before closing the session."
    )

    if "prediction_records" not in st.session_state:
        st.session_state.prediction_records = []

    with st.form("prediction_tracker"):
        player = st.text_input("Player")
        game = st.text_input("Game")
        probability = st.number_input(
            "Predicted Probability (%)",
            0.0, 100.0, 30.0
        )

        outcome = st.selectbox(
            "Actual Result",
            ["Pending", "Touchdown", "No Touchdown"]
        )

        submitted = st.form_submit_button(
            "Save Prediction"
        )

        if submitted and player:
            st.session_state.prediction_records.append({
                "Player": player,
                "Game": game,
                "Probability": probability,
                "Outcome": outcome
            })

    tracker = pd.DataFrame(
        st.session_state.prediction_records
    )

    if not tracker.empty:
        edited = st.data_editor(
            tracker,
            hide_index=True,
            use_container_width=True,
            key="tracker_editor"
        )

        if st.button("Save Table Edits"):
            st.session_state.prediction_records = (
                edited.to_dict("records")
            )

        completed = edited[
            edited["Outcome"].isin(
                ["Touchdown", "No Touchdown"]
            )
        ].copy()

        if not completed.empty:
            actual = (
                completed["Outcome"] == "Touchdown"
            ).astype(int)

            error = (
                completed["Probability"] / 100 -
                actual
            ) ** 2

            a, b, c = st.columns(3)

            a.metric(
                "Completed Predictions",
                len(completed)
            )

            b.metric(
                "Actual TD Rate",
                f"{actual.mean() * 100:.1f}%"
            )

            c.metric(
                "Brier Score",
                f"{error.mean():.4f}"
            )

        download_table(
            edited, "prediction_tracker.csv"
        )

    st.stop()


try:
    with st.spinner("Loading NFL player statistics..."):
        df = load_player_data(season)

except Exception as error:
    st.error("Unable to load NFL player data.")
    st.code(str(error))
    st.stop()

if df.empty:
    st.warning("No player data available.")
    st.stop()

latest_week = int(df["week"].max())

st.sidebar.metric(
    "Latest Player Data",
    f"Week {latest_week}"
)

summary = summarize_players(df)
metadata = player_metadata(df)


if page == "Dashboard":
    st.header(f"{season} NFL Research Dashboard")

    a, b, c, d = st.columns(4)

    a.metric("Players", df["player_id"].nunique())
    b.metric("Teams", df["team"].nunique())
    c.metric("Latest Week", latest_week)
    d.metric("Version", "7.0")

    st.success("NFL player statistics connected.")

    st.subheader("Version 7.0 Model Development")

    st.markdown("""
- Season-only probability baseline
- Version 6.0 scoring-frequency model
- Experimental usage-based Version 7.0 model
- Red-zone and goal-line conversion estimates
- Opponent defensive adjustment
- Team opportunity share
- Chronological comparative backtesting
- Manual prediction performance tracking
    """)

    st.info(
        "The season-only model remains the default "
        "until the experimental model demonstrates "
        "better accuracy on independent data."
    )

    positions = position_filter()

    report = summary[
        summary["Position"].isin(positions)
    ].sort_values(
        "Touchdowns", ascending=False
    )

    st.subheader("Season Touchdown Leaders")

    show_table(
        report.drop(columns=["player_id"])
    )

    if not report.empty:
        st.bar_chart(
            report.head(20).set_index(
                "Player"
            )["Touchdowns"]
        )

    download_table(
        report,
        f"season_statistics_{season}.csv"
    )

    st.stop()


if page == "Historical Backtesting":
    st.header("Historical Model Backtesting")

    st.caption(
        "All models are compared on the same "
        "recorded player-game observations."
    )

    positions = position_filter()

    minimum = st.slider(
        "Minimum Prior Recorded Games",
        1, 8, 4
    )

    window = st.slider(
        "Recent Calendar Weeks",
        1, 10, 5
    )

    if not positions:
        st.warning("Select at least one position.")
        st.stop()

    if st.button(
        "Run Comparative Backtest",
        type="primary"
    ):
        st.session_state.backtest_settings = (
            season, tuple(positions), minimum, window
        )

    settings = (
        season, tuple(positions), minimum, window
    )

    if st.session_state.get(
        "backtest_settings"
    ) != settings:
        st.info(
            "Click Run Comparative Backtest "
            "to evaluate the models."
        )
        st.stop()

    try:
        with st.spinner(
            "Evaluating historical weeks..."
        ):
            test = run_backtest(
                season,
                tuple(positions),
                minimum,
                window
            )

    except Exception as error:
        st.error("Backtesting could not finish.")
        st.code(str(error))
        st.stop()

    if test.empty:
        st.warning("Insufficient historical observations.")
        st.stop()

    model_names = {
        "Season": "Season Baseline",
        "V6": "Version 6.0",
        "V7": "Version 7.0",
        "Usage": "Usage Only",
        "Fixed": "Fixed 25%"
    }

    scores = {}

    for model in model_names:
        test[f"{model}_Error"] = (
            test[model] - test["Actual"]
        ) ** 2

        scores[model] = (
            test[f"{model}_Error"].mean()
        )

    a, b, c, d = st.columns(4)

    a.metric("Observations", len(test))

    b.metric(
        "V7 Brier Score",
        f'{scores["V7"]:.4f}'
    )

    c.metric(
        "V6 Brier Score",
        f'{scores["V6"]:.4f}'
    )

    d.metric(
        "Season Baseline",
        f'{scores["Season"]:.4f}'
    )

    comparison = pd.DataFrame([
        {
            "Model": model_names[model],
            "Brier Score": score
        }
        for model, score in scores.items()
    ]).sort_values("Brier Score")

    st.subheader("Model Accuracy Comparison")

    show_table(comparison)

    st.bar_chart(
        comparison.set_index("Model")["Brier Score"]
    )

    improvement = (
        (scores["Season"] - scores["V7"]) /
        max(scores["Season"], 0.000001)
    ) * 100

    st.metric(
        "V7 Improvement vs Season Baseline",
        f"{improvement:+.2f}%"
    )

    if improvement > 0:
        st.success(
            "Version 7.0 performed better than the "
            "season baseline on this historical sample."
        )
    else:
        st.warning(
            "Version 7.0 has not beaten the "
            "season-only baseline on this sample."
        )

    st.subheader("Probability Calibration")

    calibration_model = st.selectbox(
        "Calibration Model",
        ["V7", "V6", "Season"],
        format_func=lambda x: model_names[x]
    )

    test["Band"] = pd.cut(
        test[calibration_model],
        bins=[
            0, .1, .2, .3, .4,
            .5, .6, .7, .8, .9, 1
        ],
        include_lowest=True
    )

    calibration = test.groupby(
        "Band", observed=True
    ).agg(
        Observations=("Actual", "size"),
        Estimated=(calibration_model, "mean"),
        Actual=("Actual", "mean")
    ).reset_index()

    calibration["Band"] = (
        calibration["Band"].astype(str)
    )

    calibration["Estimated %"] = (
        calibration["Estimated"] * 100
    ).round(2)

    calibration["Actual %"] = (
        calibration["Actual"] * 100
    ).round(2)

    calibration["Calibration Error"] = (
        calibration["Estimated %"] -
        calibration["Actual %"]
    ).round(2)

    show_table(
        calibration.drop(
            columns=["Estimated", "Actual"]
        )
    )

    st.bar_chart(
        calibration.set_index("Band")[
            ["Estimated %", "Actual %"]
        ]
    )

    st.subheader("Weekly Model Performance")

    weekly = test.groupby("Week")[
        ["Season_Error", "V6_Error", "V7_Error"]
    ].mean()

    st.line_chart(weekly)

    st.subheader("Accuracy by Position")

    by_position = test.groupby("Position")[
        ["Season_Error", "V6_Error", "V7_Error"]
    ].mean().reset_index()

    show_table(by_position)

    st.warning(
        "Backtesting uses recorded player games, "
        "not verified pregame active rosters. "
        "Historical results do not establish future "
        "accuracy or betting profitability. "
        "Sample counts may differ from the previous "
        "backtest because schedule matching is required."
    )

    download_table(
        test.drop(columns=["Band"]),
        f"v7_backtest_{season}.csv"
    )

    st.stop()


if page in [
    "Player Analytics",
    "Recent Performance"
]:
    st.header(page)

    positions = position_filter()

    if page == "Recent Performance":
        window = st.slider(
            "Recent Weeks",
            1, max(2, latest_week),
            min(5, latest_week)
        )

        selected_data = df[
            df["week"] >= latest_week - window + 1
        ]
    else:
        selected_data = df

    report = summarize_players(selected_data)

    teams = st.multiselect(
        "Teams",
        sorted(report["Team"].dropna().unique())
    )

    report = report[
        report["Position"].isin(positions)
    ]

    if teams:
        report = report[
            report["Team"].isin(teams)
        ]

    search = st.text_input("Search Player Name")

    if search:
        report = report[
            report["Player"].str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
        ]

    minimum = st.slider(
        "Minimum Recorded Games",
        1, max(2, latest_week), 1
    )

    report = report[
        report["Games"] >= minimum
    ]

    sort_by = st.selectbox(
        "Sort By",
        [
            "Touchdowns",
            "TD Frequency %",
            "Opportunities/Game",
            "Carries/Game",
            "Targets/Game"
        ]
    )

    report = report.sort_values(
        sort_by, ascending=False
    )

    show_table(
        report.drop(columns=["player_id"])
    )

    if not report.empty:
        names = report.set_index(
            "player_id"
        )["Player"].to_dict()

        pid = st.selectbox(
            "Select Player",
            list(names),
            format_func=lambda x: names[x]
        )

        player = selected_data[
            selected_data["player_id"] == pid
        ].sort_values("week")

        a, b, c = st.columns(3)

        a.metric(
            "Touchdowns",
            int(player["touchdowns"].sum())
        )

        b.metric(
            "TD Frequency",
            f'{player["scored_td"].mean() * 100:.1f}%'
        )

        c.metric(
            "Opportunities/Game",
            f'{player["opportunities"].mean():.1f}'
        )

        show_table(
            player[
                [
                    "week", "team", "carries",
                    "targets", "receptions",
                    "rushing_yards", "receiving_yards",
                    "touchdowns", "opportunities"
                ]
            ]
        )

        st.subheader("Weekly Opportunities")

        st.line_chart(
            player.set_index("week")[
                ["carries", "targets"]
            ]
        )

        st.subheader("Weekly Touchdowns")

        st.bar_chart(
            player.set_index("week")["touchdowns"]
        )

    download_table(
        report,
        f"{page.lower().replace(' ', '_')}_{season}.csv"
    )

    st.stop()


try:
    with st.spinner("Loading NFL play-by-play data..."):
        pbp = load_play_data(season)
        plays = build_opportunities(pbp)

except Exception as error:
    st.error("Unable to load play-by-play data.")
    st.code(str(error))
    st.stop()

if pbp.empty or plays.empty:
    st.warning("Play-by-play data unavailable.")
    st.stop()

latest_pbp = int(pbp["week"].max())

st.sidebar.metric(
    "Latest Play-by-Play",
    f"Week {latest_pbp}"
)


if page in [
    "Touchdown Probability Engine",
    "Game Matchup Research"
]:
    st.header(page)

    try:
        schedule = load_schedule(season)
    except Exception as error:
        st.error(str(error))
        st.stop()

    if schedule.empty:
        st.warning("No schedule available.")
        st.stop()

    week = choose_week(schedule)

    week_games = schedule[
        schedule["week"] == week
    ].copy()

    week_games["Matchup"] = (
        week_games["away_team"] +
        " @ " +
        week_games["home_team"] +
        " | " +
        week_games["gameday"].astype(str)
    )

    selected = st.selectbox(
        "Select Game",
        week_games["Matchup"].tolist()
    )

    game = week_games[
        week_games["Matchup"] == selected
    ].iloc[0]

    away = game["away_team"]
    home = game["home_team"]

    window = st.slider(
        "Recent Weeks to Analyze",
        1, 10, 5
    )

    positions = position_filter()

    minimum = st.slider(
        "Minimum Recorded Games",
        1, 10, 1
    )

    recent_only = st.checkbox(
        "Only Show Players With Recent Games",
        value=True
    )

    model = st.selectbox(
        "Probability Model",
        [
            "Season Baseline",
            "Version 7.0 Experimental",
            "Version 6.0"
        ]
    )

    cutoff = min(
        latest_week,
        latest_pbp,
        int(week) - 1
    )

    if cutoff < 1:
        st.warning("No prior season data available.")
        st.stop()

    history = df[df["week"] <= cutoff]

    historical_pbp = pbp[
        pbp["week"] <= cutoff
    ]

    historical_plays = plays[
        plays["week"] <= cutoff
    ]

    if history.empty or historical_pbp.empty:
        st.warning("No historical data available.")
        st.stop()

    context = make_model_context(
        history,
        historical_pbp,
        historical_plays,
        window
    )

    records = []

    for pid, player in context["players"].items():
        last = player.iloc[-1]

        team = last["team"]

        if team not in [away, home]:
            continue

        if last["position"] not in positions:
            continue

        if player["week"].nunique() < minimum:
            continue

        opponent = home if team == away else away

        result = predict_player(
            context, pid, opponent
        )

        if result is None:
            continue

        if recent_only and result["Recent Games"] == 0:
            continue

        records.append(result)

    report = pd.DataFrame(records)

    if report.empty:
        st.warning("No players match these filters.")
        st.stop()

    model_column = {
        "Season Baseline": "Season Probability",
        "Version 7.0 Experimental": "V7 Probability",
        "Version 6.0": "V6 Probability"
    }[model]

    report["Estimated TD Probability %"] = (
        report[model_column] * 100
    ).round(2)

    report["Theoretical Fair Odds"] = (
        report[model_column].apply(fair_odds)
    )

    report["V7 Estimate %"] = (
        report["V7 Probability"] * 100
    ).round(2)

    report["V6 Estimate %"] = (
        report["V6 Probability"] * 100
    ).round(2)

    report["Season Estimate %"] = (
        report["Season Probability"] * 100
    ).round(2)

    st.subheader(f"{away} @ {home}")

    a, b, c, d = st.columns(4)

    a.metric("NFL Week", week)
    b.metric("Game Date", str(game["gameday"]))
    c.metric("Players", len(report))
    d.metric("Data Through", f"Week {cutoff}")

    if cutoff < week - 1:
        st.warning(
            "Recent completed weeks may be missing "
            "from the source data."
        )

    st.warning(
        "Current injuries, active rosters and sportsbook "
        "prices are not independently verified."
    )

    with st.expander("How Version 7.0 Works"):
        st.markdown("""
The experimental model combines:

- Smoothed historical touchdown frequency
- Historical and recent carries and targets
- Opportunity location on the field
- Position-specific touchdown conversion rates
- Opposing defensive touchdown rates
- Team opportunity share
- Small-sample adjustments

The model estimates expected touchdowns from projected
opportunities and conversion rates, then converts expected
touchdowns into a probability of scoring at least once.

The weights are experimental. Use Historical Backtesting
to compare the models before treating Version 7.0 as an
improvement.
        """)

    sort_by = st.selectbox(
        "Sort Players By",
        [
            "Estimated TD Probability %",
            "V7 Estimate %",
            "Red Zone Opportunities",
            "Goal Line Opportunities",
            "Recent Opportunities/Game",
            "Red Zone Share %",
            "TD Frequency %",
            "Touchdowns"
        ]
    )

    report = report.sort_values(
        sort_by, ascending=False
    )

    columns = [
        "Player", "Team", "Position", "Opponent",
        "Estimated TD Probability %",
        "Theoretical Fair Odds",
        "Season Estimate %",
        "V6 Estimate %",
        "V7 Estimate %",
        "Games", "Touchdowns",
        "TD Frequency %",
        "Recent Games",
        "Recent TD Frequency %",
        "Recent Carries/Game",
        "Recent Targets/Game",
        "Recent Opportunities/Game",
        "Red Zone Opportunities",
        "Goal Line Opportunities",
        "Opportunity Share %",
        "Red Zone Share %",
        "Goal Line Share %",
        "Opponent Position TDs/Game",
        "Defense Factor",
        "Expected TDs"
    ]

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "All Players",
        away,
        home,
        "Defensive Comparison",
        "Player Breakdown"
    ])

    with tab1:
        show_table(report[columns])

        st.bar_chart(
            report.head(15).set_index(
                "Player"
            )["Estimated TD Probability %"]
        )

        download_table(
            report[columns],
            f"matchup_{away}_{home}_{week}.csv"
        )

    for tab, team in [
        (tab2, away), (tab3, home)
    ]:
        with tab:
            team_report = report[
                report["Team"] == team
            ]

            show_table(team_report[columns])

            if not team_report.empty:
                st.bar_chart(
                    team_report.head(15).set_index(
                        "Player"
                    )[
                        [
                            "Red Zone Opportunities",
                            "Goal Line Opportunities"
                        ]
                    ]
                )

    with tab4:
        recent_pbp = historical_pbp[
            historical_pbp["week"] >=
            cutoff - window + 1
        ]

        recent_plays = historical_plays[
            historical_plays["week"] >=
            cutoff - window + 1
        ]

        reports = []

        for pos in positions:
            defense = defensive_report(
                recent_plays,
                recent_pbp,
                player_metadata(history),
                pos
            )

            defense["Position"] = pos

            reports.append(
                defense[
                    defense["Defense"].isin(
                        [away, home]
                    )
                ]
            )

        if reports:
            defense_comparison = pd.concat(
                reports, ignore_index=True
            )

            show_table(defense_comparison)

            if not defense_comparison.empty:
                st.bar_chart(
                    defense_comparison.pivot_table(
                        index="Position",
                        columns="Defense",
                        values="TDs Allowed/Game"
                    )
                )

    with tab5:
        names = report.set_index(
            "player_id"
        )["Player"].to_dict()

        pid = st.selectbox(
            "Select Player",
            list(names),
            format_func=lambda x: names[x]
        )

        row = report[
            report["player_id"] == pid
        ].iloc[0]

        st.subheader(row["Player"])

        a, b, c = st.columns(3)

        a.metric(
            "Season Baseline",
            f'{row["Season Estimate %"]:.2f}%'
        )

        b.metric(
            "Version 6.0",
            f'{row["V6 Estimate %"]:.2f}%'
        )

        c.metric(
            "Version 7.0",
            f'{row["V7 Estimate %"]:.2f}%'
        )

        a, b, c = st.columns(3)

        a.metric(
            "Recent Red Zone Opportunities",
            row["Red Zone Opportunities"]
        )

        b.metric(
            "Recent Goal Line Opportunities",
            row["Goal Line Opportunities"]
        )

        c.metric(
            "Defensive Adjustment",
            f'{row["Defense Factor"]:.2f}x'
        )

        player = history[
            history["player_id"] == pid
        ].sort_values("week")

        show_table(
            player[
                [
                    "week", "team", "carries",
                    "targets", "receptions",
                    "rushing_yards", "receiving_yards",
                    "touchdowns"
                ]
            ]
        )

        st.line_chart(
            player.set_index("week")[
                ["carries", "targets"]
            ]
        )

        st.bar_chart(
            player.set_index("week")["touchdowns"]
        )

    st.stop()


window = st.slider(
    "Weeks to Analyze",
    1,
    max(2, latest_pbp),
    min(5, latest_pbp)
)

start = latest_pbp - window + 1

recent_plays = plays[
    plays["week"] >= start
]

recent_pbp = pbp[
    pbp["week"] >= start
]

st.caption(
    f"Analyzing Weeks {start}–{latest_pbp}"
)


if page == "Red Zone Report":
    st.header("Red Zone and Goal Line Report")

    positions = position_filter()

    report = red_zone_report(
        recent_plays
    ).merge(
        metadata[
            ["player_id", "Player", "Position"]
        ],
        on="player_id",
        how="left"
    )

    report = report[
        report["Position"].isin(positions)
    ]

    sort_by = st.selectbox(
        "Sort By",
        [
            "Red_Zone_Opportunities",
            "Goal_Line_Opportunities",
            "Goal_Line_Carries",
            "Goal_Line_Targets",
            "Red_Zone_Targets",
            "Touchdowns"
        ]
    )

    report = report.sort_values(
        sort_by, ascending=False
    )

    a, b, c = st.columns(3)

    a.metric(
        "Players",
        report["player_id"].nunique()
    )

    b.metric(
        "Red Zone Opportunities",
        int(report["Red_Zone_Opportunities"].sum())
    )

    c.metric(
        "Goal Line Opportunities",
        int(report["Goal_Line_Opportunities"].sum())
    )

    columns = [
        "Player", "Team", "Position", "Games",
        "Opportunities", "Red_Zone_Carries",
        "Red_Zone_Targets", "Goal_Line_Carries",
        "Goal_Line_Targets",
        "Red_Zone_Opportunities",
        "Goal_Line_Opportunities",
        "Touchdowns"
    ]

    show_table(report[columns])

    if not report.empty:
        st.bar_chart(
            report.head(15).set_index("Player")[
                [
                    "Red_Zone_Carries",
                    "Red_Zone_Targets"
                ]
            ]
        )

    st.caption(
        "Red zone: inside the opponent's 20. "
        "Goal line: inside the opponent's 5."
    )

    download_table(
        report,
        f"red_zone_{season}.csv"
    )


elif page == "Defensive Matchups":
    st.header("Defensive Matchup Statistics")

    position = st.selectbox(
        "Offensive Position",
        ["All"] + POSITIONS
    )

    report = defensive_report(
        recent_plays,
        recent_pbp,
        metadata,
        position
    )

    show_table(report)

    if not report.empty:
        st.bar_chart(
            report.set_index("Defense")[
                "TDs Allowed/Game"
            ]
        )

    download_table(
        report,
        f"defensive_matchups_{season}.csv"
    )


elif page == "Team Opportunity Share":
    st.header("Team Offensive Opportunity Share")

    teams = sorted(
        recent_plays["posteam"].dropna().unique()
    )

    if not teams:
        st.warning("No team data available.")
        st.stop()

    team = st.selectbox("Select Team", teams)

    team_plays = recent_plays[
        recent_plays["posteam"] == team
    ]

    share = team_plays.groupby(
        "player_id", as_index=False
    ).agg(
        Opportunities=("opportunity", "sum"),
        Red_Zone=("rz", "sum"),
        Goal_Line=("goal", "sum"),
        Goal_Line_Carries=("goal_carry", "sum"),
        Goal_Line_Targets=("goal_target", "sum"),
        Touchdowns=("td", "sum")
    )

    share = share.merge(
        metadata[
            ["player_id", "Player", "Position"]
        ],
        on="player_id",
        how="left"
    )

    share["Player"] = share["Player"].fillna(
        share["player_id"]
    )

    for source, target in [
        ("Opportunities", "Opportunity Share %"),
        ("Red_Zone", "Red Zone Share %"),
        ("Goal_Line", "Goal Line Share %")
    ]:
        share[target] = (
            100 * share[source] /
            max(share[source].sum(), 1)
        ).round(2)

    sort_by = st.selectbox(
        "Sort By",
        [
            "Opportunity Share %",
            "Red Zone Share %",
            "Goal Line Share %",
            "Touchdowns"
        ]
    )

    share = share.sort_values(
        sort_by, ascending=False
    )

    show_table(
        share.drop(columns=["player_id"])
    )

    if not share.empty:
        st.bar_chart(
            share.head(15).set_index("Player")[
                [
                    "Opportunity Share %",
                    "Red Zone Share %",
                    "Goal Line Share %"
                ]
            ]
        )

    download_table(
        share,
        f"opportunity_share_{team}_{season}.csv"
    )

st.divider()

st.caption(
    "TD Edge Analytics | Version 7.0 | "
    "NFLverse public data | Experimental research"
)
