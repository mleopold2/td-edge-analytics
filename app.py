import streamlit as st
import pandas as pd
import requests
import pyarrow.parquet as pq
from io import BytesIO
from datetime import datetime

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
st.caption("NFL Touchdown Intelligence | Version 5.0")

BASE = (
    "https://github.com/nflverse/"
    "nflverse-data/releases/download/"
)

POSITIONS = ["QB", "RB", "WR", "TE", "FB"]


@st.cache_data(ttl=3600, show_spinner=False)
def download_data(path, columns=None):
    response = requests.get(
        BASE + path,
        timeout=120
    )
    response.raise_for_status()

    file = pq.ParquetFile(
        BytesIO(response.content)
    )

    if columns is not None:
        missing = [
            c for c in columns
            if c not in file.schema_arrow.names
        ]

        if missing:
            raise ValueError(
                "Unavailable fields: " +
                ", ".join(missing)
            )

    return file.read(
        columns=columns
    ).to_pandas()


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
        "rushing_tds",
        "receiving_tds",
        "carries",
        "targets",
        "receptions",
        "rushing_yards",
        "receiving_yards"
    ]

    for col in numeric:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)

    df["touchdowns"] = (
        df["rushing_tds"] +
        df["receiving_tds"]
    )

    df["scored_td"] = (
        df["touchdowns"] > 0
    ).astype(int)

    df["opportunities"] = (
        df["carries"] +
        df["targets"]
    )

    return df.sort_values("week")


@st.cache_data(ttl=3600, show_spinner=False)
def load_play_data(season):

    columns = [
        "game_id",
        "game_date",
        "week",
        "season_type",
        "posteam",
        "defteam",
        "yardline_100",
        "play_type",
        "rusher_player_id",
        "receiver_player_id",
        "rush_attempt",
        "pass_attempt",
        "rush_touchdown",
        "pass_touchdown"
    ]

    df = download_data(
        f"pbp/play_by_play_{season}.parquet",
        columns=columns
    )

    return df[
        (df["season_type"] == "REG") &
        (df["play_type"].isin(["run", "pass"]))
    ].copy()


@st.cache_data(ttl=3600, show_spinner=False)
def load_schedule(season):

    url = (
        "https://raw.githubusercontent.com/"
        "nflverse/nfldata/master/data/games.csv"
    )

    response = requests.get(
        url,
        timeout=60
    )

    response.raise_for_status()

    schedule = pd.read_csv(
        BytesIO(response.content)
    )

    schedule = schedule[
        (schedule["season"] == season) &
        (schedule["game_type"] == "REG")
    ].copy()

    return schedule.sort_values(
        ["week", "gameday"]
    )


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

    receiving = pbp[
        (pbp["pass_attempt"] == 1) &
        pbp["receiver_player_id"].notna()
    ].copy()

    receiving["player_id"] = receiving["receiver_player_id"]
    receiving["carry"] = 0
    receiving["target"] = 1
    receiving["td"] = receiving["pass_touchdown"].fillna(0)

    keep = [
        "player_id",
        "game_id",
        "week",
        "posteam",
        "defteam",
        "yardline_100",
        "carry",
        "target",
        "td"
    ]

    plays = pd.concat(
        [rush[keep], receiving[keep]],
        ignore_index=True
    )

    plays["opportunity"] = (
        plays["carry"] +
        plays["target"]
    )

    red_zone = plays["yardline_100"].between(1, 20)
    goal_line = plays["yardline_100"].between(1, 5)

    plays["rz_carry"] = (
        red_zone &
        (plays["carry"] == 1)
    ).astype(int)

    plays["rz_target"] = (
        red_zone &
        (plays["target"] == 1)
    ).astype(int)

    plays["goal_carry"] = (
        goal_line &
        (plays["carry"] == 1)
    ).astype(int)

    plays["goal_target"] = (
        goal_line &
        (plays["target"] == 1)
    ).astype(int)

    plays["rz_opportunity"] = (
        plays["rz_carry"] +
        plays["rz_target"]
    )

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
        mime="text/csv"
    )


def summarize_players(data):

    result = data.groupby(
        "player_id",
        as_index=False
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
        result["TD_Games"] /
        result["Games"] * 100
    ).round(1)

    result["Opportunities/Game"] = (
        result["Opportunities"] /
        result["Games"]
    ).round(1)

    result["Carries/Game"] = (
        result["Carries"] /
        result["Games"]
    ).round(1)

    result["Targets/Game"] = (
        result["Targets"] /
        result["Games"]
    ).round(1)

    return result


def player_metadata(data):

    return (
        data.sort_values("week")
        .drop_duplicates(
            "player_id",
            keep="last"
        )[
            [
                "player_id",
                "player_display_name",
                "position",
                "team"
            ]
        ]
        .rename(
            columns={
                "player_display_name": "Player",
                "position": "Position",
                "team": "Team"
            }
        )
    )


def defensive_report(
    plays,
    pbp,
    metadata,
    position="All"
):

    merged = plays.merge(
        metadata[
            ["player_id", "Position"]
        ],
        on="player_id",
        how="left"
    )

    if position != "All":
        merged = merged[
            merged["Position"] == position
        ]

    games = (
        pbp.dropna(
            subset=["defteam", "game_id"]
        )
        .groupby("defteam")["game_id"]
        .nunique()
        .rename("Games")
        .reset_index()
    )

    defense = merged.groupby(
        "defteam",
        as_index=False
    ).agg(
        Touchdowns_Allowed=("td", "sum"),
        Opportunities_Allowed=("opportunity", "sum"),
        Red_Zone_Allowed=("rz_opportunity", "sum"),
        Goal_Line_Carries_Allowed=("goal_carry", "sum")
    )

    defense = games.merge(
        defense,
        on="defteam",
        how="left"
    ).fillna(0)

    defense["TDs Allowed/Game"] = (
        defense["Touchdowns_Allowed"] /
        defense["Games"]
    ).round(2)

    defense["Red Zone Allowed/Game"] = (
        defense["Red_Zone_Allowed"] /
        defense["Games"]
    ).round(2)

    defense["Goal Line Carries Allowed/Game"] = (
        defense["Goal_Line_Carries_Allowed"] /
        defense["Games"]
    ).round(2)

    return defense.rename(
        columns={"defteam": "Defense"}
    ).sort_values(
        "TDs Allowed/Game",
        ascending=False
    )


st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "NFL Schedule",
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
)

st.sidebar.divider()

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

st.sidebar.caption("Data source: NFLverse")
st.sidebar.caption("No paid APIs connected.")


# NFL SCHEDULE

if page == "NFL Schedule":

    st.header(f"{season} NFL Schedule")

    try:
        schedule = load_schedule(season)

    except Exception as error:
        st.error("Unable to load NFL schedule.")
        st.code(str(error))
        st.stop()

    if schedule.empty:
        st.warning("No schedule available.")
        st.stop()

    weeks = sorted(
        schedule["week"].unique()
    )

    upcoming = schedule[
        schedule["home_score"].isna() |
        schedule["away_score"].isna()
    ]

    default_week = (
        upcoming["week"].min()
        if not upcoming.empty
        else weeks[-1]
    )

    week = st.selectbox(
        "Select NFL Week",
        weeks,
        index=weeks.index(default_week)
    )

    games = schedule[
        schedule["week"] == week
    ]

    columns = [
        "week",
        "gameday",
        "gametime",
        "away_team",
        "home_team",
        "away_score",
        "home_score"
    ]

    show_table(games[columns])

    st.subheader(
        "Games Without Recorded Final Scores"
    )

    show_table(
        games[
            games["home_score"].isna() |
            games["away_score"].isna()
        ][columns]
    )

    st.caption(
        "Schedule times are supplied by NFLverse. "
        "Missing scores do not necessarily mean "
        "a game has not started."
    )

    download_table(
        games[columns],
        f"nfl_schedule_{season}_week_{week}.csv"
    )

    st.stop()


# ATD CALCULATOR

if page == "ATD Calculator":

    st.header("Anytime Touchdown Calculator")

    odds = st.number_input(
        "American Odds",
        min_value=-10000,
        max_value=10000,
        value=400,
        step=25
    )

    if -100 < odds < 100:
        st.warning(
            "Enter American odds of +100 or higher, "
            "or -100 or lower."
        )
        st.stop()

    probability = st.slider(
        "Hypothetical TD Probability (%)",
        0.0,
        100.0,
        25.0,
        0.5
    )

    if odds > 0:
        implied = 100 / (odds + 100)
        payout = odds / 100
    else:
        implied = abs(odds) / (abs(odds) + 100)
        payout = 100 / abs(odds)

    p = probability / 100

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
        "Entered probabilities are hypothetical "
        "and are not validated predictions."
    )

    st.stop()


# PENDING MODULES

if page in [
    "Injury Impact",
    "Performance Tracker"
]:

    st.header(page)

    st.info(
        "This module is pending development."
    )

    st.stop()


# LOAD PLAYER STATISTICS

try:

    with st.spinner(
        "Loading NFL player statistics..."
    ):
        df = load_player_data(season)

except Exception as error:

    st.error(
        "Unable to load player statistics."
    )

    st.code(str(error))
    st.stop()


if df.empty:

    st.warning(
        "No player statistics available."
    )

    st.stop()


latest_week = int(df["week"].max())

st.sidebar.metric(
    "Latest Player Data",
    f"Week {latest_week}"
)

st.sidebar.caption(
    "Verify data freshness before analyzing games."
)

summary = summarize_players(df)

metadata = player_metadata(df)


# GAME MATCHUP RESEARCH CENTER

if page == "Game Matchup Research":

    st.header("Game Matchup Research Center")

    st.caption(
        "Combined historical player usage, scoring "
        "frequency, red-zone opportunities and "
        "opposing defensive statistics."
    )

    try:

        with st.spinner(
            "Loading schedule and play-by-play data..."
        ):

            schedule = load_schedule(season)
            pbp = load_play_data(season)
            plays = build_opportunities(pbp)

    except Exception as error:

        st.error(
            "Unable to load matchup research data."
        )

        st.code(str(error))
        st.stop()

    if schedule.empty or pbp.empty:

        st.warning(
            "Schedule or play-by-play data is unavailable."
        )

        st.stop()

    latest_pbp = int(pbp["week"].max())

    st.sidebar.metric(
        "Latest Play-by-Play",
        f"Week {latest_pbp}"
    )

    weeks = sorted(
        schedule["week"].unique()
    )

    upcoming = schedule[
        schedule["home_score"].isna() |
        schedule["away_score"].isna()
    ]

    default_week = (
        upcoming["week"].min()
        if not upcoming.empty
        else weeks[-1]
    )

    selected_week = st.selectbox(
        "Select NFL Week",
        weeks,
        index=weeks.index(default_week)
    )

    week_games = schedule[
        schedule["week"] == selected_week
    ].copy()

    week_games["Matchup"] = (
        week_games["away_team"] +
        " @ " +
        week_games["home_team"] +
        " | " +
        week_games["gameday"].astype(str)
    )

    selected_game = st.selectbox(
        "Select Game",
        week_games["Matchup"].tolist()
    )

    game = week_games[
        week_games["Matchup"] == selected_game
    ].iloc[0]

    away = game["away_team"]
    home = game["home_team"]

    recent_weeks = st.slider(
        "Recent Weeks to Analyze",
        1,
        10,
        5
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["RB", "WR", "TE"]
    )

    if not positions:
        st.warning("Select at least one position.")
        st.stop()

    # Only use information recorded before
    # the selected game week.

    historical = df[
        df["week"] < selected_week
    ].copy()

    historical_pbp = pbp[
        pbp["week"] < selected_week
    ].copy()

    historical_plays = plays[
        plays["week"] < selected_week
    ].copy()

    if historical.empty:

        st.warning(
            "No earlier player data is available "
            "for this selected week."
        )

        st.stop()

    if historical_pbp.empty:

        st.warning(
            "No earlier play-by-play data is available."
        )

        st.stop()

    cutoff = min(
        selected_week - 1,
        int(historical["week"].max()),
        int(historical_pbp["week"].max())
    )

    if cutoff < selected_week - 1:

        st.warning(
            f"Data is available only through Week {cutoff}. "
            "The latest completed week may be missing."
        )

    historical = historical[
        historical["week"] <= cutoff
    ]

    historical_pbp = historical_pbp[
        historical_pbp["week"] <= cutoff
    ]

    historical_plays = historical_plays[
        historical_plays["week"] <= cutoff
    ]

    recent_start = max(
        1,
        cutoff - recent_weeks + 1
    )

    recent_data = historical[
        historical["week"] >= recent_start
    ].copy()

    recent_pbp = historical_pbp[
        historical_pbp["week"] >= recent_start
    ].copy()

    recent_plays = historical_plays[
        historical_plays["week"] >= recent_start
    ].copy()

    game_metadata = player_metadata(
        historical
    )

    season_stats = summarize_players(
        historical
    )

    season_stats = season_stats[
        season_stats["Team"].isin([away, home]) &
        season_stats["Position"].isin(positions)
    ].copy()

    recent_stats = summarize_players(
        recent_data
    )

    recent_stats = recent_stats[
        [
            "player_id",
            "Games",
            "Touchdowns",
            "TD Frequency %",
            "Opportunities/Game",
            "Carries/Game",
            "Targets/Game"
        ]
    ].rename(
        columns={
            "Games": "Recent Games",
            "Touchdowns": "Recent TDs",
            "TD Frequency %": "Recent TD Frequency %",
            "Opportunities/Game": "Recent Opportunities/Game",
            "Carries/Game": "Recent Carries/Game",
            "Targets/Game": "Recent Targets/Game"
        }
    )

    matchup = season_stats.merge(
        recent_stats,
        on="player_id",
        how="left"
    )

    rz = recent_plays.groupby(
        ["player_id", "posteam"],
        as_index=False
    ).agg(
        Red_Zone_Carries=("rz_carry", "sum"),
        Red_Zone_Targets=("rz_target", "sum"),
        Goal_Line_Carries=("goal_carry", "sum"),
        Goal_Line_Targets=("goal_target", "sum"),
        Red_Zone_Opportunities=("rz_opportunity", "sum")
    )

    rz = rz.rename(
        columns={"posteam": "Team"}
    )

    matchup = matchup.merge(
        rz,
        on=["player_id", "Team"],
        how="left"
    )

    rz_columns = [
        "Red_Zone_Carries",
        "Red_Zone_Targets",
        "Goal_Line_Carries",
        "Goal_Line_Targets",
        "Red_Zone_Opportunities"
    ]

    matchup[rz_columns] = (
        matchup[rz_columns].fillna(0)
    )

    matchup["Opponent"] = matchup["Team"].map(
        {
            away: home,
            home: away
        }
    )

    defensive_frames = []

    for pos in positions:

        report = defensive_report(
            recent_plays,
            recent_pbp,
            game_metadata,
            position=pos
        )

        report["Position"] = pos

        defensive_frames.append(report)

    opponent_stats = pd.concat(
        defensive_frames,
        ignore_index=True
    )

    opponent_stats = opponent_stats.rename(
        columns={
            "Defense": "Opponent",
            "TDs Allowed/Game":
                "Opponent Position TDs Allowed/Game",
            "Red Zone Allowed/Game":
                "Opponent Position RZ Allowed/Game"
        }
    )

    matchup = matchup.merge(
        opponent_stats[
            [
                "Opponent",
                "Position",
                "Opponent Position TDs Allowed/Game",
                "Opponent Position RZ Allowed/Game"
            ]
        ],
        on=["Opponent", "Position"],
        how="left"
    )

    st.divider()

    st.subheader(f"{away} @ {home}")

    a, b, c, d = st.columns(4)

    a.metric("NFL Week", selected_week)

    b.metric(
        "Game Date",
        str(game["gameday"])
    )

    c.metric(
        "Players",
        len(matchup)
    )

    d.metric(
        "Data Through",
        f"Week {cutoff}"
    )

    st.caption(
        f"Recent statistics cover Weeks "
        f"{recent_start}–{cutoff}."
    )

    st.warning(
        "Player teams reflect their latest recorded "
        "team before the selected week. Current "
        "rosters, injuries and availability are "
        "not independently verified."
    )

    if matchup.empty:

        st.warning(
            "No matching player records found."
        )

        st.stop()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "All Players",
            away,
            home,
            "Defensive Comparison"
        ]
    )

    display_columns = [
        "Player",
        "Team",
        "Position",
        "Opponent",
        "Games",
        "Touchdowns",
        "TD Frequency %",
        "Recent Games",
        "Recent TDs",
        "Recent TD Frequency %",
        "Recent Opportunities/Game",
        "Recent Carries/Game",
        "Recent Targets/Game",
        "Red_Zone_Carries",
        "Red_Zone_Targets",
        "Goal_Line_Carries",
        "Goal_Line_Targets",
        "Red_Zone_Opportunities",
        "Opponent Position TDs Allowed/Game",
        "Opponent Position RZ Allowed/Game"
    ]

    with tab1:

        st.subheader(
            "Combined Player Research"
        )

        sort_column = st.selectbox(
            "Sort Players By",
            [
                "Red_Zone_Opportunities",
                "Goal_Line_Carries",
                "Recent Opportunities/Game",
                "Recent TD Frequency %",
                "TD Frequency %",
                "Touchdowns",
                "Opponent Position TDs Allowed/Game"
            ]
        )

        ranked = matchup.sort_values(
            sort_column,
            ascending=False
        )

        show_table(
            ranked[display_columns]
        )

        download_table(
            ranked[display_columns],
            f"matchup_{away}_{home}_week_{selected_week}.csv"
        )

    with tab2:

        st.subheader(
            f"{away} Offensive Player Research"
        )

        away_players = matchup[
            matchup["Team"] == away
        ].sort_values(
            "Red_Zone_Opportunities",
            ascending=False
        )

        show_table(
            away_players[display_columns]
        )

        if not away_players.empty:

            st.subheader(
                "Recent Red Zone Opportunities"
            )

            st.bar_chart(
                away_players.head(15)
                .set_index("Player")[
                    [
                        "Red_Zone_Carries",
                        "Red_Zone_Targets"
                    ]
                ]
            )

    with tab3:

        st.subheader(
            f"{home} Offensive Player Research"
        )

        home_players = matchup[
            matchup["Team"] == home
        ].sort_values(
            "Red_Zone_Opportunities",
            ascending=False
        )

        show_table(
            home_players[display_columns]
        )

        if not home_players.empty:

            st.subheader(
                "Recent Red Zone Opportunities"
            )

            st.bar_chart(
                home_players.head(15)
                .set_index("Player")[
                    [
                        "Red_Zone_Carries",
                        "Red_Zone_Targets"
                    ]
                ]
            )

    with tab4:

        st.subheader(
            "Defensive Comparison by Position"
        )

        comparison = opponent_stats[
            opponent_stats["Opponent"].isin(
                [away, home]
            )
        ]

        show_table(
            comparison[
                [
                    "Opponent",
                    "Position",
                    "Games",
                    "Touchdowns_Allowed",
                    "Red_Zone_Allowed",
                    "Opponent Position TDs Allowed/Game",
                    "Opponent Position RZ Allowed/Game"
                ]
            ]
        )

        if not comparison.empty:

            chart = comparison.pivot_table(
                index="Position",
                columns="Opponent",
                values="Opponent Position TDs Allowed/Game"
            )

            st.bar_chart(chart)

    st.info(
        "This research combines historical observations. "
        "Touchdown frequencies are not validated "
        "probabilities for upcoming games. "
        "Missing recent statistics remain blank."
    )

    st.stop()


# HISTORICAL BACKTESTING

if page == "Historical Backtesting":

    st.header(
        "Historical Model Backtesting"
    )

    st.caption(
        "Chronological evaluation of a historical "
        "touchdown-frequency baseline."
    )

    history = df.groupby(
        ["player_id", "week"],
        as_index=False
    ).agg(
        scored_td=("scored_td", "max"),
        position=("position", "last")
    )

    history = history.sort_values(
        ["player_id", "week"]
    )

    grouped = history.groupby("player_id")

    history["prior_games"] = (
        grouped.cumcount()
    )

    history["prior_scores"] = (
        grouped["scored_td"].cumsum() -
        history["scored_td"]
    )

    history["estimate"] = (
        history["prior_scores"] + 1
    ) / (
        history["prior_games"] + 4
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["RB", "WR", "TE"]
    )

    minimum = st.slider(
        "Minimum Prior Recorded Games",
        1,
        8,
        4
    )

    test = history[
        (history["prior_games"] >= minimum) &
        history["position"].isin(positions)
    ].copy()

    if test.empty:

        st.warning(
            "Not enough historical observations."
        )

        st.stop()

    test["squared_error"] = (
        test["estimate"] -
        test["scored_td"]
    ) ** 2

    baseline_error = (
        (0.25 - test["scored_td"]) ** 2
    ).mean()

    a, b, c = st.columns(3)

    a.metric(
        "Historical Observations",
        len(test)
    )

    b.metric(
        "Model Brier Score",
        f'{test["squared_error"].mean():.4f}'
    )

    c.metric(
        "Fixed 25% Baseline",
        f"{baseline_error:.4f}"
    )

    st.subheader(
        "Probability Calibration"
    )

    test["band"] = pd.cut(
        test["estimate"],
        bins=[
            0, .1, .2, .3, .4,
            .5, .6, .7, .8, .9, 1
        ],
        include_lowest=True
    )

    report = test.groupby(
        "band",
        observed=True
    ).agg(
        Observations=("scored_td", "size"),
        Estimated=("estimate", "mean"),
        Actual=("scored_td", "mean")
    ).reset_index()

    report["Probability Band"] = (
        report["band"].astype(str)
    )

    report["Estimated %"] = (
        report["Estimated"] * 100
    ).round(2)

    report["Actual %"] = (
        report["Actual"] * 100
    ).round(2)

    report["Calibration Error"] = (
        report["Estimated %"] -
        report["Actual %"]
    ).round(2)

    show_table(
        report[
            [
                "Probability Band",
                "Observations",
                "Estimated %",
                "Actual %",
                "Calibration Error"
            ]
        ]
    )

    st.bar_chart(
        report.set_index(
            "Probability Band"
        )[
            ["Estimated %", "Actual %"]
        ]
    )

    st.subheader(
        "Weekly Model Performance"
    )

    weekly = test.groupby(
        "week"
    ).agg(
        Observations=("scored_td", "size"),
        Brier_Score=("squared_error", "mean"),
        Actual_Scoring_Rate=("scored_td", "mean")
    ).reset_index()

    show_table(weekly)

    st.line_chart(
        weekly.set_index("week")[
            "Brier_Score"
        ]
    )

    st.info(
        "Lower Brier scores indicate better "
        "probability accuracy."
    )

    st.warning(
        "This baseline uses recorded player games only. "
        "It does not account for injuries, availability, "
        "upcoming opponents or sportsbook odds. "
        "It is not evidence of profitable betting."
    )

    download_table(
        test,
        f"historical_backtest_{season}.csv"
    )

    st.stop()


# DASHBOARD

if page == "Dashboard":

    st.header(
        f"{season} NFL Research Dashboard"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Players",
        df["player_id"].nunique()
    )

    b.metric(
        "Teams",
        df["team"].nunique()
    )

    c.metric(
        "Latest Week",
        latest_week
    )

    d.metric(
        "Data Status",
        "Connected"
    )

    st.success(
        "Historical NFL player statistics loaded."
    )

    st.subheader(
        "Season Touchdown Statistics"
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["RB", "WR", "TE"]
    )

    filtered = summary[
        summary["Position"].isin(positions)
    ].sort_values(
        "Touchdowns",
        ascending=False
    )

    show_table(
        filtered.drop(
            columns=["player_id"]
        )
    )

    download_table(
        filtered,
        f"player_statistics_{season}.csv"
    )

    st.subheader(
        "Platform Development"
    )

    development = pd.DataFrame(
        {
            "Module": [
                "Website Dashboard",
                "NFL Schedule",
                "NFL Data Collection",
                "Player Analytics",
                "Recent Performance",
                "Red Zone Analysis",
                "Defensive Matchups",
                "Team Opportunity Share",
                "Game Matchup Research",
                "ATD Calculator",
                "Historical Backtesting",
                "Injury Analysis",
                "Machine Learning",
                "Performance Tracker",
                "Live Sportsbook Odds"
            ],
            "Status": [
                "Available",
                "Available",
                "Connected",
                "Available",
                "Available",
                "Available",
                "Available",
                "Available",
                "Version 5.0",
                "Available",
                "Baseline Available",
                "Pending",
                "Pending",
                "Pending",
                "Not Connected"
            ]
        }
    )

    show_table(development)


# PLAYER ANALYTICS

elif page == "Player Analytics":

    st.header("Player Analytics")

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["RB", "WR", "TE"]
    )

    teams = sorted(
        summary["Team"].dropna().unique()
    )

    selected_teams = st.multiselect(
        "Teams",
        teams,
        default=[]
    )

    minimum_games = st.slider(
        "Minimum Recorded Games",
        1,
        max(2, int(summary["Games"].max())),
        1
    )

    filtered = summary[
        summary["Position"].isin(positions) &
        (summary["Games"] >= minimum_games)
    ].copy()

    if selected_teams:

        filtered = filtered[
            filtered["Team"].isin(selected_teams)
        ]

    search = st.text_input(
        "Search Player Name"
    )

    if search:

        filtered = filtered[
            filtered["Player"].str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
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

    filtered = filtered.sort_values(
        sort_by,
        ascending=False
    )

    show_table(
        filtered.drop(
            columns=["player_id"]
        )
    )

    if not filtered.empty:

        player_ids = filtered[
            "player_id"
        ].tolist()

        player_names = filtered.set_index(
            "player_id"
        )["Player"].to_dict()

        player_id = st.selectbox(
            "Select Player for Detailed Analysis",
            player_ids,
            format_func=lambda x: player_names[x]
        )

        player = df[
            df["player_id"] == player_id
        ].sort_values("week")

        st.subheader(
            player_names[player_id]
        )

        a, b, c = st.columns(3)

        a.metric(
            "Season Touchdowns",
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
                    "week",
                    "team",
                    "carries",
                    "targets",
                    "receptions",
                    "rushing_yards",
                    "receiving_yards",
                    "touchdowns",
                    "opportunities"
                ]
            ]
        )

        st.subheader(
            "Weekly Opportunities"
        )

        st.line_chart(
            player.set_index("week")[
                ["carries", "targets"]
            ]
        )

        st.subheader(
            "Weekly Touchdowns"
        )

        st.bar_chart(
            player.set_index("week")[
                "touchdowns"
            ]
        )

    download_table(
        filtered,
        f"player_analytics_{season}.csv"
    )


# RECENT PERFORMANCE

elif page == "Recent Performance":

    st.header("Recent Player Performance")

    weeks = st.slider(
        "Weeks to Analyze",
        1,
        max(2, latest_week),
        min(5, latest_week)
    )

    start_week = max(
        1,
        latest_week - weeks + 1
    )

    recent = df[
        df["week"] >= start_week
    ]

    recent_summary = summarize_players(
        recent
    )

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["RB", "WR", "TE"]
    )

    recent_summary = recent_summary[
        recent_summary["Position"].isin(
            positions
        )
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

    recent_summary = recent_summary.sort_values(
        sort_by,
        ascending=False
    )

    st.caption(
        f"Weeks {start_week}–{latest_week}"
    )

    show_table(
        recent_summary.drop(
            columns=["player_id"]
        )
    )

    if not recent_summary.empty:

        st.subheader(
            "Recent Touchdown Leaders"
        )

        st.bar_chart(
            recent_summary.head(15)
            .set_index("Player")[
                "Touchdowns"
            ]
        )

    download_table(
        recent_summary,
        f"recent_performance_{season}.csv"
    )


# PLAY-BY-PLAY MODULES

else:

    try:

        with st.spinner(
            "Loading NFL play-by-play data..."
        ):

            pbp = load_play_data(season)
            plays = build_opportunities(pbp)

    except Exception as error:

        st.error(
            "Unable to load play-by-play data."
        )

        st.code(str(error))
        st.stop()

    if pbp.empty:

        st.warning(
            "No play-by-play data available."
        )

        st.stop()

    st.success(
        "Play-by-play data connected."
    )

    latest_pbp = int(
        pbp["week"].max()
    )

    st.sidebar.metric(
        "Latest Play-by-Play",
        f"Week {latest_pbp}"
    )

    weeks = st.slider(
        "Weeks to Analyze",
        1,
        max(2, latest_pbp),
        min(5, latest_pbp)
    )

    start_week = max(
        1,
        latest_pbp - weeks + 1
    )

    recent_plays = plays[
        plays["week"] >= start_week
    ].copy()

    recent_pbp = pbp[
        pbp["week"] >= start_week
    ].copy()

    st.caption(
        f"Analyzing Weeks "
        f"{start_week}–{latest_pbp}"
    )


    # RED ZONE REPORT

    if page == "Red Zone Report":

        st.header(
            "Red Zone and Goal Line Report"
        )

        positions = st.multiselect(
            "Positions",
            POSITIONS,
            default=["RB", "WR", "TE"]
        )

        report = recent_plays.groupby(
            ["player_id", "posteam"],
            as_index=False
        ).agg(
            Games=("game_id", "nunique"),
            Opportunities=("opportunity", "sum"),
            Red_Zone_Carries=("rz_carry", "sum"),
            Red_Zone_Targets=("rz_target", "sum"),
            Goal_Line_Carries=("goal_carry", "sum"),
            Goal_Line_Targets=("goal_target", "sum"),
            Red_Zone_Opportunities=("rz_opportunity", "sum"),
            Touchdowns=("td", "sum")
        )

        report = report.merge(
            metadata[
                [
                    "player_id",
                    "Player",
                    "Position"
                ]
            ],
            on="player_id",
            how="left"
        )

        report = report.rename(
            columns={"posteam": "Team"}
        )

        report = report[
            report["Position"].isin(
                positions
            )
        ]

        report = report.sort_values(
            "Red_Zone_Opportunities",
            ascending=False
        )

        a, b, c = st.columns(3)

        a.metric(
            "Players",
            report["player_id"].nunique()
        )

        b.metric(
            "Red Zone Opportunities",
            int(
                report[
                    "Red_Zone_Opportunities"
                ].sum()
            )
        )

        c.metric(
            "Goal Line Carries",
            int(
                report[
                    "Goal_Line_Carries"
                ].sum()
            )
        )

        columns = [
            "Player",
            "Team",
            "Position",
            "Games",
            "Opportunities",
            "Red_Zone_Carries",
            "Red_Zone_Targets",
            "Goal_Line_Carries",
            "Goal_Line_Targets",
            "Red_Zone_Opportunities",
            "Touchdowns"
        ]

        show_table(report[columns])

        if not report.empty:

            st.subheader(
                "Red Zone Opportunity Leaders"
            )

            st.bar_chart(
                report.head(15)
                .set_index("Player")[
                    [
                        "Red_Zone_Carries",
                        "Red_Zone_Targets"
                    ]
                ]
            )

        st.caption(
            "Red zone: opponent's 20-yard line or closer. "
            "Goal line: opponent's 5-yard line or closer. "
            "Games counts games with recorded opportunities."
        )

        download_table(
            report,
            f"red_zone_report_{season}.csv"
        )


    # DEFENSIVE MATCHUPS

    elif page == "Defensive Matchups":

        st.header(
            "Defensive Matchup Statistics"
        )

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

            st.subheader(
                "Touchdowns Allowed Per Game"
            )

            st.bar_chart(
                report.set_index("Defense")[
                    "TDs Allowed/Game"
                ]
            )

        st.caption(
            "Games include all recorded defensive "
            "games in the selected period, including "
            "games with zero touchdowns allowed "
            "to the selected position."
        )

        download_table(
            report,
            f"defensive_matchups_{season}.csv"
        )


    # TEAM OPPORTUNITY SHARE

    elif page == "Team Opportunity Share":

        st.header(
            "Team Offensive Opportunity Share"
        )

        teams = sorted(
            recent_plays[
                "posteam"
            ].dropna().unique()
        )

        if not teams:

            st.warning(
                "No team opportunity data available."
            )

            st.stop()

        team = st.selectbox(
            "Select Team",
            teams
        )

        team_plays = recent_plays[
            recent_plays["posteam"] == team
        ]

        share = team_plays.groupby(
            "player_id",
            as_index=False
        ).agg(
            Opportunities=("opportunity", "sum"),
            Red_Zone=("rz_opportunity", "sum"),
            Goal_Line_Carries=("goal_carry", "sum"),
            Touchdowns=("td", "sum")
        )

        share = share.merge(
            metadata[
                [
                    "player_id",
                    "Player",
                    "Position"
                ]
            ],
            on="player_id",
            how="left"
        )

        total = share[
            "Opportunities"
        ].sum()

        rz_total = share[
            "Red_Zone"
        ].sum()

        share["Opportunity Share %"] = (
            share["Opportunities"] /
            max(total, 1) * 100
        ).round(1)

        share["Red Zone Share %"] = (
            share["Red_Zone"] /
            max(rz_total, 1) * 100
        ).round(1)

        share = share.sort_values(
            "Opportunity Share %",
            ascending=False
        )

        columns = [
            "Player",
            "Position",
            "Opportunities",
            "Red_Zone",
            "Goal_Line_Carries",
            "Touchdowns",
            "Opportunity Share %",
            "Red Zone Share %"
        ]

        show_table(share[columns])

        if not share.empty:

            st.subheader(
                "Team Opportunity Distribution"
            )

            chart = share.copy()

            chart["Player"] = chart[
                "Player"
            ].fillna(
                chart["player_id"]
            )

            st.bar_chart(
                chart.head(15)
                .set_index("Player")[
                    "Opportunity Share %"
                ]
            )

        download_table(
            share,
            f"opportunity_share_{team}_{season}.csv"
        )

        st.caption(
            "Shares use recorded carries and targets, "
            "not all offensive snaps."
        )


st.divider()

st.caption(
    "TD Edge Analytics | Version 5.0 | "
    "NFLverse public data | Historical research only."
)
