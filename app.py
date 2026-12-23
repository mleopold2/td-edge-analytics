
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
st.caption("NFL Touchdown Intelligence | Version 3.1")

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

    available = file.schema_arrow.names

    if columns is not None:

        missing = [
            c for c in columns
            if c not in available
        ]

        if missing:
            raise ValueError(
                "Unavailable data fields: "
                + ", ".join(missing)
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
        df["carries"] + df["targets"]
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

    df = df[
        (df["season_type"] == "REG") &
        (df["play_type"].isin(["run", "pass"]))
    ].copy()

    return df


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

    receiving["player_id"] = (
        receiving["receiver_player_id"]
    )

    receiving["carry"] = 0
    receiving["target"] = 1

    receiving["td"] = (
        receiving["pass_touchdown"].fillna(0)
    )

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
        plays["carry"] + plays["target"]
    )

    red_zone = plays["yardline_100"].between(1, 20)
    goal_line = plays["yardline_100"].between(1, 5)

    plays["rz_carry"] = (
        red_zone & (plays["carry"] == 1)
    ).astype(int)

    plays["rz_target"] = (
        red_zone & (plays["target"] == 1)
    ).astype(int)

    plays["goal_carry"] = (
        goal_line & (plays["carry"] == 1)
    ).astype(int)

    plays["goal_target"] = (
        goal_line & (plays["target"] == 1)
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


st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "Player Analytics",
        "Recent Performance",
        "Red Zone Report",
        "Defensive Matchups",
        "Team Opportunity Share",
        "ATD Calculator",
        "Injury Impact",
        "Historical Backtesting",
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


if page == "ATD Calculator":

    st.header("Anytime Touchdown Calculator")

    odds = st.number_input(
        "American Odds",
        min_value=100,
        max_value=10000,
        value=400,
        step=25
    )

    probability = st.slider(
        "Hypothetical TD Probability (%)",
        0.0, 100.0, 25.0, 0.5
    )

    implied = 100 / (odds + 100)
    p = probability / 100

    ev = p * (odds / 100) - (1 - p)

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


if page in [
    "Injury Impact",
    "Historical Backtesting",
    "Performance Tracker"
]:

    st.header(page)
    st.info("This module is pending development.")
    st.stop()


try:

    with st.spinner("Loading NFL player statistics..."):
        df = load_player_data(season)

except Exception as error:

    st.error("Unable to load player statistics.")
    st.code(str(error))
    st.stop()


if df.empty:

    st.warning("No player statistics available.")
    st.stop()


latest_week = int(df["week"].max())

st.sidebar.metric(
    "Latest Player Data",
    f"Week {latest_week}"
)

st.sidebar.caption(
    "Verify data freshness before analyzing games."
)


summary = df.groupby(
    "player_id", as_index=False
).agg(
    Player=("player_display_name", "last"),
    Team=("team", "last"),
    Position=("position", "last"),
    Games=("week", "size"),
    Touchdowns=("touchdowns", "sum"),
    TD_Games=("scored_td", "sum"),
    Carries=("carries", "sum"),
    Targets=("targets", "sum"),
    Opportunities=("opportunities", "sum")
)

summary["TD Frequency %"] = (
    summary["TD_Games"] /
    summary["Games"] * 100
).round(1)

summary["Opportunities/Game"] = (
    summary["Opportunities"] /
    summary["Games"]
).round(1)


if page == "Dashboard":

    st.header(f"{season} NFL Research Dashboard")

    a, b, c, d = st.columns(4)

    a.metric("Players", len(summary))
    b.metric("Teams", df["team"].nunique())
    c.metric("Latest Week", latest_week)
    d.metric("Data Status", "Connected")

    st.success("NFL player statistics loaded.")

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

    st.subheader("Season Touchdown Statistics")

    show_table(
        filtered.drop(columns=["player_id"])
    )

    st.download_button(
        "Download Player Statistics",
        filtered.to_csv(index=False),
        file_name=f"nfl_stats_{season}.csv",
        mime="text/csv"
    )


elif page == "Player Analytics":

    st.header("Individual Player Analytics")

    players = summary.sort_values("Player")

    labels = {
        row["player_id"]:
        f'{row["Player"]} | {row["Team"]}'
        for _, row in players.iterrows()
    }

    player_id = st.selectbox(
        "Search for a player",
        list(labels.keys()),
        format_func=lambda x: labels[x]
    )

    player = df[
        df["player_id"] == player_id
    ].sort_values("week")

    recent = player.tail(5)

    st.subheader(labels[player_id])

    a, b, c, d = st.columns(4)

    a.metric("Recorded Games", len(player))

    b.metric(
        "Total TDs",
        int(player["touchdowns"].sum())
    )

    c.metric(
        "Historical TD Frequency",
        f'{player["scored_td"].mean()*100:.1f}%'
    )

    d.metric(
        "Last 5 TD Frequency",
        f'{recent["scored_td"].mean()*100:.1f}%'
    )

    st.subheader("Weekly Offensive Opportunities")

    st.line_chart(
        player.set_index("week")[
            ["carries", "targets"]
        ]
    )

    st.subheader("Weekly Touchdowns")

    st.bar_chart(
        player.set_index("week")["touchdowns"]
    )

    show_table(
        player[[
            "week",
            "team",
            "carries",
            "targets",
            "receptions",
            "rushing_yards",
            "receiving_yards",
            "touchdowns"
        ]].sort_values(
            "week",
            ascending=False
        )
    )


elif page == "Recent Performance":

    st.header("Recent Player Usage Trends")

    games = st.slider(
        "Recent Recorded Games",
        3, 10, 5
    )

    recent = (
        df.sort_values("week")
        .groupby("player_id")
        .tail(games)
    )

    trends = recent.groupby(
        "player_id", as_index=False
    ).agg(
        Player=("player_display_name", "last"),
        Team=("team", "last"),
        Position=("position", "last"),
        Games=("week", "size"),
        Touchdowns=("touchdowns", "sum"),
        Carries=("carries", "sum"),
        Targets=("targets", "sum"),
        TD_Games=("scored_td", "sum"),
        Recent_Usage=("opportunities", "mean")
    )

    trends = trends.merge(
        summary[[
            "player_id",
            "Opportunities/Game"
        ]],
        on="player_id",
        how="left"
    )

    trends["Usage Change"] = (
        trends["Recent_Usage"] -
        trends["Opportunities/Game"]
    ).round(2)

    trends["Recent_Usage"] = (
        trends["Recent_Usage"].round(2)
    )

    trends["TD Frequency %"] = (
        trends["TD_Games"] /
        trends["Games"] * 100
    ).round(1)

    positions = st.multiselect(
        "Positions",
        POSITIONS,
        default=["RB", "WR", "TE"]
    )

    trends = trends[
        trends["Position"].isin(positions)
    ]

    show_table(
        trends.drop(columns=["player_id"])
        .sort_values(
            "Usage Change",
            ascending=False
        )
    )

    st.caption(
        "Recent usage compared with "
        "season-average usage."
    )


else:

    try:

        with st.spinner(
            "Loading NFL play-by-play data..."
        ):

            pbp = load_play_data(season)
            plays = build_opportunities(pbp)

    except Exception as error:

        st.error("Unable to load play-by-play data.")
        st.code(str(error))

        st.info(
            "Regular player statistics "
            "remain available."
        )

        st.stop()

    if plays.empty:

        st.warning("No play-by-play data available.")
        st.stop()

    pbp_week = int(plays["week"].max())

    st.sidebar.metric(
        "Latest Play-by-Play",
        f"Week {pbp_week}"
    )

    last_date = pd.to_datetime(
        pbp["game_date"],
        errors="coerce"
    ).max()

    if pd.notna(last_date):

        st.sidebar.caption(
            f"Latest recorded game: {last_date.date()}"
        )

    if pbp_week != latest_week:

        st.warning(
            "Player and play-by-play data cover "
            "different latest weeks."
        )

    st.success("Play-by-play data connected.")

    if pbp_week > 1:

        weeks = st.slider(
            "Weeks to Analyze",
            1,
            pbp_week,
            min(5, pbp_week)
        )

    else:

        weeks = 1

    selected = plays[
        plays["week"] > pbp_week - weeks
    ].copy()


    if page == "Red Zone Report":

        st.header("Red Zone and Goal Line Report")

        rz = selected.groupby(
            "player_id", as_index=False
        ).agg(
            Games=("game_id", "nunique"),
            Opportunities=("opportunity", "sum"),
            Red_Zone_Carries=("rz_carry", "sum"),
            Red_Zone_Targets=("rz_target", "sum"),
            Goal_Line_Carries=("goal_carry", "sum"),
            Goal_Line_Targets=("goal_target", "sum"),
            Red_Zone_Opportunities=(
                "rz_opportunity", "sum"
            ),
            Touchdowns=("td", "sum")
        )

        rz = rz.merge(
            summary[[
                "player_id",
                "Player",
                "Team",
                "Position"
            ]],
            on="player_id",
            how="inner"
        )

        positions = st.multiselect(
            "Positions",
            POSITIONS,
            default=["RB", "WR", "TE"]
        )

        rz = rz[
            rz["Position"].isin(positions)
        ]

        rz = rz.sort_values(
            "Red_Zone_Opportunities",
            ascending=False
        )

        a, b, c = st.columns(3)

        a.metric("Players", len(rz))

        b.metric(
            "Red Zone Opportunities",
            int(rz["Red_Zone_Opportunities"].sum())
        )

        c.metric(
            "Goal Line Carries",
            int(rz["Goal_Line_Carries"].sum())
        )

        show_table(rz[[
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
        ]])

        st.download_button(
            "Download Red Zone Report",
            rz.to_csv(index=False),
            file_name=f"red_zone_{season}.csv",
            mime="text/csv"
        )

        st.caption(
            "Red zone: opponent's 20-yard line or closer. "
            "Goal line: opponent's 5-yard line or closer. "
            "Games counts games with recorded opportunities."
        )


    elif page == "Defensive Matchups":

        st.header("Defensive Matchup Statistics")

        defense = selected.merge(
            summary[["player_id", "Position"]],
            on="player_id",
            how="left"
        )

        position = st.selectbox(
            "Offensive Position",
            ["All", "RB", "WR", "TE", "QB", "FB"]
        )

        games = (
            pbp[
                pbp["week"] > pbp_week - weeks
            ]
            .groupby("defteam")["game_id"]
            .nunique()
            .rename("Games")
        )

        if position != "All":

            defense = defense[
                defense["Position"] == position
            ]

        report = defense.groupby(
            "defteam"
        ).agg(
            Touchdowns_Allowed=("td", "sum"),
            Opportunities_Allowed=(
                "opportunity", "sum"
            ),
            Red_Zone_Allowed=(
                "rz_opportunity", "sum"
            )
        )

        report = report.reindex(
            games.index,
            fill_value=0
        ).join(games)

        report["TDs Allowed/Game"] = (
            report["Touchdowns_Allowed"] /
            report["Games"]
        ).round(2)

        report["Red Zone Allowed/Game"] = (
            report["Red_Zone_Allowed"] /
            report["Games"]
        ).round(2)

        report = report.reset_index().rename(
            columns={"defteam": "Defense"}
        )

        show_table(
            report.sort_values(
                "TDs Allowed/Game",
                ascending=False
            )
        )

        st.caption(
            "Historical rushing and receiving "
            "touchdowns allowed by defense."
        )


    elif page == "Team Opportunity Share":

        st.header("Team Offensive Opportunity Share")

        teams = sorted(
            selected["posteam"].dropna().unique()
        )

        if not teams:

            st.warning("No team data available.")
            st.stop()

        team = st.selectbox(
            "Select Team",
            teams
        )

        team_plays = selected[
            selected["posteam"] == team
        ]

        total = team_plays["opportunity"].sum()

        rz_total = (
            team_plays["rz_opportunity"].sum()
        )

        share = team_plays.groupby(
            "player_id", as_index=False
        ).agg(
            Opportunities=("opportunity", "sum"),
            Red_Zone=("rz_opportunity", "sum"),
            Goal_Line_Carries=("goal_carry", "sum"),
            Touchdowns=("td", "sum")
        )

        share = share.merge(
            summary[[
                "player_id",
                "Player",
                "Position"
            ]],
            on="player_id",
            how="left"
        )

        share["Opportunity Share %"] = (
            share["Opportunities"] /
            max(total, 1) * 100
        ).round(1)

        share["Red Zone Share %"] = (
            share["Red_Zone"] /
            max(rz_total, 1) * 100
        ).round(1)

        show_table(
            share.drop(columns=["player_id"])
            .sort_values(
                "Opportunity Share %",
                ascending=False
            )
        )

        st.caption(
            "Shares use recorded carries and targets, "
            "not all offensive snaps."
        )


st.divider()

st.caption(
    "TD Edge Analytics | NFLverse public data | "
    "Historical research only. Historical scoring "
    "frequency is not a future probability."
)
