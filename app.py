
import streamlit as st
import pandas as pd
import requests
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
    border-radius: 12px;
    border: 1px solid #64748b;
}
</style>
""", unsafe_allow_html=True)

st.title("🏈 TD EDGE ANALYTICS")
st.caption("NFL Touchdown Intelligence | Version 2.0")

@st.cache_data(ttl=3600, show_spinner=False)
def load_nfl_data(season):
    url = (
        "https://github.com/nflverse/nflverse-data/"
        "releases/download/stats_player/"
        f"stats_player_week_{season}.parquet"
    )

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    df = pd.read_parquet(BytesIO(response.content))

    required = [
        "player_id",
        "player_display_name",
        "position",
        "team",
        "week",
        "season_type",
        "rushing_tds",
        "receiving_tds",
        "carries",
        "targets",
        "receptions",
        "rushing_yards",
        "receiving_yards"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            "Missing data columns: " + ", ".join(missing)
        )

    df = df[df["season_type"] == "REG"].copy()

    df = df[
        df["position"].isin(["QB", "RB", "WR", "TE", "FB"])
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


st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "Player Analytics",
        "Recent Performance",
        "ATD Calculator",
        "Red Zone Report",
        "Defensive Matchups",
        "Injury Impact",
        "Historical Backtesting",
        "Performance Tracker"
    ]
)

st.sidebar.divider()

year = datetime.now().year

season = st.sidebar.selectbox(
    "NFL Season",
    list(range(year, 2019, -1))
)

if st.sidebar.button("Refresh NFL Data"):
    load_nfl_data.clear()

st.sidebar.caption("Data source: NFLverse")
st.sidebar.caption("No paid APIs connected.")

if page == "ATD Calculator":

    st.header("Touchdown Probability Calculator")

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
        "Manually entered probabilities are not "
        "validated predictions."
    )

    st.stop()

pending_pages = [
    "Red Zone Report",
    "Defensive Matchups",
    "Injury Impact",
    "Historical Backtesting",
    "Performance Tracker"
]

if page in pending_pages:
    st.header(page)
    st.info("This module is not connected yet.")
    st.stop()

try:
    with st.spinner("Downloading NFL statistics..."):
        df = load_nfl_data(season)

except Exception as error:
    st.error("Unable to load NFL data.")
    st.code(str(error))
    st.info(
        "Try selecting an earlier NFL season "
        "or clicking Refresh NFL Data."
    )
    st.stop()

if df.empty:
    st.warning("No regular season data available.")
    st.stop()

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

    a.metric("Players", df["player_id"].nunique())
    b.metric("Teams", df["team"].nunique())
    c.metric("Latest Week", int(df["week"].max()))
    d.metric("Data Status", "Connected")

    st.success(
        "Historical NFL player statistics loaded."
    )

    st.subheader("Season Touchdown Statistics")

    positions = st.multiselect(
        "Positions",
        ["QB", "RB", "WR", "TE", "FB"],
        default=["RB", "WR", "TE"]
    )

    filtered = summary[
        summary["Position"].isin(positions)
    ]

    st.dataframe(
        filtered.drop(columns=["player_id"])
        .sort_values("Touchdowns", ascending=False),
        hide_index=True,
        use_container_width=True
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
        "Search for an NFL player",
        options=list(labels.keys()),
        format_func=lambda x: labels[x]
    )

    player = df[
        df["player_id"] == player_id
    ].sort_values("week")

    recent = player.tail(5)

    st.subheader(labels[player_id])

    a, b, c, d = st.columns(4)

    a.metric("Recorded Games", len(player))
    b.metric("Total TDs", int(player["touchdowns"].sum()))
    c.metric(
        "Historical TD Frequency",
        f'{player["scored_td"].mean() * 100:.1f}%'
    )
    d.metric(
        "Last 5 Games TD Frequency",
        f'{recent["scored_td"].mean() * 100:.1f}%'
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

    st.subheader("Game-by-Game Statistics")

    st.dataframe(
        player[[
            "week",
            "team",
            "carries",
            "targets",
            "receptions",
            "rushing_yards",
            "receiving_yards",
            "touchdowns"
        ]].sort_values("week", ascending=False),
        hide_index=True,
        use_container_width=True
    )

elif page == "Recent Performance":

    st.header("Recent NFL Player Performance")

    games = st.slider(
        "Most Recent Recorded Games",
        3, 10, 5
    )

    position = st.multiselect(
        "Position Filter",
        ["QB", "RB", "WR", "TE", "FB"],
        default=["RB", "WR", "TE"]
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
        Avg_Opportunities=("opportunities", "mean")
    )

    trends["TD Frequency %"] = (
        trends["TD_Games"] /
        trends["Games"] * 100
    ).round(1)

    trends["Avg_Opportunities"] = (
        trends["Avg_Opportunities"].round(1)
    )

    trends = trends[
        trends["Position"].isin(position)
    ]

    st.dataframe(
        trends.drop(columns=["player_id"])
        .sort_values(
            "Avg_Opportunities",
            ascending=False
        ),
        hide_index=True,
        use_container_width=True
    )

st.divider()

st.caption(
    "Source: NFLverse public weekly player statistics. "
    "Touchdowns include rushing and receiving scores only. "
    "Recorded games may exclude some appearances. "
    "Historical touchdown frequency is not a future "
    "touchdown probability."
)
