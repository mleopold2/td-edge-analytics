
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="TD Edge Analytics",
    page_icon="🏈",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #ffffff;
}
[data-testid="stMetric"] {
    background-color: #172033;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #293548;
}
</style>
""", unsafe_allow_html=True)

st.title("🏈 TD EDGE ANALYTICS")
st.caption("NFL Touchdown Intelligence Platform | Version 1.0")

st.sidebar.header("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "ATD Calculator",
        "Player Analytics",
        "Red Zone Report",
        "Defensive Matchups",
        "Injury Impact",
        "Historical Backtesting",
        "Performance Tracker"
    ]
)

st.sidebar.divider()
st.sidebar.header("Odds Settings")

min_odds, max_odds = st.sidebar.slider(
    "Target American Odds",
    min_value=100,
    max_value=1000,
    value=(250, 600),
    step=25
)

st.sidebar.success("Platform Online")
st.sidebar.caption("No paid services connected.")

if page == "Dashboard":

    st.header("NFL Touchdown Research Dashboard")

    a, b, c, d = st.columns(4)

    a.metric("NFL Teams", "32")
    b.metric("Minimum Odds", f"+{min_odds}")
    c.metric("Maximum Odds", f"+{max_odds}")
    d.metric("Data Status", "Pending")

    st.info(
        "Version 1.0: Website foundation. "
        "Live NFL data and prediction models "
        "will be connected in the next stages."
    )

    st.subheader("Platform Development")

    modules = pd.DataFrame({
        "Module": [
            "Website Dashboard",
            "Odds Calculator",
            "NFL Data Collection",
            "Player Usage Analysis",
            "Red Zone Analysis",
            "Defensive Matchups",
            "Injury Analysis",
            "Machine Learning",
            "Historical Backtesting",
            "Automatic Updates"
        ],
        "Status": [
            "Complete",
            "Complete",
            "Pending",
            "Pending",
            "Pending",
            "Pending",
            "Pending",
            "Pending",
            "Pending",
            "Pending"
        ]
    })

    st.dataframe(
        modules,
        use_container_width=True,
        hide_index=True
    )

elif page == "ATD Calculator":

    st.header("Anytime Touchdown Calculator")

    st.caption(
        "Research calculator using manually entered "
        "hypothetical probabilities."
    )

    player = st.text_input("Player Name")

    odds = st.number_input(
        "American Odds",
        min_value=100,
        max_value=10000,
        value=400,
        step=25
    )

    probability = st.slider(
        "Estimated Touchdown Probability (%)",
        min_value=0.0,
        max_value=100.0,
        value=25.0,
        step=0.5
    )

    implied = 100 / (odds + 100)
    estimated = probability / 100
    edge = estimated - implied
    ev = estimated * (odds / 100) - (1 - estimated)

    if player:
        st.subheader(player)

    a, b, c = st.columns(3)

    a.metric(
        "Break-Even Probability",
        f"{implied * 100:.2f}%"
    )

    b.metric(
        "Probability Difference",
        f"{edge * 100:+.2f} pp"
    )

    c.metric(
        "Hypothetical Expected Return",
        f"{ev * 100:+.2f}%"
    )

    chart = pd.DataFrame({
        "Probability (%)": [
            implied * 100,
            probability
        ]
    }, index=[
        "Break-Even Probability",
        "Entered Probability"
    ])

    st.bar_chart(chart)

    st.warning(
        "These calculations depend entirely on the "
        "accuracy of the probability entered. "
        "They are not validated predictions."
    )

elif page == "Player Analytics":

    st.header("Player Analytics")
    st.info("NFL player statistics will be connected here.")

elif page == "Red Zone Report":

    st.header("Red Zone Report")
    st.info("Red zone targets and carries will appear here.")

elif page == "Defensive Matchups":

    st.header("Defensive Matchups")
    st.info("Opponent defensive statistics will appear here.")

elif page == "Injury Impact":

    st.header("Injury Impact")
    st.info("Player availability and usage changes will appear here.")

elif page == "Historical Backtesting":

    st.header("Historical Backtesting")
    st.info("Historical model validation will appear here.")

elif page == "Performance Tracker":

    st.header("Performance Tracker")
    st.info("Historical prediction accuracy will appear here.")

st.divider()
st.caption(
    "TD Edge Analytics | NFL Statistical Research | "
    "No guaranteed outcomes."
)
