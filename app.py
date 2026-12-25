import json
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from common import CAT, NUM, RISK, add_features

st.set_page_config(page_title="RailPredict AI", page_icon="🚆", layout="wide")

ORANGE = "#FF7A1A"
COLORS = [ORANGE, "#3B82F6", "#8B5CF6", "#14B8A6", "#EAB308", "#EF4444"]
st.markdown("""<style>
.block-container{padding-top:2rem;max-width:100%}
h1{font-size:1.8rem!important} h3{font-size:1.05rem!important}
[data-testid="stSidebar"]{border-right:1px solid #1F2A3C}
[data-testid="stMetric"]{background:#111A2B;border:1px solid #1F2A3C;border-radius:12px;padding:14px}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:8px 10px;border-radius:8px}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#2A1B12;border-left:3px solid #FF7A1A}
</style>""", unsafe_allow_html=True)


def show(fig, where=st, height=320, key=None):
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", colorway=COLORS,
                      plot_bgcolor="rgba(0,0,0,0)", font_color="#AEB9CC",
                      margin=dict(l=8, r=8, t=36, b=8) if height < 100 else
                             dict(l=60, r=16, t=36, b=55))
    fig.update_xaxes(gridcolor="#1F2A3C", automargin=True)
    fig.update_yaxes(gridcolor="#1F2A3C", automargin=True)
    where.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})


def summary(d, key):
    g = d.groupby(key)[["journeys", "delayed", "minutes"]].sum().reset_index()
    g["Delayed %"] = g.delayed / g.journeys * 100
    g["On time %"] = 100 - g["Delayed %"]
    g["Average delay (min)"] = g.minutes / g.journeys
    return g


@st.cache_resource
def models():
    return {n: joblib.load(f"{n}.pkl") for n in ["delay", "risk", "duration"]}


@st.cache_data
def data():
    with open("options.json") as f, open("results.json") as g:
        return json.load(f), json.load(g), pd.read_csv("analytics.csv"), pd.read_csv("sample.csv")


options, results, agg, sample = data()
st.sidebar.title("🚆 RailPredict AI")
page = st.sidebar.radio("Menu", ["Home", "Predict", "Analytics",
                                 "Model Performance", "Data Explorer"])
st.sidebar.caption("Student project. Not official railway information.")
st.title("Executive Overview" if page == "Home" else page)

if page == "Home":
    year = st.selectbox("Period", ["All years"] + sorted(agg.year.unique().tolist()))
    d = agg if year == "All years" else agg[agg.year == year]
    m = summary(d, "month")
    total = d.journeys.sum()
    late = d.delayed.sum() / total * 100
    cards = [("Total journeys", f"{total:,}", "journeys"),
             ("Delayed", f"{late:.1f}%", "Delayed %"),
             ("On time", f"{100 - late:.1f}%", "On time %"),
             ("Average delay", f"{d.minutes.sum() / total:.1f} min", "Average delay (min)")]
    for col, (label, value, y), color in zip(st.columns(4), cards, COLORS):
        with col.container(border=True):
            st.metric(label, value)
            spark = px.line(m, x="month", y=y)
            spark.update_traces(line_color=color)
            spark.update_xaxes(visible=False)
            spark.update_yaxes(visible=False)
            show(spark, height=70, key=label)

    main, side = st.columns([3, 1])
    peak = m.loc[m["Average delay (min)"].idxmax()]
    zones = summary(d, "zone").sort_values("Delayed %")
    trains = summary(d, "train_type").sort_values("Delayed %")
    zones["code"] = zones.zone.str.extract(r"\((.+)\)", expand=False)
    name = pd.Timestamp(2000, int(peak.month), 1).month_name()
    with main.container(border=True):
        st.subheader("Average delay by month")
        fig = px.area(m, x="month", y="Average delay (min)", markers=True)
        fig.update_traces(line_color=ORANGE, fillcolor="rgba(255,122,26,0.15)")
        fig.add_annotation(x=peak.month, y=peak["Average delay (min)"], text=f"Peak: {name}")
        fig.update_xaxes(title="Month", dtick=1)
        show(fig, height=340)
    with side.container(border=True):
        st.subheader("✨ Key insights")
        st.markdown(f"**{name}** has the highest average delay, "
                    f"**{peak['Average delay (min)']:.0f} min**.")
        st.markdown(f"**Most delayed zone:** {zones.iloc[-1].zone}, "
                    f"{zones.iloc[-1]['Delayed %']:.0f}%")
        st.markdown(f"**Most punctual train:** {trains.iloc[0].train_type}, "
                    f"{trains.iloc[0]['On time %']:.0f}% on time")

    a, b, c = st.columns(3)
    with a.container(border=True):
        st.subheader("Most delayed zones")
        fig = px.bar(zones.tail(6), x="Delayed %", y="code", orientation="h",
                     hover_name="zone")
        fig.update_traces(marker_color=ORANGE)
        fig.update_yaxes(title=None)
        show(fig)
    with b.container(border=True):
        st.subheader("Journeys by train type")
        t = trains.sort_values("journeys", ascending=False)
        top = t.head(5)[["train_type", "journeys"]]
        top.loc[len(top) + 100] = ["Others", t.journeys.iloc[5:].sum()]
        show(px.pie(top, names="train_type", values="journeys", hole=0.65))
    with c.container(border=True):
        st.subheader("Zone performance")
        st.dataframe(zones[["code", "On time %", "Average delay (min)"]].round(1)
                     .rename(columns={"code": "Zone", "Average delay (min)": "Delay (min)"}),
                     hide_index=True, height=320)

elif page == "Predict":
    row = dict(options["defaults"])
    with st.form("journey"):
        a, b = st.columns(2)
        for c in [c for c in CAT if c != "season"]:
            row[c] = a.selectbox(c.replace("_", " ").title(), options["choices"][c])
        date = b.date_input("Journey date")
        row["departure_hour"] = b.slider("Departure hour", 0, 23, 9)
        row["distance_km"] = b.number_input("Distance (km)", 50, 3000, 550)
        row["scheduled_travel_hours"] = b.number_input("Scheduled hours", 1.0, 50.0, 10.0)
        row["num_scheduled_stops"] = b.number_input("Stops", 1, 34, 12)
        row["route_historical_ontime_pct"] = b.slider("Route on-time history (%)", 30, 95, 63)
        row["is_festival_season"] = int(b.checkbox("Festival season"))
        go = st.form_submit_button("Predict", type="primary")
    if go:
        row.update(month=date.month, day_of_week=date.weekday(),
                   is_weekend=int(date.weekday() >= 5),
                   season=options["season"][str(date.month)],
                   is_peak_hour=options["peak"][str(row["departure_hour"])])
        row["is_monsoon_season"] = int(row["season"] == "Monsoon")
        X = add_features(pd.DataFrame([row]))[CAT + NUM]
        m = models()
        chance = m["delay"].predict_proba(X)[0, 1]
        minutes = max(0, m["duration"].predict(X)[0])
        risk = m["risk"].predict_proba(X)[0]
        x, y, z = st.columns(3)
        x.metric("Chance of delay", f"{chance:.0%}")
        y.metric("Expected delay", f"{minutes:.0f} min")
        z.metric("Risk level", RISK[risk.argmax()])
        show(px.bar(x=RISK, y=risk, labels={"x": "Risk", "y": "Probability"}))
        st.caption("Three separate models, so results may not always agree. "
                   "Unlisted settings use typical values.")

elif page == "Analytics":
    d = agg
    for col, name in zip(st.columns(4), ["year", "season", "zone", "train_type"]):
        picked = col.multiselect(name.replace("_", " ").title(), sorted(agg[name].unique()))
        if picked:
            d = d[d[name].isin(picked)]
    if d.empty:
        st.info("No journeys match these filters.")
        st.stop()
    tabs = st.tabs(["Delay trends", "Seasons", "Train performance", "Railway zones"])
    for tab, key in zip(tabs, ["month", "season", "train_type", "zone"]):
        g = d.groupby(key)[["journeys", "delayed", "minutes"]].sum().reset_index()
        g["Delayed %"] = g.delayed / g.journeys * 100
        g["Average delay (min)"] = g.minutes / g.journeys
        for col, y in zip(tab.columns(2), ["Delayed %", "Average delay (min)"]):
            draw = px.line if key == "month" else px.bar
            show(draw(g, x=key, y=y, title=y, color_discrete_sequence=[ORANGE]), col)

elif page == "Model Performance":
    st.write(f"Trained on {results['train_rows']:,} sampled journeys from 2018–2022, "
             "model chosen on 2023, scores shown for 2024.")
    for task, title, metric in [("delay", "Delay classification", "F1"),
                                ("risk", "Risk classification (macro average)", "F1"),
                                ("duration", "Delay duration", "RMSE")]:
        st.subheader(title)
        t = pd.DataFrame(results[task])
        st.dataframe(t.round(4), hide_index=True)
        show(px.bar(t, x="Model", y=metric, color_discrete_sequence=[ORANGE]), key=task)
        st.success(f"Selected: {results['best'][task]}")
        if task in results["confusion"]:
            names = RISK if task == "risk" else ["On time", "Delayed"]
            show(px.imshow(results["confusion"][task], x=names, y=names,
                                      text_auto=True, color_continuous_scale="Oranges",
                           labels={"x": "Predicted", "y": "Actual"}), key=task + "cm")
    st.info("Delay accuracy without route on-time history: "
            f"{results['accuracy_without_route_history']:.1%}")

else:
    with st.expander("Data quality: missing values (%)"):
        st.dataframe(pd.Series(results["eda"]["missing_pct"], name="Missing %"))
    cols = st.multiselect("Columns", sample.columns.tolist(), sample.columns.tolist()[:12])
    zone = st.selectbox("Zone", ["All"] + options["choices"]["zone"])
    view = sample if zone == "All" else sample[sample.zone == zone]
    st.caption(f"{len(view):,} rows from a random sample of 5,000")
    st.dataframe(view[cols], hide_index=True)
    st.download_button("Download CSV", view[cols].to_csv(index=False), "journeys.csv")