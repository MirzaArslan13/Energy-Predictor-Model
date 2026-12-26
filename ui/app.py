"""Streamlit UI. It only talks to the API — no model inside.

Local:   streamlit run ui/app.py          (API must run on http://localhost:8000)
Cloud:   set API_URL in Streamlit Cloud -> App settings -> Secrets:   API_URL = "https://your-api.onrender.com"
"""
import calendar
import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Smart Electricity Bill Predictor", page_icon="⚡", layout="wide")


def get_api_url() -> str:
    url = os.getenv("API_URL")
    if not url:
        try:
            url = st.secrets["API_URL"]
        except Exception:
            url = "http://localhost:8000"
    return url.rstrip("/")


API = get_api_url()

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg,#0f172a,#1d4ed8); color:#fff; padding:28px 32px; border-radius:18px; margin-bottom:22px;}
.hero h1 {margin:0; font-size:2rem;} .hero p {margin:6px 0 0; opacity:.85;}
.card {border-radius:16px; padding:20px 22px; border:1px solid #e5e7eb; background:#fff; box-shadow:0 2px 10px rgba(15,23,42,.06);}
.card .label {font-size:.85rem; color:#6b7280; text-transform:uppercase; letter-spacing:.04em;}
.card .value {font-size:2.1rem; font-weight:700; color:#0f172a; margin-top:4px;}
.card .sub {font-size:.85rem; color:#6b7280; margin-top:2px;}
.tip-high {background:#fef2f2; border-left:6px solid #dc2626; padding:16px 20px; border-radius:10px; color:#7f1d1d;}
.tip-medium {background:#fffbeb; border-left:6px solid #d97706; padding:16px 20px; border-radius:10px; color:#78350f;}
.tip-ok {background:#f0fdf4; border-left:6px solid #16a34a; padding:16px 20px; border-radius:10px; color:#14532d;}
</style>
<div class="hero"><h1>⚡ Smart Electricity Usage &amp; Bill Predictor</h1>
<p>Ghar ki usage enter karein — model next month ke estimated units aur bill predict karega.</p></div>
""",
    unsafe_allow_html=True,
)

# ---------- sidebar: API + model status ----------
with st.sidebar:
    st.header("Settings")
    rate = st.number_input("Demo rate (Rs per unit)", 1.0, 200.0, 40.0, 1.0,
                           help="Demo value. Real bill mein slabs, taxes aur fixed charges hote hain.")
    st.caption("Estimated Bill = Predicted Units × Rate. Exact government bill nahi.")
    st.divider()
    st.subheader("Backend status")
    try:
        mi = requests.get(f"{API}/model", timeout=60).json()
        m = mi["metrics"][mi["best_model"]]
        st.success("API online")
        st.write(f"Model: **{mi['best_model']}**  \nMAE: **{m['MAE']:.2f}** kWh/day  \nR²: **{m['R2']:.2f}**")
        st.caption(f"Trained: {mi.get('trained_at')}")
    except Exception:
        st.error("API offline / waking up. Free server 30–60 sec le sakta hai — page refresh karein.")

tab_predict, tab_monitor = st.tabs(["🔮 Predict", "📊 Monitoring"])

months = list(calendar.month_name)[1:]
with tab_predict:
    with st.form("usage"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("❄️ Cooling & heating")
            ac_hours = st.slider("AC hours / day", 0.0, 24.0, 6.0, 0.5)
            geyser_hours = st.slider("Geyser / water heater hours / day", 0.0, 6.0, 0.5, 0.25)
        with c2:
            st.subheader("💡 Fans, lights, TV")
            fans = st.number_input("Fans (quantity)", 0, 20, 4)
            fan_hours = st.slider("Fan hours / day (each)", 0.0, 24.0, 10.0, 0.5)
            lights = st.number_input("Lights (quantity)", 0, 40, 8)
            light_hours = st.slider("Light hours / day (each)", 0.0, 24.0, 6.0, 0.5)
            tv_hours = st.slider("TV hours / day", 0.0, 24.0, 4.0, 0.5)
        with c3:
            st.subheader("🏠 Other")
            fridges = st.number_input("Fridges / freezers", 0, 5, 1)
            washer_loads = st.number_input("Washing machine loads / week", 0, 30, 4)
            kitchen_hours = st.slider("Oven / microwave / kettle hours / day", 0.0, 6.0, 1.0, 0.25)
            family = st.number_input("Family members", 1, 20, 5)
            prev_month_units = st.number_input("Previous month units", 0, 3000, 350)
            next_month = st.selectbox("Predict for month", months, index=pd.Timestamp.today().month % 12)
        submitted = st.form_submit_button("⚡ Predict Bill", use_container_width=True, type="primary")

    if submitted:
        payload = dict(
            ac_hours=ac_hours, geyser_hours=geyser_hours, fans=int(fans), fan_hours=fan_hours,
            lights=int(lights), light_hours=light_hours, tv_hours=tv_hours, fridges=int(fridges),
            washer_loads=int(washer_loads), kitchen_hours=kitchen_hours, family=int(family),
            prev_month_units=float(prev_month_units), month=months.index(next_month) + 1, rate=rate,
        )
        try:
            with st.spinner("Predicting... (pehli request par server jaag raha ho sakta hai)"):
                r = requests.post(f"{API}/predict", json=payload, timeout=90)
            r.raise_for_status()
            res = r.json()
        except Exception as e:
            st.error(f"API se jawab nahi aaya: {e}")
            st.stop()

        st.markdown("### Result")
        chg = res["change_vs_prev_pct"]
        cards = [
            ("Estimated units", f"{res['estimated_units']:,.0f}", f"{res['daily_units']:.1f} units/day × {res['days_in_month']} days"),
            ("Estimated bill", f"Rs. {res['estimated_bill']:,.0f}", f"at Rs. {res['rate']:.0f}/unit (demo rate)"),
            ("vs previous month", f"{chg:+.0f}%" if chg is not None else "—", f"previous: {prev_month_units} units"),
            ("Per person", f"{res['units_per_person']:,.0f} units", f"{family} family members"),
        ]
        for col, (label, value, sub) in zip(st.columns(4), cards):
            col.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div>'
                         f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown(f'<div class="tip-{res["tip_level"]}"><b>{res["tip"]}</b></div>', unsafe_allow_html=True)
        with st.expander("Model ne kya input use kiya (explainability)"):
            st.dataframe(pd.DataFrame({"feature": list(res["features_used"]), "kWh/day": list(res["features_used"].values())}),
                         hide_index=True)

with tab_monitor:
    st.subheader("Live input vs training data")
    st.caption("Har prediction log hoti hai. Yahan live inputs ka average training data se compare hota hai (drift check).")
    if st.button("Refresh stats"):
        pass
    try:
        s = requests.get(f"{API}/stats", timeout=60).json()
        st.metric("Predictions logged", s["n_predictions"])
        st.write(f"Status: **{s['status']}**")
        if s["features"]:
            st.dataframe(pd.DataFrame(s["features"]), hide_index=True)
            st.caption("shift_in_std = (live mean − train mean) / train std. |shift| > 1 ⇒ drift flag.")
    except Exception:
        st.warning("Stats abhi available nahi (API offline).")

st.caption("Note: Model UCI ke aik ghar (France) ke data par train hua hai. Estimates indicative hain; bill exact nahi.")
