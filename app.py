import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Will My Flight Be Delayed?", layout="wide")
st.title("Will My Flight Be Delayed?")
st.markdown("The chance that a U.S. domestic flight arrives 15+ minutes late, from its schedule alone, "
            "for an airline operations center deciding which connecting passengers to rebook.")

@st.cache_resource
def load():
    return joblib.load("model.pkl"), json.load(open("app_numbers.json"))

model, nums = load()
columns = nums["columns"]

def options(prefix):
    """The choices for one category, read from the model's 0/1 column names."""
    return sorted(c[len(prefix):] for c in columns if c.startswith(prefix))

# Inputs: one control per feature
st.sidebar.header("Flight")
airline = st.sidebar.selectbox("Airline", options("Reporting_Airline_"))
origin = st.sidebar.selectbox("Origin airport", options("Origin_"))
dest = st.sidebar.selectbox("Destination airport", options("Dest_"))
day = st.sidebar.selectbox("Day of week", options("DayOfWeek_"))
hour = st.sidebar.slider("Scheduled departure hour", 5, 23, 17)
distance = st.sidebar.slider("Distance (miles)", 50, 3000, 800)

def make_row(hour):
    """One flight as the model's columns: the numbers, plus a 1 in each chosen category's column."""
    row = pd.DataFrame(0, index=[0], columns=columns)
    row["dep_hour"] = hour
    row["Distance"] = distance
    for col in [f"Reporting_Airline_{airline}", f"Origin_{origin}", f"Dest_{dest}", f"DayOfWeek_{day}"]:
        if col in row.columns:
            row[col] = 1
    return row

prob = model.predict_proba(make_row(hour))[0, 1]
st.metric("Chance of a 15+ minute delay", f"{prob:.0%}")
st.caption("On held-out flights the model's probabilities were close to the true delay rate up to about 40%, "
           "and rougher above that. The model ranks delays only modestly (test AUC 0.669, 95% interval "
           "0.656 to 0.682): it uses the schedule only, not weather or congestion on the day.")

# A chart that moves with the inputs: the chance of a delay at every departure hour
hours = np.arange(5, 24)
probs = [model.predict_proba(make_row(h))[0, 1] for h in hours]
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(hours, 100 * np.array(probs), "o-", color="navy")
ax.axvline(hour, color="firebrick", linestyle="--", label="your departure hour")
ax.set_xlabel("scheduled departure hour")
ax.set_ylabel("chance of a delay (%)")
ax.set_title("Later departures are more likely to be delayed")
ax.legend()
st.pyplot(fig)
