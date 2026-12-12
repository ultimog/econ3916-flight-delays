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

def options(prefix, first):
    """The choices for one category, read from the model's 0/1 column names.
    get_dummies(drop_first=True) dropped the first choice (it is the row of all 0s), so add it back."""
    return sorted([first] + [c[len(prefix):] for c in columns if c.startswith(prefix)])

# Full names for the BTS airline codes
airline_names = {"AA": "American", "AS": "Alaska", "B6": "JetBlue", "DL": "Delta", "F9": "Frontier",
                 "G4": "Allegiant", "MQ": "Envoy (American Eagle)", "NK": "Spirit",
                 "OH": "PSA (American Eagle)", "OO": "SkyWest", "UA": "United", "WN": "Southwest",
                 "YX": "Republic (Delta/United/American regional)"}

# Full names for the 50 busiest airports (all others were grouped as "Other")
airport_names = {
    "ATL": "Atlanta",
    "AUS": "Austin",
    "BNA": "Nashville",
    "BOS": "Boston",
    "BWI": "Baltimore",
    "CLE": "Cleveland",
    "CLT": "Charlotte",
    "CMH": "Columbus",
    "DAL": "Dallas Love Field",
    "DCA": "Washington Reagan",
    "DEN": "Denver",
    "DFW": "Dallas/Fort Worth",
    "DTW": "Detroit",
    "EWR": "Newark",
    "FLL": "Fort Lauderdale",
    "HNL": "Honolulu",
    "HOU": "Houston Hobby",
    "IAD": "Washington Dulles",
    "IAH": "Houston Bush",
    "IND": "Indianapolis",
    "JFK": "New York JFK",
    "LAS": "Las Vegas",
    "LAX": "Los Angeles",
    "LGA": "New York LaGuardia",
    "MCI": "Kansas City",
    "MCO": "Orlando",
    "MDW": "Chicago Midway",
    "MIA": "Miami",
    "MSP": "Minneapolis",
    "MSY": "New Orleans",
    "OAK": "Oakland",
    "ORD": "Chicago O'Hare",
    "PBI": "West Palm Beach",
    "PDX": "Portland",
    "PHL": "Philadelphia",
    "PHX": "Phoenix",
    "PIT": "Pittsburgh",
    "RDU": "Raleigh/Durham",
    "RSW": "Fort Myers",
    "SAN": "San Diego",
    "SAT": "San Antonio",
    "SEA": "Seattle",
    "SFO": "San Francisco",
    "SJC": "San Jose",
    "SJU": "San Juan",
    "SLC": "Salt Lake City",
    "SMF": "Sacramento",
    "SNA": "Santa Ana (Orange County)",
    "STL": "St. Louis",
    "TPA": "Tampa",
    "Other": "Any smaller airport",
}

# Inputs: one control per feature
st.sidebar.header("Flight")
airline = st.sidebar.selectbox("Airline", options("Reporting_Airline_", "AA"),
                               format_func=lambda code: f"{airline_names.get(code, code)} ({code})")
origin = st.sidebar.selectbox("Origin airport", options("Origin_", "ATL"),
                              format_func=lambda code: f"{airport_names.get(code, code)} ({code})")
dest = st.sidebar.selectbox("Destination airport", options("Dest_", "ATL"),
                            format_func=lambda code: f"{airport_names.get(code, code)} ({code})")
day = st.sidebar.selectbox("Day of week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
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
ax.set_xticks(range(5, 24, 2))   # whole hours, not 7.5
ax.set_ylabel("chance of a delay (%)")
ax.set_title("Later departures are more likely to be delayed")
ax.legend()
st.pyplot(fig)
