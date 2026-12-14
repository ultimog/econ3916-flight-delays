# econ3916-flight-delays
# Will My Flight Be Delayed?

Predicts the chance that a U.S. domestic flight arrives 15+ minutes late, using only its schedule:
airline, origin, destination, day of the week, departure hour and distance.

- Live app (Streamlit): https://econ3916-flight-delays-3pqdoh4bwxfvujnzugvits.streamlit.app
- Video walkthrough: https://youtu.be/v9dWvYiYZsg

ECON 3916, Applied Machine Learning for Economists, Northeastern University, Fall 2026.

## Data
Bureau of Transportation Statistics, Reporting Carrier On-Time Performance, January 2026
(544,003 flights, 20.8% delayed). I used a random sample of 50,000 flights. Cancelled and
diverted flights have no arrival delay, so they were dropped (47,556 flights left). The 50
busiest airports are kept, and all others are grouped as "Other".

## Method
- Target: ArrDel15 (1 if the flight arrived 15+ minutes late).
- Features: airline, origin, destination, day of week, scheduled departure hour, distance.
  Day of the month was left out: it mostly captures single storm days and would not carry over
  to other months.
- 80/20 train/test split, stratified on the target.
- Compared logistic regression (with StandardScaler) and a random forest using 5-fold
  cross-validated ROC AUC.

## Results
| Model | CV AUC (SD) | Test AUC [95% CI] |
|---|---|---|
| Logistic regression | 0.6411 (0.0073) | 0.6470 [0.6337, 0.6610] |
| Random forest | 0.6671 (0.0072) | 0.6686 [0.6558, 0.6819] |

- The random forest ranks delays modestly better than chance: most delay causes (weather,
  congestion on the day) are not in the schedule.
- Departure hour matters most (permutation importance 0.0497): delays build up during the
  day. Then come Southwest (0.0171) and Chicago O'Hare as origin (0.0139) or destination (0.0101).
- Calibration: predicted probabilities match actual delay rates up to about 40%; above
  that the model overstates the risk.

## Limitations
Trained on one winter month, so it may not hold in summer or holiday seasons. It uses the
schedule only, not weather or real-time conditions, and it says nothing about cancelled flights.

## Files
- `app.py`: the Streamlit app
- `model.pkl`: the trained random forest
- `app_numbers.json`: the model's column names and the numbers shown in the app
- `requirements.txt`: packages for Streamlit Cloud

## Run locally
pip install -r requirements.txt
streamlit run app.py
