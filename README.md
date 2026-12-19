# econ3916-flight-delays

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
- Calibration: predicted probabilities match actual delay rates up to about 40% (under 20%:
  14.2% predicted, 13.3% actual; 20-40%: 26.8% predicted, 27.5% actual). Above 40% they are
  rougher (40-60%: 44.0% predicted, 51.2% actual), so a high number means "high risk", not an
  exact percentage.
- At a 30% cutoff the model flags 15% of test flights (1,469 of 9,512). Of those, 38.6% were
  really late (21% of all flights are late), and it catches 28.3% of the late flights.

## Limitations
Trained on one winter month, so it may not hold in summer or holiday seasons. It uses the
schedule only, not weather or real-time conditions, and it says nothing about cancelled flights.
The train/test split is random, not by date, so flights from the same day appear in both sets
and the test AUC may be somewhat optimistic for future days.

## Method details
- Random seed 42 for the 50,000-flight sample, the train/test split, the cross-validation folds, the random forest and the bootstrap.
- The 50 busiest airports are counted by origin in the full January file, before any rows are dropped, and applied to both origin and destination.
- Departure hour is the scheduled departure time (CRSDepTime) divided by 100, rounded down.
- Rows with a missing target or feature are dropped, which leaves the 47,556 flights.
- Both models use the same inputs: categories turned into 0/1 columns, with the first category of each dropped.
- Random forest: 300 trees, at least 5 flights per leaf.
- The 95% intervals come from 2,000 bootstrap resamples of the 9,512 test flights (percentile method).
- The 21% delay rate is the share of late flights among the 47,556 landed flights in the sample.

## Files
- `Econ_3916_Final_Project.ipynb`: the notebook that builds every number above
- `app.py`: the Streamlit app
- `model.pkl`: the trained random forest
- `app_numbers.json`: the model's column names and the numbers shown in the app
- `requirements.txt`: packages for Streamlit Cloud

## Reproduce the results
1. Download the January 2026 file from the Bureau of Transportation Statistics
   (https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD, Reporting Carrier On-Time Performance,
   year 2026, month January, "Prezipped File").
2. Save the zip in a `data/` folder, named
   `On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2026_1.zip`.
3. Open `Econ_3916_Final_Project.ipynb` in Google Colab, upload the zip into `data/`, and choose
   Runtime > Run all. The test AUC for the random forest should be 0.669 (0.6686).

The notebook was run on Python 3.13 with pandas 2.2.3 and scikit-learn 1.6.1. The saved model
(`model.pkl`) was fitted with scikit-learn 1.6.1, so keep that version when loading it.

## Run the app locally
```
pip install -r requirements.txt
streamlit run app.py
```
