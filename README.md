# RoomGuard · Know which bookings will cancel, before the room is lost

RoomGuard helps hotel reservations and revenue teams protect revenue from cancellations by predicting which bookings will be cancelled, so they can reconfirm, ask for a deposit, or overbook safely.

**Student:** Youssef Taya · ML Capstone "From Data to Business" · DotPy Academy · December 2026

**App:** https://roomguard-egypt.streamlit.app (live, try a booking or upload `data/sample_bookings.csv`)

## The problem

Cancelled bookings leave rooms empty. Hotel cancellation rates range from 18% to 42% depending on the booking channel (D-EDGE, 2024), and Egypt welcomed nearly 19 million tourists in 2025 (Ministry of Tourism and Antiquities, via the State Information Service). Small independent hotels usually handle cancellations with a flat overbooking rule or by phoning everyone.

## Data

- **Hotel Booking Demand** (Antonio, Almeida & Nunes, *Data in Brief* 22, 2019): https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
- Licence: CC BY 4.0. Real bookings from two hotels in Portugal, July 2015 to August 2017.
- 119,390 rows × 32 columns; 86,637 rows after removing duplicates and impossible rows.
- The dataset is not stored in this repository: add it as input on Kaggle, or download `hotel_bookings.csv` from the link above.

## Approach

1. Data audit with 10 checks and a decision log (duplicates, missing values, impossible values, outliers, leakage).
2. Six leaky columns removed (`reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `required_car_parking_spaces`, `country`).
3. Business features: booking value, total nights, total guests, families, season, agent and company flags.
4. One scikit-learn `Pipeline` + `ColumnTransformer`; stratified 80/20 split; 5-fold cross-validation.
5. Dummy baseline, Logistic Regression, Decision Tree, Random Forest and Gradient Boosting compared; Gradient Boosting tuned with `RandomizedSearchCV`.
6. Decision threshold (0.35) chosen by money on out-of-fold predictions, not by default.
7. K-Means booking segments as an extra business insight.

## Results (17,328 unseen test bookings)

| Metric | Value |
|---|---|
| ROC-AUC | 0.821 |
| Recall (cancellations caught) | 85.4% |
| Precision (flagged bookings that really cancel) | 44.1% |

| Policy | Guests contacted | Net value (EUR, illustrative assumptions) |
|---|---|---|
| Do nothing | 0 | 0 |
| Contact every booking | 17,328 | 422,858 |
| **RoomGuard (flagged only)** | **9,285** | **476,920** |

Assumptions: EUR 2 per contact, 30% of a cancelled booking's value recovered when flagged, 5% risk of losing a wrongly flagged guest. Replace them with a client's own numbers.

**Limitations:** two Portuguese hotels from 2015-2017, not Egyptian data; no booking ID; weaker recall on direct and offline-agent bookings. In a pilot, the pipeline is retrained on the hotel's own booking history.

## Repository structure

```
ml-capstone-roomguard/
├── data/
│   └── sample_bookings.csv      # 30 unseen test bookings to demo the app's CSV upload
├── notebooks/
│   └── project.ipynb            # audit, pre-processing, modelling, evaluation
├── models/
│   ├── model.joblib             # the full fitted Pipeline
│   └── model_meta.json          # threshold, feature lists, categories, test metrics
├── app/
│   └── app.py                   # Streamlit app
├── reports/
│   ├── Youssef_Taya_Research_Report.pdf
│   ├── Youssef_Taya_Business_Report.pdf
│   ├── Youssef_Taya_Technical_Report.pdf
│   └── Youssef_Taya_Pitch.pdf
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

- Python 3.11 or newer. The model was trained with scikit-learn 1.6.1, pandas 2.3.3 and numpy 2.1.3 (pinned in `requirements.txt` so the saved pipeline loads correctly).
- To retrain: open `notebooks/project.ipynb` on Kaggle, add the "Hotel booking demand" dataset as input and run all cells (about 5 minutes on CPU). `random_state = 42` everywhere.

## Credits

Data: Nuno Antonio, Ana de Almeida, Luis Nunes, "Hotel booking demand datasets", *Data in Brief* 22 (2019) 41-49, CC BY 4.0. Market research was assisted by an AI research tool and checked by the author.
