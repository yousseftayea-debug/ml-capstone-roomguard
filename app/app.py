"""RoomGuard: Streamlit app.

Run from the project folder:
    pip install -r requirements.txt
    streamlit run app/app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "model_meta.json"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# Plain-language labels for the dataset's codes
MEAL_LABELS = {"BB": "Bed & breakfast", "HB": "Half board", "FB": "Full board", "SC": "Room only"}
SEGMENT_LABELS = {"Online TA": "Online travel agent (Booking.com, Expedia...)",
                  "Offline TA/TO": "Offline travel agent / tour operator",
                  "Direct": "Direct (phone, website, walk-in)", "Groups": "Group booking",
                  "Corporate": "Corporate", "Complementary": "Complimentary stay",
                  "Aviation": "Airline crew", "Undefined": "Unknown"}
CHANNEL_LABELS = {"TA/TO": "Travel agent / tour operator", "Direct": "Direct",
                  "Corporate": "Corporate", "GDS": "Global distribution system", "Undefined": "Unknown"}
CUSTOMER_LABELS = {"Transient": "Individual guest", "Transient-Party": "Individual, linked to another booking",
                   "Group": "Part of a group", "Contract": "Contract / allotment"}


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Same business features as in the notebook (section 3)."""
    d = d.copy()
    d["total_nights"] = d["stays_in_weekend_nights"] + d["stays_in_week_nights"]
    d["total_guests"] = d["adults"] + d["children"].fillna(0) + d["babies"]
    d["has_kids"] = ((d["children"].fillna(0) + d["babies"]) > 0).astype(int)
    d["booking_value"] = d["adr"] * d["total_nights"]
    d["arrival_month_num"] = d["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    d["has_agent"] = d["agent"].notna().astype(int)
    d["has_company"] = d["company"].notna().astype(int)
    return d


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    return model, meta


def risk_band(p: float, threshold: float) -> str:
    if p >= threshold:
        return "High"
    if p >= threshold / 2:
        return "Medium"
    return "Low"


ACTIONS = {
    "High": "Contact the guest within 48 hours: reconfirm the stay and ask for a deposit or prepayment. "
            "Count this room as likely to free up when planning overbooking.",
    "Medium": "Send an automatic reconfirmation message one week before arrival.",
    "Low": "No action needed.",
}


def risk_signals(row: pd.Series) -> list[str]:
    """Simple, human-readable signals seen in this booking (patterns from the training data)."""
    signals = []
    if row["lead_time"] > 90:
        signals.append(f"Booked {int(row['lead_time'])} days before arrival: early bookings cancel more often.")
    if row["market_segment"] in ("Online TA", "Groups"):
        signals.append(f"Came through '{SEGMENT_LABELS.get(row['market_segment'], row['market_segment'])}', "
                       "a channel with a high cancellation rate.")
    if row["previous_cancellations"] > 0:
        signals.append(f"The guest cancelled {int(row['previous_cancellations'])} booking(s) before.")
    if row["total_of_special_requests"] == 0:
        signals.append("No special requests: guests who ask for something are usually committed to coming.")
    if row["is_repeated_guest"] == 1:
        signals.append("Returning guest: returning guests rarely cancel.")
    if row["market_segment"] == "Direct":
        signals.append("Booked directly with the hotel: direct bookings cancel less.")
    return signals or ["No strong warning signs in this booking."]


# ---------------------------------------------------------------- page
st.set_page_config(page_title="RoomGuard", page_icon="🏨", layout="wide")
st.title("🏨 RoomGuard")
st.subheader("Know which bookings will cancel, before the room is lost.")
st.caption("For hotel reservations and revenue teams: a cancellation-risk score for every booking, "
           "with the reason and the action to take.")

try:
    model, meta = load_model()
except FileNotFoundError:
    st.error("Model files not found. Put model.joblib and model_meta.json in the models/ folder "
             "(they are created by the last section of the notebook).")
    st.stop()

THRESHOLD = float(meta["threshold"])
cats = meta["categories"]

tab_one, tab_batch, tab_about = st.tabs(["Check one booking", "Score tomorrow's list (CSV)", "About"])

# ---------------------------------------------------------------- one booking
with tab_one:
    with st.form("booking"):
        st.markdown("#### Booking details")
        c1, c2, c3 = st.columns(3)
        with c1:
            hotel = st.selectbox("Hotel type", cats["hotel"])
            arrival_month = st.selectbox("Arrival month", MONTHS, index=6)
            lead_time = st.number_input("Days between booking and arrival", 0, 700, 120)
            weekend_nights = st.number_input("Weekend nights", 0, 20, 2)
            week_nights = st.number_input("Week nights", 0, 50, 3)
        with c2:
            adults = st.number_input("Adults", 0, 10, 2)
            children = st.number_input("Children", 0, 10, 0)
            babies = st.number_input("Babies", 0, 5, 0)
            adr = st.number_input("Price per night (€)", 0.0, 1000.0, 110.0, step=5.0)
            meal = st.selectbox("Meal plan", cats["meal"], format_func=lambda x: MEAL_LABELS.get(x, x))
            room = st.selectbox("Room type reserved", cats["reserved_room_type"])
        with c3:
            segment = st.selectbox("How was it booked?", cats["market_segment"],
                                   index=cats["market_segment"].index("Online TA") if "Online TA" in cats["market_segment"] else 0,
                                   format_func=lambda x: SEGMENT_LABELS.get(x, x))
            channel = st.selectbox("Distribution channel", cats["distribution_channel"],
                                   index=cats["distribution_channel"].index("TA/TO") if "TA/TO" in cats["distribution_channel"] else 0,
                                   format_func=lambda x: CHANNEL_LABELS.get(x, x))
            deposit = st.selectbox("Deposit", cats["deposit_type"])
            customer = st.selectbox("Customer type", cats["customer_type"],
                                    format_func=lambda x: CUSTOMER_LABELS.get(x, x))
            requests = st.number_input("Special requests (late check-out, sea view...)", 0, 5, 0)
        c4, c5, c6 = st.columns(3)
        with c4:
            repeated = st.checkbox("Returning guest")
            via_agent = st.checkbox("Booked through a travel agent", value=True)
        with c5:
            prev_cancel = st.number_input("Guest's previous cancellations", 0, 30, 0)
            via_company = st.checkbox("Booked by a company")
        with c6:
            prev_ok = st.number_input("Guest's previous completed stays", 0, 80, 0)
            waiting = st.number_input("Days on the waiting list", 0, 400, 0)
        submitted = st.form_submit_button("Check cancellation risk", type="primary")

    if submitted:
        if weekend_nights + week_nights == 0 or adults + children + babies == 0:
            st.warning("A booking needs at least one night and one guest.")
            st.stop()
        raw = pd.DataFrame([{
            "hotel": hotel, "lead_time": lead_time, "arrival_date_month": arrival_month,
            "stays_in_weekend_nights": weekend_nights, "stays_in_week_nights": week_nights,
            "adults": adults, "children": float(children), "babies": babies, "meal": meal,
            "market_segment": segment, "distribution_channel": channel,
            "is_repeated_guest": int(repeated), "previous_cancellations": prev_cancel,
            "previous_bookings_not_canceled": prev_ok, "reserved_room_type": room,
            "deposit_type": deposit, "agent": 1.0 if via_agent else np.nan,
            "company": 1.0 if via_company else np.nan, "days_in_waiting_list": waiting,
            "customer_type": customer, "adr": adr, "total_of_special_requests": requests,
        }])
        X = add_features(raw)[meta["numeric_features"] + meta["categorical_features"]]
        p = float(model.predict_proba(X)[0, 1])
        band = risk_band(p, THRESHOLD)
        value = float(X["booking_value"].iloc[0])

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Cancellation risk", f"{p:.0%}")
        m2.metric("Booking value", f"€{value:,.0f}")
        m3.metric("Expected loss if we do nothing", f"€{p * value:,.0f}")
        box = {"High": st.error, "Medium": st.warning, "Low": st.success}[band]
        box(f"**{band} risk.** {ACTIONS[band]}")
        st.markdown("**What we see in this booking:**")
        for s in risk_signals(X.iloc[0]):
            st.markdown(f"- {s}")
        st.caption(f"High risk = {THRESHOLD:.0%} or more. This threshold was chosen to maximise the hotel's "
                   "net value in our tests, not set by default.")

# ---------------------------------------------------------------- batch
with tab_batch:
    st.markdown("Upload a CSV export of upcoming bookings with the same columns as the training data "
                "(`hotel_bookings.csv` format). RoomGuard ranks them so your team knows who to call first.")
    sample_path = ROOT / "data" / "sample_bookings.csv"
    if sample_path.exists():
        st.download_button("Download an example file", sample_path.read_bytes(),
                           "sample_bookings.csv", "text/csv")
    file = st.file_uploader("Bookings CSV", type="csv")
    if file is not None:
        raw = pd.read_csv(file)
        needed = ["hotel", "lead_time", "arrival_date_month", "stays_in_weekend_nights", "stays_in_week_nights",
                  "adults", "children", "babies", "meal", "market_segment", "distribution_channel",
                  "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
                  "reserved_room_type", "deposit_type", "agent", "company", "days_in_waiting_list",
                  "customer_type", "adr", "total_of_special_requests"]
        missing = [c for c in needed if c not in raw.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
            st.stop()
        if "meal" in raw:
            raw["meal"] = raw["meal"].replace("Undefined", "SC")
        X = add_features(raw)[meta["numeric_features"] + meta["categorical_features"]]
        proba = model.predict_proba(X)[:, 1]
        out = raw.copy()
        out.insert(0, "risk", (proba * 100).round(0).astype(int))
        out.insert(1, "risk_band", [risk_band(p, THRESHOLD) for p in proba])
        out.insert(2, "action", out["risk_band"].map(ACTIONS))
        out.insert(3, "expected_loss_eur", (proba * X["booking_value"]).round(0))
        out = out.sort_values("risk", ascending=False)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Bookings", len(out))
        k2.metric("High risk (call first)", int((out["risk_band"] == "High").sum()))
        k3.metric("Expected cancellations", f"{proba.sum():.0f}")
        k4.metric("Revenue at risk", f"€{(proba * X['booking_value']).sum():,.0f}")
        st.dataframe(out[["risk", "risk_band", "expected_loss_eur", "action", "hotel", "lead_time",
                          "market_segment", "deposit_type", "adr"]], use_container_width=True, hide_index=True)
        st.download_button("Download the ranked list", out.to_csv(index=False).encode(),
                           "roomguard_ranked_bookings.csv", "text/csv")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
**What it does.** RoomGuard scores each booking's chance of being cancelled and turns it into an action:
call, send a reconfirmation, or do nothing.

**Data.** 119,390 real bookings from two hotels in Portugal, 2015-2017
(Hotel Booking Demand, Antonio, Almeida & Nunes, *Data in Brief*, 2019; CC BY 4.0). Prices are in euros.

**Model.** A tuned gradient-boosting classifier inside a scikit-learn pipeline, chosen against a baseline,
logistic regression, a decision tree and a random forest with 5-fold cross-validation.
On bookings it never saw: ROC-AUC **{meta['test_roc_auc']}**, it catches **{meta['test_recall']:.0%}**
of cancellations, and **{meta['test_precision']:.0%}** of the bookings it flags really cancel.

**Main limitation.** The data comes from Portuguese hotels, not Egyptian ones. In a pilot, RoomGuard is
retrained on the hotel's own booking history before it is used. Scores support staff decisions; they never
cancel or charge a guest automatically.
""")
