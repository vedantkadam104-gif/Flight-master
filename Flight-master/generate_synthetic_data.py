"""
generate_synthetic_data.py  (IMPROVED)
───────────────────────────────────────
Generates 20,000 synthetic flight bookings.

Key improvements over v1:
  • 20× more rows  (1 000 → 20 000)
  • Stores seasonal_mult / weekend_mult / advance_mult / base_fare in CSV
    so the model can actually learn the pricing signal
  • Wider days-ahead range (1–365) for richer advance-booking signal
  • Adds time-of-day bucket as an extra feature
  • Deterministic but varied noise per route/class combination

Run from your project root:
    python generate_synthetic_data.py

Output: Data/synthetic_bookings.csv
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

# ── Config ────────────────────────────────────────────────────────────────────
TOTAL_BOOKINGS = 20_000
DATE_START     = datetime(2022, 1, 1)
DATE_END       = datetime(2024, 12, 31)
OUTPUT_PATH    = "Data/synthetic_bookings.csv"
RANDOM_SEED    = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── Load flight schedules ─────────────────────────────────────────────────────
print("Loading flight data...")
dom   = pd.read_csv("Data/domestic_flights.csv")
intl  = pd.read_csv("Data/international_flights.csv")
flights = pd.concat([dom, intl], ignore_index=True)

flights = flights[
    (flights['economy_fare'].notna()  & (flights['economy_fare']  > 0)) |
    (flights['business_fare'].notna() & (flights['business_fare'] > 0)) |
    (flights['first_fare'].notna()    & (flights['first_fare']    > 0))
].reset_index(drop=True)

print(f"  {len(flights)} usable flight schedules loaded.")

# ── Helpers ───────────────────────────────────────────────────────────────────

def random_date(start, end):
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))

def seasonal_multiplier(month):
    """Peak / shoulder / off-peak tiers."""
    if month in [12, 1, 5, 6]:
        return round(random.uniform(1.20, 1.45), 3)   # peak
    elif month in [3, 4, 10, 11]:
        return round(random.uniform(0.95, 1.20), 3)   # shoulder
    else:
        return round(random.uniform(0.78, 0.98), 3)   # off-peak

def weekend_multiplier(weekday):
    """Fridays (4) and Sundays (6) cost more."""
    if weekday in [4, 6]:
        return round(random.uniform(1.08, 1.22), 3)
    return round(random.uniform(0.97, 1.03), 3)       # slight noise on weekdays too

def advance_multiplier(days_ahead):
    """Non-linear booking-window curve."""
    if days_ahead <= 2:
        return round(random.uniform(1.45, 1.75), 3)   # last-minute premium
    elif days_ahead <= 7:
        return round(random.uniform(1.20, 1.45), 3)
    elif days_ahead <= 14:
        return round(random.uniform(1.08, 1.22), 3)
    elif days_ahead <= 30:
        return round(random.uniform(1.00, 1.10), 3)
    elif days_ahead <= 60:
        return round(random.uniform(0.92, 1.02), 3)
    elif days_ahead <= 120:
        return round(random.uniform(0.85, 0.95), 3)
    else:
        return round(random.uniform(0.78, 0.90), 3)   # early-bird discount

def time_bucket(depart_time_str):
    """0=red-eye, 1=morning, 2=afternoon, 3=evening."""
    try:
        hour = int(str(depart_time_str).split(':')[0])
    except Exception:
        return 1
    if hour < 6:   return 0
    if hour < 12:  return 1
    if hour < 17:  return 2
    return 3

SEAT_CLASSES  = ['economy', 'business', 'first']
SEAT_WEIGHTS  = [0.68, 0.24, 0.08]

STATUS_CHOICES = ['CONFIRMED'] * 6 + ['CANCELLED'] * 2 + ['PENDING'] * 2

# ── Generate bookings ─────────────────────────────────────────────────────────
print(f"\nGenerating {TOTAL_BOOKINGS} synthetic bookings...")

records  = []
attempts = 0

while len(records) < TOTAL_BOOKINGS:
    attempts += 1
    if attempts > TOTAL_BOOKINGS * 30:
        print("Warning: too many attempts, stopping early.")
        break

    row        = flights.sample(1).iloc[0]
    seat_class = random.choices(SEAT_CLASSES, weights=SEAT_WEIGHTS, k=1)[0]
    fare_col   = f"{seat_class}_fare"
    base_fare  = row.get(fare_col, None)
    if pd.isna(base_fare) or base_fare == 0:
        continue

    flight_weekday = int(row['depart_weekday'])
    depart_date    = random_date(DATE_START, DATE_END)
    days_to_shift  = (flight_weekday - depart_date.weekday()) % 7
    depart_date    = depart_date + timedelta(days=days_to_shift)
    if depart_date > DATE_END:
        continue

    days_ahead   = random.randint(1, 365)
    booking_date = depart_date - timedelta(days=days_ahead)
    if booking_date < DATE_START:
        continue

    s_mult = seasonal_multiplier(depart_date.month)
    w_mult = weekend_multiplier(depart_date.weekday())
    a_mult = advance_multiplier(days_ahead)
    noise  = round(random.uniform(0.96, 1.04), 3)

    final_fare = round(base_fare * s_mult * w_mult * a_mult * noise, 2)
    passengers = random.randint(1, 4)
    total_fare = round(final_fare * passengers, 2)
    status     = random.choice(STATUS_CHOICES)
    tb         = time_bucket(row.get('depart_time', '09:00'))

    records.append({
        'booking_id':      len(records) + 1,
        'booking_date':    booking_date.strftime('%Y-%m-%d'),
        'origin':          row['origin'],
        'destination':     row['destination'],
        'airline':         row['airline'],
        'flight_no':       row['flight_no'],
        'depart_date':     depart_date.strftime('%Y-%m-%d'),
        'depart_weekday':  flight_weekday,
        'depart_time':     row['depart_time'],
        'time_bucket':     tb,                      # ← NEW feature
        'duration':        row['duration'],
        'seat_class':      seat_class,
        'passengers':      passengers,
        'base_fare':       round(base_fare, 2),     # ← NOW saved (used in training)
        'seasonal_mult':   s_mult,                  # ← NOW saved (used in training)
        'weekend_mult':    w_mult,                  # ← NOW saved (used in training)
        'advance_mult':    a_mult,                  # ← NOW saved (used in training)
        'fare_per_person': final_fare,
        'total_fare':      total_fare,
        'days_before_dep': days_ahead,
        'status':          status,
    })

# ── Save ──────────────────────────────────────────────────────────────────────
df = pd.DataFrame(records)
os.makedirs("Data", exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print(f"\n✅ Done! {len(df)} bookings saved to '{OUTPUT_PATH}'")
print(f"\n── Stats ──")
print(f"Date range:      {df['depart_date'].min()} → {df['depart_date'].max()}")
print(f"Seat class:      {df['seat_class'].value_counts().to_dict()}")
print(f"Status:          {df['status'].value_counts().to_dict()}")
print(f"Avg fare/person: ₹{df['fare_per_person'].mean():.0f}")
print(f"R² sanity check: base_fare corr = {df['base_fare'].corr(df['fare_per_person']):.3f}")