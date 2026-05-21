"""
load_synthetic_data.py
──────────────────────
Loads synthetic_bookings.csv into your Django Ticket table.

Run from project root:
    python load_synthetic_data.py
"""

import os
import django
import sys

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'capstone.settings')
django.setup()

import pandas as pd
import secrets
from datetime import datetime
from flight.models import Ticket, Flight, Passenger, Place, User

CSV_PATH = "Data/synthetic_bookings.csv"

print("Loading synthetic_bookings.csv...")
df = pd.read_csv(CSV_PATH)
print(f"  {len(df)} rows found.\n")

# Get a default user (superuser or first user)
user = User.objects.filter(is_superuser=True).first()
if not user:
    user = User.objects.first()
if not user:
    print("❌ No users found in DB. Please create a superuser first:")
    print("   python manage.py createsuperuser")
    sys.exit(1)

print(f"  Assigning all bookings to user: {user.username}\n")

created = 0
skipped = 0

for i, row in df.iterrows():
    try:
        # Find matching flight
        origin = Place.objects.filter(code=row['origin']).first()
        destination = Place.objects.filter(code=row['destination']).first()
        if not origin or not destination:
            skipped += 1
            continue

        flight = Flight.objects.filter(
            origin=origin,
            destination=destination
        ).first()
        if not flight:
            skipped += 1
            continue

        # Create a dummy passenger
        passenger = Passenger.objects.create(
            first_name=f"Passenger{i+1}",
            last_name="Synthetic",
            gender="male" if i % 2 == 0 else "female"
        )

        # Parse dates
        depart_date = datetime.strptime(row['depart_date'], "%Y-%m-%d").date()
        booking_date = datetime.strptime(row['booking_date'], "%Y-%m-%d")

        # Create ticket
        ticket = Ticket.objects.create(
            user=user,
            ref_no=secrets.token_hex(3).upper(),
            flight=flight,
            flight_ddate=depart_date,
            flight_adate=depart_date,
            seat_class=row['seat_class'],
            flight_fare=float(row['fare_per_person']),
            other_charges=300.0,
            total_fare=float(row['total_fare']),
            booking_date=booking_date,
            mobile="+91 9000000000",
            email="synthetic@example.com",
            status=row['status'],
            coupon_discount=0.0,
        )
        ticket.passengers.add(passenger)
        ticket.save()
        created += 1

        if created % 100 == 0:
            print(f"  ✅ {created} bookings loaded...")

    except Exception as e:
        skipped += 1
        continue

print(f"\n✅ Done! {created} bookings added to DB. {skipped} skipped.")
print("Now open /dashboard/ to see your charts populated!")