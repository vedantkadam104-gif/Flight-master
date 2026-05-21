from xml.parsers.expat import model

from django.shortcuts import render, HttpResponse, HttpResponseRedirect
from django.urls import reverse
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import authenticate, login, logout
from django.db.models.functions import TruncMonth
from datetime import datetime
import math
from django.utils.timezone import now
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO
import base64

from django.db.models import Count, Sum
from .models import *
from capstone.utils import render_to_pdf, createticket

from .constant import FEE
from flight.utils import createWeekDays, addPlaces, addDomesticFlights, addInternationalFlights

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
import os

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    if len(Week.objects.all()) == 0:
        createWeekDays()
    if len(Place.objects.all()) == 0:
        addPlaces()
    if len(Flight.objects.all()) == 0:
        print("Do you want to add flights in the Database? (y/n)")
        if input().lower() in ['y', 'yes']:
            addDomesticFlights()
            addInternationalFlights()
except:
    pass


# ── Helper ────────────────────────────────────────────────────────────────────
def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', transparent=True)
    buf.seek(0)
    encoded = base64.b64encode(buf.getvalue()).decode('utf-8')
    buf.close()
    plt.close(fig)
    return encoded


# ── ML paths ──────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'price_model.pkl')
CSV_PATH   = os.path.join(os.path.dirname(__file__), '..', 'Data', 'synthetic_bookings.csv')

# ── Feature list (must match generate_synthetic_data.py output) ───────────────
FEATURES = [
    'origin_enc',
    'dest_enc',
    'class_enc',
    'depart_weekday',
    'month',
    'is_weekend',
    'is_peak',
    'days_before',
    'duration_mins',
    'time_bucket',
    'base_fare',
    'seasonal_mult',
    'weekend_mult',
    'advance_mult',
]
# ── Module-level cache for comparison results ─────────────────────────────────
_comparison_cache: list | None = None


# ─────────────────────────────────────────────────────────────────────────────
# PRIMARY MODEL  (GradientBoosting — unchanged from original)
# ─────────────────────────────────────────────────────────────────────────────
def get_price_model():
    """Load cached GradientBoosting model or retrain from CSV."""

    if os.path.exists(MODEL_PATH) and os.path.exists(CSV_PATH):
        if os.path.getmtime(CSV_PATH) > os.path.getmtime(MODEL_PATH):
            os.remove(MODEL_PATH)

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)

    if not os.path.exists(CSV_PATH):
        return _train_from_db()

    print("Training ML model from synthetic_bookings.csv...")
    df = pd.read_csv(CSV_PATH)
    df = df[df['fare_per_person'] > 0].dropna(subset=['fare_per_person'])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    df['depart_date']  = pd.to_datetime(df['depart_date'])
    df['booking_date'] = pd.to_datetime(df['booking_date'])
    df['month']        = df['depart_date'].dt.month
    df['is_weekend']   = df['depart_date'].dt.weekday.isin([4, 6]).astype(int)
    df['is_peak']      = df['month'].isin([12, 1, 5, 6]).astype(int)
    df['days_before']  = df['days_before_dep'].clip(1, 365)

    def dur_to_mins(d):
        try:
            parts = str(d).split(':')
            return int(parts[0]) * 60 + int(parts[1])
        except Exception:
            return 120

    df['duration_mins'] = df['duration'].apply(dur_to_mins)

    for col in ['base_fare', 'seasonal_mult', 'weekend_mult', 'advance_mult']:
        if col not in df.columns:
            df[col] = df['fare_per_person'] if col == 'base_fare' else 1.0

    if 'time_bucket' not in df.columns:
        def _tb(t):
            try:
                h = int(str(t).split(':')[0])
                return 0 if h < 6 else (1 if h < 12 else (2 if h < 17 else 3))
            except Exception:
                return 1
        df['time_bucket'] = df['depart_time'].apply(_tb)

    le_o = LabelEncoder()
    le_d = LabelEncoder()
    le_c = LabelEncoder()
    df['origin_enc'] = le_o.fit_transform(df['origin'].astype(str))
    df['dest_enc']   = le_d.fit_transform(df['destination'].astype(str))
    df['class_enc']  = le_c.fit_transform(df['seat_class'].astype(str))

    X = df[FEATURES].values
    y = np.log1p(df['fare_per_person'].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = GradientBoostingRegressor(
    n_estimators=700,
    learning_rate=0.03,
    max_depth=4,
    subsample=0.9,
    min_samples_leaf=3,
    random_state=42
)
    model.fit(X_train, y_train)

    preds = np.expm1(model.predict(X_test))
    y_test_actual = np.expm1(y_test)
    mae = mean_absolute_error(y_test_actual, preds)
    r2 = r2_score(y_test_actual, preds)

    print(f"Model trained | MAE: {mae:.0f} | R2: {r2:.3f}")

    bundle = {
        'model':      model,
        'le_origin':  le_o,
        'le_dest':    le_d,
        'le_class':   le_c,
        'features':   FEATURES,
        'mae':        round(mae, 2),
        'r2':         round(r2, 3),
        'trained_on': 'synthetic_bookings.csv',
        'rows':       len(df),
        # expose encoders and split for comparison training
        '_X_train': X_train, '_X_test': X_test,
        '_y_train': y_train, '_y_test': y_test,
    }
    with open(MODEL_PATH, 'wb') as f:
        # don't pickle the raw arrays — keep file small
        pickle.dump({k: v for k, v in bundle.items() if not k.startswith('_')}, f)

    return bundle


def _train_from_db():
    flights = Flight.objects.select_related('origin', 'destination').prefetch_related('depart_day').all()
    rows = []
    for fl in flights:
        for day in fl.depart_day.all():
            dur = int(fl.duration.total_seconds() // 60) if fl.duration else 120
            for enc, fare in [(0, fl.economy_fare), (1, fl.business_fare), (2, fl.first_fare)]:
                if fare and fare > 0:
                    rows.append({'o': 0, 'd': 0, 'c': enc, 'wd': day.number, 'mo': 6,
                                 'iw': 1 if day.number in [4, 6] else 0,
                                 'ip': 0, 'db': 30, 'dur': dur, 'fare': fare})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    le_o = LabelEncoder(); le_d = LabelEncoder(); le_c = LabelEncoder()
    X = df[['o', 'd', 'c', 'wd', 'mo', 'iw', 'ip', 'db', 'dur']].values
    y = df['fare'].values
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    bundle = {'model': model, 'le_origin': le_o, 'le_dest': le_d, 'le_class': le_c,
              'features': ['o', 'd', 'c', 'wd', 'mo', 'iw', 'ip', 'db', 'dur'],
              'mae': 0, 'r2': 0, 'trained_on': 'db', 'rows': len(rows)}
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(bundle, f)
    return bundle


# ─────────────────────────────────────────────────────────────────────────────
# 3-MODEL COMPARISON  (Linear Regression · Random Forest · XGBoost)
# ─────────────────────────────────────────────────────────────────────────────
def get_model_comparison():
    """
    Train LR, RF, and XGBoost on the same feature set and return a list of
    comparison dicts.  Results are cached in-process after first call.

    Returns: list of {name, mae, r2, r2_pct, best}
    """
    global _comparison_cache
    if _comparison_cache is not None:
        return _comparison_cache

    if not os.path.exists(CSV_PATH):
        _comparison_cache = []
        return []

    try:
        df = pd.read_csv(CSV_PATH)
        df = df[df['fare_per_person'] > 0].dropna(subset=['fare_per_person'])

        df['depart_date'] = pd.to_datetime(df['depart_date'])
        df['month']       = df['depart_date'].dt.month
        df['is_weekend']  = df['depart_date'].dt.weekday.isin([4, 6]).astype(int)
        df['is_peak']     = df['month'].isin([12, 1, 5, 6]).astype(int)
        df['days_before'] = df['days_before_dep'].clip(1, 365)

        def dur_to_mins(d):
            try:
                parts = str(d).split(':')
                return int(parts[0]) * 60 + int(parts[1])
            except Exception:
                return 120

        df['duration_mins'] = df['duration'].apply(dur_to_mins)

        for col in ['base_fare', 'seasonal_mult', 'weekend_mult', 'advance_mult']:
            if col not in df.columns:
                df[col] = df['fare_per_person'] if col == 'base_fare' else 1.0

        if 'time_bucket' not in df.columns:
            def _tb(t):
                try:
                    h = int(str(t).split(':')[0])
                    return 0 if h < 6 else (1 if h < 12 else (2 if h < 17 else 3))
                except Exception:
                    return 1
            df['time_bucket'] = df['depart_time'].apply(_tb)

        le_o = LabelEncoder(); le_d = LabelEncoder(); le_c = LabelEncoder()
        df['origin_enc'] = le_o.fit_transform(df['origin'].astype(str))
        df['dest_enc']   = le_d.fit_transform(df['destination'].astype(str))
        df['class_enc']  = le_c.fit_transform(df['seat_class'].astype(str))

        X = df[FEATURES].values
        y = df['fare_per_person'].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        candidates = [
            ('Linear Regression', LinearRegression()),
            ('Random Forest',     RandomForestRegressor(
                                      n_estimators=200, max_depth=None,
                                      random_state=42, n_jobs=-1)),
            ('Gradient Boosting', GradientBoostingRegressor(
             n_estimators=700,
             learning_rate=0.03,
             max_depth=4,
             subsample=0.9,
             min_samples_leaf=3,
             random_state=42
)),
        ]
        if XGBOOST_AVAILABLE:
            candidates.append((
                'XGBoost',
                XGBRegressor(n_estimators=200, learning_rate=0.08,
                             max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, random_state=42,
                             verbosity=0, n_jobs=-1)
            ))

        results  = []
        best_mae = float('inf')
        best_name = ''

        for name, m in candidates:
            m.fit(X_train, y_train)
            preds = m.predict(X_test)
            mae   = round(float(mean_absolute_error(y_test, preds)), 0)
            r2    = round(float(r2_score(y_test, preds)), 4)
            results.append({
                'name':   name,
                'mae':    int(mae),
                'r2':     r2,
                'r2_pct': round(r2 * 100, 1),
                'best':   False,
            })
            if mae < best_mae:
                best_mae  = mae
                best_name = name

        for r in results:
            r['best'] = (r['name'] == best_name)

        _comparison_cache = results

    except Exception as exc:
        print(f"[ModelComparison] Failed: {exc}")
        _comparison_cache = []

    return _comparison_cache


# ── Existing Views ────────────────────────────────────────────────────────────

def index(request):
    min_date = f"{datetime.now().date().year}-{datetime.now().date().month}-{datetime.now().date().day}"
    max_date = f"{datetime.now().date().year if (datetime.now().date().month+3)<=12 else datetime.now().date().year+1}-{(datetime.now().date().month+3) if (datetime.now().date().month+3)<=12 else (datetime.now().date().month+3-12)}-{datetime.now().date().day}"
    if request.method == 'POST':
        origin = request.POST.get('Origin')
        destination = request.POST.get('Destination')
        depart_date = request.POST.get('DepartDate')
        seat = request.POST.get('SeatClass')
        trip_type = request.POST.get('TripType')
        if trip_type == '1':
            return render(request, 'flight/index.html', {
                'origin': origin, 'destination': destination,
                'depart_date': depart_date, 'seat': seat.lower(), 'trip_type': trip_type})
        elif trip_type == '2':
            return_date = request.POST.get('ReturnDate')
            return render(request, 'flight/index.html', {
                'min_date': min_date, 'max_date': max_date, 'origin': origin,
                'destination': destination, 'depart_date': depart_date,
                'seat': seat.lower(), 'trip_type': trip_type, 'return_date': return_date})
    else:
        return render(request, 'flight/index.html', {'min_date': min_date, 'max_date': max_date})


def login_view(request):
    if request.method == "POST":
        username = request.POST["username"]
        password = request.POST["password"]
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return HttpResponseRedirect(reverse("index"))
        else:
            return render(request, "flight/login.html", {"message": "Invalid username and/or password."})
    else:
        if request.user.is_authenticated:
            return HttpResponseRedirect(reverse('index'))
        return render(request, "flight/login.html")


def register_view(request):
    if request.method == "POST":
        fname = request.POST['firstname']; lname = request.POST['lastname']
        username = request.POST["username"]; email = request.POST["email"]
        password = request.POST["password"]; confirmation = request.POST["confirmation"]
        if password != confirmation:
            return render(request, "flight/register.html", {"message": "Passwords must match."})
        try:
            user = User.objects.create_user(username, email, password)
            user.first_name = fname; user.last_name = lname; user.save()
        except:
            return render(request, "flight/register.html", {"message": "Username already taken."})
        login(request, user)
        return HttpResponseRedirect(reverse("index"))
    return render(request, "flight/register.html")


def logout_view(request):
    logout(request)
    return HttpResponseRedirect(reverse("index"))


def query(request, q):
    places = Place.objects.all()
    q = q.lower()
    filters = [p for p in places if q in p.city.lower() or q in p.airport.lower()
               or q in p.code.lower() or q in p.country.lower()]
    return JsonResponse([{'code': p.code, 'city': p.city, 'country': p.country} for p in filters], safe=False)


@csrf_exempt
def flight(request):
    o_place = request.GET.get('Origin'); d_place = request.GET.get('Destination')
    trip_type = request.GET.get('TripType')
    depart_date = datetime.strptime(request.GET.get('DepartDate'), "%Y-%m-%d")
    return_date = None
    if trip_type == '2':
        return_date  = datetime.strptime(request.GET.get('ReturnDate'), "%Y-%m-%d")
        flightday2   = Week.objects.get(number=return_date.weekday())
        origin2      = Place.objects.get(code=d_place.upper())
        destination2 = Place.objects.get(code=o_place.upper())
    seat        = request.GET.get('SeatClass')
    flightday   = Week.objects.get(number=depart_date.weekday())
    destination = Place.objects.get(code=d_place.upper())
    origin      = Place.objects.get(code=o_place.upper())

    fare_field = {'economy': 'economy_fare', 'business': 'business_fare', 'first': 'first_fare'}[seat]
    flights = Flight.objects.filter(depart_day=flightday, origin=origin, destination=destination).exclude(**{fare_field: 0}).order_by(fare_field)
    try:
        max_price = getattr(flights.last(), fare_field)
        min_price = getattr(flights.first(), fare_field)
    except:
        max_price = 0; min_price = 0

    ctx = {
        'flights': flights, 'origin': origin, 'destination': destination,
        'seat': seat.capitalize(), 'trip_type': trip_type,
        'depart_date': depart_date, 'return_date': return_date,
        'max_price': math.ceil(max_price / 100) * 100,
        'min_price': math.floor(min_price / 100) * 100,
    }
    if trip_type == '2':
        flights2 = Flight.objects.filter(depart_day=flightday2, origin=origin2, destination=destination2).exclude(**{fare_field: 0}).order_by(fare_field)
        try:
            max_price2 = getattr(flights2.last(), fare_field)
            min_price2 = getattr(flights2.first(), fare_field)
        except:
            max_price2 = 0; min_price2 = 0
        ctx.update({'flights2': flights2, 'origin2': origin2, 'destination2': destination2,
                    'max_price2': math.ceil(max_price2 / 100) * 100,
                    'min_price2': math.floor(min_price2 / 100) * 100})
    return render(request, "flight/search.html", ctx)


def review(request):
    flight_1 = request.GET.get('flight1Id'); date1 = request.GET.get('flight1Date')
    seat = request.GET.get('seatClass'); round_trip = bool(request.GET.get('flight2Id'))
    if round_trip:
        flight_2 = request.GET.get('flight2Id'); date2 = request.GET.get('flight2Date')
    if not request.user.is_authenticated:
        return HttpResponseRedirect(reverse("login"))
    flight1 = Flight.objects.get(id=flight_1)
    d1 = [int(x) for x in date1.split('-')]
    flight1ddate = datetime(d1[2], d1[1], d1[0], flight1.depart_time.hour, flight1.depart_time.minute)
    flight1adate = flight1ddate + flight1.duration
    ctx = {'flight1': flight1, 'flight1ddate': flight1ddate, 'flight1adate': flight1adate, 'seat': seat, 'fee': FEE}
    if round_trip:
        flight2 = Flight.objects.get(id=flight_2)
        d2 = [int(x) for x in date2.split('-')]
        flight2ddate = datetime(d2[2], d2[1], d2[0], flight2.depart_time.hour, flight2.depart_time.minute)
        flight2adate = flight2ddate + flight2.duration
        ctx.update({'flight2': flight2, 'flight2ddate': flight2ddate, 'flight2adate': flight2adate})
    return render(request, "flight/book.html", ctx)


def book(request):
    if request.method != 'POST': return HttpResponse("Method must be post.")
    if not request.user.is_authenticated: return HttpResponseRedirect(reverse("login"))
    flight_1 = request.POST.get('flight1'); flight_1date = request.POST.get('flight1Date')
    flight_1class = request.POST.get('flight1Class'); f2 = bool(request.POST.get('flight2'))
    if f2:
        flight_2 = request.POST.get('flight2'); flight_2date = request.POST.get('flight2Date')
        flight_2class = request.POST.get('flight2Class')
    countrycode = request.POST['countryCode']; mobile = request.POST['mobile']; email = request.POST['email']
    flight1 = Flight.objects.get(id=flight_1)
    if f2: flight2 = Flight.objects.get(id=flight_2)
    passengerscount = request.POST['passengersCount']
    passengers = [Passenger.objects.create(
        first_name=request.POST[f'passenger{i}FName'],
        last_name=request.POST[f'passenger{i}LName'],
        gender=request.POST[f'passenger{i}Gender'].lower()
    ) for i in range(1, int(passengerscount) + 1)]
    coupon = request.POST.get('coupon')
    try:
        ticket1 = createticket(request.user, passengers, passengerscount, flight1, flight_1date, flight_1class, coupon, countrycode, email, mobile)
        if f2: ticket2 = createticket(request.user, passengers, passengerscount, flight2, flight_2date, flight_2class, coupon, countrycode, email, mobile)
        fare_map = {'Economy': 'economy_fare', 'Business': 'business_fare', 'First': 'first_fare'}
        f1_fare = getattr(flight1, fare_map[flight_1class]) * int(passengerscount)
        fare = f1_fare + (getattr(flight2, fare_map[flight_1class]) * int(passengerscount) if f2 else 0)
    except Exception as e:
        return HttpResponse(e)
    ctx = {'fare': fare + FEE, 'ticket': ticket1.id}
    if f2: ctx['ticket2'] = ticket2.id
    return render(request, "flight/payment.html", ctx)


def payment(request):
    if not request.user.is_authenticated: return HttpResponseRedirect(reverse('login'))
    if request.method != 'POST': return HttpResponse("Method must be post.")
    ticket_id = request.POST['ticket']; t2 = bool(request.POST.get('ticket2'))
    if t2: ticket2_id = request.POST['ticket2']
    try:
        ticket = Ticket.objects.get(id=ticket_id)
        ticket.status = 'CONFIRMED'; ticket.booking_date = datetime.now(); ticket.save()
        if t2:
            ticket2 = Ticket.objects.get(id=ticket2_id)
            ticket2.status = 'CONFIRMED'; ticket2.save()
            return render(request, 'flight/payment_process.html', {'ticket1': ticket, 'ticket2': ticket2})
        return render(request, 'flight/payment_process.html', {'ticket1': ticket, 'ticket2': ""})
    except Exception as e:
        return HttpResponse(e)


def ticket_data(request, ref):
    ticket = Ticket.objects.get(ref_no=ref)
    return JsonResponse({'ref': ticket.ref_no, 'from': ticket.flight.origin.code,
                         'to': ticket.flight.destination.code,
                         'flight_date': ticket.flight_ddate, 'status': ticket.status})


@csrf_exempt
def get_ticket(request):
    ref = request.GET.get("ref")
    ticket1 = Ticket.objects.get(ref_no=ref)
    pdf = render_to_pdf('flight/ticket.html', {'ticket1': ticket1, 'current_year': datetime.now().year})
    return HttpResponse(pdf, content_type='application/pdf')


def bookings(request):
    if not request.user.is_authenticated: return HttpResponseRedirect(reverse('login'))
    tickets = Ticket.objects.filter(user=request.user).order_by('-booking_date')
    return render(request, 'flight/bookings.html', {'page': 'bookings', 'tickets': tickets})


@csrf_exempt
def cancel_ticket(request):
    if request.method != 'POST': return HttpResponse("Method must be POST.")
    if not request.user.is_authenticated: return HttpResponse("User unauthorised")
    ref = request.POST['ref']
    try:
        ticket = Ticket.objects.get(ref_no=ref)
        if ticket.user != request.user:
            return JsonResponse({'success': False, 'error': "User unauthorised"})
        ticket.status = 'CANCELLED'; ticket.save()
        return JsonResponse({'success': True})
    except Exception as e:
        return JsonResponse({'success': False, 'error': str(e)})


def resume_booking(request):
    if request.method != 'POST': return HttpResponse("Method must be post.")
    if not request.user.is_authenticated: return HttpResponseRedirect(reverse("login"))
    ref = request.POST['ref']
    ticket = Ticket.objects.get(ref_no=ref)
    if ticket.user != request.user: return HttpResponse("User unauthorised")
    return render(request, "flight/payment.html", {'fare': ticket.total_fare, 'ticket': ticket.id})


def contact(request): return render(request, 'flight/contact.html')
def privacy_policy(request): return render(request, 'flight/privacy-policy.html')
def terms_and_conditions(request): return render(request, 'flight/terms.html')
def about_us(request): return render(request, 'flight/about.html')


# ── DASHBOARD ─────────────────────────────────────────────────────────────────

def dashboard(request):
    tickets = Ticket.objects.all()
    total_bookings = tickets.count()
    confirmed      = tickets.filter(status='CONFIRMED').count()
    cancelled      = tickets.filter(status='CANCELLED').count()
    pending        = tickets.filter(status='PENDING').count()
    total_revenue  = (tickets.filter(status='CONFIRMED').aggregate(t=Sum('total_fare'))['t'] or 0)
    total_revenue  = total_revenue / 100

    days      = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    day_counts = [0] * 7
    for t in tickets.filter(status='CONFIRMED'):
        if t.flight_ddate:
            day_counts[t.flight_ddate.weekday()] += 1

    fig1, ax1 = plt.subplots(figsize=(7, 3.5))
    ax1.bar(days, day_counts, color='#2563eb')
    chart_days = fig_to_base64(fig1)

    class_data   = tickets.values('seat_class').annotate(total=Count('id'))
    class_labels = [d['seat_class'].capitalize() for d in class_data]
    class_vals   = [d['total'] for d in class_data]
    fig2, ax2 = plt.subplots(figsize=(4.5, 4.5))
    ax2.pie(class_vals, labels=class_labels, autopct=lambda p: f'{p:.0f}%' if p > 5 else '')
    chart_class = fig_to_base64(fig2)

    route_data = (tickets.values('flight__origin__code', 'flight__destination__code')
                         .annotate(total=Count('id')).order_by('-total')[:10])
    route_labels = [f"{r['flight__origin__code']} → {r['flight__destination__code']}" for r in route_data]
    route_vals   = [r['total'] for r in route_data]
    fig3, ax3 = plt.subplots(figsize=(7, 3.5))
    ax3.barh(route_labels, route_vals, color='#7c3aed')
    chart_routes = fig_to_base64(fig3)

    today = now()
    monthly_rev = (tickets.filter(status='CONFIRMED', booking_date__year=today.year,
                                  booking_date__month__lte=today.month)
                          .annotate(month=TruncMonth('booking_date'))
                          .values('month').annotate(total=Sum('total_fare')).order_by('month'))
    month_labels = [m['month'].strftime('%b %Y') for m in monthly_rev]
    month_vals   = [round(m['total'] / 100000, 2) for m in monthly_rev]
    fig4, ax4 = plt.subplots(figsize=(7, 3.5))
    if month_vals:
        ax4.plot(month_labels, month_vals, color='#0891b2', linewidth=2.5, marker='o')
        ax4.fill_between(month_labels, month_vals, alpha=0.1, color='#0891b2')
    ax4.set_title('Revenue Over Time')
    ax4.set_ylabel('Revenue (₹ Lakhs)')
    chart_revenue = fig_to_base64(fig4)

    return render(request, 'flight/dashboard.html', {
        'page': 'dashboard',
        'total_bookings': total_bookings,
        'confirmed':      confirmed,
        'cancelled':      cancelled,
        'pending':        pending,
        'total_revenue':  round(total_revenue, 2),
        'chart_days':     chart_days,
        'chart_class':    chart_class,
        'chart_routes':   chart_routes,
        'chart_revenue':  chart_revenue,
    })


# ── PRICE PREDICTOR ───────────────────────────────────────────────────────────

def predict(request):

    places       = Place.objects.all().order_by('city')
    seat_classes = ['Economy', 'Business', 'First']
    months = [
        (1, 'January'),  (2, 'February'), (3, 'March'),
        (4, 'April'),    (5, 'May'),      (6, 'June'),
        (7, 'July'),     (8, 'August'),   (9, 'September'),
        (10, 'October'), (11, 'November'), (12, 'December'),
    ]

    predicted_price = None
    error           = None
    form_data       = {}
    model_info      = {}

    # ── Load primary model info (for MAE/R² display) ──────────────────────────
    try:
        bundle = get_price_model()
        if bundle:
            model_info = {
                'trained_on': bundle.get('trained_on', '?'),
                'rows':       bundle.get('rows', 0),
                'mae':        bundle.get('mae', 0),
                'r2':         bundle.get('r2', 0),
            }
    except Exception:
        pass

    # ── 3-model comparison (cached after first call) ──────────────────────────
    comparison = get_model_comparison()
    best_model_name = next((m['name'] for m in comparison if m['best']), 'Gradient Boosting')

    # ── Handle POST prediction ────────────────────────────────────────────────
    if request.method == 'POST':

        origin_code = request.POST.get('origin')
        dest_code   = request.POST.get('destination')
        travel_date = request.POST.get('travel_date')
        seat_class  = request.POST.get('seat_class')
        days_before = int(request.POST.get('days_before', 30))

        travel_dt = datetime.strptime(travel_date, "%Y-%m-%d")
        day_i     = travel_dt.weekday()
        month_i   = travel_dt.month

        form_data = {
            'origin':      origin_code,
            'destination': dest_code,
            'travel_date': travel_date,
            'seat_class':  seat_class,
            'days_before': days_before,
        }

        try:
            bundle = get_price_model()
            if not bundle:
                error = "Not enough data to train the model."
            else:
                model = bundle['model']
                le_o  = bundle['le_origin']
                le_d  = bundle['le_dest']
                le_c  = bundle['le_class']

                origin_obj = Place.objects.get(code=origin_code)
                dest_obj   = Place.objects.get(code=dest_code)

                sample_flight = Flight.objects.filter(
                    origin=origin_obj, destination=dest_obj
                ).first()

                duration_mins = (
                    int(sample_flight.duration.total_seconds() // 60)
                    if sample_flight and sample_flight.duration else 120
                )

                base_fare = 0.0
                if sample_flight:
                    fare_map = {
                        'economy':  sample_flight.economy_fare,
                        'business': sample_flight.business_fare,
                        'first':    sample_flight.first_fare,
                    }
                    base_fare = fare_map.get(seat_class.lower(), 0.0) or 0.0

                time_bucket = 1
                if sample_flight and sample_flight.depart_time:
                    h = sample_flight.depart_time.hour
                    time_bucket = 0 if h < 6 else (1 if h < 12 else (2 if h < 17 else 3))

                days_before_clipped = max(1, min(days_before, 365))

                if days_before_clipped <= 2:    advance_mult = 1.60
                elif days_before_clipped <= 7:  advance_mult = 1.32
                elif days_before_clipped <= 14: advance_mult = 1.15
                elif days_before_clipped <= 30: advance_mult = 1.05
                elif days_before_clipped <= 60: advance_mult = 0.97
                elif days_before_clipped <= 120: advance_mult = 0.90
                else:                           advance_mult = 0.84

                if month_i in [12, 1, 5, 6]:       seasonal_mult = 1.30
                elif month_i in [3, 4, 10, 11]:     seasonal_mult = 1.07
                else:                               seasonal_mult = 0.88

                weekend_mult = 1.15 if day_i in [4, 6] else 1.00
                is_weekend   = 1 if day_i in [4, 6] else 0
                is_peak      = 1 if month_i in [12, 1, 5, 6] else 0

                origin_str = origin_obj.city
                dest_str   = dest_obj.city

                try:    o_enc = le_o.transform([origin_str])[0]
                except: o_enc = 0
                try:    d_enc = le_d.transform([dest_str])[0]
                except: d_enc = 0
                try:    c_enc = le_c.transform([seat_class.lower()])[0]
                except: c_enc = 0

           # ✅ FIXED (14 features - advance_mult added)
            features = np.array([[
           o_enc, d_enc, c_enc,
           day_i, month_i,
           is_weekend, is_peak,
           days_before_clipped,
           duration_mins,
           time_bucket,
           base_fare,
           seasonal_mult,
           weekend_mult,
           advance_mult        # ← this was missing
]])

            expected_n = len(bundle.get('features', features[0]))
            if features.shape[1] != expected_n:
               features = features[:, :expected_n]

            predicted_price = round(float(np.expm1(model.predict(features)[0])), 2)  # always runs

        except Place.DoesNotExist:
            error = "Invalid origin or destination code."
        except Exception as e:
            error = f"Prediction failed: {str(e)}"

    return render(request, 'flight/predict.html', {
        'page':            'predict',
        'places':          places,
        'seat_classes':    seat_classes,
        'months':          months,
        'predicted_price': predicted_price,
        'error':           error,
        'form_data':       form_data,
        'model_info':      model_info,
        # ── NEW: comparison table data ──────────────────────────────────────
        'comparison':      comparison,
        'best_model_name': best_model_name,
    })
