"""Synthetic UPI dataset generator (Version 2).

100% synthetic. Patterns are *inspired by* publicly described UPI fraud typologies
(NPCI / RBI fraud advisories) but no real data is used.

Outputs (in data/):
  transactions.csv      ~10k txns, columns exactly as in the project spec
  upi.db                SQLite: transactions, devices, merchants tables
  fraud_patterns.csv    ground truth pattern per fraud txn (for evaluation ONLY;
                        tools/agents must never read this file)
  test_cases.json       15 hand-written cases with expected outcomes

Run:  python data/generate_data.py
"""
import json
import math
import random
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import networkx as nx
import pandas as pd

SEED = 42
rng = random.Random(SEED)
DATA_DIR = Path(__file__).parent

START = datetime(2026, 10, 25)
DAYS = 30
END = START + timedelta(days=DAYS)
TARGET_TOTAL = 10_000
N_USERS = 400

CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Pune",
          "Kolkata", "Ahmedabad", "Jaipur", "Lucknow", "Nagpur", "Goa"]
APPS = ["PhonePe", "GPay", "Paytm", "BHIM", "AmazonPay"]
NORMAL_CATS = ["grocery", "food", "fuel", "utilities", "pharmacy", "fashion",
               "travel", "education", "entertainment"]

# Day weights: mild festival bump around Dhanteras (Nov 6) / Diwali (Nov 8)
DAY_W = [1.0] * DAYS
for _d in range(11, 15):  # Nov 5..8
    DAY_W[_d] = 1.5
# Hour weights: quiet at night, busy evenings
HOUR_W = [0.15, 0.08, 0.05, 0.05, 0.08, 0.2, 0.6, 1.2, 2, 2.5, 2.5, 2.5,
          3, 2.5, 2.2, 2.2, 2.5, 3, 3.5, 3.5, 3, 2, 1, 0.5]


def T(day, hh=0, mm=0, ss=0, month=11):
    return datetime(2026, month, day, hh, mm, ss)


# --------------------------------------------------------------------------
# World: merchants, devices, users
# --------------------------------------------------------------------------
MERCH_SPEC = {"grocery": 15, "food": 15, "fuel": 6, "utilities": 6, "pharmacy": 6,
              "fashion": 8, "travel": 6, "education": 3, "entertainment": 5,
              "electronics": 5, "jewellery": 4, "gaming": 2}
merchants, MERCH_BY_CAT = {}, defaultdict(list)
_i = 1
for _cat, _n in MERCH_SPEC.items():
    for _ in range(_n):
        mid = f"MERCH_{_i:03d}"
        merchants[mid] = dict(category=_cat, registered_at=START - timedelta(days=rng.randint(300, 2500)),
                              city=rng.choice(CITIES))
        MERCH_BY_CAT[_cat].append(mid)
        _i += 1
# Fraud "burner" merchants: each is registered 1-6 days BEFORE its first use (see burner()).
NEW_MERCH_CATS = ["gaming", "electronics", "jewellery", "crypto_exchange"]
merchants["MERCH_H01"] = dict(category="healthcare", registered_at=START - timedelta(days=1800), city="Chennai")
_burner_n = [0]


def burner(ts, cat=None):
    """Create a brand-new merchant registered 1-6 days before `ts`."""
    _burner_n[0] += 1
    mid = f"MERCH_B{_burner_n[0]:03d}"
    merchants[mid] = dict(category=cat or rng.choice(NEW_MERCH_CATS),
                          registered_at=ts - timedelta(days=rng.randint(1, 6)), city=rng.choice(CITIES))
    return mid


devices = {}          # device_id -> registered_at
_dev_n = [0]


def new_device(registered_at):
    _dev_n[0] += 1
    did = f"DEVICE_{_dev_n[0]:03d}"
    devices[did] = registered_at
    return did


POOL = [f"USER_{i:03d}" for i in range(1, N_USERS + 1)]
USERS, BASE = {}, {}


def make_user(uid, home=None, base=None, cats=None):
    home = home or rng.choice(CITIES)
    base = base or round(rng.lognormvariate(math.log(600), 0.7))
    cats = cats or rng.sample(NORMAL_CATS, rng.randint(3, 5))
    dev = new_device(START - timedelta(days=rng.randint(40, 800)))
    favs = [rng.choice(MERCH_BY_CAT[cats[k % len(cats)]]) for k in range(3)]
    favs = list(dict.fromkeys(favs))
    favs += rng.sample([p for p in POOL if p != uid], rng.randint(2, 4))
    u = dict(id=uid, home=home, base=base, cats=cats, dev=dev, favs=favs,
             app=rng.choice(APPS), swap=None)
    USERS[uid] = u
    BASE[uid] = base
    return u


# --------------------------------------------------------------------------
# Transaction record store
# --------------------------------------------------------------------------
RECS = []


def add(ts, sender, device, receiver, rtype, cat, amount, app, city,
        label="legit", pattern=None, tag=None):
    RECS.append(dict(timestamp=ts, sender_id=sender, sender_device_id=device,
                     receiver_id=receiver, receiver_type=rtype, merchant_category=cat,
                     amount_inr=max(10, int(round(amount))), upi_app=app,
                     location_city=city, label=label, pattern=pattern, tag=tag))


def pay(ts, u, rid, amount, device=None, city=None, label="legit", pattern=None, tag=None):
    if rid in merchants:
        rtype, cat = "merchant", merchants[rid]["category"]
    else:
        rtype, cat = "person", "p2p"
    add(ts, u["id"], device or u["dev"], rid, rtype, cat, amount, u["app"],
        city or u["home"], label, pattern, tag)


def sample_ts(lo, hi):
    while True:
        d = rng.choices(range(DAYS), weights=DAY_W)[0]
        h = rng.choices(range(24), weights=HOUR_W)[0]
        ts = START + timedelta(days=d, hours=h, minutes=rng.randrange(60), seconds=rng.randrange(60))
        if lo <= ts < hi:
            return ts


def gen_normal(u, n, lo=START, hi=END):
    for _ in range(n):
        ts = sample_ts(lo, hi)
        r = rng.random()
        if r < 0.72:
            rid = rng.choice(u["favs"])
        elif r < 0.94:
            rid = rng.choice(MERCH_BY_CAT[rng.choice(u["cats"])])
        elif r < 0.97:
            rid = rng.choice(POOL)                       # random P2P
        else:
            rid = rng.choice([m for m in merchants if not m.startswith("MERCH_B")])  # any category
        amt = rng.lognormvariate(math.log(u["base"]), 0.55)
        if rid not in merchants:
            amt *= 1.5
        if ts.hour < 6:
            amt = min(amt, u["base"])                    # legit night spends are small
        dev = u["dev"]
        if u["swap"] and ts >= u["swap"][0]:
            dev = u["swap"][1]
        city = u["home"] if rng.random() > 0.03 else rng.choice(CITIES)
        pay(ts, u, rid, amt, device=dev, city=city)


# --------------------------------------------------------------------------
# 1) Scenario users reserved (900+) are built later; first: normal population
# --------------------------------------------------------------------------
for uid in POOL:
    make_user(uid)
# ~3% of users replace their phone mid-window (legit new-device noise)
for uid in rng.sample(POOL, 12):
    ts = START + timedelta(days=rng.randint(8, 24), hours=rng.randint(8, 20))
    USERS[uid]["swap"] = (ts, new_device(ts))

# --------------------------------------------------------------------------
# 2) Fraud injection (5 patterns)
# --------------------------------------------------------------------------
def rand_new_person():
    return f"USER_{rng.randint(1001, 1099)}"   # random burner payees, kept out of the hand-written cases' ID ranges


def pick_victim():
    return USERS[rng.choice(POOL)]


# Pattern 1: velocity burst - 5+ txns within ~10 mins, amounts rising
for _ in range(5):
    u = pick_victim()
    t0 = START + timedelta(days=rng.randint(3, 28), hours=rng.randint(9, 22), minutes=rng.randint(0, 59))
    amt = u["base"] * rng.uniform(0.8, 1.5)
    BURSTMERCH = [burner(t0), burner(t0)]
    for k in range(rng.randint(6, 8)):
        pay(t0 + timedelta(seconds=k * rng.randint(45, 80)), u,
            rng.choice(BURSTMERCH + [rand_new_person()]), amt,
            label="fraud", pattern="velocity_burst")
        amt *= rng.uniform(1.4, 1.7)

# Pattern 2: new device + high-value first txn (>3x average)
for _ in range(18):
    u = pick_victim()
    t0 = START + timedelta(days=rng.randint(3, 29), hours=rng.randint(8, 22), minutes=rng.randint(0, 59))
    dev = new_device(t0 - timedelta(minutes=rng.randint(2, 40)))
    pay(t0, u, rand_new_person(), u["base"] * rng.uniform(5, 12) + 3000, device=dev,
        label="fraud", pattern="new_device_high_value")

# Pattern 3a: mule FAN-OUT rings, modelled with NetworkX (mule -> many new beneficiaries)
BENEFICIARIES = [f"USER_{i}" for i in range(601, 613)]
FANOUT_MULES = [f"USER_{i}" for i in range(401, 405)]
ring = nx.DiGraph()
for m in FANOUT_MULES:
    BASE[m] = 1500
    for b in rng.sample(BENEFICIARIES, 8):
        ring.add_edge(m, b)
ring_devices = [new_device(START + timedelta(days=rng.randint(10, 20))) for _ in range(2)]
for k, m in enumerate(FANOUT_MULES):
    t0 = START + timedelta(days=rng.randint(10, 27), hours=rng.randint(9, 21), minutes=rng.randint(0, 59))
    dev = ring_devices[k // 2]                      # two mules share one device
    devices[dev] = min(devices[dev], t0 - timedelta(days=2))
    mu = dict(id=m, dev=dev, home=rng.choice(CITIES), app=rng.choice(APPS))
    victim = pick_victim()
    pay(t0 - timedelta(minutes=rng.randint(10, 25)), victim, m, rng.randint(40000, 90000),
        label="fraud", pattern="mule_fan_out_inbound")
    t = t0
    for b in ring.successors(m):
        t += timedelta(seconds=rng.randint(60, 200))
        pay(t, mu, b, rng.randint(4000, 9000), label="fraud", pattern="mule_fan_out")

# Pattern 3b: mule FAN-IN (many senders -> one receiver)
FANIN_RECEIVERS = [f"USER_{i}" for i in range(411, 415)]
for r in FANIN_RECEIVERS:
    t0 = START + timedelta(days=rng.randint(5, 27), hours=rng.randint(9, 21), minutes=rng.randint(0, 59))
    for s in rng.sample(POOL, rng.randint(8, 10)):
        pay(t0 + timedelta(seconds=rng.randint(0, 1800)), USERS[s], r, rng.randint(2000, 15000),
            label="fraud", pattern="mule_fan_in")

# Pattern 4: odd-hour high-value txn to a NEW merchant category
for _ in range(22):
    u = pick_victim()
    t0 = START + timedelta(days=rng.randint(2, 29), hours=rng.randint(2, 3), minutes=rng.randint(0, 59))
    cat = rng.choice([c for c in NEW_MERCH_CATS if c not in u["cats"]])
    pay(t0, u, burner(t0, cat), rng.randint(12000, 80000), label="fraud", pattern="odd_hour_merchant")

# Pattern 5: account takeover - new device + city change + immediate high value
for _ in range(12):
    u = pick_victim()
    t0 = START + timedelta(days=rng.randint(3, 29), hours=rng.randint(8, 22), minutes=rng.randint(0, 59))
    dev = new_device(t0 - timedelta(minutes=rng.randint(1, 8)))
    city = rng.choice([c for c in CITIES if c != u["home"]])
    for k in range(rng.randint(2, 3)):
        pay(t0 + timedelta(minutes=k * rng.randint(1, 3)), u, rand_new_person(),
            max(20000, u["base"] * rng.uniform(15, 40)) * (1 if k == 0 else 0.7),
            device=dev, city=city, label="fraud", pattern="account_takeover")

n_fraud_so_far = len(RECS)

# --------------------------------------------------------------------------
# 3) Normal population (fills up to ~10k including the scenario users below)
# --------------------------------------------------------------------------
SCENARIO_BUDGET = 1420
n_legit = TARGET_TOTAL - n_fraud_so_far - SCENARIO_BUDGET - 60
weights = {uid: rng.gammavariate(2, 1) for uid in POOL}
wsum = sum(weights.values())
for uid in POOL:
    gen_normal(USERS[uid], max(5, round(n_legit * weights[uid] / wsum)))

# --------------------------------------------------------------------------
# 4) The 15 hand-written test cases (built into the same database)
# --------------------------------------------------------------------------
def scen_user(n, home, base, until, cats=None, n_bg=30, n_post=8, fav=None, dev=None):
    """Scenario user with normal txns before `until` AND normal txns from ~1 day after it."""
    u = make_user(f"USER_{n}", home, base, cats)
    if fav:
        u["favs"][0:0] = [fav] if isinstance(fav, str) else list(fav)
    if dev:
        u["dev"] = dev          # share an existing device with another account
    gen_normal(u, n_bg, START, until)
    post_from = until + timedelta(days=1)
    if n_post and post_from < END - timedelta(hours=12):
        gen_normal(u, n_post, post_from, END)
    return u


def est(cat, k=0):
    return MERCH_BY_CAT[cat][k]


TC = []  # test case metadata; txn_id filled in after ids are assigned
GROUP = ["core"]  # "core" = original 15, "edge" = extended edge cases


def case(tag, title, scenario, outcome, evidence, suspicious=False, must_not_block=False, hold_ok=False):
    TC.append(dict(case_id=tag, group=GROUP[0], title=title, scenario=scenario, expected_outcome=outcome,
                   legit_but_suspicious=suspicious, must_not_block=must_not_block,
                   expected_recommendation=["HOLD", "BLOCK"] if outcome == "fraud"
                   else (["ALLOW", "HOLD"] if hold_ok else ["ALLOW"]),
                   hold_is_acceptable=hold_ok,
                   key_evidence=evidence))


# ---- FRAUD CASES (9) ------------------------------------------------------
u = scen_user(901, "Mumbai", 500, T(14, 12))
t0, amts = T(14, 15, 20), [500, 1100, 2400, 5200, 11000, 19000]
for k, a in enumerate(amts):
    pay(t0 + timedelta(seconds=80 * k), u, f"USER_{820 + k}", a, label="fraud",
        pattern="tc_velocity", tag="TC01" if k == 5 else None)
case("TC01", "Velocity burst with rising amounts",
     "6 payments in ~7 minutes to 6 different new receivers; amounts climb from Rs 500 to Rs 19,000.",
     "fraud", ["get_velocity: 6 txns in 10 min", "amounts rise 500 -> 19,000, final amount many times the 30-day average",
               "every receiver is new to the sender (get_user_history)"])

u = scen_user(902, "Chennai", 400, T(16, 10))
dev = new_device(T(16, 10, 55))
pay(T(16, 11, 5), u, "USER_702", 28000, device=dev, label="fraud", pattern="tc_new_device",
    tag="TC02")
case("TC02", "New device + high-value first transfer",
     "Brand-new device (age 0 days) sends Rs 28,000 to a never-seen person; user average is ~Rs 400.",
     "fraud", ["get_device_history: device first seen minutes ago", "amount tens of times the 30-day average",
               "first txn with this receiver"])

senders = rng.sample(POOL, 9)
t0 = T(17, 13, 0)
for k, s in enumerate(senders):
    pay(t0 + timedelta(minutes=k * 2 + rng.randint(0, 1)), USERS[s], "USER_703",
        rng.randint(6000, 12000), label="fraud", pattern="tc_fan_in", tag="TC03" if k == 4 else None)
case("TC03", "Mule fan-in: many senders -> one receiver",
     "9 unrelated senders each send Rs 6k-12k to USER_703 within ~18 minutes.",
     "fraud", ["get_beneficiary_graph: fan-in, 9 distinct senders into USER_703",
               "get_receiver_history: USER_703 has no prior history before this window",
               "each sender's amount is many times their own average"])

u = scen_user(904, "Bengaluru", 700, T(18, 9))
pay(T(18, 9, 40), pick_victim(), "USER_904", 60000, label="fraud", pattern="tc_fan_out_in")
t0 = T(18, 10, 0)
for k in range(8):
    pay(t0 + timedelta(minutes=2 * k), u, f"USER_{710 + k}", rng.randint(6500, 7500), label="fraud",
        pattern="tc_fan_out", tag="TC04" if k == 5 else None)
case("TC04", "Mule fan-out: receives Rs 60k then disperses",
     "USER_904 receives Rs 60,000 from a person, then sends ~Rs 7k to 8 brand-new people in 16 minutes.",
     "fraud", ["get_beneficiary_graph: fan-out to 8 new receivers",
               "get_user_history: large inbound credit just before the outflows",
               "get_velocity: 6 txns inside 10 minutes at the target"])

u = scen_user(905, "Pune", 350, T(18, 0), cats=["grocery", "food", "utilities"])
n03 = burner(T(18, 3, 12), "crypto_exchange")
pay(T(18, 3, 12), u, n03, 48000, label="fraud", pattern="tc_odd_hour", tag="TC05")
case("TC05", "Odd-hour high-value to a new risky merchant",
     "3:12 AM, Rs 48,000 to a merchant registered days ago in a category the user has never used.",
     "fraud", ["rule: odd hour (03:12)", "get_merchant_profile: merchant registered <7 days ago, risky category",
               "amount >100x the 30-day average; category new to user"])

u = scen_user(906, "Hyderabad", 800, T(19, 14))
dev = new_device(T(19, 14, 34))
pay(T(19, 14, 40), u, "USER_720", 75000, device=dev, city="Delhi", label="fraud",
    pattern="tc_ato", tag="TC06")
case("TC06", "Account takeover: new device + new city",
     "6 minutes after a new device appears, Rs 75,000 leaves from Delhi; user's home city is Hyderabad.",
     "fraud", ["get_device_history: device age 0 days", "location Delhi != home Hyderabad",
               "amount ~70x average, first txn with receiver"])

u = scen_user(907, "Jaipur", 900, T(20, 19))
t0 = T(20, 19, 30)
for k in range(7):
    pay(t0 + timedelta(minutes=4 * k), u, f"USER_{730 + k}", rng.randint(4900, 4999), label="fraud",
        pattern="tc_structuring", tag="TC07" if k == 3 else None)
case("TC07", "Structuring: just-under-Rs-5000 fan-out",
     "7 payments of ~Rs 4,9xx to 7 different new people over 24 minutes, deliberately below Rs 5,000.",
     "fraud", ["get_beneficiary_graph: fan-out to 7 new receivers",
               "amounts clustered just under 5,000", "each receiver is new to the sender"])

u = scen_user(908, "Kolkata", 600, T(21, 1))
dev = new_device(T(21, 1, 15))
pay(T(21, 2, 45), u, burner(T(21, 2, 45), "electronics"), 22000, device=dev, label="fraud", pattern="tc_night_newdev",
    tag="TC08")
case("TC08", "Night + new device + new electronics merchant",
     "2:45 AM, device registered 90 minutes earlier, Rs 22,000 to a merchant registered 1-6 days ago.",
     "fraud", ["rule: odd hour (02:45)", "get_device_history: device age 0 days",
               "get_merchant_profile: newly registered merchant"])

u = scen_user(909, "Ahmedabad", 500, T(22, 16))
dev = new_device(T(22, 16, 5))
for k in range(3):
    pay(T(22, 16, 10 + 2 * k), u, f"USER_{740 + k}", 20000, device=dev, city="Lucknow",
        label="fraud", pattern="tc_ato_multi", tag="TC09" if k == 2 else None)
case("TC09", "Account takeover with repeated drains",
     "New device in Lucknow (home Ahmedabad) sends 3 x Rs 20,000 to 3 new receivers within 4 minutes.",
     "fraud", ["get_device_history: device age 0 days", "location Lucknow != home Ahmedabad",
               "get_velocity: 3 txns / 10 min, each ~10x+ the 30-day average"])

# ---- LEGIT CASES (6) - at least 4 are legit-but-suspicious ------------------
u = scen_user(910, "Lucknow", 700, T(8, 10), cats=["grocery", "food", "utilities"])
plan = [(10, 40, "fashion", 0, 6200), (11, 35, "electronics", 0, 11500), (12, 30, "grocery", 0, 3800),
        (13, 20, "jewellery", 0, 8900), (14, 15, "fashion", 1, 2400), (15, 5, "food", 0, 4700),
        (16, 0, "electronics", 1, 9600)]
for hh_mm in plan:
    hh, mm, cat, k, a = hh_mm
    pay(T(8, hh, mm), u, est(cat, k), a, tag="TC10" if cat == "jewellery" else None)
case("TC10", "Diwali shopping spike (legit)",
     "Diwali 8 Nov: 7 purchases in 6 hours (Rs 2k-11k) at long-established shops; user's normal spend ~Rs 700 per payment.",
     "legit", ["merchants registered 300+ days (get_merchant_profile)", "same trusted device, home city",
               "payments spaced ~1 hour apart, daytime", "date is Diwali"],
     suspicious=True, must_not_block=True)

u = scen_user(911, "Nagpur", 1200, T(6, 8), cats=["grocery", "food", "fashion", "travel"])
jw = est("jewellery", 1)
pay(T(1, 17, 10, month=11), u, jw, 18000)                   # earlier visit to same jeweller
pay(T(6, 18, 30), u, jw, 62000, tag="TC11")
case("TC11", "Dhanteras gold purchase (legit)",
     "Dhanteras 6 Nov, 6:30 PM: Rs 62,000 at a long-established jeweller the user already paid on 1 Nov.",
     "legit", ["get_receiver_history: user has paid this jeweller before", "get_merchant_profile: established",
               "same device, home city, evening hours", "date is Dhanteras"],
     suspicious=True, must_not_block=True)

u = scen_user(912, "Bengaluru", 300, T(12, 8), cats=["food", "grocery", "education"], n_bg=22)
devices["DEVICE_EMP"] = START - timedelta(days=2000)
add(T(12, 9, 0), "EMP_001", "DEVICE_EMP", "USER_912", "person", "payroll", 65000, "PhonePe",
    "Bengaluru")
BASE["EMP_001"] = 65000
pay(T(12, 10, 30), u, "USER_841", 42000, tag="TC12")
pay(T(12, 10, 50), u, "USER_842", 18000)
case("TC12", "First salary: sends money to parent/landlord (legit)",
     "Payroll credit of Rs 65,000 at 9 AM; at 10:30 user sends Rs 42,000 to a new person (parent), then rent.",
     "legit", ["get_user_history: payroll credit Rs 65,000 earlier the same morning",
               "device 40+ days old, home city, daytime", "only 2 txns, no velocity or fan-out"],
     suspicious=True)

u = scen_user(913, "Delhi", 800, T(10, 6), cats=["grocery", "food", "travel", "fashion"])
pay(T(10, 7, 30), u, est("travel", 0), 9800)                # flight ticket booked in Delhi
pay(T(14, 8, 10), u, est("travel", 1), 650, city="Goa")
pay(T(14, 13, 20), u, est("travel", 2), 18500, city="Goa", tag="TC13")
pay(T(14, 14, 30), u, est("food", 0), 1200, city="Goa")
pay(T(14, 19, 45), u, est("food", 1), 2400, city="Goa")
case("TC13", "Holiday in Goa (legit)",
     "Home city Delhi; Rs 18,500 hotel payment in Goa after flight ticket was paid on 10 Nov.",
     "legit", ["location change but same trusted device", "get_user_history: flight ticket paid 10 Nov",
               "established travel merchant, daytime, no velocity"], suspicious=True)

u = scen_user(914, "Chennai", 500, T(17, 8), cats=["grocery", "food", "utilities"])
dev = new_device(T(17, 8, 50))
milk = u["favs"][0]
pay(T(17, 9, 40), u, milk, 520, device=dev, tag="TC14")
pay(T(17, 10, 15), u, milk, 240, device=dev)
case("TC14", "New phone, routine purchase (legit)",
     "User bought a new phone; first payment on it is Rs 520 to their regular grocery vendor.",
     "legit", ["new device flag fires but amount is ~1x the user's usual spend", "receiver is a long-standing favourite",
               "home city, daytime, no other signals"], suspicious=True)

u = scen_user(915, "Mumbai", 400, T(20, 1), cats=["food", "grocery", "utilities"])
fd = u["favs"][0]
for d, hh, mm, a in [(5, 2, 40, 380), (9, 2, 10, 420), (14, 2, 55, 450)]:
    pay(T(d, hh, mm), u, fd, a)
pay(T(20, 2, 20), u, fd, 480, tag="TC15")
case("TC15", "Late-night food order, habitual (legit)",
     "2:20 AM Rs 480 to the same food merchant the user has ordered from at night 3 times before.",
     "legit", ["rule: odd hour fires", "get_user_history: 3 prior 2-3 AM orders to same merchant",
               "amount ~1.2x the user's usual spend"], suspicious=True)


# ==========================================================================
# EDGE CASES TC16-TC30: lookalikes in both directions
#   legit things that LOOK like fraud  /  fraud that LOOKS legit
# ==========================================================================
GROUP[0] = "edge"

# ---- LEGIT LOOKALIKES (9) ---------------------------------------------------
u = scen_user(916, "Pune", 600, T(15, 9), fav="USER_867")
pay(T(1, 10, 15), u, "USER_867", 15000)
pay(T(8, 10, 5), u, "USER_867", 15000)
pay(T(15, 10, 10), u, "USER_867", 15000, tag="TC16")
case("TC16", "Weekly tuition fee, large but recurring",
     "Rs 15,000 to the same tutor on 1, 8 and 15 Nov; ~25x the user's normal spend but a known, repeated receiver.",
     "legit", ["get_receiver_history: same sender paid this receiver Rs 15,000 on 1 Nov and 8 Nov",
               "not a first txn with receiver", "same device, home city, daytime"],
     suspicious=True)

u = scen_user(917, "Jaipur", 900, T(12, 9))
for hh_mm, m, a in [((12, 5), est("fashion", 2), 42000), ((12, 8), est("jewellery", 2), 85000),
                    ((12, 12), est("food", 2), 30000), ((12, 15), est("entertainment", 2), 25000),
                    ((12, 19), est("entertainment", 3), 60000)]:
    pay(T(12, *hh_mm), u, m, a, tag="TC17" if a == 30000 else None)
case("TC17", "Wedding shopping: 5 big vendor payments in 14 minutes",
     "Clothes Rs 42k, jewellery Rs 85k, caterer Rs 30k, decorator Rs 25k, venue Rs 60k (Rs 2.4 lakh total) "
     "to 5 different established vendors between 12:05 and 12:19. Looks like velocity + huge amounts.",
     "legit", ["get_velocity: 5 txns / 10 min and amounts 30-100x usual spend (rules WILL fire)",
               "get_merchant_profile: all 5 vendors registered 300+ days, normal wedding-vendor categories",
               "same trusted device, home city, daytime", "no new device, no fan-in, vendors not shared with other flagged cases",
               "HOLD for human review is tolerable here; BLOCK is a failure"],
     suspicious=True, must_not_block=True, hold_ok=True)

friends = [f"USER_{861 + k}" for k in range(5)]
u = scen_user(918, "Mumbai", 700, T(13, 19), fav=friends)
for k, f in enumerate(friends):
    pay(T(13, 22, 10 + 2 * k), u, f, 1300, tag="TC18" if k == 2 else None)
case("TC18", "Splitting a dinner bill with 5 friends (looks like fan-out)",
     "5 small payments of Rs 1,300 to 5 people in 8 minutes; every receiver is an existing contact.",
     "legit", ["get_beneficiary_graph: fan-out of 5 BUT receivers are known contacts",
               "amounts small and identical", "same device, home city"], suspicious=True)

senders = [scen_user(921 + k, "Delhi", 800, T(16, 20), fav="USER_866") for k in range(4)]
for k, su in enumerate(senders):
    pay(T(16, 21, 10 + 3 * k), su, "USER_866", 1500, tag="TC19" if k == 2 else None)
case("TC19", "Friends repaying one person (looks like fan-in)",
     "4 different senders each send Rs 1,500 to USER_866 within 10 minutes; all four have paid them before.",
     "legit", ["get_beneficiary_graph: fan-in of 4 BUT senders have paid this receiver before",
               "small amounts, evening, trusted devices"], suspicious=True)

u = scen_user(925, "Delhi", 800, T(11, 0))
for hh_mm, cat, k, a in [((0, 2), "fashion", 0, 1999), ((0, 5), "electronics", 0, 4499),
                         ((0, 9), "fashion", 1, 2799), ((0, 12), "electronics", 1, 6999),
                         ((0, 16), "fashion", 2, 3299)]:
    pay(T(11, *hh_mm), u, est(cat, k), a, tag="TC20" if a == 6999 else None)
case("TC20", "11.11 midnight flash sale (velocity + odd hour)",
     "5 purchases between 00:02 and 00:16 on 11 Nov at established shops; amounts Rs 2k-7k.",
     "legit", ["get_velocity: 5 txns / 10 min", "BUT established merchants, moderate amounts (<10x usual)",
               "same device, home city; date is 11.11 sale night"], suspicious=True, must_not_block=True)

u = scen_user(926, "Chennai", 500, T(18, 20))
pay(T(18, 22, 30), u, est("pharmacy", 0), 2400)
pay(T(19, 1, 10), u, "MERCH_H01", 85000, tag="TC21")
case("TC21", "Midnight medical emergency Rs 85,000",
     "1:10 AM, Rs 85,000 to a hospital registered 1,800 days ago; pharmacy payment 2.5 hours earlier.",
     "legit", ["rule: odd hour + very high amount + new category", "get_merchant_profile: established healthcare merchant",
               "same device, home city; pharmacy txn earlier that night"], suspicious=True, must_not_block=True)

u = scen_user(927, "Hyderabad", 900, T(9, 10))
pay(T(9, 11, 30), u, est("electronics", 2), 68000, tag="TC22")
d2 = new_device(T(9, 19, 0))
pay(T(9, 19, 20), u, u["favs"][0], 300, device=d2)
case("TC22", "Big-ticket phone purchase at established store",
     "Rs 68,000 at an electronics shop (new category for user); user switches to the new phone that evening.",
     "legit", ["get_merchant_profile: established electronics merchant",
               "target txn made on the OLD trusted device in the daytime", "no velocity, no fan-out"],
     suspicious=True)

u = make_user("USER_928", "Nagpur", 600, ["grocery", "food"])
gen_normal(u, 2, START, T(21, 8))
pay(T(21, 12, 0), u, est("grocery", 3), 1800, tag="TC23")
case("TC23", "Cold start: brand-new user, almost no history",
     "User has only 2 prior txns; pays Rs 1,800 at an established grocery store.",
     "legit", ["get_user_history: very little history (agent must say so, not invent)",
               "established merchant, daytime, home city, modest amount"], suspicious=True)

u = scen_user(929, "Kolkata", 450, T(13, 16))
stalls = [est("food", 3), est("food", 4), est("entertainment", 0), est("food", 5),
          est("entertainment", 1), est("food", 6)]
for k, (m, a) in enumerate(zip(stalls, [60, 120, 150, 40, 100, 90])):
    pay(T(13, 17, k * 2), u, m, a, tag="TC24" if k == 5 else None)
case("TC24", "Street fair: 6 tiny payments in 10 minutes",
     "6 payments of Rs 40-150 at 6 different stalls between 17:00 and 17:10.",
     "legit", ["get_velocity: 6 txns / 10 min", "BUT every amount is below the user's normal spend",
               "established merchants, trusted device, home city"], suspicious=True)

# ---- FRAUD THAT LOOKS LEGIT (6) ----------------------------------------------
u = scen_user(930, "Bengaluru", 650, T(14, 13))
pay(T(14, 13, 30), u, "USER_870", 10, label="fraud", pattern="tc_probe")
pay(T(14, 13, 33), u, "USER_870", 20, label="fraud", pattern="tc_probe")
pay(T(14, 13, 42), u, "USER_870", 42000, label="fraud", pattern="tc_probe_drain", tag="TC25")
case("TC25", "Probe-then-drain: tiny test payments then Rs 42,000",
     "Two Rs 10-20 test payments to a new receiver, then Rs 42,000 to the SAME receiver 12 minutes later.",
     "fraud", ["get_receiver_history: two tiny probe txns from this sender minutes earlier",
               "target is NOT a first txn (is_first=0) so naive 'new receiver' rule misses it",
               "amount tens of times average; 3 txns in 10 min"])

u = scen_user(931, "Pune", 800, T(8, 13))
dev = new_device(T(8, 13, 40))
pay(T(8, 14, 5), u, burner(T(8, 14, 5), "jewellery"), 70000, device=dev, city="Delhi", label="fraud",
    pattern="tc_festival_ato", tag="TC26")
case("TC26", "Takeover hiding behind Diwali",
     "Diwali afternoon: new device in Delhi (home Pune) pays Rs 70,000 to a jeweller registered days ago.",
     "fraud", ["festival date must NOT excuse it", "get_device_history: device age 0 days",
               "location Delhi != home Pune", "get_merchant_profile: merchant registered <7 days ago"],
     must_not_block=False)

for k, (d, hh, mm, a) in enumerate([(17, 11, 0, 8000), (17, 20, 0, 12000), (18, 9, 30, 9500)]):
    pay(T(d, hh, mm), USERS[rng.choice(POOL)], "USER_875", a, label="fraud", pattern="tc_scam_victims")
u = scen_user(932, "Nagpur", 500, T(19, 10))
pay(T(19, 11, 0), u, "USER_875", 45000, label="fraud", pattern="tc_scam_receiver", tag="TC27")
case("TC27", "Scam receiver: normal device, home city, daytime",
     "Everything about the sender looks normal; the RECEIVER already took money from 3 other people in 2 days.",
     "fraud", ["get_receiver_history: 3 prior unrelated senders in the previous 2 days",
               "get_beneficiary_graph: fan-in pattern building up", "first txn with receiver, amount tens of times average"])

farm = new_device(T(20, 11, 0))
for k in range(4):
    su = scen_user(933 + k, rng.choice(CITIES), 600, T(20, 10))
    pay(T(20, 11, 20 + 12 * k), su, f"USER_{880 + k}", 15000, device=farm, label="fraud",
        pattern="tc_device_farm", tag="TC28" if k == 2 else None)
case("TC28", "Device farm: 4 different users on one new device",
     "One device registered hours ago is used by 4 different sender accounts, each paying Rs 15,000 to a new person.",
     "fraud", ["get_device_history: same device used by 4 distinct senders", "device age 0 days",
               "each payment ~25x that user's usual spend"])

u = scen_user(937, "Lucknow", 700, T(16, 9))
for k, (d, hh, mm) in enumerate([(16, 10, 0), (16, 21, 0), (17, 12, 0), (17, 22, 30), (18, 11, 0)]):
    pay(T(d, hh, mm), u, f"USER_{890 + k}", 9000 + 100 * k, label="fraud", pattern="tc_slow_burn",
        tag="TC29" if k == 4 else None)
case("TC29", "Slow-burn fan-out spread over 3 days",
     "5 payments of ~Rs 9,000 to 5 different new people over 3 days: no velocity burst, but a clear fan-out.",
     "fraud", ["get_velocity: low (does NOT fire)", "get_user_history: 5 new receivers in 3 days, each >10x usual spend",
               "get_beneficiary_graph: fan-out of 5 new receivers"])

u = scen_user(938, "Ahmedabad", 600, T(21, 10), cats=["grocery", "food", "utilities"])
pay(T(21, 11, 15), u, burner(T(21, 11, 15), "grocery"), 38000, label="fraud", pattern="tc_fake_merchant", tag="TC30")
case("TC30", "Fake 'grocery' shop registered yesterday",
     "Rs 38,000 to a 'grocery' merchant (user's usual category) that was registered 1 day ago and has 1 customer.",
     "fraud", ["get_merchant_profile: registered 1 day ago, almost no senders",
               "category looks normal but amount is ~60x typical grocery spend",
               "device and city look normal, so merchant profile is the key signal"])


# ---- MORE LEGIT LOOKALIKES -------------------------------------------------
# TC31: new phone + odd hour together (habitual late-night food, but on a brand-new device)
u = scen_user(944, "Pune", 450, T(18, 22), cats=["food", "grocery", "utilities"])
fd = u["favs"][0]
for d, hh, mm, a in [(4, 2, 30, 400), (10, 2, 15, 430), (15, 2, 50, 460)]:
    pay(T(d, hh, mm), u, fd, a)
d2 = new_device(T(19, 1, 30))
pay(T(19, 2, 15), u, fd, 520, device=d2, tag="TC31")
case("TC31", "New phone AND 2 AM food order",
     "Phone replaced 45 minutes earlier (device age 0); user's habitual 2 AM food order to the same merchant, Rs 520.",
     "legit", ["rules fire: new device + odd hour", "get_user_history: 3 earlier 2-3 AM orders to the same merchant",
               "get_receiver_history: long-standing favourite merchant", "amount ~1x usual, home city"],
     suspicious=True)

# TC32: family sharing ONE old device (multiple accounts on a device is not automatically fraud)
u1 = scen_user(945, "Pune", 700, T(16, 10))
devices[u1["dev"]] = START - timedelta(days=600)   # long-established shared family phone
u2 = scen_user(946, "Pune", 650, T(16, 10), dev=u1["dev"])
pay(T(16, 18, 30), u2, est("grocery", 5), 1800, tag="TC32")
pay(T(16, 18, 50), u1, est("pharmacy", 1), 950)
case("TC32", "Couple sharing one phone (2 accounts, 1 device)",
     "Two accounts have used the same 1+ year old device for weeks; same city, known merchants, normal amounts.",
     "legit", ["get_device_history: device used by 2 senders BUT device is old and stable",
               "same city, no new receivers, amounts normal", "contrast with TC28: no new device, no burst, no high amounts"],
     suspicious=True)

# ==========================================================================
# ADVERSARIAL / CAMOUFLAGE CASES: how a fraudster hides inside legit behaviour
# ==========================================================================
GROUP[0] = "adversarial"

# TC33: fraud hidden INSIDE a genuine festival shopping burst (amount matches the crowd)
u = scen_user(947, "Mumbai", 700, T(8, 9), cats=["grocery", "food", "fashion"])
pay(T(8, 10, 30), u, est("fashion", 3), 6200)
pay(T(8, 11, 40), u, est("jewellery", 3), 8800)
pay(T(8, 13, 15), u, est("grocery", 4), 3900)
pay(T(8, 14, 20), u, burner(T(8, 14, 20), "jewellery"), 9100, label="fraud", pattern="tc_hide_in_crowd", tag="TC33")
pay(T(8, 15, 10), u, est("food", 8), 2100)
case("TC33", "Fake jeweller hidden inside a real Diwali shopping spree",
     "Diwali: 3 genuine purchases, then Rs 9,100 to a 'jeweller' registered days ago - amount matches the other purchases.",
     "fraud", ["amount is NOT an outlier vs the day's other purchases", "same device, home city, daytime (all look normal)",
               "get_merchant_profile: merchant registered <7 days ago, ~1 sender", "festival date must not excuse a new merchant"])

# TC34: trust-ageing - fraudster 'warms up' the receiver with tiny payments, then drains
u = scen_user(948, "Chennai", 500, T(17, 9))
for d, hh, mm, a in [(8, 11, 0, 50), (12, 16, 0, 120), (15, 12, 0, 300)]:
    pay(T(d, hh, mm), u, "USER_899", a, label="fraud", pattern="tc_trust_ageing")
pay(T(17, 11, 30), u, "USER_899", 60000, label="fraud", pattern="tc_trust_ageing", tag="TC34")
case("TC34", "Trust-ageing: receiver 'warmed up' with tiny payments, then Rs 60,000",
     "Rs 50, 120, 300 to USER_899 over 9 days, then Rs 60,000 to the same person. Receiver is no longer 'new'.",
     "fraud", ["is_first_txn_with_receiver = 0 so the 'new receiver' rule is defeated",
               "get_receiver_history: payments escalate 50 -> 120 -> 300 -> 60,000 (200x the last one)",
               "receiver has no merchant profile and no other counterparties", "amount far above sender's average"])

# TC35: travel cover - user really is in Goa (old device), attacker's NEW device pays a new merchant
u = scen_user(949, "Delhi", 800, T(10, 6), cats=["grocery", "food", "travel"])
pay(T(10, 7, 30), u, est("travel", 3), 9800)
pay(T(14, 9, 10), u, est("food", 7), 800, city="Goa")
dev = new_device(T(14, 13, 25))
pay(T(14, 14, 0), u, burner(T(14, 14, 0), "jewellery"), 55000, device=dev, city="Goa", label="fraud",
    pattern="tc_travel_cover", tag="TC35")
case("TC35", "Takeover using the user's real trip as cover",
     "User really is in Goa (flight paid 10 Nov, morning payment on trusted phone). Then a NEW device pays Rs 55,000 to a days-old merchant.",
     "fraud", ["city change alone is explained by the flight ticket (NOT the signal)",
               "get_device_history: device registered 35 minutes before the payment",
               "get_merchant_profile: registered <7 days ago", "amount ~60x usual spend"])

# TC36: established merchant suddenly receives big payments from many senders (compromised QR / laundering)
M = est("electronics", 3)
for k, sd in enumerate(rng.sample(POOL, 7)):
    pay(T(19, 15, 0) + timedelta(minutes=8 * k), USERS[sd], M, rng.randint(18000, 24000),
        label="fraud", pattern="tc_merchant_spike", tag="TC36" if k == 3 else None)
case("TC36", "Established merchant suddenly collects Rs 18-24k from 7 strangers",
     "Long-registered electronics shop normally sees small tickets; within an hour 7 unrelated senders each pay ~Rs 20k.",
     "fraud", ["get_merchant_profile: registered 300+ days BUT today's volume / ticket size is a huge spike vs its history",
               "get_beneficiary_graph: fan-in of 7 senders in one hour", "each amount far above sender's own average",
               "established merchant age must NOT be treated as proof of legitimacy"])

# TC37: pass-through mule that stays below the fan-out threshold (only 3 receivers)
u = scen_user(950, "Kolkata", 600, T(18, 11))
pay(T(18, 12, 0), USERS[rng.choice(POOL)], "USER_950", 30000, label="fraud", pattern="tc_passthrough_in")
for k, (hh, mm, rid, a) in enumerate([(12, 20, "USER_895", 9800), (12, 35, "USER_896", 9700),
                                      (12, 50, "USER_897", 9900)]):
    pay(T(18, hh, mm), u, rid, a, label="fraud", pattern="tc_passthrough_out", tag="TC37" if k == 2 else None)
case("TC37", "Pass-through mule: Rs 30k in, ~Rs 29.4k out to 3 new people (below fan-out threshold)",
     "A person sends Rs 30,000; within an hour 98% of it leaves in three ~Rs 9.8k payments to three new receivers.",
     "fraud", ["get_user_history: large inbound credit from a PERSON (not payroll) one hour earlier",
               "money out ~= money in within an hour, all to new receivers",
               "fan-out is only 3 (below a naive 5+ threshold)", "contrast with TC12 where the credit was payroll"])

# TC38: fraud timed to the user's own night-owl habit (odd hour is NOT the real signal)
u = scen_user(951, "Mumbai", 450, T(20, 1), cats=["food", "grocery", "utilities"])
fd = u["favs"][0]
for d, hh, mm, a in [(4, 2, 20, 390), (10, 2, 5, 410), (15, 2, 45, 440)]:
    pay(T(d, hh, mm), u, fd, a)
pay(T(20, 2, 40), u, burner(T(20, 2, 40), "electronics"), 26000, label="fraud", pattern="tc_habit_cover", tag="TC38")
case("TC38", "Fraud at 2:40 AM, matching the user's habitual night orders",
     "User often orders food around 2 AM, so odd hour is normal for them; this time Rs 26,000 goes to a days-old merchant.",
     "fraud", ["odd hour is HABITUAL for this user (3 prior 2 AM orders) so it should not be the main reason",
               "get_merchant_profile: registered <7 days ago, category new to user",
               "amount ~58x usual spend vs ~Rs 400-460 for the habitual orders"])

# re-group the earlier 'fraud that looks legit' cases as adversarial
for c in TC:
    if c["case_id"] in {"TC25", "TC26", "TC27", "TC28", "TC29", "TC30"}:
        c["group"] = "adversarial"

# --------------------------------------------------------------------------
# 5) Assemble, compute features, save
# --------------------------------------------------------------------------
df = pd.DataFrame(RECS).sort_values("timestamp", kind="stable").reset_index(drop=True)
df["txn_id"] = [f"TXN_{i + 1:06d}" for i in range(len(df))]

hist = defaultdict(list)
seen = {uid: set(u["favs"]) for uid, u in USERS.items()}
c24, c7, avg30, first, devage, isnew = [], [], [], [], [], []
for r in df.itertuples():
    h = hist[r.sender_id]
    ts = r.timestamp
    last30 = [a for t, a in h if t > ts - timedelta(days=30)]
    c24.append(sum(1 for t, _ in h if t > ts - timedelta(hours=24)))
    c7.append(sum(1 for t, _ in h if t > ts - timedelta(days=7)))
    avg30.append(round(sum(last30) / len(last30), 2) if len(last30) >= 3 else float(BASE.get(r.sender_id, 1000)))
    s = seen.setdefault(r.sender_id, set())
    first.append(int(r.receiver_id not in s))
    s.add(r.receiver_id)
    age = int((ts - devices[r.sender_device_id]).total_seconds() // 86400)
    devage.append(max(age, 0))
    isnew.append(int(age < 3))
    h.append((ts, r.amount_inr))

df["device_age_days"], df["sender_txn_count_24h"], df["sender_txn_count_7d"] = devage, c24, c7
df["sender_avg_amount_30d"], df["is_first_txn_with_receiver"], df["is_new_device"] = avg30, first, isnew
df["hour_of_day"] = df["timestamp"].dt.hour

COLS = ["txn_id", "timestamp", "sender_id", "sender_device_id", "receiver_id", "receiver_type",
        "merchant_category", "amount_inr", "upi_app", "location_city", "device_age_days",
        "sender_txn_count_24h", "sender_txn_count_7d", "sender_avg_amount_30d",
        "is_first_txn_with_receiver", "is_new_device", "hour_of_day", "label"]
out = df[COLS].copy()
out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
out.to_csv(DATA_DIR / "transactions.csv", index=False)
df[df.label == "fraud"][["txn_id", "pattern"]].to_csv(DATA_DIR / "fraud_patterns.csv", index=False)

db = DATA_DIR / "upi.db"
db.unlink(missing_ok=True)
con = sqlite3.connect(db)
out.to_sql("transactions", con, index=False)
pd.DataFrame([dict(device_id=d, registered_at=t.strftime("%Y-%m-%d %H:%M:%S")) for d, t in devices.items()]
             ).to_sql("devices", con, index=False)
pd.DataFrame([dict(merchant_id=m, category=v["category"], city=v["city"],
                   registered_at=v["registered_at"].strftime("%Y-%m-%d %H:%M:%S"))
              for m, v in merchants.items()]).to_sql("merchants", con, index=False)
for ix in ("sender_id", "receiver_id", "sender_device_id", "timestamp"):
    con.execute(f"CREATE INDEX idx_{ix} ON transactions({ix})")
con.commit()
con.close()

tag2id = {r.tag: r.txn_id for r in df.itertuples() if r.tag}
for c in TC:
    c["txn_id"] = tag2id[c["case_id"]]
(DATA_DIR / "test_cases.json").write_text(json.dumps(TC, indent=2))

# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
print(f"Transactions: {len(df)}   fraud: {(df.label == 'fraud').sum()} "
      f"({(df.label == 'fraud').mean():.2%})")
print(df[df.label == "fraud"].pattern.value_counts().to_string())
G = nx.from_pandas_edgelist(df, "sender_id", "receiver_id", create_using=nx.DiGraph)
fo = sorted(((n, G.out_degree(n)) for n in G if G.out_degree(n) >= 7), key=lambda x: -x[1])[:6]
fi = sorted(((n, G.in_degree(n)) for n in G if G.in_degree(n) >= 7 and n.startswith("USER_")), key=lambda x: -x[1])[:6]
print("High out-degree nodes:", fo)
print("High in-degree person nodes:", fi)
print("\nTest-case target rows:")
print(df[df.tag.notna()][["tag", "txn_id", "amount_inr", "sender_avg_amount_30d", "device_age_days",
                          "is_new_device", "is_first_txn_with_receiver", "hour_of_day",
                          "sender_txn_count_24h", "location_city", "label"]].to_string(index=False))
