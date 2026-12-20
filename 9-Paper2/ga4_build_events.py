"""
ga4_build_events.py
===================

C2 step S3 (rules: docs/paper2/c2_ga4_rules_2026-12-19.md, Zenodo 10.5281/zenodo.25417837).
Cleaning, sessions and descriptive statistics of the GA4 extract. No model is fitted.

Steps (rules §3, paper 1's rules unchanged)
  0. Rows without a visitor or a timestamp are dropped and counted (§6). Rows are put in a fixed
     order (visitor, timestamp, event, items, transaction, GA session), because BigQuery returns
     them in no particular order.
  1. Exact duplicate rows dropped. Then front-end repeats collapsed: same visitor, event and item set
     within two seconds (the flower shop's rule, 7-Own-Data/build_own_events.py, step 4).
  2. Paper 1's vocabulary (§2); timestamp in ms. Paper 1's bot rules (remove_bots), unchanged.
  3. Paper 1's 30-minute sessions per user_pseudo_id (sessionize). Cart sessions: at least one
     add-to-cart; label: the session contains a purchase.
Descriptives (§7, S3)
  - stop rule (§6): fewer than 1,000 cart sessions or 100 purchased ones -> descriptives only
  - secondary sessions: GA's own ga_session_id (§3.3), cart-session count and purchase rate
  - count identity share (Q4'), copied unchanged from 9-Paper2/scoring_rules.py
  - session endings, copied unchanged from 9-Paper2/leak_size_mechanism.py
  - burst rule (0-Shared/burst_check.py, unchanged) on session starts in fixed UTC-8 (§1)
  - P2b: the prediction for GA4's completed-session leak, from the endings (rule below, written
    before this script was first run)

Output: 1-Data/ga4/clean/events_clean.parquet, events_cart_sessions.parquet (git-ignored)
        5-Results/ga4__clean.json, 5-Results/paper2__ga4-s3-descriptives.csv,
        5-Results/paper2__ga4-p2b-prediction.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "0-Shared"))
from burst_check import check as burst_check  # noqa: E402
from clean_events import remove_bots, sessionize  # noqa: E402

RAW = ROOT / "1-Data/ga4/raw/ga4_events_raw.parquet"
CLEAN = ROOT / "1-Data/ga4/clean"
RES = ROOT / "5-Results"
EVENT_MAP = {"view_item": "view", "add_to_cart": "addtocart", "remove_from_cart": "remove",
             "begin_checkout": "checkout_begin", "add_shipping_info": "checkout_shipping",
             "add_payment_info": "checkout_payment", "purchase": "transaction"}
DOUBLE_FIRE_MS = 2000
LOCAL_OFFSET_MS = -8 * 3600 * 1000          # fixed UTC-8 (rules §1)
MISSING_ITEM = {"", "(not set)"}            # rules §2: treated as missing
AUTO_GAP_MS = 3000                          # as in leak_size_mechanism.py (no effect: no auto page)

stats = {}
raw = pd.read_parquet(RAW)
stats["raw_rows"] = len(raw)


def item_ids(items):
    return tuple(sorted(i["item_id"] for i in items
                        if i["item_id"] is not None and i["item_id"] not in MISSING_ITEM))


raw["items_repr"] = raw["items"].map(lambda a: json.dumps([dict(i) for i in a], sort_keys=True))
raw["item_key"] = raw["items"].map(lambda a: "|".join(item_ids(a)))

# 0. rows that cannot be placed, then a fixed order
bad = raw["user_pseudo_id"].isna() | raw["event_timestamp"].isna()
stats["rows_without_visitor_or_time_dropped"] = raw.loc[bad, "event_name"].value_counts().to_dict()
raw = raw[~bad].sort_values(["user_pseudo_id", "event_timestamp", "event_name", "items_repr",
                             "transaction_id", "ga_session_id"], kind="stable", na_position="first")

# 1a. exact duplicates
dup = raw.drop(columns=["items", "item_key"]).duplicated()
stats["exact_duplicates_dropped"] = raw.loc[dup, "event_name"].value_counts().to_dict()
raw = raw[~dup]

# 2a. paper 1's vocabulary (done before 1b so that the repeat rule works on the mapped names)
df = pd.DataFrame({
    "timestamp": (raw["event_timestamp"] // 1000).astype("int64").values,
    "visitorid": raw["user_pseudo_id"].values,
    "event": raw["event_name"].map(EVENT_MAP).values,
    "item_key": raw["item_key"].values,
    "items": raw["items"].values,
    "transaction_id": raw["transaction_id"].values,
    "ga_session_id": raw["ga_session_id"].values,
})
assert df["event"].notna().all(), "unmapped event name"
del raw

# 1b. front-end repeats: same visitor, event and item set within two seconds
df = df.sort_values(["visitorid", "timestamp"], kind="stable").reset_index(drop=True)
gap = df.groupby(["visitorid", "event", "item_key"], sort=False)["timestamp"].diff()
rep = gap.notna() & (gap <= DOUBLE_FIRE_MS)
stats["repeats_within_2s_dropped"] = df.loc[rep, "event"].value_counts().to_dict()
# check added after the first run: are the repeated purchases the same order?
prev_tid = df.groupby(["visitorid", "event", "item_key"], sort=False)["transaction_id"].shift()
rep_buy = rep & df["event"].eq("transaction")
stats["repeated_purchases_same_transaction_id"] = int((df.loc[rep_buy, "transaction_id"]
                                                       == prev_tid[rep_buy]).sum())
stats["repeats_median_gap_ms"] = {e: float(gap[rep & df["event"].eq(e)].median())
                                  for e in ["checkout_begin", "transaction"]}
df = df[~rep].reset_index(drop=True)
stats["events_before_bot_rules"] = len(df)
stats["visitors_before_bot_rules"] = int(df["visitorid"].nunique())

# 2b. paper 1's bot rules
df["event"] = df["event"].astype("category")
df, bot = remove_bots(df)
stats["rr_rule_bot_visitors"] = bot["n_bot_visitors"]
stats["rr_rule_bot_events"] = bot["n_bot_events"]
stats["rr_rule_transactions_removed"] = int(bot["transactions_removed_by_bot_filter"])
stats["clean_event_mix"] = {k: int(v) for k, v in bot["clean_event_mix"].items()}

# 3. paper 1's 30-minute sessions, cart sessions
df = sessionize(df).drop(columns=["prev_ts", "gap_ms", "new_session", "session_id"])
stats["sessions"] = int(df["session_key"].nunique())
cart_keys = df.loc[df["event"] == "addtocart", "session_key"].unique()
cart = df[df["session_key"].isin(cart_keys)].reset_index(drop=True)
has_txn = (cart["event"] == "transaction").groupby(cart["session_key"]).any()
stats["cart_sessions"] = int(len(cart_keys))
stats["cart_sessions_with_transaction"] = int(has_txn.sum())
stats["cart_session_transaction_rate"] = round(float(has_txn.mean()), 4)
stats["cart_session_events"] = len(cart)
stats["cart_visitors"] = int(cart["visitorid"].nunique())
local = pd.to_datetime(df["timestamp"] + LOCAL_OFFSET_MS, unit="ms")
stats["window_local_utc_minus_8"] = [str(local.min()), str(local.max())]
stats["days_with_events"] = int(local.dt.date.nunique())
stats["stop_rule_descriptives_only"] = bool(stats["cart_sessions"] < 1000
                                            or stats["cart_sessions_with_transaction"] < 100)

# secondary sessions: GA's own session id (rules §3.3)
stats["events_without_ga_session_id"] = round(float(df["ga_session_id"].isna().mean()), 4)
gs = df[df["ga_session_id"].notna()]
gkey = gs["visitorid"].astype(str) + "_ga" + gs["ga_session_id"].astype("int64").astype(str)
gcart = gkey[gs["event"].eq("addtocart").values].unique()
gbuy = gs["event"].eq("transaction").groupby(gkey.values).any()
stats["ga_sessions_cart_sessions"] = int(len(gcart))
stats["ga_sessions_cart_transaction_rate"] = round(float(gbuy[gcart].mean()), 4) if len(gcart) else None


# --- count identity share: copied unchanged from 9-Paper2/scoring_rules.py ----------------------
def identity_share(name, ev, purchase):
    ev = ev.assign(event=ev["event"].astype(str))
    g = ev.groupby("session_key")["event"]
    n = pd.DataFrame({"events": g.size(),
                      "views": g.agg(lambda s: (s == "view").sum()),
                      "carts": g.agg(lambda s: (s == "addtocart").sum()),
                      "buys": g.agg(lambda s: (s == purchase).sum())})
    n = n[n["carts"] > 0]
    holds = (n["events"] - n["views"] - n["carts"]) == n["buys"]
    return {"dataset": name, "cart_sessions": len(n), "identity_holds": round(holds.mean(), 4)}


# --- session endings: copied unchanged from 9-Paper2/leak_size_mechanism.py ---------------------
def ending_shares(ev, purchase):
    # Same definition as below: the session ends at the time of its last add-to-cart.
    end = ev.groupby("session_key", sort=False)["timestamp"].max()
    is_cart = ev["event"].eq("addtocart")
    last_cart = ev.loc[is_cart, "timestamp"].groupby(ev.loc[is_cart, "session_key"]).max()
    bought = ev["event"].eq(purchase).groupby(ev["session_key"], sort=False).any()
    ends_on_cart = end[last_cart.index].eq(last_cart)
    bought = bought[last_cart.index]
    return round(ends_on_cart[~bought].mean(), 4), round(ends_on_cart[bought].mean(), 4)


def endpoint_stats(name, ev, purchase, auto_page=None):
    ev = ev.sort_values(["session_key", "timestamp"], kind="stable")
    ev["event"] = ev["event"].astype(str)
    prev = ev.shift(1)
    auto = (ev["event"].eq(auto_page) & prev["event"].eq("addtocart")
            & prev["session_key"].eq(ev["session_key"])
            & (ev["timestamp"] - prev["timestamp"]).le(AUTO_GAP_MS))
    merged_ab, merged_pu = ending_shares(ev[~auto], purchase)
    g = ev.groupby("session_key", sort=False)
    s = pd.DataFrame({"start": g["timestamp"].min(), "end": g["timestamp"].max(),
                      "last_event": g["event"].last()})
    is_buy, is_cart = ev["event"].eq(purchase), ev["event"].eq("addtocart")
    s["bought"] = is_buy.groupby(ev["session_key"], sort=False).any()
    s["last_cart"] = ev.loc[is_cart, "timestamp"].groupby(ev.loc[is_cart, "session_key"]).max()
    s["last_buy"] = ev.loc[is_buy, "timestamp"].groupby(ev.loc[is_buy, "session_key"]).max()
    s = s[s["last_cart"].notna()]
    s["age_s"] = (s["end"] - s["start"]) / 1000
    p, a = s[s["bought"]], s[~s["bought"]]
    return {
        "dataset": name, "cart_sessions": len(s), "purchase_rate": round(s["bought"].mean(), 4),
        "abandoned_ending_on_add_to_cart": round((a["end"] == a["last_cart"]).mean(), 4),
        "purchased_ending_on_add_to_cart": round((p["end"] == p["last_cart"]).mean(), 4),
        "auto_cart_page_events": int(auto.sum()),
        "abandoned_ending_on_add_to_cart_merged": merged_ab,
        "purchased_ending_on_add_to_cart_merged": merged_pu,
        "purchased_ending_on_purchase": round((p["last_event"] == purchase).mean(), 4),
        "median_s_after_last_purchase": round(((p["end"] - p["last_buy"]) / 1000).median(), 1),
        "median_age_purchased_s": round(p["age_s"].median(), 1),
        "median_age_abandoned_s": round(a["age_s"].median(), 1),
        "auto_cart_page_median_lag_s": (round(float(((ev["timestamp"] - prev["timestamp"])[auto]
                                                     / 1000).median()), 1) if auto.any() else None),
    }


cols = ["timestamp", "event", "session_key"]
ends = endpoint_stats("ga4", cart[cols].copy(), "transaction")
ident = identity_share("ga4", cart[cols], "transaction")
ends["identity_holds"] = ident["identity_holds"]
ends["median_age_ratio_abandoned_to_purchased"] = round(
    ends["median_age_abandoned_s"] / ends["median_age_purchased_s"], 2)

# burst rule on cart-session starts, fixed UTC-8
start = cart.groupby("session_key")["timestamp"].min()
burst, flagged = burst_check((start + LOCAL_OFFSET_MS).values, has_txn[start.index].values)
stats["burst_check_utc_minus_8"] = burst

# checks added after the first run (descriptive only): days without any add-to-cart (UTC days,
# the daily tables' own boundaries), and the burst rule on UTC days as a sensitivity check
utc_day = pd.to_datetime(df["timestamp"], unit="ms").dt.date
per_day = df["event"].eq("addtocart").groupby(utc_day).sum()
gap_days = list(per_day.index[per_day == 0])
stats["utc_days_without_add_to_cart"] = [f"{len(gap_days)} days"] + [str(d) for d in gap_days]
stats["events_on_those_days"] = df.loc[utc_day.isin(gap_days), "event"].value_counts().to_dict()
stats["burst_check_utc_sensitivity"] = burst_check(start.values, has_txn[start.index].values)[0]

# --- P2b (rules §5). Rule fixed before the first run of this script --------------------------------
# Endings difference = abandoned minus purchased sessions ending on an add-to-cart (merged columns,
# in points), from 5-Results/paper2__leak-size-mechanism.csv; leak = L2 gap (XGBoost, seed 42,
# visitor-grouped split) from 5-Results/paper2__headline-cis*.csv. Sort the five datasets by their
# endings difference. If GA4's lies between two neighbours, the prediction is the closed interval
# between those two datasets' leaks. If it lies below the smallest or above the largest, the
# prediction is one-sided: a leak below (above) that extreme dataset's leak.
mech = pd.read_csv(RES / "paper2__leak-size-mechanism.csv")
mech["diff_pts"] = 100 * (mech["abandoned_ending_on_add_to_cart_merged"]
                          - mech["purchased_ending_on_add_to_cart_merged"])
cis = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("paper2__headline-cis*.csv"))])
leak = cis[cis["mechanism"] == "L2 completed-session timing"].set_index("dataset")["gap"]
mech["leak"] = mech["dataset"].map(leak)
mech = mech.sort_values("diff_pts").reset_index(drop=True)
ga4_diff = 100 * (ends["abandoned_ending_on_add_to_cart_merged"]
                  - ends["purchased_ending_on_add_to_cart_merged"])
below, above = mech[mech["diff_pts"] <= ga4_diff], mech[mech["diff_pts"] >= ga4_diff]
p2b = {"ga4_endings_difference_pts": round(ga4_diff, 1),
       "reference": mech[["dataset", "diff_pts", "leak"]].round(4).to_dict("records")}
if len(below) and len(above):
    lo, hi = below.iloc[-1], above.iloc[0]
    p2b.update({"kind": "interval", "bracket": [lo["dataset"], hi["dataset"]],
                "predicted_leak_low": float(min(lo["leak"], hi["leak"])),
                "predicted_leak_high": float(max(lo["leak"], hi["leak"]))})
elif len(below):
    p2b.update({"kind": "one-sided, above", "bracket": [below.iloc[-1]["dataset"], None],
                "predicted_leak_low": float(below.iloc[-1]["leak"]), "predicted_leak_high": None})
else:
    p2b.update({"kind": "one-sided, below", "bracket": [None, above.iloc[0]["dataset"]],
                "predicted_leak_low": None, "predicted_leak_high": float(above.iloc[0]["leak"])})

CLEAN.mkdir(parents=True, exist_ok=True)
keep = ["timestamp", "visitorid", "event", "item_key", "items", "transaction_id", "ga_session_id",
        "session_key"]
df[keep].to_parquet(CLEAN / "events_clean.parquet", index=False)
cart[keep].to_parquet(CLEAN / "events_cart_sessions.parquet", index=False)
(RES / "ga4__clean.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
pd.DataFrame([ends]).to_csv(RES / "paper2__ga4-s3-descriptives.csv", index=False, lineterminator="\n")
(RES / "paper2__ga4-p2b-prediction.json").write_text(json.dumps(p2b, indent=2), encoding="utf-8")
print(json.dumps(stats, indent=2, default=str))
print(pd.Series(ends).to_string())
print(json.dumps(p2b, indent=2))
