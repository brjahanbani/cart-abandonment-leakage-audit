"""
ga4_models.py
=============

C2 step S4 (rules: docs/paper2/c2_ga4_rules_2026-12-19.md, Zenodo 10.5281/zenodo.25417837):
models, gaps and the scoring of P1-P7 on the GA4 sample. Run after ga4_build_events.py (S3).

Tables (rules §3.5): paper 1's own feature functions (0-Shared/paper1_protocol.py,
completed_features and prefix_features), one session at a time. GA4 events carry item arrays, so
three features are read from the arrays instead of the single itemid column (rules §2):
unique_items_count (distinct item ids), repeated_views_of_cart_items (view-item entries whose item
was carted by then) and, for the history and product facts, the first carted item (first item of the
first add-to-cart event). Hour of day and day of week use fixed UTC-8 (rules §1). Counts are counts of
events.

Runs (protocol unchanged; seeds 11..55):
  group A        run_plan(): every model paper 1 fitted (completed table x 4 configurations x 3 splits;
                 first add-to-cart table x 2 splits; DT, RF at seed 42 where paper 1 fitted them)
  L6 + product   counts_only vs counts + checkout steps (completed table, 3 splits); PREFIX13 vs
                 PREFIX13 + product facts (price of the first carted item, item categories seen so far)
  history        the Oct 2 probe protocol (group_b_rees46.probe_auc): asof / full_loo / full
  gaps           headline_cis.py: L1, L2 (+ last-add recency, not ending on a cart), L6, L4, L5, L4+L5;
                 L2 and L6 again under GA's own sessions (rules §3.3, secondary)
  controls       negative_control.py: prefix13, + history before the first add, + product facts
Scoring: P1-P4, P2b, P6 from the numbers (rules §5); P5, P7 in docs/paper2/c2_ga4_steps.md.

Outputs (aggregate only): 5-Results/ga4__paper1-replication__{runs,summary}.csv,
ga4__extras-funnel-product.csv, ga4__history-window.csv, ga4__label-checks.json,
paper2__headline-cis__ga4.csv, paper2__negative-control__ga4.csv, paper2__ga4-predictions.csv
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "0-Shared"))
from paper1_protocol import (  # noqa: E402
    COMPLETED_CONFIGS, PREFIX13, SEEDS, completed_features, fit_predict, models, prefix_features,
    prepare, retail_rocket_reference, run_plan, split, summarize)

CLEAN = ROOT / "1-Data/ga4/clean"
RES = ROOT / "5-Results"
PURCHASE = "transaction"
LOCAL_OFFSET_MS = -8 * 3600 * 1000
STEPS = ["checkout_begin", "checkout_shipping", "checkout_payment"]
FUNNEL = ["checkout_step_count", "reached_payment"]
PRODUCT = ["first_item_price", "categories_so_far"]
HIST = ["item_cr_asof", "vis_txns_asof"]
MISSING = {"", "(not set)", None}


def ids(items):
    """Item ids of one event, in array order, missing ones left out (rules §2)."""
    return [i["item_id"] for i in items if i["item_id"] not in MISSING]


def cats(items):
    return {i["item_category"] for i in items if i["item_category"] not in MISSING}


def first_price(items):
    for i in items:
        if i["item_id"] not in MISSING:
            return np.nan if i["price"] is None else float(i["price"])
    return np.nan


# ============================================================================
# TABLES
# ============================================================================
def build_tables(ev):
    """Completed-session and first add-to-cart tables of one session definition."""
    ev = ev.sort_values(["session_key", "timestamp"], kind="stable").reset_index(drop=True)
    ev["event"] = ev["event"].astype(str)
    ev["itemid"] = None                         # item features come from the arrays (below)
    comp, pref = {}, {}
    for sk, g in ev.groupby("session_key", sort=False):
        e, ts, items = g["event"].values, g["timestamp"].values, g["items"].values
        row = completed_features(g, PURCHASE)
        row["unique_items_count"] = len({x for a in items for x in ids(a)})
        row.update(visitorid=g["visitorid"].iat[0], start_ts=int(ts[0]),
                   checkout_step_count=int(np.isin(e, STEPS).sum()),
                   reached_payment=int((e == "checkout_payment").any()))
        comp[sk] = row
        t0 = ts[e == "addtocart"].min()
        buys = ts[e == PURCHASE]
        if len(buys) and buys.min() <= t0:
            continue                             # bought before the first add (paper 1, IV-C)
        p = prefix_features(g, t0)
        keep = ts <= t0
        pe, pitems = e[keep], items[keep]
        carted = {x for a, ev_ in zip(pitems, pe) if ev_ == "addtocart" for x in ids(a)}
        first_add = pitems[pe == "addtocart"][0]
        local = pd.to_datetime(int(t0) + LOCAL_OFFSET_MS, unit="ms")
        p.update(unique_items_count=len({x for a in pitems for x in ids(a)}),
                 repeated_views_of_cart_items=sum(x in carted for a, ev_ in zip(pitems, pe)
                                                  if ev_ == "view" for x in ids(a)),
                 hour_of_day=local.hour, day_of_week=local.dayofweek,
                 visitorid=g["visitorid"].iat[0], start_ts=int(ts[0]), t0=int(t0),
                 y=int(len(buys) > 0 and buys.min() > t0),
                 first_item=(ids(first_add) or [None])[0], first_item_price=first_price(first_add),
                 categories_so_far=len(set().union(*[cats(a) for a in pitems])))
        pref[sk] = p
    comp = pd.DataFrame.from_dict(comp, orient="index")
    pref = pd.DataFrame.from_dict(pref, orient="index")
    return ev, comp, pref


cart = pd.read_parquet(CLEAN / "events_cart_sessions.parquet")
ev, completed, prefix = build_tables(cart)
assert completed["y"].sum() == json.loads((RES / "ga4__clean.json").read_text())["cart_sessions_with_transaction"]
print(f"tables: {len(completed)} cart sessions ({completed['y'].mean():.4f} bought); "
      f"{len(prefix)} first add-to-cart rows ({prefix['y'].mean():.4f} positive)", flush=True)

# GA's own sessions (secondary): every clean event, key = visitor + ga_session_id
allev = pd.read_parquet(CLEAN / "events_clean.parquet")
ga = allev.assign(session_key=allev["visitorid"].astype(str) + "_ga"
                  + allev["ga_session_id"].astype("int64").astype(str))
ga = ga[ga["session_key"].isin(ga.loc[ga["event"].astype(str) == "addtocart", "session_key"].unique())]
_, completed_ga, _ = build_tables(ga)
print(f"GA sessions: {len(completed_ga)} cart sessions", flush=True)

# ============================================================================
# HISTORY (group_b_rees46.py B3, from every clean event; items from the arrays)
# ============================================================================
allev["event"] = allev["event"].astype(str)
# one row per (event, distinct item of the event): an item's adds and purchases
expl = pd.DataFrame([(t, i, sk, e) for t, a, sk, e in zip(allev["timestamp"], allev["items"],
                                                          allev["session_key"], allev["event"])
                     if e in ("addtocart", PURCHASE) for i in dict.fromkeys(ids(a))],
                    columns=["timestamp", "itemid", "session_key", "event"])
adds, ibuys = expl[expl["event"] == "addtocart"], expl[expl["event"] == PURCHASE]
buys = allev[allev["event"] == PURCHASE]
add_t = {i: np.sort(g.values) for i, g in adds.groupby("itemid")["timestamp"]}
buy_t = {i: np.sort(g.values) for i, g in ibuys.groupby("itemid")["timestamp"]}
vis_t = {v: np.sort(g.values) for v, g in buys.groupby("visitorid")["timestamp"]}
own_item_adds = adds.groupby(["session_key", "itemid"]).size()
own_item_buys = ibuys.groupby(["session_key", "itemid"]).size()
own_buys = buys.groupby("session_key").size()
EMPTY = np.array([], dtype="int64")
hist = {}
for sk, item, t0, vis in zip(prefix.index, prefix["first_item"], prefix["t0"], prefix["visitorid"]):
    at, bt, vt = add_t.get(item, EMPTY), buy_t.get(item, EMPTY), vis_t.get(vis, EMPTY)
    oa, ob = int(own_item_adds.get((sk, item), 0)), int(own_item_buys.get((sk, item), 0))
    hist[sk] = ((np.searchsorted(bt, t0, "left") + 1) / (np.searchsorted(at, t0, "left") + 2),
                (len(bt) - ob + 1) / (len(at) - oa + 2),
                (len(bt) + 1) / (len(at) + 2),
                np.searchsorted(vt, t0, "left"),
                len(vt) - int(own_buys.get(sk, 0)),
                len(vt))
prefix = prefix.join(pd.DataFrame.from_dict(hist, orient="index", columns=[
    "item_cr_asof", "item_cr_full_loo", "item_cr_full", "vis_txns_asof", "vis_txns_full_loo",
    "vis_txns_full"]))
assert (prefix["item_cr_full_loo"] > 0).all() and (prefix["vis_txns_full_loo"] >= 0).all()

# ============================================================================
# LABEL CHECKS (paper 1, IV-C; rules §4 L3: no removals are logged on GA4)
# ============================================================================
pairs = lambda name: {(sk, i) for sk, a, e in zip(ev["session_key"], ev["items"], ev["event"])  # noqa: E731
                      if e == name for i in ids(a)}
carted, bought = pairs("addtocart"), pairs(PURCHASE)
paid = set(completed.index[completed["y"] == 1])
not_bought = {s for s, i in carted if s in paid and (s, i) not in bought}
label = {"cart_sessions": len(completed), "purchased_sessions": len(paid),
         "purchase_before_first_add_removed": int(len(completed) - len(prefix)),
         "purchased_sessions_with_carted_item_not_bought_not_removed": len(not_bought),
         "share_of_purchased_sessions": round(len(not_bought) / len(paid), 4),
         "first_add_rows": len(prefix), "first_add_positive_rate": round(float(prefix["y"].mean()), 4),
         "ga_sessions_cart_sessions": len(completed_ga)}
(RES / "ga4__label-checks.json").write_text(json.dumps(label, indent=2), encoding="utf-8")
print(json.dumps(label, indent=2), flush=True)


# ============================================================================
# GAPS: copied unchanged from 9-Paper2/headline_cis.py (that file runs every dataset on import)
# ============================================================================
SEED, N_BOOT = 42, 1000


def paired_ci(y, p_leaky, p_fair, groups=None):
    """Percentile interval of the AUC difference; resamples sessions, or visitors if given."""
    rng = np.random.default_rng(SEED)
    if groups is None:
        draws = (rng.integers(0, len(y), size=len(y)) for _ in range(N_BOOT))
    else:
        codes, uniq = pd.factorize(groups)
        members = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
        draws = (np.concatenate([members[k] for k in rng.integers(0, len(uniq), size=len(uniq))])
                 for _ in range(N_BOOT))
    d = []
    for i in draws:
        if len(np.unique(y[i])) == 2:
            d.append(roc_auc_score(y[i], p_leaky[i]) - roc_auc_score(y[i], p_fair[i]))
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def paper1_pair(df, leaky_cols, fair_cols, table, seed=SEED, keep=None):
    """keep: optional boolean column of df; the test sessions are then limited to it."""
    tr, te = split(df, "visitor_grouped", seed, table)
    probs = []
    for cols in (leaky_cols, fair_cols):
        X_tr, X_te, y_tr, y_te = prepare(df, cols, tr, te)
        m = models(seed, y_tr, extra=False)["XGB"]
        m.fit(X_tr, y_tr)
        probs.append(m.predict_proba(X_te)[:, 1])
    k = df[keep].values[te] if keep else np.ones(len(te), bool)
    return y_te[k], probs[0][k], probs[1][k], df["visitorid"].values[te][k]


def probe_pair(df, leaky_cols, fair_cols, seed=SEED):
    i_tr, i_te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed)
                      .split(df, groups=df["visitorid"]))
    y = df["y"].values
    probs = []
    for cols in (leaky_cols, fair_cols):
        m = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, tree_method="hist",
                          scale_pos_weight=(y[i_tr] == 0).sum() / (y[i_tr] == 1).sum(),
                          random_state=seed, eval_metric="logloss", n_jobs=-1)
        m.fit(df[cols].values[i_tr], y[i_tr])
        probs.append(m.predict_proba(df[cols].values[i_te])[:, 1])
    return y[i_te], probs[0], probs[1], df["visitorid"].values[i_te]


rows = []


def record(mech, dataset, pair):
    """pair(seed) -> (y, p_leaky, p_fair, visitor ids of the test sessions)."""
    gaps = {}
    for s in SEEDS:
        y, pl, pf, vis = pair(s)
        gaps[s] = roc_auc_score(y, pl) - roc_auc_score(y, pf)
        if s == SEED:
            al, af = roc_auc_score(y, pl), roc_auc_score(y, pf)
            lo, hi = paired_ci(y, pl, pf)
            vlo, vhi = paired_ci(y, pl, pf, groups=vis)
            n, n_vis = len(y), len(np.unique(vis))
    rows.append({"mechanism": mech, "dataset": dataset, "auc_leaky": al, "auc_fair": af,
                 "gap": al - af, "gap_ci_lo": lo, "gap_ci_hi": hi,
                 "gap_ci_vis_lo": vlo, "gap_ci_vis_hi": vhi,
                 "gap_seed_min": min(gaps.values()), "gap_seed_max": max(gaps.values()),
                 "n_test": n, "n_test_visitors": n_vis})
    print(f"{mech:32s} {dataset:14s} {al:.3f} vs {af:.3f}  gap {al - af:+.3f} "
          f"[{lo:+.3f}, {hi:+.3f}] visitors [{vlo:+.3f}, {vhi:+.3f}] "
          f"seeds {min(gaps.values()):+.3f}..{max(gaps.values()):+.3f}  n={n}", flush=True)


ORIG, COUNTS = COMPLETED_CONFIGS["original_completed"], COMPLETED_CONFIGS["counts_only"]
PROXY = COMPLETED_CONFIGS["target_proxy"]
PROXY_FAIR = [c for c in PROXY if c != "event_count"]
NO_RECENCY = [c for c in ORIG if c != "recency_last_cart_seconds"]


def completed_rows(name, comp, l1=True):
    if l1:
        record("L1 count reconstructs the label", name,
               lambda s: paper1_pair(comp, PROXY, PROXY_FAIR, "completed", s))
    record("L2 completed-session timing", name,
           lambda s: paper1_pair(comp, ORIG, COUNTS, "completed", s))
    record("L2 last-add recency", name,
           lambda s: paper1_pair(comp, ORIG, NO_RECENCY, "completed", s))
    comp = comp.assign(not_ending_on_cart=comp["recency_last_cart_seconds"] > 3)
    record("L2 not ending on a cart", name,
           lambda s: paper1_pair(comp, ORIG, COUNTS, "completed", s, keep="not_ending_on_cart"))


def history_rows(name, pref, base):
    w = {k: base + [f"item_cr_{k}", f"vis_txns_{k}"] for k in ("full", "full_loo", "asof")}
    record("L4 history incl. the scored purchase", name, lambda s: probe_pair(pref, w["full"], w["full_loo"], s))
    record("L5 history incl. later purchases", name, lambda s: probe_pair(pref, w["full_loo"], w["asof"], s))
    record("L4+L5 whole-period history", name, lambda s: probe_pair(pref, w["full"], w["asof"], s))


# probe protocol (group_b_rees46.probe_auc, unchanged)
def probe_auc(pref, feats, kind, seed):
    if kind == "temporal":
        tr = (pref["start_ts"].rank(method="first") <= 0.8 * len(pref)).values
    else:
        i_tr, _ = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed)
                       .split(pref, groups=pref["visitorid"]))
        tr = np.zeros(len(pref), bool)
        tr[i_tr] = True
    te, y = ~tr, pref["y"].values
    m = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, tree_method="hist",
                      scale_pos_weight=(y[tr] == 0).sum() / (y[tr] == 1).sum(),
                      random_state=seed, eval_metric="logloss", n_jobs=-1)
    m.fit(pref[feats].values[tr], y[tr])
    return roc_auc_score(y[te], m.predict_proba(pref[feats].values[te])[:, 1])


# ============================================================================
# RUNS
# ============================================================================
def main():
    """Every run and the scoring; importing the module only builds the tables (ci_audit_extra.py)."""
    prefix["y"] = prefix["y"].astype(int)
    completed["y"] = completed["y"].astype(int)
    completed_ga["y"] = completed_ga["y"].astype(int)

    # group A
    runs = run_plan(completed, prefix[["visitorid", "start_ts", "y"] + PREFIX13])
    summary = summarize(runs, retail_rocket_reference(RES))
    runs.round(4).to_csv(RES / "ga4__paper1-replication__runs.csv", index=False)
    summary.round(4).to_csv(RES / "ga4__paper1-replication__summary.csv", index=False)
    print(summary.round(3).to_string(index=False), flush=True)

    # L6 + product facts (extras_funnel_product.py plan)
    xr = []
    for table, config, cols, df in [("completed", "counts_only", COUNTS, completed),
                                    ("completed", "counts_plus_funnel", COUNTS + FUNNEL, completed),
                                    ("first_add_k0", "prefix13", PREFIX13, prefix),
                                    ("first_add_k0", "prefix13_plus_product", PREFIX13 + PRODUCT, prefix)]:
        for kind in (["stratified", "visitor_grouped", "temporal"] if table == "completed"
                     else ["visitor_grouped", "temporal"]):
            for seed in SEEDS:
                tr, te = split(df, kind, seed, table)
                X_tr, X_te, y_tr, y_te = prepare(df, cols, tr, te)
                for name, m in models(seed, y_tr, extra=False).items():
                    xr.append({"table": table, "config": config, "split": kind, "model": name, "seed": seed,
                               "roc_auc": roc_auc_score(y_te, fit_predict(name, m, X_tr, y_tr, X_te))})
    xs = (pd.DataFrame(xr).groupby(["table", "config", "split", "model"], sort=False)["roc_auc"]
          .agg(roc_auc="mean", roc_sd="std").reset_index())
    xs.round(4).to_csv(RES / "ga4__extras-funnel-product.csv", index=False)
    print(xs.round(3).to_string(index=False), flush=True)

    # history window (probe protocol)
    hw = []
    for w, name, feats in [("none", "base", PREFIX13)] + [
            (w, n, f) for w in ["asof", "full_loo", "full"]
            for n, f in (("agg_only", [f"item_cr_{w}", f"vis_txns_{w}"]),
                         ("base+agg", PREFIX13 + [f"item_cr_{w}", f"vis_txns_{w}"]))]:
        res = {k: [probe_auc(prefix, feats, k, s) for s in SEEDS] for k in ["visitor_grouped", "temporal"]}
        hw.append({"window": w, "features": name,
                   "visitor_auc": np.mean(res["visitor_grouped"]), "visitor_sd": np.std(res["visitor_grouped"]),
                   "temporal_auc": np.mean(res["temporal"]), "temporal_sd": np.std(res["temporal"])})
    hw = pd.DataFrame(hw)
    hw.round(4).to_csv(RES / "ga4__history-window.csv", index=False)
    print(hw.round(3).to_string(index=False), flush=True)

    # paired gaps
    completed_rows("ga4", completed)
    record("L6 checkout steps", "ga4", lambda s: paper1_pair(completed, COUNTS + FUNNEL, COUNTS, "completed", s))
    history_rows("ga4", prefix, PREFIX13)
    record("L2 completed-session timing", "ga4_ga_sessions",
           lambda s: paper1_pair(completed_ga, ORIG, COUNTS, "completed", s))
    record("L6 checkout steps", "ga4_ga_sessions",
           lambda s: paper1_pair(completed_ga, COUNTS + FUNNEL, COUNTS, "completed", s))
    gaps = pd.DataFrame(rows)
    gaps.round(4).to_csv(RES / "paper2__headline-cis__ga4.csv", index=False)

    # negative controls (negative_control.py, unchanged logic)
    nc = []
    for name, cols in {"prefix13": PREFIX13, "prefix13_hist": PREFIX13 + HIST,
                       "prefix13_product": PREFIX13 + PRODUCT}.items():
        true_auc, perm_auc = [], []
        for seed in SEEDS:
            tr, te = split(prefix, "visitor_grouped", seed, "first_add_k0")
            X_tr, X_te, y_tr, y_te = prepare(prefix, cols, tr, te)
            for target, store in ((y_tr, true_auc), (np.random.default_rng(seed).permutation(y_tr), perm_auc)):
                m = models(seed, target, extra=False)["XGB"]
                m.fit(X_tr, target)
                store.append(roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]))
        single = {c: roc_auc_score(prefix["y"], prefix[c].fillna(0).values) for c in cols
                  if prefix[c].fillna(0).nunique() > 1}
        best = max(single, key=lambda c: max(single[c], 1 - single[c]))
        nc.append({"dataset": "ga4", "config": name, "n": len(prefix),
                   "true_auc": np.mean(true_auc), "true_sd": np.std(true_auc),
                   "permuted_auc": np.mean(perm_auc), "permuted_sd": np.std(perm_auc),
                   "permuted_min": np.min(perm_auc), "permuted_max": np.max(perm_auc),
                   "max_single_feature": best, "max_single_feature_auc": max(single[best], 1 - single[best])})
    nc = pd.DataFrame(nc)
    nc.round(4).to_csv(RES / "paper2__negative-control__ga4.csv", index=False)
    print(nc.round(3).to_string(index=False), flush=True)

    # ============================================================================
    # SCORING (rules §5)
    # ============================================================================
    g = gaps[gaps["dataset"] == "ga4"].set_index("mechanism")
    p2b = json.loads((RES / "paper2__ga4-p2b-prediction.json").read_text())
    ident = pd.read_csv(RES / "paper2__ga4-s3-descriptives.csv")["identity_holds"].iat[0]
    l1, l2, l4, l6 = (g.loc[m] for m in ["L1 count reconstructs the label", "L2 completed-session timing",
                                          "L4 history incl. the scored purchase", "L6 checkout steps"])
    first = summary[(summary["table"] == "first_add_k0")]
    gain_l5 = (hw.query("window == 'full_loo' and features == 'base+agg'")[["visitor_auc", "temporal_auc"]].values.mean()
               - hw.query("window == 'asof' and features == 'base+agg'")[["visitor_auc", "temporal_auc"]].values.mean())
    l5 = g.loc["L5 history incl. later purchases"]
    l5_label = ("unstable" if l5["gap_seed_min"] < 0 < l5["gap_seed_max"]
                else ("yes" if gain_l5 >= 0.03 else "weak"))
    pred = [
        {"prediction": "P1 L6 sign (gap >= +0.10, session interval low end > +0.05)",
         "value": f"{l6['gap']:+.3f} [{l6['gap_ci_lo']:+.3f}, {l6['gap_ci_hi']:+.3f}]",
         "confirmed": bool(l6["gap"] >= 0.10 and l6["gap_ci_lo"] > 0.05)},
        {"prediction": "P1 L6 size (+0.10 to +0.40)", "value": f"{l6['gap']:+.3f}",
         "confirmed": bool(0.10 <= l6["gap"] <= 0.40)},
        {"prediction": "P2 L2 > 0, interval excludes 0",
         "value": f"{l2['gap']:+.3f} [{l2['gap_ci_lo']:+.3f}, {l2['gap_ci_hi']:+.3f}]",
         "confirmed": bool(l2["gap"] > 0 and l2["gap_ci_lo"] > 0)},
        {"prediction": f"P2b L2 in [{p2b['predicted_leak_low']:+.3f}, {p2b['predicted_leak_high']:+.3f}]",
         "value": f"{l2['gap']:+.3f}",
         "confirmed": bool(p2b["predicted_leak_low"] <= l2["gap"] <= p2b["predicted_leak_high"])},
        {"prediction": "P3 L4 > 0, interval excludes 0",
         "value": f"{l4['gap']:+.3f} [{l4['gap_ci_lo']:+.3f}, {l4['gap_ci_hi']:+.3f}]",
         "confirmed": bool(l4["gap"] > 0 and l4["gap_ci_lo"] > 0)},
        {"prediction": "P4 identity share strictly between 0 and 100%; L1 > 0, interval excludes 0",
         "value": f"identity {ident:.1%}; L1 {l1['gap']:+.3f} [{l1['gap_ci_lo']:+.3f}, {l1['gap_ci_hi']:+.3f}]",
         "confirmed": bool(0 < ident < 1 and l1["gap"] > 0 and l1["gap_ci_lo"] > 0)},
        {"prediction": "P6 first add-to-cart: all four models' mean ROC-AUC < 0.70 on every split",
         "value": "; ".join(f"{r.model} {r.split} {r.roc_auc:.3f}" for r in first.itertuples()),
         "confirmed": bool((first["roc_auc"] < 0.70).all())},
        {"prediction": "L5 (no prediction): label", "value": f"{l5_label}; mean gain {gain_l5:+.3f}; seed-42 gap "
         f"{l5['gap']:+.3f}, seeds {l5['gap_seed_min']:+.3f} to {l5['gap_seed_max']:+.3f}", "confirmed": None},
    ]
    pred = pd.DataFrame(pred)
    pred.to_csv(RES / "paper2__ga4-predictions.csv", index=False, lineterminator="\n")
    print(pred.to_string(index=False))


if __name__ == "__main__":
    main()
