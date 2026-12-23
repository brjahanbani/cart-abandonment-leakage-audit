"""
d1_checker.py
=============

D1 (docs/paper2/d1_rules_2026-12-23.md, committed c4a926a before this code): an automated leakage
checker with two tests, run on the public datasets' configurations.

  T1 count identity (Q4')           a {-1, 0, +1} combination of count columns that separates the
                                    label (ROC-AUC >= 0.999 exact, >= 0.90 approximate)
  T2 point-in-time invariance       each feature recomputed after removing events later than the
     (Q5, Q10, Q11)                 prediction moment, in the scored session (own) or everywhere
                                    (global); a column that changes is flagged

  python 9-Paper2/d1_checker.py <dataset>     retail_rocket | rees46_oct | rees46_nov | taobao | ga4
  python 9-Paper2/d1_checker.py summary

Writes 5-Results/paper2__d1__<dataset>.csv, paper2__d1__integrity__<dataset>.csv, and with
"summary" paper2__d1__summary.csv and paper2__d1__gate.json.
"""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent.parent
for sub in ["0-Shared", "8-REES46", "9-Paper2", "6-Point-In-Time/probes"]:
    sys.path.insert(0, str(ROOT / sub))
from paper1_protocol import COMPLETED_CONFIGS, PREFIX13, completed_features, prefix_features  # noqa: E402

RES = ROOT / "5-Results"
DATASETS = ["retail_rocket", "rees46_oct", "rees46_nov", "taobao", "ga4"]
PURCHASE = "transaction"
T1_ROWS, T1_MAX_COLS, T1_EXACT, T1_APPROX = 50_000, 8, 0.999, 0.90
T2_N, TOL = 300, 1e-9
PROXY = COMPLETED_CONFIGS["target_proxy"]
ORIG = COMPLETED_CONFIGS["original_completed"]
COUNTS = COMPLETED_CONFIGS["counts_only"]
TIMING = COMPLETED_CONFIGS["timing_only"]
COMPLETED_COLS = ["event_count", "view_count", "addtocart_count", "view_to_cart_ratio", "unique_items_count",
                  "session_age_seconds", "inter_event_interval_mean", "recency_last_cart_seconds"]
HIST = {w: [f"item_cr_{w}", f"vis_txns_{w}"] for w in ("full", "full_loo", "asof")}
HIST_ALL = [c for w in ("asof", "full_loo", "full") for c in HIST[w]]
FUNNEL = ["checkout_step_count", "reached_payment"]


# ============================================================================
# T1: count identity
# ============================================================================
def fast_auc(score, y):
    r = rankdata(score)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def t1(table, y, cols):
    rng = np.random.default_rng(0)
    idx = rng.choice(len(table), size=min(T1_ROWS, len(table)), replace=False)
    X, yy = table[cols].iloc[idx], np.asarray(y)[idx]
    count_cols = [c for c in cols
                  if X[c].notna().all() and (X[c] >= 0).all() and np.allclose(X[c], np.round(X[c]))
                  and X[c].nunique() > 1]
    # at most T1_MAX_COLS non-zero coefficients per combination (rules section 8, 23 Dec)
    M = X[count_cols].to_numpy(float)
    combos = np.array([c for c in itertools.product((-1, 0, 1), repeat=len(count_cols))
                       if 0 < sum(map(abs, c)) <= T1_MAX_COLS], float)
    n1 = yy.sum()
    n0 = len(yy) - n1
    aucs = []
    for i in range(0, len(combos), 200):  # columnwise ranks, 200 combinations at a time
        r = rankdata(M @ combos[i:i + 200].T, axis=0)
        aucs.append((r[yy == 1].sum(axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0))
    aucs = np.concatenate(aucs)
    j = int(np.argmax(aucs))
    auc, coef = float(aucs[j]), tuple(int(k) for k in combos[j])
    named = [c for c, k in zip(count_cols, coef) if k]
    verdict = "exact" if auc >= T1_EXACT else ("approximate" if auc >= T1_APPROX else "none")
    combo = " ".join(f"{'+' if k > 0 else '-'}{c}" for c, k in zip(count_cols, coef) if k)
    return {"t1_count_cols": " ".join(count_cols), "t1_best_auc": auc, "t1_combo": combo,
            "t1_verdict": verdict, "t1_named": named if verdict != "none" else []}


# ============================================================================
# T2: point-in-time invariance
# ============================================================================
def censor_own(log, sk, t0):
    return {k: f[~((f["session_key"] == sk) & (f["timestamp"] > t0))] for k, f in log.items()}


def censor_global(log, t0):
    return {k: f[f["timestamp"] <= t0] for k, f in log.items()}


def same(a, b):
    if pd.isna(a) and pd.isna(b):
        return True
    if pd.isna(a) or pd.isna(b):
        return False
    return abs(float(a) - float(b)) <= TOL * max(1.0, abs(float(a)))


def t2(funcs, log, sample):
    """funcs: name -> f(log, sk, t0) -> {column: value}. Returns per column: values on the log as it
    is (for the integrity check) and the share of sessions changed under each censoring."""
    orig, own, glob = {}, {}, {}
    for sk, t0 in zip(sample.index, sample["t0"]):
        lo, lg = censor_own(log, sk, t0), censor_global(log, t0)
        for name, f in funcs.items():
            v0, v1, v2 = f(log, sk, t0), f(lo, sk, t0), f(lg, sk, t0)
            for c in v0:
                k = f"{name}:{c}"  # completed and prefix share column names
                orig.setdefault(k, {})[sk] = v0[c]
                own.setdefault(k, []).append(not same(v0[c], v1[c]))
                glob.setdefault(k, []).append(not same(v0[c], v2[c]))
    return (pd.DataFrame(orig),
            {c: float(np.mean(v)) for c, v in own.items()}, {c: float(np.mean(v)) for c, v in glob.items()})


# ============================================================================
# FEATURE FUNCTIONS (per session; the paper's reference code or per-session bulk code)
# ============================================================================
def session(log, sk):
    S = log["S"]
    return S[S["session_key"] == sk].sort_values("timestamp", kind="stable")


def first_add_item(g):
    return g.loc[g["event"] == "addtocart", "itemid"].iloc[0]


def f_completed(log, sk, t0):
    d = completed_features(session(log, sk), PURCHASE)
    return {c: d[c] for c in COMPLETED_COLS}


def f_prefix(log, sk, t0):
    return prefix_features(session(log, sk), t0)


def history(H, sk, t0, item, vis):
    """group_b_rees46.py B3, one session."""
    adds = np.sort(H.loc[(H["event"] == "addtocart") & (H["itemid"] == item), "timestamp"].values)
    ib = H[(H["event"] == PURCHASE) & (H["itemid"] == item)]
    buys_item = np.sort(ib["timestamp"].values)
    vb = np.sort(H.loc[(H["event"] == PURCHASE) & (H["visitorid"] == vis), "timestamp"].values)
    own = H["session_key"] == sk
    oa = int(((H["event"] == "addtocart") & (H["itemid"] == item) & own).sum())
    ob = int(((ib["session_key"] == sk)).sum())
    own_buys = int(((H["event"] == PURCHASE) & own).sum())
    return {"item_cr_asof": (np.searchsorted(buys_item, t0, "left") + 1) / (np.searchsorted(adds, t0, "left") + 2),
            "item_cr_full_loo": (len(buys_item) - ob + 1) / (len(adds) - oa + 2),
            "item_cr_full": (len(buys_item) + 1) / (len(adds) + 2),
            "vis_txns_asof": int(np.searchsorted(vb, t0, "left")),
            "vis_txns_full_loo": len(vb) - own_buys,
            "vis_txns_full": len(vb)}


def f_hist(log, sk, t0):
    g = session(log, sk)
    return history(log["H"], sk, t0, first_add_item(g), g["visitorid"].iat[0])


def f_product_rees46(log, sk, t0):
    g = session(log, sk)
    p = g[g["timestamp"] <= t0]
    fa = p[p["event"] == "addtocart"].iloc[0]
    return {"first_item_price": float(fa["price"]), "first_item_has_brand": int(pd.notna(fa["brand"])),
            "categories_so_far": p["category_id"].nunique(),
            "removals_so_far": int((p["event"] == "remove_from_cart").sum())}


def f_product_taobao(log, sk, t0):
    p = session(log, sk)
    p = p[p["timestamp"] <= t0]
    return {"categories_so_far": p["category_id"].nunique(), "favourites_so_far": int((p["event"] == "fav").sum())}


# ============================================================================
# DATASETS: log, sampled sessions, paper tables, configurations, feature functions
# ============================================================================
def load(dataset):
    if dataset == "retail_rocket":
        import agg_probe as src  # paper 2's Retail Rocket first-add table with history (prints its probe)
        pref = src.pref.set_index("session_key")
        pref["t0"], pref["item"] = pref["cart_ts"], pref["itemid"]
        comp = pd.read_csv(ROOT / "1-Data/completed-session/cart_session_features.csv").set_index("session_key")
        comp["y"] = comp["has_transaction"].astype(int)
        ev = pd.read_csv(ROOT / "1-Data/events_clean.csv",
                         usecols=["timestamp", "visitorid", "event", "itemid", "session_key"])
        log = {"S": ev, "H": ev}
        product, f_prod = [], None
        funcs_extra = {}
    elif dataset == "ga4":
        return load_ga4()
    else:
        sys.argv = [sys.argv[0]] + {"rees46_oct": ["--from", "2019-10-09"], "rees46_nov": ["--month", "2019-Nov"],
                                    "taobao": ["--dataset", "taobao"]}[dataset]
        import group_b_rees46 as gb
        pref, comp = gb.pref, gb.a.completed
        cols = ["timestamp", "visitorid", "event", "itemid", "session_key", "category_id"] + \
            ([] if gb.a.TAOBAO else ["price", "brand"])
        S = pd.read_parquet(gb.CLEAN / "events_cart_sessions.parquet", columns=cols)
        S["event"] = S["event"].astype(str)
        log = {"S": S, "H": gb.allev[["timestamp", "visitorid", "event", "itemid", "session_key"]]}
        product = gb.PRODUCT
        f_prod = f_product_taobao if gb.a.TAOBAO else f_product_rees46
        funcs_extra = {}
    funcs = {"completed": f_completed, "prefix": f_prefix, "hist": f_hist, **funcs_extra}
    if f_prod:
        funcs["product"] = f_prod
    return pref, comp, log, product, funcs, []


def load_ga4():
    import ga4_models as g4
    pref, comp = g4.prefix, g4.completed
    S = g4.ev.copy()                                           # itemid is None, items are arrays
    allev = g4.allev
    expl = pd.DataFrame([(t, i, sk, e, v) for t, a, sk, e, v in zip(allev["timestamp"], allev["items"],
                                                                    allev["session_key"], allev["event"],
                                                                    allev["visitorid"])
                         if e in ("addtocart", PURCHASE) for i in dict.fromkeys(g4.ids(a))],
                        columns=["timestamp", "itemid", "session_key", "event", "visitorid"])
    buys = allev.loc[allev["event"] == PURCHASE, ["timestamp", "visitorid", "session_key"]]
    log = {"S": S, "X": expl, "B": buys}

    def f_comp(log, sk, t0):
        g = session(log, sk)
        d = completed_features(g, PURCHASE)
        d["unique_items_count"] = len({x for a in g["items"].values for x in g4.ids(a)})
        return {c: d[c] for c in COMPLETED_COLS}

    def f_pref(log, sk, t0):
        g = session(log, sk)
        p = prefix_features(g, t0)
        keep = g["timestamp"].values <= t0
        pe, pitems = g["event"].values[keep], g["items"].values[keep]
        carted = {x for a, e in zip(pitems, pe) if e == "addtocart" for x in g4.ids(a)}
        local = pd.to_datetime(int(t0) + g4.LOCAL_OFFSET_MS, unit="ms")
        p.update(unique_items_count=len({x for a in pitems for x in g4.ids(a)}),
                 repeated_views_of_cart_items=sum(x in carted for a, e in zip(pitems, pe)
                                                  if e == "view" for x in g4.ids(a)),
                 hour_of_day=local.hour, day_of_week=local.dayofweek)
        return p

    def f_prod(log, sk, t0):
        g = session(log, sk)
        keep = g["timestamp"].values <= t0
        pe, pitems = g["event"].values[keep], g["items"].values[keep]
        first_add = pitems[pe == "addtocart"][0]
        return {"first_item_price": g4.first_price(first_add),
                "categories_so_far": len(set().union(*[g4.cats(a) for a in pitems]))}

    def f_funnel(log, sk, t0):
        e = session(log, sk)["event"].values
        return {"checkout_step_count": int(np.isin(e, g4.STEPS).sum()),
                "reached_payment": int((e == "checkout_payment").any())}

    def f_hist_ga4(log, sk, t0):
        g = session(log, sk)
        keep = g["timestamp"].values <= t0
        pe, pitems = g["event"].values[keep], g["items"].values[keep]
        item = (g4.ids(pitems[pe == "addtocart"][0]) or [None])[0]
        X, B = log["X"], log["B"]  # item adds/purchases (exploded arrays); purchases by visitor
        adds = np.sort(X.loc[(X["event"] == "addtocart") & (X["itemid"] == item), "timestamp"].values)
        ib = X[(X["event"] == PURCHASE) & (X["itemid"] == item)]
        bt = np.sort(ib["timestamp"].values)
        vis = g["visitorid"].iat[0]
        vb = np.sort(B.loc[B["visitorid"] == vis, "timestamp"].values)
        oa = int(((X["event"] == "addtocart") & (X["itemid"] == item) & (X["session_key"] == sk)).sum())
        ob = int((ib["session_key"] == sk).sum())
        own_buys = int((B["session_key"] == sk).sum())
        return {"item_cr_asof": (np.searchsorted(bt, t0, "left") + 1) / (np.searchsorted(adds, t0, "left") + 2),
                "item_cr_full_loo": (len(bt) - ob + 1) / (len(adds) - oa + 2),
                "item_cr_full": (len(bt) + 1) / (len(adds) + 2),
                "vis_txns_asof": int(np.searchsorted(vb, t0, "left")),
                "vis_txns_full_loo": len(vb) - own_buys, "vis_txns_full": len(vb)}

    pref = pref.copy()
    pref["item"] = pref["first_item"]
    funcs = {"completed": f_comp, "prefix": f_pref, "hist": f_hist_ga4, "product": f_prod, "funnel": f_funnel}
    return pref, comp, log, g4.PRODUCT, funcs, FUNNEL


def configurations(dataset, product, funnel):
    """(mechanism, config, table, columns, truth, leaking columns, designated test)."""
    c = [("L1", "count_proxy", "completed", PROXY, "present", ["event_count"], "T1"),
         ("L2", "original_completed", "completed", ORIG, "present", TIMING, "T2_own"),
         ("L4", "prefix13_hist_full", "prefix", PREFIX13 + HIST["full"], "present", HIST["full"], "T2_own"),
         ("L5", "prefix13_hist_full_loo", "prefix", PREFIX13 + HIST["full_loo"], "present", HIST["full_loo"],
          "T2_global"),
         ("control", "prefix13", "prefix", PREFIX13, "control", [], ""),
         ("control", "prefix13_hist_asof", "prefix", PREFIX13 + HIST["asof"], "control", [], "")]
    if product:
        c.append(("control", "prefix13_product", "prefix", PREFIX13 + product, "control", [], ""))
    if funnel:
        c.append(("L6", "counts_funnel", "completed", COUNTS + funnel, "present", funnel, "T2_own"))
    return c


def key_of(table, col, product):
    """Which feature function computes a configuration's column."""
    if col in HIST_ALL:
        return f"hist:{col}"
    if col in FUNNEL:
        return f"funnel:{col}"
    if col in product:
        return f"product:{col}"
    return f"{table}:{col}"


# ============================================================================
# RUN
# ============================================================================
def reduce_log(log, sample, pref):
    """Rows any feature of the sampled sessions can read: their own events, and every event of
    their visitors and of their first-carted items (history). Censoring commutes with this."""
    sks, vis, items = set(sample.index), set(pref.loc[sample.index, "visitorid"]), set(pref.loc[sample.index, "item"])
    out = {}
    for k, f in log.items():
        keep = f["session_key"].isin(sks)
        if "visitorid" in f:
            keep |= f["visitorid"].isin(vis)
        if "itemid" in f and k != "S":
            keep |= f["itemid"].isin(items)
        out[k] = f[keep].copy()
    return out


def run(dataset):
    t_start = time.time()
    pref, comp, log, product, funcs, funnel = load(dataset)
    pref = pref.copy()
    pref["y"] = pref["y"].astype(int)
    comp = comp.copy()
    comp["y"] = comp["y"].astype(int)
    sample = pref.sample(n=T2_N, random_state=0)[["t0"]]
    red = reduce_log(log, sample, pref)
    print(f"{dataset}: first-add {len(pref)}, completed {len(comp)}; T2 sample {len(sample)}; reduced log "
          + ", ".join(f"{k} {len(f)}" for k, f in red.items()) + f" ({time.time() - t_start:.0f} s)", flush=True)
    values, own_all, glob_all = t2(funcs, red, sample)
    # integrity: recomputed (uncensored) values vs the paper's tables
    integ = []
    for key in values.columns:
        fname, col = key.split(":", 1)
        src = comp if fname in ("completed", "funnel") else pref
        paper = src.loc[values.index, col]
        mism = [sk for sk in values.index if not same(values.at[sk, key], paper.at[sk])]
        integ.append({"dataset": dataset, "column": key, "n": len(values), "mismatches": len(mism),
                      "example": mism[0] if mism else ""})
    integ = pd.DataFrame(integ)
    integ.to_csv(RES / f"paper2__d1__integrity__{dataset}.csv", index=False)
    print(f"integrity: {int(integ['mismatches'].sum())} mismatches over {len(integ)} columns x {T2_N} sessions",
          flush=True)
    if integ["mismatches"].sum():
        print(integ[integ["mismatches"] > 0].to_string(index=False))
    rows = []
    for mech, config, table, cols, truth, leaking, test in configurations(dataset, product, funnel):
        src = comp if table == "completed" else pref
        r1 = t1(src, src["y"].values, cols)
        keys = {c: key_of(table, c, product) for c in cols}
        own = {c: own_all[keys[c]] for c in cols}
        glob = {c: glob_all[keys[c]] for c in cols}
        own_cols = [c for c in cols if own[c] > 0]
        glob_cols = [c for c in cols if glob[c] > 0]
        flagged_any = set(r1["t1_named"]) | set(own_cols) | set(glob_cols)
        designated = {"T1": set(r1["t1_named"]), "T2_own": set(own_cols), "T2_global": set(glob_cols)}.get(test, set())
        rows.append({"dataset": dataset, "mechanism": mech, "config": config, "truth": truth,
                     "n_rows": len(src), **{k: v for k, v in r1.items() if k != "t1_named"},
                     "t2_own_flagged": " ".join(f"{c}({own[c]:.2f})" for c in own_cols),
                     "t2_global_flagged": " ".join(f"{c}({glob[c]:.2f})" for c in glob_cols),
                     "designated_test": test,
                     "designated_flags_leak": bool(designated & set(leaking)) if truth == "present" else None,
                     "any_test_flags_leak": bool(flagged_any & set(leaking)) if truth == "present" else None,
                     "false_alarm": bool(flagged_any) if truth == "control" else None})
        print(f"  {mech:7s} {config:24s} T1 {r1['t1_verdict']:11s} {r1['t1_best_auc']:.3f} [{r1['t1_combo']}]  "
              f"own {own_cols}  global {[c for c in glob_cols if c not in own_cols]}", flush=True)
    pd.DataFrame(rows).round(4).to_csv(RES / f"paper2__d1__{dataset}.csv", index=False)
    print(f"wrote paper2__d1__{dataset}.csv ({time.time() - t_start:.0f} s)")


def summary():
    d = pd.concat([pd.read_csv(RES / f"paper2__d1__{x}.csv") for x in DATASETS])
    integ = pd.concat([pd.read_csv(RES / f"paper2__d1__integrity__{x}.csv") for x in DATASETS])
    d.to_csv(RES / "paper2__d1__summary.csv", index=False)
    pres, ctrl = d[d["truth"] == "present"], d[d["truth"] == "control"]
    gate = {"rule": "zero false alarms on the 14 controls (rules section 5)",
            "controls": len(ctrl), "false_alarms": int(ctrl["false_alarm"].astype(bool).sum()),
            "present_in_scope": len(pres),
            "designated_flagged": int(pres["designated_flags_leak"].astype(bool).sum()),
            "any_test_flagged": int(pres["any_test_flags_leak"].astype(bool).sum()),
            "t1_l1_verdicts": dict(zip(pres.loc[pres["mechanism"] == "L1", "dataset"],
                                       pres.loc[pres["mechanism"] == "L1", "t1_verdict"])),
            "integrity_mismatches": int(integ["mismatches"].sum())}
    gate["verdict"] = "gate met" if gate["false_alarms"] == 0 else "gate not met"
    (RES / "paper2__d1__gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(d[["dataset", "mechanism", "config", "t1_verdict", "t1_best_auc", "designated_flags_leak",
             "any_test_flags_leak", "false_alarm"]].to_string(index=False))
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "summary":
        summary()
    elif arg in DATASETS:
        run(arg)
    else:
        sys.exit(__doc__)
