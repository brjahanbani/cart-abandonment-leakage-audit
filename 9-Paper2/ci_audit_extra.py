"""
ci_audit_extra.py
=================

B2 of the extension plan (docs/paper2/extension_decisions_2026-12-14.md): every ROC-AUC
difference quoted in paper2.tex should carry a paired-bootstrap interval. headline_cis.py
covers the leak gaps (L1, L2, L4, L5, L4+L5, L6). This script adds the differences it does
not cover, on the PUBLIC datasets only (the flower shop waits for the ethics approval letter;
see docs/paper2/b2_ci_audit.md):

  lr_l2           L2 gap with logistic regression (original completed set minus counts only),
                  each split: the robustness sentence "+0.08 to +0.23" of Section 3.1
  subset_drop     XGBoost, original completed set: ROC-AUC on test sessions that do not end
                  within 3 s of an add-to-cart minus ROC-AUC on all test sessions
                  ("the score hardly falls", Section 3.2)
  product_facts   first add-to-cart: 13 features + product facts minus 13 features, XGBoost
                  and LR, visitor-grouped and chronological ("+0.01 to +0.03", Discussion)
  l7_auc          first add-to-cart XGBoost on all of REES46 October and on the days from
                  9 October, each with its own interval; `l7` combines the two bootstrap
                  distributions into an unpaired interval of the difference

Setting as in headline_cis.py: seed 42; 1,000 resamples of test sessions and, to keep a
visitor's sessions together, of test visitors; percentile intervals. Models and splits from
0-Shared/paper1_protocol.py, unchanged.

  python 9-Paper2/ci_audit_extra.py retail_rocket | rees46_oct | rees46_nov | taobao
  python 9-Paper2/ci_audit_extra.py rees46_oct_all     (L7 bootstrap only)
  python 9-Paper2/ci_audit_extra.py l7                 (after rees46_oct and rees46_oct_all)

Output: 5-Results/paper2__ci-audit__<dataset>.csv; L7 bootstrap draws in
5-Results/paper2__ci-audit__l7-draws__<window>.npy (small, 1,000 values each).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
for sub in ["0-Shared", "8-REES46"]:
    sys.path.insert(0, str(ROOT / sub))
from paper1_protocol import COMPLETED_CONFIGS, PREFIX13, fit_predict, models, prepare, split  # noqa: E402

SEED, N_BOOT = 42, 1000
RES = ROOT / "5-Results"
ORIG, COUNTS = COMPLETED_CONFIGS["original_completed"], COMPLETED_CONFIGS["counts_only"]
rows = []


def draws(n, groups=None):
    """Index resamples of the test set: sessions, or whole visitors if groups is given."""
    rng = np.random.default_rng(SEED)
    if groups is None:
        for _ in range(N_BOOT):
            yield rng.integers(0, n, size=n)
        return
    codes, uniq = pd.factorize(groups)
    members = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    for _ in range(N_BOOT):
        yield np.concatenate([members[k] for k in rng.integers(0, len(uniq), size=len(uniq))])


def ci(stat, n, groups=None):
    """Percentile interval of stat(idx) over the resamples (resamples with one class skipped)."""
    vals = [v for v in (stat(i) for i in draws(n, groups)) if v is not None]
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5), np.array(vals)


def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else None


def record(item, dataset, model, split_kind, est, s_ci, v_ci, n, n_vis):
    rows.append({"item": item, "dataset": dataset, "model": model, "split": split_kind,
                 "estimate": est, "ci_lo": s_ci[0], "ci_hi": s_ci[1],
                 "ci_vis_lo": v_ci[0], "ci_vis_hi": v_ci[1], "n_test": n, "n_test_visitors": n_vis})
    print(f"{item:14s} {dataset:14s} {model:4s} {split_kind:16s} {est:+.4f} "
          f"[{s_ci[0]:+.4f}, {s_ci[1]:+.4f}] visitors [{v_ci[0]:+.4f}, {v_ci[1]:+.4f}] n={n}", flush=True)


def predict(df, cols, kind, table, name):
    tr, te = split(df, kind, SEED, table)
    X_tr, X_te, y_tr, y_te = prepare(df, cols, tr, te)
    m = models(SEED, y_tr, extra=False)[name]
    return te, y_te, fit_predict(name, m, X_tr, y_tr, X_te)


def paired_gap(item, dataset, df, leaky, fair, kind, table, name):
    te, y, pl = predict(df, leaky, kind, table, name)
    _, _, pf = predict(df, fair, kind, table, name)
    vis = df["visitorid"].values[te]

    def stat(i):
        a, b = auc(y[i], pl[i]), auc(y[i], pf[i])
        return None if a is None or b is None else a - b
    s_lo, s_hi, _ = ci(stat, len(y))
    v_lo, v_hi, _ = ci(stat, len(y), vis)
    record(item, dataset, name, kind, auc(y, pl) - auc(y, pf), (s_lo, s_hi), (v_lo, v_hi),
           len(y), len(np.unique(vis)))


def completed_items(dataset, comp):
    for kind in ["stratified", "visitor_grouped", "temporal"]:
        paired_gap("lr_l2", dataset, comp, ORIG, COUNTS, kind, "completed", "LR")
    # Subset drop: same XGBoost model, AUC on sessions not ending on a cart minus AUC on all.
    te, y, p = predict(comp, ORIG, "visitor_grouped", "completed", "XGB")
    keep = (comp["recency_last_cart_seconds"].values[te] > 3)
    vis = comp["visitorid"].values[te]

    def stat(i):
        a, b = auc(y[i][keep[i]], p[i][keep[i]]), auc(y[i], p[i])
        return None if a is None or b is None else a - b
    s_lo, s_hi, _ = ci(stat, len(y))
    v_lo, v_hi, _ = ci(stat, len(y), vis)
    record("subset_drop", dataset, "XGB", "visitor_grouped", auc(y[keep], p[keep]) - auc(y, p),
           (s_lo, s_hi), (v_lo, v_hi), len(y), len(np.unique(vis)))


def product_items(dataset, pref, product):
    for name in ["XGB", "LR"]:
        for kind in ["visitor_grouped", "temporal"]:
            paired_gap("product_facts", dataset, pref, PREFIX13 + product, PREFIX13, kind, "first_add_k0", name)


def l7_draws(window, prefix):
    te, y, p = predict(prefix, PREFIX13, "visitor_grouped", "first_add_k0", "XGB")
    lo, hi, vals = ci(lambda i: auc(y[i], p[i]), len(y))
    np.save(RES / f"paper2__ci-audit__l7-draws__{window}.npy", vals)
    rows.append({"item": "l7_auc", "dataset": f"rees46_oct_{window}", "model": "XGB", "split": "visitor_grouped",
                 "estimate": auc(y, p), "ci_lo": lo, "ci_hi": hi, "ci_vis_lo": np.nan, "ci_vis_hi": np.nan,
                 "n_test": len(y), "n_test_visitors": len(np.unique(prefix["visitorid"].values[te]))})
    print(f"l7_auc {window}: {auc(y, p):.4f} [{lo:.4f}, {hi:.4f}] n={len(y)}", flush=True)


ARGV = {"rees46_oct": ["--from", "2019-10-09"], "rees46_oct_all": [],
        "rees46_nov": ["--month", "2019-Nov"], "taobao": ["--dataset", "taobao"]}
target = sys.argv[1] if len(sys.argv) > 1 else ""
out = RES / f"paper2__ci-audit__{target}.csv"

if target == "retail_rocket":
    rr = pd.read_csv(ROOT / "1-Data" / "completed-session" / "cart_session_features.csv")
    rr["y"] = rr["has_transaction"].astype(int)
    # Session start for the chronological split, as in reanalysis_split_robustness.py.
    starts = (pd.read_csv(ROOT / "1-Data" / "events_clean.csv", usecols=["timestamp", "session_key"])
              .groupby("session_key")["timestamp"].min())
    rr["start_ts"] = rr["session_key"].map(starts)
    assert rr["start_ts"].notna().all()
    completed_items("retail_rocket", rr)  # no product facts in Retail Rocket
elif target == "rees46_oct_all":
    sys.argv = [sys.argv[0]]
    import replicate_paper1_rees46 as a  # noqa: E402
    l7_draws("all", a.prefix)
elif target in ARGV:
    sys.argv = [sys.argv[0]] + ARGV[target]
    import group_b_rees46 as gb  # noqa: E402
    completed_items(target, gb.a.completed)
    product_items(target, gb.pref, gb.PRODUCT)
    if target == "rees46_oct":
        l7_draws("from_09", gb.a.prefix)
elif target == "ga4":
    # Added 20 Dec 2026 (C2): the same items on GA4; importing builds its tables, no model run.
    sys.path.insert(0, str(ROOT / "9-Paper2"))
    import ga4_models as g4  # noqa: E402
    completed_items("ga4", g4.completed)
    product_items("ga4", g4.prefix, g4.PRODUCT)
elif target == "l7":
    d_all = np.load(RES / "paper2__ci-audit__l7-draws__all.npy")
    d_cln = np.load(RES / "paper2__ci-audit__l7-draws__from_09.npy")
    m = min(len(d_all), len(d_cln))
    diff = d_all[:m] - d_cln[:m]  # independent resamples of two different test sets
    prev = pd.concat([pd.read_csv(RES / "paper2__ci-audit__rees46_oct_all.csv"),
                      pd.read_csv(RES / "paper2__ci-audit__rees46_oct.csv")])
    est = prev.query("item == 'l7_auc'").set_index("dataset")["estimate"]
    lo, hi = np.percentile(diff, 2.5), np.percentile(diff, 97.5)
    rows.append({"item": "l7_difference", "dataset": "rees46_oct", "model": "XGB", "split": "visitor_grouped",
                 "estimate": est["rees46_oct_all"] - est["rees46_oct_from_09"], "ci_lo": lo, "ci_hi": hi,
                 "ci_vis_lo": np.nan, "ci_vis_hi": np.nan, "n_test": np.nan, "n_test_visitors": np.nan})
    print(f"L7 difference {rows[-1]['estimate']:+.4f} [{lo:+.4f}, {hi:+.4f}] (unpaired)")
else:
    sys.exit(__doc__)

pd.DataFrame(rows).round(4).to_csv(out, index=False)
print("wrote", out)
