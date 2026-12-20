"""
ga4_scoring.py
==============

GA4's column of the detection matrix and its lenient Q8 reading, from GA4's committed result files
only (run after ga4_models.py). The same rules as build_detection_matrix.py and scoring_rules.py.
Those two scripts are not rerun here, because they also read the flower shop's data.

  verdicts   the first author's answers, recorded in the deposited rules before any GA4 model
             (c2_ga4_rules_2026-12-19.md, §4 and P7; Zenodo 10.5281/zenodo.25417837)
  Q4'        identity share from ga4_build_events.py; approximate if it holds in >= 50% of sessions
  Q8 lenient a missed leak is partly flagged if its score (XGBoost, visitor-grouped, mean of five
             seeds) exceeds GA4's best negative control by more than 0.10 (0.05 as sensitivity)
  L5 label   build_detection_matrix.py's rule: "unstable" if the seed-42 gap changes sign between
             seeds, else "yes" if the mean gain >= 0.03, else "weak"

Outputs: 5-Results/paper2__detection-matrix__ga4.csv, 5-Results/paper2__q8-lenient__ga4.csv
"""

from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parent.parent / "5-Results"
gaps = pd.read_csv(RES / "paper2__headline-cis__ga4.csv").query("dataset == 'ga4'").set_index("mechanism")
runs = pd.read_csv(RES / "ga4__paper1-replication__runs.csv")
extras = pd.read_csv(RES / "ga4__extras-funnel-product.csv")
hw = pd.read_csv(RES / "ga4__history-window.csv").query("features == 'base+agg'").set_index("window")
ident = pd.read_csv(RES / "paper2__ga4-s3-descriptives.csv")["identity_holds"].iat[0]
burst = __import__("json").loads((RES / "ga4__clean.json").read_text())["burst_check_utc_minus_8"]
label = __import__("json").loads((RES / "ga4__label-checks.json").read_text())
best_correct = pd.read_csv(RES / "paper2__negative-control__ga4.csv")["true_auc"].max()


def pair(mech):
    g = gaps.loc[mech]
    return f"{g['auc_leaky']:.3f}", f"{g['auc_fair']:.3f}"


gain_l5 = (hw.loc["full_loo", ["visitor_auc", "temporal_auc"]].mean()
           - hw.loc["asof", ["visitor_auc", "temporal_auc"]].mean())
l5 = gaps.loc["L5 history incl. later purchases"]
l5_label = ("unstable" if l5["gap_seed_min"] < 0 < l5["gap_seed_max"]
            else ("yes" if gain_l5 >= 0.03 else "weak"))
approx = "approximate" if 0.5 <= ident < 1 else ("yes (exact)" if ident == 1 else "no")

m = []
m.append(("L1 count reconstructs label", f"{approx} ({ident:.1%} of sessions; extra events: checkout steps)",
          "Q4", "partial", *pair("L1 count reconstructs the label"), "seed 42, visitor-grouped"))
m.append(("L2 completed-session timing", "yes", "Q5, Q6", "yes", *pair("L2 completed-session timing"),
          "seed 42, visitor-grouped"))
m.append(("L3 session-level label", f"yes ({label['share_of_purchased_sessions']:.1%} of purchased sessions; "
          "no removals logged)", "Q3", "yes", "", "", "label, no score"))
m.append(("L4 history includes the scored purchase", "yes", "none", "no (missed)",
          *pair("L4 history incl. the scored purchase"), "seed 42, visitor-grouped"))
m.append(("L5 history includes later purchases", l5_label, "none", "no (missed)",
          *pair("L5 history incl. later purchases"),
          f"mean gain {gain_l5:+.3f} (weak below +0.03); seed-42 gap over seeds "
          f"{l5['gap_seed_min']:+.3f} to {l5['gap_seed_max']:+.3f} (unstable if it changes sign)"))
m.append(("L6 post-decision funnel steps", "yes", "none", "no (missed)", *pair("L6 checkout steps"),
          "seed 42, visitor-grouped"))
m.append(("L7 hidden automated traffic", f"no ({burst['flagged_days']} flagged days, purchase rate "
          f"{burst['purchase_rate_flagged']:.3f} vs {burst['purchase_rate_other']:.3f})", "none", "no (correct)",
          "", "", "burst rule, UTC-8 days"))
cols = ["mechanism", "present", "v1_question", "v1_flags", "auc_leaky", "auc_fair", "note"]
matrix = pd.DataFrame(m, columns=cols).assign(dataset="ga4")[
    ["mechanism", "dataset", "present", "v1_question", "v1_flags", "auc_leaky", "auc_fair", "note"]]
matrix.to_csv(RES / "paper2__detection-matrix__ga4.csv", index=False, lineterminator="\n")


def xgb_visitor(table, config):
    s = runs.query("table == @table and config == @config and model == 'XGB' and split == 'visitor_grouped'")
    return s["roc_auc"].mean()


cells = [("L1", "partly", xgb_visitor("completed", "target_proxy")),
         ("L4", "missed", hw.loc["full", "visitor_auc"]),
         ("L5", "missed", hw.loc["full_loo", "visitor_auc"]),
         ("L6", "missed", extras.query("config == 'counts_plus_funnel' and split == 'visitor_grouped' "
                                       "and model == 'XGB'")["roc_auc"].item())]
out = []
for mech, strict, score in cells:
    row = {"dataset": "ga4", "mechanism": mech, "strict": strict, "score": round(score, 4),
           "best_correct": round(best_correct, 4), "excess": round(score - best_correct, 4)}
    for mg in (0.10, 0.05):
        row[f"lenient_{mg:.2f}"] = "partly" if strict == "missed" and score - best_correct > mg else strict
    out.append(row)
q8 = pd.DataFrame(out)
q8.to_csv(RES / "paper2__q8-lenient__ga4.csv", index=False, lineterminator="\n")
print(matrix.to_string(index=False))
print(q8.to_string(index=False))
# L2 and L3 are flagged (2 cells); with L1, L4, L5, L6 GA4 has 6 present cells.
for col in ("strict", "lenient_0.10", "lenient_0.05"):
    t = q8[col].value_counts().to_dict()
    print(f"{col:13s} flagged {t.get('flagged', 0) + 2}, partly {t.get('partly', 0)}, missed {t.get('missed', 0)}")
