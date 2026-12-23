# Reproducing Paper 2

One command, after the inputs below are in place:

```
python 9-Paper2/run_all.py          # 52 steps; --list shows them, --from N resumes
```

Every step is the script that produced a committed file in `5-Results/`. A rerun should
reproduce those files exactly. The 30 steps write 45 files (`own-data__*`, `rees46__*`,
`taobao__*`, `paper2__*`). Two committed files are not part of the run:
`rees46__profile.json` and `taobao__profile.json` are read-only data profiles from
`8-REES46/profile_rees46.py` and `10-Taobao/profile_taobao.py`. The shared code lives in `0-Shared/`: paper 1's protocol in
`paper1_protocol.py`, paper 1's cleaning rules in `clean_events.py`, and the bot rule in
`burst_check.py`.

## Inputs

| Dataset | Where | How to get it |
|---|---|---|
| Retail Rocket (paper 1) | `1-Data/events_clean.csv`, `1-Data/completed-session/cart_session_features.csv`, `1-Data/decision-time/prefix_dataset.parquet`; `5-Results/split_robustness_summary.csv` and `decision-time__*` (committed) | Raw `events.csv` from Kaggle "Retailrocket recommender system dataset" into `1-Data/raw/1-events.csv`; then `2-Completed-Session/stage1_data_cleaning_feature_engineering.py` (`events_clean.csv`), `2-Completed-Session/build_cart_session_table.py` (session table), `3-Decision-Time/build_prefix_dataset.py` (prefix table). See paper 1's `docs/results_provenance.md` |
| REES46 cosmetics shop | `1-Data/rees46/raw/2019-Oct.csv`, `2019-Nov.csv` | Kaggle "eCommerce Events History in Cosmetics Shop" |
| Taobao User Behavior | `1-Data/taobao/raw/UserBehavior.csv` (3,672,347,465 bytes, no header) | Alibaba Tianchi dataset 649 (https://tianchi.aliyun.com/dataset/649); the copy used is the Kaggle mirror "User Behavior Data from Taobao for Recommendation" (`marwa80/userbehavior`), whose file size matches |
| Flower shop | `1-Data/own/raw/*.json` | **Private.** Not distributed; see `data_statement.md` |
| GA4 obfuscated sample (Google Merchandise Store) | `1-Data/ga4/raw/ga4_events_raw.parquet` | BigQuery public dataset `bigquery-public-data.ga4_obfuscated_sample_ecommerce`, 1 Nov 2020 – 31 Jan 2021. Run once: `python 9-Paper2/ga4_extract.py --project <your BigQuery sandbox project>` (needs `gcloud` logged in; google-cloud-bigquery 3.47.2, google-cloud-bigquery-storage 2.44.0). The query is the one deposited with the rules (Zenodo 10.5281/zenodo.25417837) |

All of `1-Data/` is git-ignored. Only aggregate results are committed.

## Environment

Python 3.13.7, pandas 2.3.2, numpy 2.3.3, scikit-learn 1.8.0, xgboost 3.3.0, scipy 1.16.2,
pyarrow 25.0.0 (Windows 10).

## Resources

The REES46 steps load one month (about 4–5 million rows) at a time. About 5 GB of free memory is
enough; on a 12 GB laptop, close other heavy programs first. The Taobao file (3.7 GB) is read
in chunks.

**Verified rerun (2026-10-27):** all 29 steps ran in 79 minutes on the 12 GB laptop. The
slowest steps are the confidence intervals for Taobao and REES46 November (12 and 8 min,
five seeds with session and visitor bootstraps), the main confidence intervals (8 min), the
scoring rules (11 min, mostly the lenient-Q8 probes) and Taobao groups A and B (4 and 5 min).
All 44 files the run writes were rewritten, and `git status 5-Results/` was clean: every
committed result was reproduced byte for byte. (Earlier verified run, 2026-10-21: 24 steps,
55 minutes, 37 files, also byte for byte.)

**Added 2026-11-09 (not yet part of a full rerun):** step 30, `9-Paper2/burst_day_profile.py`
(about 12 s), writes `paper2__burst-days-profile.csv`, the day-level profile of REES46 October
behind the burst paragraph. `leak_size_mechanism.py` gained one column,
`auto_cart_page_median_lag_s` (the flower shop's 0.6 s); rerun alone, all its older columns were
unchanged. Both scripts are deterministic (no models, no sampling).

**Added 2026-12-19 (B2 interval audit, `b2_ci_audit.md`; not yet part of a full rerun):** six
steps of `9-Paper2/ci_audit_extra.py` (public datasets only; about 3 min for Retail Rocket, longer
for REES46 and Taobao), which write `paper2__ci-audit__*.csv` and two small `.npy` files of L7
bootstrap draws. `build_detection_matrix.py` now reads the seed ranges in
`paper2__headline-cis*.csv` (L5 "unstable" label), so it moved after the three
headline-interval steps. Its only change in output: the L5 row of each dataset gains the seed range
in its note, and Retail Rocket's L5 becomes "unstable".

**Added 2026-12-20 (C2, GA4 sixth dataset; `c2_ga4_steps.md`; not yet part of a full rerun):** two
steps, `ga4_build_events.py` (about 1 min) and `ga4_models.py` (14 min), which write `ga4__*` and
`paper2__ga4-*`, `paper2__headline-cis__ga4.csv` and `paper2__negative-control__ga4.csv`. Two more
steps for the paper: `ci_audit_extra.py ga4` (the GA4 rows of Table S2, continued) and
`ga4_scoring.py` (GA4's detection-matrix column and lenient Q8). The
computer now has SciPy 1.18.1 (installed 17 Dec 2026). Under it, `ci_audit_extra.py retail_rocket`
rewrote its committed file byte for byte on 20 Dec.

**Added 2026-12-22 (B1, tuned and sequence models; `b1_rules_2026-12-22.md`, results in
`b1_results_2026-12-22.md`; not yet part of a full rerun):** six steps of
`9-Paper2/b1_tuned_sequence.py` (GA4, Retail Rocket, REES46 Oct, REES46 Nov, Taobao, summary), which
write `paper2__b1__*`. They need lightgbm 4.5.0 and torch 2.12.0 (CPU). The first run took 100 min
on the 12 GB laptop (Taobao 49 min). Each dataset step first refits the protocol's default XGBoost
and stops if it does not reproduce the committed means within 0.0005. Importing the REES46/Taobao
builders rewrites their `*__label-checks__*.json`; on 22 Dec these stayed byte for byte. A second
run of B1 itself has not been made yet, so byte-for-byte reproduction of `paper2__b1__*` is not
yet checked (LightGBM runs with `deterministic=True`; torch on CPU).

**Added 2026-12-23 (D1, automated checker; `d1_rules_2026-12-23.md`, results in
`d1_results_2026-12-23.md`):** six steps of `9-Paper2/d1_checker.py` (GA4, Retail Rocket, REES46
Oct, REES46 Nov, Taobao, summary), which write `paper2__d1__*`. The second run took 40 min. GA4 was
run twice with the same output (identical CSV). Each dataset step first checks that its per-session
feature functions reproduce the paper's tables on the 300 sampled sessions (0 mismatches on all
five). No models are fitted.

**Verified rerun of the public-data steps (2026-12-21):** the 28 of the 40 steps that never open
the flower-shop data ran in 195 minutes on the 12 GB laptop (SciPy 1.18.1). This covers Retail
Rocket, REES46 October and November, Taobao and GA4, and includes every step added since
2026-10-27 except `scoring_rules.py`. The slowest steps were the Taobao headline intervals (27 min),
the Taobao and REES46 November interval audits (26 and 16 min) and the REES46 November headline
intervals (17 min). All 51 committed result files these steps write were rewritten, and
`git status` stayed clean: every one was reproduced byte for byte. The other 12 steps (1–5, 16, 19,
26, 28, 32, 33, 35) read the flower-shop data or its results. **Since 2026-12-23 the flower shop is
not part of the paper** (five public datasets only), so these steps are kept for the record but
no number in the manuscript depends on them.

**Added 2026-11-12 (compact manuscript):** two values in the text follow from committed files by
taking a minimum and a maximum; no script prints them.

- Logistic regression, original completed set minus counts only: +0.08 to +0.23 on every dataset
  and split (exactly +0.082 to +0.225). Source: the LR rows (`original_completed`, `counts_only`)
  of the four `*__paper1-replication__*summary.csv` files used in the paper (flower shop, REES46
  from 9 October, REES46 November, Taobao) and of `split_robustness_summary.csv` (Retail Rocket).
- Flower shop, original completed set, single XGBoost runs: 0.737–0.825 over 15 runs (three
  splits, five seeds). Source: `own-data__paper1-replication__runs.csv`.

The ranges in the manuscript's Table 4 (Group A) and Table 9 (negative control) are ranges of
means over five seeds, as their captions say: the means of the splits (and, in the last row, of
the four models) in Table 4, and of the configurations in Table 9. Every printed cell was
re-derived from the summary files on 2026-11-12.
