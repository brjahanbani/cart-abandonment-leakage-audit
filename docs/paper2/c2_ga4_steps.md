# C2 · GA4 sixth dataset: step log

Rules: `c2_ga4_rules_2026-12-19.md`, deposited as Zenodo 10.5281/zenodo.25417837 (S0). Each step is
committed here before the next one starts. Changes to the rules go to the rules file's §8 and to a new
Zenodo version, never to this log.

**Account:** BigQuery sandbox (Google Cloud project without billing; checked `billingEnabled = False`
on 20 Dec). Commands run with the Google Cloud SDK 593.0.0 (`bq` 2.1.42).

## S0 · Rules public (19 Dec 2026)

Committed 9bc00aa; Zenodo record published 2026-12-19 13:08:33 UTC; published file checked against the
commit (`c2_zenodo_deposit.md`).

## S1 · Schema check and dry run (20 Dec 2026, 15:00 +03:00)

Data seen: column names and types only. No row was read.

**1. Columns of one daily table** (`events_20201101`, from
`INFORMATION_SCHEMA.COLUMNS`). 23 columns, saved in `c2_ga4_s1_columns.json`. The fields used by
the extraction query, compared with §1 of the rules:

| Field in the query | Found | Type |
|---|---|---|
| `user_pseudo_id` | yes | STRING |
| `event_timestamp` | yes | INT64 |
| `event_name` | yes | STRING |
| `event_params[].key`, `.value.int_value` (for `ga_session_id`) | yes | STRING, INT64 |
| `ecommerce.transaction_id` | yes | STRING |
| `items[].item_id`, `.item_category`, `.price` | yes | STRING, STRING, FLOAT64 |

**2. Dry run of the extraction query** (§1, copied from the rules file without change):

- Valid. Output columns: `user_pseudo_id`, `event_timestamp`, `event_name`, `ga_session_id` (INTEGER),
  `transaction_id`, `items` (repeated record: `item_id`, `item_category`, `price`).
- Bytes processed: 1,207,069,777 (1.21 GB); bytes billed by the dry run: 0. The sandbox allows 1 TB of
  queries a month.
- Technical note: the Windows `bq` launcher cuts an argument at its first line break, so the query was
  passed as one line, with each run of whitespace replaced by one space. The SQL is unchanged.
  SHA-256 of the one-line text: `607eeaeb966885f3…`.

**Differences from §1 of the rules: none.** Two things the schema cannot show, which S2 will:

- whether `ga_session_id` is filled in this obfuscated sample (it is used only for the secondary
  session check, §3.3);
- which of the seven event names occur. The S2 stop rule applies.

**§8 amendments: none needed.**

## S2 · Extraction (20 Dec 2026, 15:19 +03:00)

Data seen: event counts by `event_name` only.

**Run once** by `9-Paper2/ga4_extract.py`. The script:
- reads the SQL from the rules file and checks its SHA-256 against the deposit first;
- records the job id before fetching rows;
- refuses to start a second query.

| Job | Value |
|---|---|
| BigQuery job | `f44a6925-5856-4730-90f2-07f840682a2c` (US), 12:19:00–12:19:06 UTC, query cache off |
| Bytes processed / billed | 1,207,069,777 / 1,207,959,552 (sandbox, free) |
| Rows returned | 522,681 |
| Saved to | `1-Data/ga4/raw/ga4_events_raw.parquet` (15.9 MB, git-ignored; `1-Data/ga4/` added to `.gitignore` before the first commit of this step) |
| Packages | google-cloud-bigquery 3.47.2, google-cloud-bigquery-storage 2.44.0, pyarrow 25.0.0 |

**Rows by event name** (`5-Results/paper2__ga4-s2-event-counts.csv`):

| GA4 event | Rows |
|---|---|
| `view_item` | 386,068 |
| `add_to_cart` | 58,543 |
| `remove_from_cart` | **0** |
| `begin_checkout` | 38,757 |
| `add_shipping_info` | 19,722 |
| `add_payment_info` | 13,899 |
| `purchase` | 5,692 |
| total | 522,681 |

**Stop rule (§6, S2):** `add_to_cart`, `purchase`, `begin_checkout` and `add_payment_info` are all
present. **C2 continues.**

**Removals:** `remove_from_cart` does not occur in this period. As the rules provide (§2), GA4 is
treated as "removals not logged", like Retail Rocket and Taobao. No amendment is needed.

**Environment note:** SciPy on this computer is 1.18.1 (installed 17 Dec 2026, before this step), not
the 1.16.2 listed in `REPRODUCE.md`. It does not affect S2, which fits no model. Check it before S4.

**§8 amendments: none.**

## S3 · Cleaning, sessions, endings, burst check; P2b committed (20 Dec 2026)

Data seen: descriptive statistics only. No model was fitted, and no table for the models was built.

**Script:** `9-Paper2/ga4_build_events.py`. It was committed with the P2b rule in it (a7832e8,
15:28 +03:00) **before its first run**. After the first run, three descriptive checks were added
(repeated orders, days without add-to-cart, burst rule on UTC days). The rerun reproduced the
descriptives and P2b byte for byte. The definitions of the endings (`leak_size_mechanism.py`) and of
the identity share (`scoring_rules.py`) were copied into it and checked to be identical in code (AST
comparison). Outputs: `5-Results/ga4__clean.json`, `paper2__ga4-s3-descriptives.csv`,
`paper2__ga4-p2b-prediction.json`.

### Cleaning (rules §3)

| Step | Result |
|---|---|
| Rows without visitor or time (§6) | 0 |
| Exact duplicates | 0 |
| Repeats within 2 s (same visitor, event, item set) | 20,036 dropped: `begin_checkout` 18,771, view 821, purchase 274, add-to-cart 167, shipping 3 |
| Of which purchases | all 274 repeat the transaction id of the kept purchase (median 32 ms apart): duplicates of the same order |
| Of which `begin_checkout` | median 69 ms apart: the front end fires it twice |
| Paper 1's bot rules | 49 visitors, 832 events removed; no purchase removed |
| Clean events | view 384,662 · add-to-cart 58,152 · checkout begin 19,977 · shipping 19,710 · payment 13,894 · purchase 5,418 |
| Sessions (30 min) | 77,253 |
| **Cart sessions** | **15,135**, of which **2,844 purchased (18.8%)**; 12,511 visitors |

**Stop rule (§6):** at least 1,000 cart sessions and 100 purchased ones. **Passed: models will be run.**

**GA's own sessions (§3.3, secondary):** `ga_session_id` is filled in every event, which S1 could not
show. Under GA's sessions there are 15,154 cart sessions, also with an 18.8% purchase rate. The L2 and
L6 gaps under them follow in S4.

### Two facts the rules did not foresee (rules applied as written; no amendment)

1. **No add-to-cart events at all on 18 days:** 2–15 Nov 2020 (14 days) and 21–24 Nov 2020 (4 days),
   UTC days. Views, checkout steps and 903 purchases are logged on those days. The store's add-to-cart
   tagging appears to have been off. Under the rules a cart session needs an add-to-cart, so these days
   give no cart sessions. Cart sessions come from 74 of the 92 days. The purchases on those days still
   count in the history features (L4, L5), as purchases outside cart sessions do on REES46 and Taobao.
   The chronological split will span the gap. This is reported, not corrected.
2. **Time zone of the daily tables:** the first event is at 00:07 UTC on 1 Nov and the last at 23:59
   UTC on 31 Jan. The daily tables therefore follow UTC days, not the store's Pacific time. The
   rules fixed UTC−8 for local time (§1), and that is kept. The burst rule gives the same verdict on
   UTC days (below).

### Burst rule (L7; `0-Shared/burst_check.py`, unchanged)

| Days | Median cart sessions per day | Flagged days | Purchase rate, flagged / other | Automated? |
|---|---|---|---|---|
| UTC−8 (rules) | 74 days, 173 | 21 (17 Nov; 26 Nov to 18 Dec) | 0.197 / 0.179 | **No** |
| UTC (sensitivity) | 74 days, 178.5 | 20 | 0.201 / 0.175 | No |

The flagged days are the holiday sales season (Black Friday 27 Nov, Cyber Monday 30 Nov). Their
purchase rate is *higher*, not below 0.6 × the rest, so the rule does not call them automated. **L7 is
absent on GA4.** No days are removed.

### Endings and identity share

| | GA4 | (for comparison: RR · REES46 Oct · Nov · Taobao · flower shop) |
|---|---|---|
| Abandoned sessions ending on an add-to-cart | 49.6% | 60.6 · 48.3 · 48.7 · 36.4 · 18.4% |
| Purchased sessions ending on an add-to-cart | 1.1% | 2.1 · 2.0 · 1.9 · 15.2 · 0.0% |
| **Difference (points)** | **48.5** | 58.4 · 46.2 · 46.8 · 21.2 · 18.4 |
| Purchased sessions ending on the purchase | 93.1% | |
| Median session age, abandoned / purchased | 160 s / 901 s = 0.18 | 0.21 · 0.41 · 0.40 · 0.38 · 0.61 |
| Count identity holds (Q4′) | 60.8% of cart sessions | |

The identity share lies strictly between 0% and 100%, as P4 predicts. P4 also needs the count-proxy
gap, which is scored in S4.

### P2b · prediction committed now, before any model

Rule (in the script since a7832e8): sort the five datasets by their endings difference; the prediction
is the interval between the leaks of the two that bracket GA4.

GA4's difference, **48.5 points**, lies between REES46 November (46.8 points, leak +0.222) and Retail
Rocket (58.4 points, leak +0.396).

> **P2b: GA4's completed-session leak (L2; XGBoost, seed 42, visitor-grouped split, original
> completed set minus counts only) lies in [+0.222, +0.396].**

GA4's median age ratio (0.18) is closer to Retail Rocket's (0.21) than to REES46's (0.40). That points
to the upper half of the interval, but only the interval is the prediction.

**§8 amendments: none.**

## S4 · Models and gaps; P1–P7 scored (20 Dec 2026, 15:49–16:03 +03:00)

**Decision before S4 (user, 20 Dec):** run S4 now. D1's rules are not yet committed, so **GA4 is
reported as "not held out" for D1** (rules §7).

**Environment:** SciPy 1.18.1 (not 1.16.2 as in `REPRODUCE.md`); scikit-learn 1.8.0, XGBoost 3.3.0,
NumPy 2.3.3, pandas 2.3.2. Check: `ci_audit_extra.py retail_rocket`, which fits logistic regression,
was rerun under 1.18.1 on 20 Dec. It rewrote `paper2__ci-audit__retail_rocket.csv` **byte for byte**
(git shows no change). The SciPy update does not change results.

**Script:** `9-Paper2/ga4_models.py`, one run of 14 minutes.
- **Tables:** paper 1's own feature functions (`completed_features`, `prefix_features`), one
  session at a time. Only the item features (distinct items, repeated views of carted items, first
  carted item) are read from the item arrays (§2), and hour and day use UTC−8 (§1).
- **Gap functions:** `paired_ci`, `paper1_pair`, `probe_pair`, `record`, `completed_rows` and
  `history_rows` were copied from `headline_cis.py` and checked identical in code (AST). The
  history probe is `group_b_rees46.probe_auc`, with the table passed as an argument.

### Tables

| | Value |
|---|---|
| Cart sessions (completed table) | 15,135; 18.8% bought |
| First add-to-cart rows | 15,104 (31 sessions bought before the first add and are left out, as paper 1 does); 18.6% positive |
| Purchased sessions with a carted item never bought (L3; removals are not logged) | 2,796 of 2,844 (**98.3%**) |

### Gaps (XGBoost, seed 42, visitor-grouped split; `paper2__headline-cis__ga4.csv`)

| Mechanism | Leaky vs fair | Gap [95% interval, sessions] | Over visitors | Seeds 11–55 |
|---|---|---|---|---|
| L1 count proxy | 0.962 vs 0.711 | **+0.250** [0.226, 0.274] | [0.226, 0.273] | +0.241 to +0.262 |
| L2 completed-session timing | 0.956 vs 0.721 | **+0.235** [0.211, 0.258] | [0.212, 0.258] | +0.208 to +0.235 |
| L2 last-add recency only | 0.956 vs 0.945 | +0.011 [0.006, 0.016] | [0.006, 0.016] | +0.001 to +0.011 |
| L2, test sessions not ending on a cart | 0.916 vs 0.672 | +0.244 [0.217, 0.269] | [0.217, 0.271] | +0.213 to +0.244 |
| **L6 checkout steps** | 0.964 vs 0.721 | **+0.242** [0.221, 0.264] | [0.220, 0.265] | +0.221 to +0.242 |
| L4 history incl. the scored purchase | 0.945 vs 0.630 | **+0.315** [0.290, 0.339] | [0.291, 0.339] | +0.315 to +0.334 |
| L5 history incl. later purchases | 0.630 vs 0.638 | −0.008 [−0.028, +0.013] | [−0.029, +0.013] | −0.018 to −0.004 |
| L4+L5 whole-period history | 0.945 vs 0.638 | +0.307 [0.284, 0.331] | [0.284, 0.330] | +0.307 to +0.328 |
| L2 under GA's own sessions (§3.3) | 0.955 vs 0.723 | +0.232 [0.209, 0.255] | [0.210, 0.253] | +0.203 to +0.232 |
| L6 under GA's own sessions (§3.3) | 0.962 vs 0.723 | +0.239 [0.215, 0.261] | [0.218, 0.259] | +0.216 to +0.239 |

GA's own sessions give the same L2 and L6 gaps, within 0.003. As on the other public datasets, the
last-add recency alone carries little (+0.011), and the leak stays when sessions ending on a cart are
left out of the test (+0.244).

**Group A** (`ga4__paper1-replication__summary.csv`, means of five seeds; DT and RF at seed 42):

| | Target proxy | Original completed | Timing only | Counts only | First add-to-cart (LR / XGB / DT / RF) |
|---|---|---|---|---|---|
| Visitor-grouped, XGB | 0.960 | 0.951 | 0.901 | 0.733 | 0.530 / 0.578 / 0.592 / 0.586 |
| Temporal, XGB | 0.955 | 0.943 | 0.887 | 0.693 | 0.527 / 0.547 / 0.533 / 0.549 |

**L6 and product facts** (`ga4__extras-funnel-product.csv`, XGBoost, visitor-grouped): counts only
0.733 → counts + checkout steps 0.965. Prefix13 0.578 → + product facts 0.596 (+0.018; LR +0.085).

**History window** (`ga4__history-window.csv`, probe protocol, visitor / temporal): base 0.602 / 0.559;
history before the add 0.626 / 0.560; whole period minus this session 0.616 / 0.577; whole period
0.944 / 0.944.

**Negative controls** (`paper2__negative-control__ga4.csv`):

| Config | Real-label AUC | Shuffled-label AUC (range) | Strongest single feature |
|---|---|---|---|
| prefix13 | 0.578 | 0.484 (0.470–0.494) | repeated views of carted items (0.55) |
| prefix13_hist | 0.600 | 0.481 (0.465–0.496) | repeated views of carted items (0.55) |
| prefix13_product | 0.596 | 0.473 (0.452–0.496) | item categories seen so far (0.58) |

Shuffled-label scores sit slightly below 0.5, as on Retail Rocket and Taobao (0.475–0.489). No
single feature is strong (≤ 0.58).

### Predictions scored (rules §5; `paper2__ga4-predictions.csv`)

| # | Prediction | Result | Verdict |
|---|---|---|---|
| **P1** sign | L6 gap ≥ +0.10 and session interval low end > +0.05 | +0.242 [0.221, 0.264] | **Confirmed** |
| **P1** size | within +0.10 to +0.40 (flower shop +0.255) | +0.242 | **Confirmed** |
| P2 | L2 > 0, interval excludes 0 | +0.235 [0.211, 0.258] | **Confirmed** |
| P2b | L2 in [+0.222, +0.396] (committed in S3) | +0.235 | **Confirmed**, in the lower part of the interval, though the age ratio pointed to the upper half |
| P3 | L4 > 0, interval excludes 0 | +0.315 [0.290, 0.339] | **Confirmed** |
| P4 | identity share strictly between 0 and 100%; L1 > 0 with interval excluding 0 | 60.8%; +0.250 [0.226, 0.274] | **Confirmed** |
| P5 | no question flags a feature of the 3 negative controls | The features are built exactly as on the other datasets, so Q3–Q8 and Q10–Q13 give the same answers: none flags. Q3's label caveat applies to the label, not to a feature (as on every dataset). Data check: shuffled ≈ 0.47–0.48, strongest single feature ≤ 0.58 | **Confirmed** (0 of 3) |
| P6 | first add-to-cart: all four models below 0.70 on both splits | 0.527–0.592 | **Confirmed** |
| P7 | the author's answers (record) | Q10 → L6: leak +0.242, **correct**. Q11 → L4: +0.315, **correct**. Q11 → L5: flags a leak that exists by construction but has no measurable effect here (weak, mean gain +0.004). Q5/Q6 → L2: +0.235, **correct**. Q3 → L3: 98.3% of purchased sessions, **correct** | Recorded |

**L5 (no prediction):** label **"weak"**: mean gain +0.004 (below +0.03); the seed-42 gap is −0.008
and stays negative over the seeds (−0.018 to −0.004), so it does not change sign ("unstable" needs a
sign change).

**L7 (no prediction):** absent (S3).

### What C2 shows

**Q10's evidence transfers.** On public data from an unrelated shop, checkout-step features leak the
label by +0.242, the same size as on the flower shop (+0.255). The leak is now shown on two shops,
one of them public, instead of one private shop. The other mechanisms recur with the predicted signs.
L2's size was predicted from the endings before any model and fell inside the predicted interval.

**§8 amendments: none.** The rules were followed from S0 to S4 without change.

## Into the paper (20 Dec 2026; not part of C2's rules)

GA4 is in `paper2.tex` and the supplement as the sixth dataset (five shops). The changes:
- **Abstract, introduction and conclusions:** six datasets, 17 negative controls, and one sentence
  on the pre-registered test.
- **Methods:** the GA4 data and cleaning paragraph, the 18 days without add-to-cart, and the
  pre-registration paragraph (§2.4) citing Zenodo 10.5281/zenodo.25417837.
- **Tables 1, 4 (Group A), 5 (endings), 6 (matrix), 8 (bursts), 9 (negative control) and 10
  (Q10 is now tested):** each gains GA4. **New Table 11:** P1–P7 with results. **Figure 3 (costs):**
  GA4 rows.
- **Tallies:** 13/4/15 over 32 cells; on the five datasets the raters read, still 11/3/12. The rater
  study stays on its 41 configurations.
- **Threats:** L6 no longer rests on the flower shop alone. GA4's limits are stated (obfuscated
  sample, 18 days, double-sent checkout events).
- **Supplement:** GA4 rows in S1 (17 configurations), S2 and S2 continued (new
  `ci_audit_extra.py ga4`), S3 and Figure S1 (with the predicted interval).
- **Detection-matrix column and lenient Q8:** `ga4_scoring.py`. `build_detection_matrix.py` and
  `scoring_rules.py` were not rerun, because they read the flower shop's data.
- **`ga4_models.py`:** its runs moved under `main()` so that the audit can import its tables. The
  rerun rewrote every GA4 result file byte for byte.

One new number: product facts on GA4 add +0.008 with XGBoost (interval includes zero) but
+0.055 to +0.093 with logistic regression. The discussion says so.
