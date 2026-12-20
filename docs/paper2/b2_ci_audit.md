# B2 · Interval audit of `paper2.tex` (19 Dec 2026)

**Question** (`extension_decisions_2026-12-14.md` §2, row B2): is every ROC-AUC difference that the
paper quotes backed by an interval? **Gate:** done when the list has no gap.

**Result:** every difference on the **public datasets** now has a paired-bootstrap interval. Four
differences were missing one and were computed in this audit. **Three flower-shop differences remain
open.** Computing them is new analysis of the shop's data, so they wait for the ethics approval letter
(meeting 30 Dec). The gate is therefore met for the public data and pending for the shop.

**Method:** the same as `9-Paper2/headline_cis.py`. Seed 42; 1,000 paired resamples of test sessions
and, separately, of whole test visitors; percentile intervals. New script:
`9-Paper2/ci_audit_extra.py`. New results: `5-Results/paper2__ci-audit__*.csv`.

## 1. Every difference quoted in the paper

| # | Where | Claim in the paper | Interval before the audit | Status now |
|---|---|---|---|---|
| 1 | Abstract, Conclusions | L4 "up to +0.337"; "+0.149 to +0.337"; L6 "+0.255" | Table S2 | ✅ covered |
| 2 | §3.1 | Logistic regression: original completed set exceeds counts only "by +0.08 to +0.23" on every dataset and split | none | ✅ **new** (public); ⏳ shop |
| 3 | §3.2 | Taobao's leak below REES46's: "+0.155 against +0.243" | Table 5 | ✅ covered (intervals do not overlap) |
| 4 | §3.2 | Removing last-add recency lowers the score "by at most 0.013 … and 0.053 on the flower shop" | Table S2 | ✅ covered |
| 5 | §3.2 | The L2 model's score on sessions not ending on an add-to-cart "hardly falls" | none | ✅ **new**; wording changed |
| 6 | §3.2, Table 5 | Shop leak "+0.122 to +0.065, interval includes zero"; all Table 5 leak rows | Table 5, Table S2 | ✅ covered |
| 7 | §3.2 (new paragraph of 19 Dec) | Shop intervals "6 to 20 times wider" | ratios of existing intervals | ✅ covered |
| 8 | §3.3 | Q8 margins of 0.10 and 0.05 | — | ➖ a scoring rule applied to point estimates, not an estimate; its sensitivity is shown by the two margins |
| 9 | Table 6 | Leaky / fair ROC-AUC pairs (L1, L2, L4, L6) | the gaps in Table S2 | ✅ covered |
| 10 | Table 6, §3.3 | L5 "+0.08 / +0.05 / +0.08", "weak" | Table S2 | ✅ covered; **Retail Rocket relabelled "unstable"** (§3) |
| 11 | Table 6, §3.4 | L7: 0.65 / 0.54; "0.59–0.66", "0.48–0.53", "0.49–0.55" | none | ✅ **new** (difference); the ranges are levels over models |
| 12 | §3.3 | L4+L5 "+0.165 to +0.338" | Table S2 | ✅ covered |
| 13 | §3.3, Fig. 3, Table 10 | L6 +0.255 [0.161, 0.353]; L2 and L4 per dataset | Fig. 3, Table S2 | ✅ covered |
| 14 | §3.5 | "No single feature exceeds 0.66", "0.73–0.98" | — | ➖ levels, not differences |
| 15 | Discussion | Product facts "add only +0.01 to +0.03 on the public datasets and +0.07 on the flower shop" | none | ✅ **new** (public); ⏳ shop |
| 16 | Validity | Shop label vs paid orders: "L2, L4 and L6 gaps change by at most 0.034" | none | ⏳ shop |

Levels (single ROC-AUC values and ranges over models, splits or seeds in Tables 4, 9 and the
abstract) are not differences. They are not in scope.

## 2. The new intervals (seed 42)

**#2 L2 with logistic regression** (original completed minus counts only):

| Dataset | Stratified | Visitor-grouped | Chronological |
|---|---|---|---|
| Retail Rocket | +0.215 [0.200, 0.230] | +0.229 [0.213, 0.244] | +0.222 [0.208, 0.237] |
| REES46 Oct | +0.134 [0.125, 0.143] | +0.143 [0.134, 0.151] | +0.139 [0.130, 0.147] |
| REES46 Nov | +0.129 [0.123, 0.135] | +0.124 [0.118, 0.130] | +0.131 [0.125, 0.137] |
| Taobao | +0.078 [0.072, 0.083] | +0.085 [0.080, 0.090] | +0.084 [0.078, 0.089] |

All exclude zero, and the range +0.078 to +0.229 matches the paper's "+0.08 to +0.23" (which is
based on five-seed means).

**#5 Same L2 model, sessions not ending within 3 s of an add-to-cart minus all test sessions**
(XGBoost, visitor-grouped): Retail Rocket −0.004 [−0.006, −0.003]; REES46 Oct −0.026 [−0.028,
−0.024]; REES46 Nov −0.025 [−0.027, −0.023]; Taobao −0.022 [−0.024, −0.021]. The fall is real
(every interval excludes zero) but small. The paper now says "falls only slightly, by 0.004 to 0.026"
instead of "hardly falls".

**#11 L7** (first add-to-cart, XGBoost, visitor-grouped): all of October 0.653 [0.645, 0.659];
from 9 October 0.537 [0.527, 0.548]; difference **+0.116 [0.103, 0.127]**. The two test sets
differ, so each is resampled on its own (an unpaired interval). The two windows share the sessions
from 9 October, which makes this interval somewhat conservative.

**#15 Product facts at the first add-to-cart** (13 features + product facts minus 13 features):

| Dataset | XGB visitor-grouped | XGB chronological | LR visitor-grouped | LR chronological |
|---|---|---|---|---|
| REES46 Oct | +0.023 [0.012, 0.035] | +0.024 [0.013, 0.035] | +0.014 [0.008, 0.019] | +0.014 [0.008, 0.020] |
| REES46 Nov | +0.018 [0.010, 0.026] | +0.015 [0.007, 0.024] | +0.010 [0.006, 0.014] | +0.008 [0.003, 0.012] |
| Taobao | **+0.006 [−0.002, 0.015]** | +0.016 [0.007, 0.025] | +0.014 [0.008, 0.020] | +0.017 [0.009, 0.024] |

Eleven of twelve intervals exclude zero. The paper now says "once with an interval that includes
zero". Retail Rocket has no product facts.

## 3. One wording change from the existing intervals: Retail Rocket's L5

The paper said L5 adds "little on Retail Rocket". At seed 42 the gap is −0.062 [−0.074, −0.050],
an interval that excludes zero in the negative direction. Over visitors the interval is [−0.162,
+0.016], and over the five seeds the gap runs from −0.062 to +0.015. "Little" hid this. Decided
19 Dec: the paper calls it **unstable**, a label defined in §2 and in the caption of Table 6 ("the gap
changes sign between seeds"). `build_detection_matrix.py` applies the same rule, and only Retail
Rocket changes (Taobao stays "weak": +0.012 to +0.019 over seeds).

## 4. What changed in the paper

- `paper2.tex`:
  - §3.1: logistic-regression sentence → "with intervals that exclude zero on the public datasets (Supplementary Table S2)".
  - §3.2: "hardly falls" → "falls only slightly, by 0.004 to 0.026 on the public datasets".
  - §3.3: Retail Rocket's L5 is "unstable", with its intervals.
  - §3.4: L7 difference with its interval.
  - Discussion: product facts "once with an interval that includes zero".
  - §2 and the caption of Table 6: the definition of "unstable".
- `paper2_supplement.tex`, Table S2: a new block "Further differences quoted in the article (seed
  42 only)" with the visitor-grouped rows of #2, #5, #15 and the L7 row, plus a paragraph above
  the table. No table was added, so the numbering of the supplementary tables is unchanged.

## 5. Open: three flower-shop differences (after the approval letter)

| # | Difference | How |
|---|---|---|
| 2 | Logistic-regression L2 gap, three splits | `ci_audit_extra.py`, the shop branch (to be added, same code as the public datasets) |
| 15 | Product facts "+0.07" | the same |
| 16 | Change of the L2, L4 and L6 gaps under the paid-order label ("at most 0.034") | paired bootstrap of the difference between the two gaps |

The shop rows of Table S2 are added then. Until the letter arrives, nothing is computed on the
shop's data. This includes rebuilding `build_detection_matrix.py`, which reads the shop's existing
export for its burst check. That script was rerun once on 19 Dec to apply the "unstable" label. Its
shop output is unchanged and reproduces the published numbers.
