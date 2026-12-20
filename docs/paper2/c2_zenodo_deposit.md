# C2 · Zenodo deposit of the GA4 rules (step S0, public timestamp)

Prepared 19 Dec 2026. The rules file was committed as 9bc00aa; the copy on disk is byte-identical
to the committed one (checked 19 Dec).

| | |
|---|---|
| File to upload | `docs/paper2/c2_ga4_rules_2026-12-19.md` (10,675 bytes). Upload it **as it is**: no rename, no edit, no PDF instead |
| SHA-256 | `a775193e3032ac65c894e196547c6685ee1d0a79d1466a293140586541d05f5c` |
| Git commit | `9bc00aa0b41a9bf9389d2e36b690982d85a458a9`, 2026-12-19 00:43:17 +03:00 (private repository) |

**Do not open the GA4 data (S1) until the record is published and has a DOI.**

## Steps (zenodo.org, about 5 minutes)

1. Log in with the same account as the code records (GitHub login). Top right: **+ → New upload**.
2. **Files:** drag in the file above. Nothing else.
3. **Do you already have a DOI?** No. Zenodo reserves one.
4. **Resource type:** Publication → Other.
5. **Title:** paste from below.
6. **Publication date:** 2026-12-19.
7. **Creators:** Rad Jahanbani, Babak. ORCID 0009-0001-6910-9747, affiliation Bahçeşehir University.
   Sole creator: Prof. Sayar is not added unless he agrees first.
8. **Description:** paste from below.
9. **Licence:** Creative Commons Attribution 4.0 International.
10. **Keywords:** paste from below.
    **Languages:** English. **Version:** v1. Everything else on the form stays empty.
11. **Related works:** relation "References", identifier `10.5281/zenodo.24202793`, scheme DOI,
    resource type Software.
12. **Visibility:** Public. No embargo, no restriction.
13. **Preview**, check the file and the hash in the description, then **Publish**.
    A published file cannot be changed or removed. A change goes into a new version of the record.
14. Send the DOI. It is recorded in `TODO.md` and below. The rules file itself stays unchanged, so its
    hash still matches.

## Text to paste

**Title**

Checkout-step leakage on the GA4 public e-commerce sample: rules and predictions fixed before data access

**Description**

Analysis rules and predictions for a planned test on Google's public GA4 obfuscated sample
e-commerce dataset (Google Merchandise Store, BigQuery). They were written and committed on
19 December 2026, before any query was made to the dataset. This deposit fixes them in time. The data
are opened only after this record is public.

The study adds a sixth dataset to a leakage checklist for cart-abandonment prediction (code and
results: https://doi.org/10.5281/zenodo.24202793). The main question is whether checkout-step
features leak the label on public data from an unrelated shop, as they did on a private shop dataset.

The file gives the extraction query, the event mapping, the cleaning and session rules, the
configurations compared, seven dated predictions with the criteria that confirm them, the stop rules
and the order of data access. Any later change is dated in its amendments section and deposited as a
new version of this record.

File: c2_ga4_rules_2026-12-19.md
SHA-256: a775193e3032ac65c894e196547c6685ee1d0a79d1466a293140586541d05f5c
Git commit (private repository): 9bc00aa0b41a9bf9389d2e36b690982d85a458a9, 2026-12-19 00:43:17 +03:00

**Keywords** (one per field)

data leakage · cart abandonment · pre-registration · Google Analytics 4 · checkout steps ·
point-in-time evaluation

## Record

| | |
|---|---|
| DOI | **10.5281/zenodo.25417837** (https://zenodo.org/records/25417837), version v1, Publication / Other, open, CC BY 4.0 |
| Published | 2026-12-19 13:08:33 UTC (16:08 +03:00), from the record's API |
| Check | Published file `c2_ga4_rules_2026-12-19.md`, 10,675 bytes, `md5:064878e9507b6f5ade57883c3943ec45`, the same as the committed file (checked 19 Dec) |

S0 is complete. S1 (schema check) may start.
