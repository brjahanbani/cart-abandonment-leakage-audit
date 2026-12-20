<!-- Cover letter for Informatics (MDPI), chosen by Prof. Sayar on 2026-11-19. Paste into
     MDPI SuSy or save as PDF. Items in [square brackets] are filled at submission.
     2026-11-21: sent while ECR (ELEC-D-26-02718) is still open (author and Prof. Sayar's
     decision), so the letter does NOT say "not under consideration elsewhere". If ECR is closed
     before submission, that clause may be added back to the first declaration.
     2026-11-29: ECR desk-rejected; the paper is now under consideration only at Informatics.
     CompJ lesson (2026-11-17): the letter presents the paper as an original research article. -->

21 November 2026

Editor-in-Chief
*Informatics*

**Submission of an original research article (article type: Article)**

Dear Editor,

We submit our manuscript, "Does a Leakage Checklist Transfer? Testing and Extending a Point-in-Time Audit for Cart-Abandonment Prediction on Independent E-Commerce Data", by Babak Rad Jahanbani and Ahmet Sayar, for consideration as an original research article in *Informatics*.

This is an original empirical study with new data, new experiments and a new instrument. It is not a review. Shops that act when a visitor abandons a cart rely on models evaluated offline, and such evaluations can be inflated by features that are not available when the shop acts. We test a published leakage checklist the way a detector is tested: against leaks built on purpose, correctly built pipelines, and rules fixed before new data were opened. The test covers five datasets from four online shops (Retail Rocket, a private flower shop, two months of the REES46 cosmetics shop, and Taobao).

The original contributions are:

- **New measurements on independent data.** Features of completed sessions reach an ROC-AUC of 0.76–0.995, whereas the protocol's models at the first add-to-cart score 0.48–0.65.
- **Measured detection rates.** Of the 26 combinations of dataset and leak mechanism in which a leak is present, the checklist flags 11, partly flags 3 and misses 12. It flags no feature in 14 correctly built configurations.
- **Newly identified leak mechanisms.** History aggregates that count the purchase being predicted add +0.149 to +0.337 ROC-AUC, and checkout steps recorded after the prediction moment add +0.255. The checklist has no question for either.
- **A reliability study.** Two independent raters agreed with the verdicts only slightly (Cohen's κ 0.02 and 0.19), mostly over what counts as a flag.
- **A revised checklist.** It has written scoring rules, one widened question and four new questions, tested on the two datasets opened last.

The paper suits *Informatics* because it concerns the reliability of data-driven decision systems: how offline evaluation of machine-learning models can mislead, and how to check it before deployment. All code and aggregate results are public, and one command reruns every reported number on the public datasets. Supplementary Materials (Tables S1–S3, Figure S1) accompany the manuscript.

**Relation to previous work.** The checklist under test was published in our earlier article (B. Rad Jahanbani and A. Sayar, *International Journal of Advanced Computer Science and Applications*, 17(10), 1109–1118, 2026, doi:10.14569/IJACSA.2026.0171097), which analysed one dataset. The overlap is limited to the description of the original checklist and protocol, which is cited. What is new here: four further datasets, four leak mechanisms outside the original checklist, a negative control, tests on data opened after the rules were fixed, two independent raters and a revised checklist.

**Declarations.**

- The manuscript is original and has not been published.
- All authors have read and approved it.
- **Editorial board:** Ahmet Sayar is a member of the Editorial Board of *Informatics*. He had no role in the editorial handling of this manuscript, and we ask that it be handled by another editor.
- **Competing interests:** B.R.J. is paid by the flower shop that provided the private dataset to develop its web platform. The shop had no role in the study.
- **Data:** the private dataset was used in pseudonymised form with the owner's written permission, and the shop is not identified.
- **Ethics:** an ethics application to the university committee was submitted in November 2026. The committee's decision is pending (meeting on 25 November 2026) and will be forwarded on receipt.
- **Use of AI:** the use of generative AI tools is disclosed in the Acknowledgments. The authors take full responsibility for the content.

**Authors.**

1. Babak Rad Jahanbani (corresponding author). Information Technology, Graduate School, Bahçeşehir University, Istanbul, Türkiye. babakrad.jahanbani@bahcesehir.edu.tr
2. Ahmet Sayar. Department of Artificial Intelligence Engineering, Bahçeşehir University, Istanbul, Türkiye. ahmet.sayar@bau.edu.tr

Thank you for considering our manuscript.

Yours sincerely,

Babak Rad Jahanbani (corresponding author)
Information Technology, Graduate School, Bahçeşehir University, Istanbul, Türkiye
babakrad.jahanbani@bahcesehir.edu.tr · ORCID 0009-0001-6910-9747

on behalf of both authors
