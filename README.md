# Peer-to-Peer Lending Loan Default Prediction

**Individual project:** Shriya Sathyanarayanan (NJIT)

## Problem and data
Predict charge-off versus full repayment using loan-origination information. The instructor-provided LendingClub CSV contains 199,999 loans (March–December 2014); 175,421 have either final outcome. A seeded sample of 50,000 includes 9,290 charge-offs. The source is the [course shared folder](https://drive.google.com/drive/folders/1VDsyBk6UVNwBazwWQhGIaZq7a5-vNsXY). The redistribution license of this exact CSV is unverified, so the raw file is excluded. See [data instructions](data/README.md).

## Reproduce from a fresh clone
1. Clone this repository using its GitHub URL, then enter its directory.
2. Install Python 3.13.5. Run `python -m venv .venv`.
3. Activate: macOS/Linux `source .venv/bin/activate`; Windows PowerShell `.venv\Scripts\Activate.ps1`.
4. Run `python -m pip install -r requirements.txt`.
5. Download the exact CSV using the data instructions; place it at `data/200000.csv`.
6. Run `python run_all.py`. No keys or code edits are needed. Outputs appear in `results/`. Optional: `python run_all.py --quick` uses 5,000 rows and writes separate results; numbers will differ.
7. Compare `results/metrics.csv` and `results/summary.json` with committed outputs. Expect agreement to rounding with pinned packages and identical input; other platforms may have minor numerical variation.

## Approach
Filter to Fully Paid (0) and Charged Off (1), remove duplicate IDs, sample with seed 42, and split stratified into 32,000 training, 8,000 validation and 10,000 test rows. Use an explicit origination feature list, excluding payment history, recoveries, updated FICO, IDs and location. Engineer loan-to-income ratio and log transforms. Median/mode imputation, scaling and one-hot encoding are fitted within each training fold. Tune logistic regression, random forest and histogram gradient boosting with three-fold stratified cross-validation using AUROC. Choose the model by CV AUROC and the classification threshold by validation F1; test data are not used for tuning.

## Final results
Test results at each model's validation-selected threshold:

| Model | AUROC | Accuracy | Precision | Recall | F1 | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | .7378 | .6489 | .3089 | .7191 | .4322 | .17 |
| Random forest | .7339 | .7076 | .3413 | .6168 | .4394 | .20 |
| Gradient boosting | .7335 | .7105 | .3410 | .5985 | .4345 | .21 |

Logistic regression had the highest CV AUROC (.7249). Its test AUROC exceeds the instructor's approximate .72 reference by .0178, but the starter notebook uses a different temporal split and sample, so this is not a controlled improvement comparison. At threshold .17 it catches 1,336 of 1,858 defaults, misses 522 and flags 2,989 fully paid loans. At .50 it catches only 180 defaults. An always-paid classifier has 81.42% test accuracy and zero recall. Term, interest rate and loan-to-income ratio lead permutation importance; this is predictive association, not causation.

![ROC curves](results/roc.png)

## Limitations
Random splits do not establish future-period performance. Excluding unresolved loans may introduce maturity bias. The dataset covers accepted loans only and a limited historical period. No fairness, calibration or profit validation was performed; this is an educational model, not a lending decision system.

## Files
`run_all.py` generates all metrics and figures; `results/` contains the full run; `slides/` contains the presentation; `ai_log/` documents AI assistance; `report.md` contains a draft to personalize before submission.

Reference: Cohen, M. C., Guetta, C. D., Jiao, K., & Provost, F. (2018). Data-driven investment strategies for peer-to-peer lending: A case study for teaching data science. Big Data, 6(3), 191–213. https://doi.org/10.1089/big.2018.0092
