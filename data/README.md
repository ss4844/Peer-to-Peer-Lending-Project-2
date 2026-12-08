# Dataset

The dataset used in this project contains historical LendingClub peer-to-peer lending records. It is used to develop and evaluate machine learning models that predict whether a borrower will fully repay or default on a loan.

## Dataset Information

- **Dataset Name:** LendingClub Loan Dataset
- **Filename:** `200000.csv`
- **Source:** Professor-provided LendingClub dataset
- **Download Link:** https://drive.google.com/drive/folders/1VDsyBk6UVNwBazwWQhGIaZq7a5-vNsXY
- **Original Dataset Size:** 199,999 observations and 151 columns
- **Loan Origination Period:** March 2014 – December 2014
- **Eligible Records After Filtering:** 175,421
- **Final Modeling Sample:** 50,000 loans
- **License:** Redistribution permissions have not been verified. Therefore, the original dataset is not distributed through this repository.

## Download Instructions

The original CSV file is not included in this repository because it exceeds GitHub's browser upload size limit and its redistribution permissions have not been verified.

To reproduce the project:

1. Open the Google Drive download link provided above.
2. Locate and download `200000.csv`.
3. Clone or download this GitHub repository.
4. Place the downloaded CSV file inside the `data` folder.
5. Ensure that the filename remains `200000.csv`.
6. Install the required Python dependencies using `pip install -r requirements.txt`.
7. Follow the execution instructions provided in the main README.md file to reproduce the analysis and model results.

## Data Preprocessing

The original dataset was filtered to include loans with a final status of either Fully Paid or Charged Off. After filtering, 142,730 fully paid loans and 32,691 charged-off loans remained. A sample of 50,000 loans was used for the final machine learning analysis.
