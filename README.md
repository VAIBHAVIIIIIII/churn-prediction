<a href="https://github.com/VAIBHAVIIIIIII"><img src="sketch.svg" width="100%" alt="Churn prediction — who might leave? Back to Vaibhavi’s sketchbook"/></a>

## Churn prediction

A Streamlit dashboard that estimates churn risk from customer account and billing data. It lets you compare two outreach rankings under the same contact budget and review logistic regression and gradient boosting on a held-out test set.

## Run locally

Use Python 3.11 or 3.12. From the repository root, run the following commands in an activated virtual environment.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app downloads the public IBM sample on startup and trains both models in memory. For offline use, download the original [IBM Telco Customer Churn CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) and save it in the repository root as `Telco-Customer-Churn.csv`. The app verifies the dataset checksum. Set `CHURN_CSV` to use a different local path for the same CSV.

## What to try

1. **Account prediction** estimates risk for an editable sample account. Use the SQLite button to save its inputs and score to `predictions.sqlite3`. The database stays local to the machine running the app. Use demo inputs.
2. **Outreach queue** ranks held-out accounts by churn score or by the revenue-at-risk proxy. Set the contact budget and compare the number of historical churners captured. Export the ranked sample as CSV.
3. **Model evaluation** shows validation average precision and test ROC-AUC, average precision, precision, and recall. Run `python churn.py` for the same comparison in the terminal.

## Evaluation and assumptions

- A stratified 60/20/20 split keeps model fitting, selection, and evaluation separate. The app selects its model using validation average precision. The account identifier is used only for the outreach table.
- The revenue proxy multiplies the churn score by current monthly charges and an assumed billing horizon. The IBM sample records historical churn. It provides no future receipts, margins, or results from a retention campaign.
- [Customer-Churn-Baseline.ipynb](Customer-Churn-Baseline.ipynb) walks through the modeling and ranking experiment. The notebook was built with ChatGPT assistance as a learning project.
