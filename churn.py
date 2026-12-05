from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
DATA_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_customers() -> pd.DataFrame:
    csv_path = Path(os.getenv("CHURN_CSV", Path(__file__).with_name("Telco-Customer-Churn.csv")))
    if csv_path.is_file() or "CHURN_CSV" in os.environ:
        csv = csv_path.read_bytes()
    else:
        with urlopen(DATA_URL, timeout=15) as response:
            csv = response.read()
    if sha256(csv).hexdigest() != DATA_SHA256:
        raise ValueError("Expected the original IBM Telco Customer Churn CSV. Download a fresh copy from the README.")
    return pd.read_csv(BytesIO(csv))


def prepare_features(accounts: pd.DataFrame) -> pd.DataFrame:
    features = accounts.drop(columns=["customerID", "Churn"], errors="ignore").copy()
    features["TotalCharges"] = pd.to_numeric(features["TotalCharges"], errors="coerce")
    features["tenure_band"] = pd.cut(
        features["tenure"], [-1, 12, 24, 48, float("inf")], labels=["0–12", "13–24", "25–48", "49+"]
    )
    return features


def make_model(classifier, features: pd.DataFrame) -> Pipeline:
    categories = features.columns.difference(NUMERIC_COLUMNS).tolist()
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC_COLUMNS),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), categories),
    ])
    return make_pipeline(preprocessing, classifier)


@dataclass
class ChurnDemo:
    model: Pipeline
    model_name: str
    example: dict
    form_choices: dict
    comparison: pd.DataFrame
    portfolio: pd.DataFrame
    test_churn_rate: float

    def score(self, account: dict) -> float:
        features = prepare_features(pd.DataFrame([account]))
        return float(self.model.predict_proba(features)[0, 1])


def train_demo(customers: pd.DataFrame) -> ChurnDemo:
    features = prepare_features(customers)
    target = customers["Churn"].map({"No": 0, "Yes": 1})
    dev, test = train_test_split(features.index, test_size=0.20, random_state=42, stratify=target)
    train, val = train_test_split(dev, test_size=0.25, random_state=42, stratify=target.loc[dev])
    estimators = {
        "Logistic regression": LogisticRegression(max_iter=1_000),
        "Gradient boosting": GradientBoostingClassifier(random_state=42),
    }
    models = {name: make_model(clf, features) for name, clf in estimators.items()}
    for model in models.values():
        model.fit(features.loc[train], target.loc[train])

    validation_ap = {
        name: average_precision_score(target.loc[val], model.predict_proba(features.loc[val])[:, 1])
        for name, model in models.items()
    }
    model_name = max(validation_ap, key=validation_ap.get)
    test_scores = {name: model.predict_proba(features.loc[test])[:, 1] for name, model in models.items()}
    y_test = target.loc[test]
    comparison = pd.DataFrame({
        "Validation AP": validation_ap,
        "Test ROC-AUC": {name: roc_auc_score(y_test, score) for name, score in test_scores.items()},
        "Test AP": {name: average_precision_score(y_test, score) for name, score in test_scores.items()},
        "Precision at 0.50": {
            name: precision_score(y_test, score >= 0.50, zero_division=0) for name, score in test_scores.items()
        },
        "Recall at 0.50": {
            name: recall_score(y_test, score >= 0.50, zero_division=0) for name, score in test_scores.items()
        },
    })
    portfolio = customers.loc[test, ["customerID", "Contract", "MonthlyCharges"]].copy()
    portfolio["Churn score"] = test_scores[model_name]
    portfolio["Observed churn"] = y_test.astype(bool)

    inputs = customers.drop(columns=["customerID", "Churn"])
    example = inputs.iloc[0].to_dict()
    choices = {
        column: sorted(inputs.loc[train, column].unique().tolist())
        for column in inputs.columns.difference(NUMERIC_COLUMNS)
    }
    return ChurnDemo(models[model_name], model_name, example, choices, comparison, portfolio, float(y_test.mean()))


def rank_customers(portfolio: pd.DataFrame, slots: int, months: int, sort_by: str) -> pd.DataFrame:
    ranked = portfolio.copy()
    ranked["Revenue at risk proxy"] = ranked["Churn score"] * ranked["MonthlyCharges"] * months
    return ranked.sort_values([sort_by, "customerID"], ascending=[False, True]).head(slots)


if __name__ == "__main__":
    demo = train_demo(load_customers())
    print(demo.comparison.round(3).to_string())
    print(f"Selected by validation AP: {demo.model_name}")
