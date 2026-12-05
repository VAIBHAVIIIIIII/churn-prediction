import sqlite3
from urllib.error import URLError

import streamlit as st

from churn import load_customers, rank_customers, train_demo
from storage import save_prediction


@st.cache_resource(show_spinner="Training the demo models…")
def load_demo():
    return train_demo(load_customers())


def show_prediction(demo, value_months):
    st.subheader("Score an account")
    st.caption("Edit the example account to see how its attributes affect the model’s estimate.")
    example = demo.example
    with st.form("account"):
        tenure, monthly, total = st.columns(3)
        account = {
            "tenure": tenure.number_input("Tenure in months", min_value=0, value=int(example["tenure"])),
            "MonthlyCharges": monthly.number_input("Monthly charges ($)", min_value=0.0, value=float(example["MonthlyCharges"])),
            "TotalCharges": total.number_input("Total charges to date ($)", min_value=0.0, value=float(example["TotalCharges"])),
        }
        with st.expander("Account, services and billing details"):
            columns = st.columns(3)
            for i, (field, options) in enumerate(demo.form_choices.items()):
                label = {
                    "Dependents": "Has dependents", "gender": "Gender in sample data", "SeniorCitizen": "Senior citizen",
                    "DeviceProtection": "Device protection", "InternetService": "Internet service",
                    "MultipleLines": "Multiple phone lines", "OnlineBackup": "Online backup", "OnlineSecurity": "Online security",
                    "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method", "PhoneService": "Phone service",
                    "StreamingMovies": "Streams movies", "StreamingTV": "Streams TV", "TechSupport": "Tech support",
                }.get(field, field)
                account[field] = columns[i % 3].selectbox(label, options, index=options.index(example[field]), key=f"demo_{field}")
        submitted = st.form_submit_button("Estimate churn risk", type="primary")

    if submitted:
        st.session_state.prediction = {"inputs": account, "score": demo.score(account), "saved": False}
    result = st.session_state.get("prediction")
    if result is None:
        return

    first, second = st.columns(2)
    first.metric("Estimated churn risk", f"{result['score']:.1%}")
    value = result["inputs"]["MonthlyCharges"] * value_months * result["score"]
    second.metric("Revenue at risk proxy", f"${value:,.2f}", help=f"Churn score × monthly charges × {value_months} assumed months.")
    if st.button("Save example to SQLite", disabled=result["saved"]):
        try:
            save_prediction(demo.model_name, result["inputs"], result["score"])
        except sqlite3.Error as error:
            st.error(f"The estimate is available, but SQLite could not save it. {error}")
        else:
            result["saved"] = True
            st.rerun()
    if result["saved"]:
        st.success("Example inputs and churn score saved.")


def show_queue(demo, value_months):
    st.subheader("Prioritize outreach")
    with st.container(horizontal=True, horizontal_alignment="left"):
        percent = st.slider("Contact budget (% of test accounts)", 1, 100, 10)
        sort_by = st.radio("Rank by", ["Churn score", "Revenue at risk proxy"], horizontal=True)
    slots = max(1, round(percent / 100 * len(demo.portfolio)))
    ranked = rank_customers(demo.portfolio, slots, value_months, sort_by)
    observed = ranked.loc[ranked["Observed churn"]]
    first, second, third = st.columns(3)
    first.metric("Contact slots", f"{len(ranked):,}")
    second.metric("Observed churners in queue", f"{len(observed):,}")
    third.metric("Those churners’ monthly charges", f"${observed['MonthlyCharges'].sum():,.2f}")
    st.caption("Historical test-set simulation. The outreach ranking uses model scores and billing amounts. Observed churn is shown only to evaluate the queue.")
    display = ranked.rename(columns={"customerID": "Customer ID", "MonthlyCharges": "Monthly charges"}).copy()
    display["Churn risk (%)"] = 100 * display.pop("Churn score")
    display = display[["Customer ID", "Contract", "Monthly charges", "Churn risk (%)", "Revenue at risk proxy", "Observed churn"]]
    st.dataframe(
        display, hide_index=True,
        column_config={
            "Monthly charges": st.column_config.NumberColumn(format="dollar"),
            "Churn risk (%)": st.column_config.NumberColumn(format="%.1f"),
            "Revenue at risk proxy": st.column_config.NumberColumn(format="dollar"),
        },
    )
    st.download_button("Download outreach queue", display.round(2).to_csv(index=False), "retention-queue.csv", "text/csv")


def show_evaluation(demo):
    st.subheader("Model comparison")
    st.dataframe(demo.comparison.round(3))
    st.caption(
        f"60% training, 20% validation and 20% test. The dashboard uses {demo.model_name.lower()}, chosen by validation "
        f"average precision (AP). A constant score would achieve {demo.test_churn_rate:.3f} test AP."
    )


def main():
    st.set_page_config(page_title="Telco Churn & Retention", page_icon="📊", layout="wide")
    st.title("Telco Churn & Retention")
    st.caption("Estimate churn risk and compare who lands on the outreach list using IBM’s sample customer data.")
    try:
        demo = load_demo()
    except (OSError, URLError, ValueError) as error:
        st.error(f"Could not load the IBM sample. Follow the dataset instructions in the README. {error}")
        st.stop()

    st.sidebar.header("Retention assumptions")
    value_months = st.sidebar.slider("Months of current charges", 1, 24, 3)
    st.sidebar.caption("Revenue at risk = churn score × monthly charges × assumed months. This scenario uses current charges as a customer value proxy.")

    prediction, queue, evaluation = st.tabs(["Account prediction", "Outreach queue", "Model evaluation"])
    with prediction:
        show_prediction(demo, value_months)
    with queue:
        show_queue(demo, value_months)
    with evaluation:
        show_evaluation(demo)


if __name__ == "__main__":
    main()
