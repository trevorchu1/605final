import io
from pathlib import Path

import pandas as pd
import streamlit as st

import ai_helper

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

st.set_page_config(page_title="Airline Passenger Satisfaction", layout="wide")

SECTIONS = [
    "1. Dataset Overview",
    "2. Data Cleaning",
    "3. Exploratory Analysis",
    "4. Statistical Testing",
    "5. Machine Learning",
    "6. AI Assistant & Log",
    "7. Conclusions",
]


#data
@st.cache_data
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    return train, test

# data summary for ai prompts
def data_summary(df: pd.DataFrame) -> str:
    buf = io.StringIO()
    df.info(buf=buf)
    nulls = df.isna().sum()
    nulls = nulls[nulls > 0]
    return (
        f"Shape: {df.shape}\n\n{buf.getvalue()}\n"
        f"Columns with nulls:\n{nulls.to_string() if len(nulls) else 'none'}\n\n"
        f"Describe:\n{df.describe().T.round(2).to_string()}"
    )


try:
    train_raw, test_raw = load_raw()
    data_ok = True
except FileNotFoundError:
    data_ok = False



st.title("What Drives Airline Passenger Satisfaction?")
section = st.sidebar.radio("Report sections", SECTIONS)

if not data_ok and section != "6. AI Assistant & Log":
    st.error(
        "Data not found. Download train.csv and test.csv from Kaggle into "
        "the `data/` folder (see data/README.md)."
    )
    st.stop()


# overview of the dataset, research questions, and sample rows
if section == SECTIONS[0]:
    st.header("Dataset Overview")
    st.markdown(
        "**Source:** [Kaggle: Airline Passenger Satisfaction]"
        "(https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)"
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Train rows", f"{len(train_raw):,}")
    c2.metric("Test rows", f"{len(test_raw):,}")
    c3.metric("Columns", train_raw.shape[1])

    st.subheader("Research questions")
    st.markdown(
        "1. Can we predict whether a passenger will be satisfied from their trip details?\n"
        "2. Which factors have the greatest influence on satisfaction?\n"
        "3. Does satisfaction differ significantly between travel classes?"
    )

    st.subheader("Sample rows")
    st.dataframe(train_raw.head(10), width="stretch")

    st.subheader("Column types and null counts")
    st.dataframe(
        pd.DataFrame({
            "dtype": train_raw.dtypes.astype(str),
            "nulls": train_raw.isna().sum(),
            "unique": train_raw.nunique(),
        }),
        width="stretch",
    )

    st.subheader("Target distribution")
    st.dataframe(
        train_raw["satisfaction"].value_counts(normalize=True).rename("share").round(3)
    )

# placeholders
elif section == SECTIONS[1]:
    st.header("Data Cleaning")
    st.info("To build: missing values (Arrival Delay), 0 ratings → 'not applicable', "
            "outliers in delays and distance, encoding, dropped ID columns. Justify each step.")

elif section == SECTIONS[2]:
    st.header("Exploratory Analysis")
    st.info("To build: satisfaction rate by class, travel type and customer type; "
            "Spearman heatmap of ratings and delays; group-by tables; descriptive statistics.")

elif section == SECTIONS[3]:
    st.header("Statistical Testing")
    st.info("To build: chi-square (class × satisfaction) + Cramér's V; Welch t-test / "
            "Mann-Whitney U (departure delay by satisfaction); Spearman among ratings. "
            "For each test: H0, why it fits, statistic, p-value, interpretation.")

elif section == SECTIONS[4]:
    st.header("Machine Learning")
    st.info("To build: Logistic Regression (baseline) and Random Forest; accuracy, "
            "precision, recall, F1, ROC-AUC; confusion matrices; feature importance.")

elif section == SECTIONS[6]:
    st.header("Conclusions")
    st.info("To build: answer each research question with supporting evidence.")

elif section == SECTIONS[5]:
    st.header("AI Assistant & Decision Log")
    st.caption("LangChain + OpenAI API. Every prompt and response is saved to "
               "logs/ai_log.json with your decision and justification.")

    st.subheader("Ask the assistant")
    with st.form("ask_form"):
        ask_section = st.selectbox("Analysis step", SECTIONS[1:5] + ["Other"])
        prompt = st.text_area("Prompt", height=150)
        include_ctx = st.checkbox("Include training data summary as context", value=data_ok,
                                  disabled=not data_ok)
        submitted = st.form_submit_button("Ask")

    if submitted and prompt.strip():
        try:
            with st.spinner("Asking the assistant..."):
                ctx = data_summary(train_raw) if (include_ctx and data_ok) else None
                entry = ai_helper.ask(prompt.strip(), ask_section, ctx)
            st.success(f"Logged as entry {entry['id']}. Record your decision below.")
        except Exception as e:
            st.error(f"AI request failed: {e}")

    st.subheader("Log")
    entries = ai_helper.load_log()
    if not entries:
        st.write("No AI interactions yet.")
    for e in reversed(entries):
        status = e["decision"] or "awaiting decision"
        with st.expander(f"[{e['section']}] {e['prompt'][:80]}  ({status})",
                         expanded=e["decision"] is None):
            st.markdown(f"**Prompt** · {e['timestamp']} · `{e['model']}`")
            st.write(e["prompt"])
            st.markdown("**AI response**")
            st.markdown(e["response"])
            if e["decision"]:
                st.markdown(f"**Decision:** {e['decision']}")
                st.markdown(f"**Justification:** {e['justification']}")
            else:
                with st.form(f"decide_{e['id']}"):
                    decision = st.radio("Decision", ai_helper.DECISIONS, horizontal=True)
                    why = st.text_area("Justification (required)", height=100)
                    if st.form_submit_button("Save decision"):
                        if why.strip():
                            ai_helper.record_decision(e["id"], decision, why.strip())
                            st.rerun()
                        else:
                            st.warning("Justification is required to save your decision.")
