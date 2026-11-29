import io

import pandas as pd
import streamlit as st

import ai_helper
import charts
import data_prep as dp
import models
import stats_tests as stt
from stats_tests import fmt_p

st.set_page_config(page_title="Airline Passenger Satisfaction", layout="wide")
st.markdown("<style>@media print { [data-testid='stSidebar'], "
            "[data-testid='stHeader'], [data-testid='stToolbar'] "
            "{ display: none !important; } }</style>", unsafe_allow_html=True)


# =====================================================================
# Cached computation
# =====================================================================

@st.cache_data(show_spinner="Loading and cleaning data...")
def get_data():
    train_raw, test_raw = dp.load_raw()
    train, report = dp.clean(train_raw)
    test, _ = dp.clean(test_raw)
    return train_raw, test_raw, train, test, report


@st.cache_data(show_spinner="Running statistical tests...")
def get_stats(train: pd.DataFrame):
    rho, pval = stt.spearman_pairs(train, dp.RATING_COLS + dp.DELAY_COLS)
    return {
        "chi": stt.chi_square_class(train),
        "posthoc": stt.chi_square_posthoc(train),
        "delay": stt.delay_by_satisfaction(train),
        "rho": rho,
        "pval": pval,
        "top_pairs": stt.top_pairs(rho, pval),
        "bonf": stt.bonferroni_summary(rho, pval),
        "rvt": stt.ratings_vs_target(train),
    }


@st.cache_resource(show_spinner="Training models (about 30 seconds the first time)...")
def get_models(train: pd.DataFrame, test: pd.DataFrame):
    results = models.train_and_evaluate(train, test)
    perm = models.rf_permutation_importance(results, test)
    coefs = models.lr_coefficients(results)
    return results, perm, coefs


@st.cache_resource(show_spinner="Checking Random Forest settings (about 50 seconds the first time)...")
def get_rf_check(train: pd.DataFrame, test: pd.DataFrame):
    return models.rf_regularization_check(train, test)


@st.cache_resource(show_spinner="Computing grouped feature importance...")
def get_grouped_importance(train: pd.DataFrame, test: pd.DataFrame):
    results, _, _ = get_models(train, test)
    return models.rf_grouped_importance(results, test)

def df_text(df: pd.DataFrame, digits: int = 3) -> str:
    return df.round(digits).to_string()


# =====================================================================
# Small display helpers
# =====================================================================

def figure(fig, number: int, caption: str, interpretation: str):
    st.pyplot(fig, width="content")
    charts.plt.close(fig)
    st.caption(f"**Figure {number}.** {caption}")
    st.markdown(f"**Interpretation.** {interpretation}")


def table(df: pd.DataFrame, caption: str, fmt: dict | str | None = None,
          hide_index: bool = False):
    styled = df.style.format(fmt) if fmt else df.style
    if PRINT_MODE:
        # Interactive grids only print their visible rows; static tables print fully.
        st.table(styled.hide(axis="index") if hide_index else styled)
    else:
        st.dataframe(styled, width="stretch", hide_index=hide_index)
    st.caption(caption)


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


# =====================================================================
# AI assistant (LangChain + OpenAI) panels
# =====================================================================

def show_entries(section: str | None = None, print_view: bool = False):
    entries = ai_helper.load_log()
    if section:
        entries = [e for e in entries if e["section"] == section]
    if print_view:
        entries = [e for e in entries if e["decision"]]
    if not entries:
        st.write("No AI interactions logged yet." if not print_view
                 else "No AI interactions with recorded decisions yet.")
        return
    for e in reversed(entries):
        if print_view:
            st.markdown(f"#### [{e['section']}] {e['prompt'][:90]}")
            st.markdown(f"**Prompt:** {e['prompt']}")
            st.markdown(f"**AI response:**\n\n{e['response']}")
            st.markdown(f"**Decision: {e['decision']}.** {e['justification']}")
            st.divider()
            continue
        status = e["decision"] or "awaiting decision"
        with st.expander(f"[{e['section']}] {e['prompt'][:80]}  ({status})",
                         expanded=e["decision"] is None):
            st.markdown(f"**Prompt** · `{e['model']}`")
            st.write(e["prompt"])
            st.markdown("**AI response**")
            st.markdown(e["response"])
            if e["decision"]:
                st.markdown(f"**Decision:** {e['decision']}")
                st.markdown(f"**Justification:** {e['justification']}")
            else:
                with st.form(f"decide_{e['id']}"):
                    decision = st.radio("Decision", ai_helper.DECISIONS, horizontal=True)
                    why = st.text_area("Justification (why you accepted, modified, or rejected it)")
                    if st.form_submit_button("Save decision"):
                        if why.strip():
                            ai_helper.record_decision(e["id"], decision, why.strip())
                            st.rerun()
                        else:
                            st.warning("Add a justification. The rubric requires one.")


def ai_panel(section: str, prompts: dict[str, str], context: str):
    """Per-section assistant: suggested prompts + this section's results as context."""
    if PRINT_MODE:
        return
    st.divider()
    with st.expander(f"AI assistant for this step ({section})"):
        st.caption("Pick a suggested prompt or write your own. The section's results "
                   "can be attached as context. Every exchange is logged with your decision.")
        choice = st.selectbox("Suggested prompt", list(prompts) + ["Write my own"],
                              key=f"sel_{section}")
        default = "" if choice == "Write my own" else prompts[choice]
        with st.form(f"ask_{section}"):
            prompt = st.text_area("Prompt (edit before sending)", value=default,
                                  height=160, key=f"prompt_{section}_{choice}")
            send_ctx = st.checkbox("Attach this section's results as context", value=True)
            submitted = st.form_submit_button("Ask")
        if submitted and prompt.strip():
            try:
                with st.spinner("Asking the assistant..."):
                    ai_helper.ask(prompt.strip(), section, context if send_ctx else None)
            except Exception as err:
                st.error(f"AI request failed: {err}")
        show_entries(section)


# =====================================================================
# Sections
# =====================================================================

def render_overview():
    st.header("1. Dataset Overview")
    st.markdown(
        "**Source:** [Kaggle: Airline Passenger Satisfaction]"
        "(https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)\n\n"
        "The dataset is a satisfaction survey of passengers of a US airline. Each row is "
        "one passenger: demographics, trip details (class, type of travel, distance), "
        "departure and arrival delays, fourteen service ratings on a 1-5 scale "
        "(0 = not applicable), and an overall label: *satisfied* or "
        "*neutral or dissatisfied*."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training rows", f"{len(train_raw):,}")
    c2.metric("Test rows", f"{len(test_raw):,}")
    c3.metric("Columns", train_raw.shape[1])
    c4.metric("Service ratings", len(dp.RATING_COLS))

    st.subheader("Research questions")
    st.markdown(
        "1. Can we predict whether a passenger will be satisfied from their trip details?\n"
        "2. Which factors have the greatest influence on satisfaction?\n"
        "3. Does satisfaction differ significantly between travel classes?\n\n"
        "Satisfied passengers are more likely to fly with the airline again, so knowing "
        "what drives satisfaction shows where service investment pays off."
    )

    st.subheader("Workflow")
    st.markdown(
        "Data acquisition → cleaning → exploratory analysis → hypothesis tests → "
        "machine learning (baseline + advanced) → evaluation → conclusions. An LLM "
        "assistant (LangChain + OpenAI API) was consulted at each major decision; "
        "the exchanges and my decisions are in Section 6."
    )

    st.subheader("Variables")
    table(pd.DataFrame({
        "type": train_raw.dtypes.astype(str),
        "nulls": train_raw.isna().sum(),
        "unique values": train_raw.nunique(),
        "example": train_raw.iloc[0].astype(str),
    }), "Column types, null counts, and an example value (raw training data).")

    st.subheader("Sample rows")
    if PRINT_MODE:
        table(train_raw.head(4).T.astype(str), "First four passengers (columns shown as rows).")
    else:
        st.dataframe(train_raw.head(8), width="stretch")

    sat_share = train["satisfied"].mean()
    figure(
        charts.target_distribution(train), 1,
        "Number of passengers in each satisfaction class (training set).",

        f"{pct(sat_share, 0)} of passengers are satisfied and {pct(1 - sat_share, 0)} are "
        "neutral or dissatisfied. The classes are moderately imbalanced but not severely, "
        "so no resampling is needed. Accuracy alone would still be misleading, so the "
        "models are also judged on precision, recall, F1, and ROC-AUC. Note that "
        "'neutral' and 'dissatisfied' are merged into a single class by the dataset "
        "itself, so the models predict 'satisfied vs. not satisfied'.",
    )


def render_cleaning():
    st.header("2. Data Cleaning and Preprocessing")
    miss = dp.missing_summary(train_raw)
    out = dp.outlier_summary(train_raw)
    na_cols = report["rating_zeros_to_nan"]
    big_na = {k: v for k, v in na_cols.items() if v > 100}

    st.subheader("2.1 Missing values")
    table(miss, "Rows with true nulls or a rating of 0 ('not applicable'), training set.",
          {"% of rows": "{:.2f}"})
    figure(
        charts.missing_values(miss), 2,
        "Rows affected by nulls and 'not applicable' ratings (columns above 0.05%).",
        f"Only one column has true nulls: Arrival Delay ({report['arrival_delay_nulls']} rows, "
        f"{pct(report['arrival_delay_nulls'] / len(train_raw), 2)}). The larger issue is "
        f"rating 0, which the dataset documentation defines as 'not applicable'. It "
        f"appears mainly in {', '.join(big_na)}. Left as a number, 0 would be read as "
        "the worst possible score and would bias means and correlations downward.",
    )
    st.markdown(
        "**Decisions.**\n"
        f"- **Rating = 0 → missing (NaN).** For descriptive statistics and Spearman tests, "
        "these rows are excluded pairwise. For the models, they are filled with the column "
        "median *and* a binary 'not applicable' indicator is added, because the fact that "
        "a service was not applicable turns out to carry information (Figure 6). No rows "
        "are dropped.\n"
        f"- **Arrival Delay nulls → filled with the same passenger's Departure Delay.** "
        f"The two columns have Pearson r = {report['delay_pearson_r']:.3f}, so departure "
        "delay is a far better estimate than the column median (which is 0).\n"
        f"- **ID columns dropped** ({', '.join(report['dropped_columns'])}): a row index "
        "and a passenger ID carry no information about satisfaction."
    )

    st.subheader("2.2 Outliers")
    table(out, "1.5 × IQR outlier counts for numeric columns (training set).",
          {"Q1": "{:.0f}", "Q3": "{:.0f}", "upper fence": "{:.0f}", "max": "{:.0f}",
           "% outliers": "{:.2f}"})
    dep = out.set_index("column").loc["Departure Delay in Minutes"]
    figure(
        charts.outlier_boxplots(train), 3,
        "Box plots on a symmetric log scale. Grey points are beyond 1.5 × IQR.",
        f"Delays are extremely right-skewed: the median is 0 but the maximum is "
        f"{dep['max']:.0f} minutes, and {pct(dep['% outliers'] / 100)} of departure delays "
        "fall outside the IQR fence. These are real long delays, not recording errors, "
        "and they are exactly the passengers whose satisfaction we care about. Flight "
        "distance has a few long-haul outliers that are also plausible (up to about "
        "5,000 miles). Age has no outliers.",
    )
    st.markdown(
        "**Decision: keep all outliers.** Deleting about 14% of rows would remove "
        "genuine bad experiences. Instead, the analysis is made robust to them: "
        "rank-based tests (Mann-Whitney U, Spearman) for the statistics, and a "
        "log(1 + x) transform of delays and distance before logistic regression. "
        "Random Forest splits are unaffected by extreme values."
    )

    st.subheader("2.3 Encoding")
    st.markdown(
        "- Target: `satisfied` = 1, `neutral or dissatisfied` = 0.\n"
        "- Gender, Customer Type, Type of Travel, Class: one-hot encoded inside the model "
        "pipeline (Class is also kept as an ordered category Eco < Eco Plus < Business "
        "for charts).\n"
        "- All preprocessing is fitted on the training set only and then applied to the "
        "test set, to avoid data leakage."
    )

    st.subheader("Cleaning log")
    table(pd.DataFrame([
        ["Dropped columns", ", ".join(report["dropped_columns"])],
        ["Rating 0 → NaN (cells)", f"{sum(na_cols.values()):,}"],
        ["Arrival Delay nulls filled", f"{report['arrival_delay_nulls']:,}"],
        ["Outliers removed", "0 (kept, see 2.2)"],
        ["Rows before / after", f"{report['rows_in']:,} / {report['rows_out']:,}"],
    ], columns=["step", "result"]), "Summary of cleaning applied to the training set "
       "(identical steps applied to the test set).", hide_index=True)

    ai_panel("Cleaning", {
        "0 ratings": (
            "In this airline satisfaction survey, service ratings are 1-5 and 0 means "
            "'not applicable'. The counts of 0 per column are in the context. Should I "
            "treat 0 as missing? Compare at least two options for (a) descriptive "
            "statistics and Spearman correlation tests and (b) logistic regression and "
            "random forest, and recommend one. Consider whether the missingness could be "
            "informative rather than random."
        ),
        "Arrival Delay nulls": (
            f"Arrival Delay has {report['arrival_delay_nulls']} nulls "
            f"({pct(report['arrival_delay_nulls'] / len(train_raw), 2)} of rows). Departure "
            f"and Arrival Delay have Pearson r = {report['delay_pearson_r']:.3f}. Compare "
            "dropping the rows, median imputation, and filling with Departure Delay. "
            "Which is most defensible and why?"
        ),
        "Outliers": (
            "Departure and arrival delays are heavily right-skewed (median 0, max about "
            "1,600 minutes); the 1.5×IQR rule flags about 14% of rows. Should I remove, "
            "cap, or transform these values before (a) comparing delays between satisfied "
            "and dissatisfied passengers and (b) fitting logistic regression and random "
            "forest? Justify the recommendation."
        ),
    }, f"Missing/N/A summary:\n{df_text(miss)}\n\nOutlier summary:\n{df_text(out)}\n\n"
       f"Pearson r between delays: {report['delay_pearson_r']:.3f}")


def render_eda():
    st.header("3. Exploratory Data Analysis")

    st.subheader("3.1 Descriptive statistics")
    desc = train[dp.NUM_COLS + dp.RATING_COLS].describe().T
    table(desc, "Descriptive statistics after cleaning (ratings exclude 'not applicable').",
          "{:.2f}")
    st.markdown(
        f"Passengers are {train['Age'].min():.0f}-{train['Age'].max():.0f} years old "
        f"(mean {train['Age'].mean():.0f}). Mean service ratings range from "
        f"{desc.loc[dp.RATING_COLS, 'mean'].min():.2f} "
        f"({desc.loc[dp.RATING_COLS, 'mean'].idxmin()}) to "
        f"{desc.loc[dp.RATING_COLS, 'mean'].max():.2f} "
        f"({desc.loc[dp.RATING_COLS, 'mean'].idxmax()}). Delay means are far above their "
        "medians, confirming the skew seen in Figure 3."
    )

    st.subheader("3.2 Group-by aggregation")
    by_class = (train.groupby("Class", observed=True)
                .agg(passengers=("satisfied", "size"), satisfaction_rate=("satisfied", "mean"),
                     mean_age=("Age", "mean"), mean_distance=("Flight Distance", "mean"),
                     mean_dep_delay=("Departure Delay in Minutes", "mean")))
    table(by_class, "Satisfaction and trip profile by travel class.",
          {"passengers": "{:,}", "satisfaction_rate": "{:.1%}", "mean_age": "{:.1f}",
           "mean_distance": "{:,.0f}", "mean_dep_delay": "{:.1f}"})
    mix = pd.crosstab(train["Class"], train["Type of Travel"], normalize="index")
    rate_mix = train.pivot_table(index="Class", columns="Type of Travel",
                                 values="satisfied", aggfunc="mean", observed=True)
    c1, c2 = st.columns(2)
    with c1:
        table(mix, "Share of each class by type of travel.", "{:.1%}")
    with c2:
        table(rate_mix, "Satisfaction rate by class × type of travel.", "{:.1%}")
    st.markdown(
        f"Business class is {pct(mix.loc['Business', 'Business travel'], 0)} business "
        "travellers, while Eco is mostly personal travel. Class and purpose of travel are "
        "therefore entangled: part of the class gap may be a travel-purpose gap. The "
        "right-hand table separates them. Within business travel, Business class is "
        f"still far more satisfied ({pct(rate_mix.loc['Business', 'Business travel'], 0)}) "
        f"than Eco ({pct(rate_mix.loc['Eco', 'Business travel'], 0)}), so class matters "
        "on its own as well. Among personal travellers, however, satisfaction is low in "
        f"every class ({pct(rate_mix['Personal Travel'].min(), 0)}-"
        f"{pct(rate_mix['Personal Travel'].max(), 0)}): a better seat doesn't win over "
        "leisure passengers. This is an interaction that a Random Forest can learn but a "
        "plain logistic regression cannot."
    )

    rates = {c: train.groupby(c, observed=True)["satisfied"].mean()
             for c in ["Class", "Type of Travel", "Customer Type"]}
    figure(
        charts.satisfaction_by_group(train), 4,
        "Share of satisfied passengers by class, type of travel, and customer type.",
        f"Satisfaction rises sharply with class (Eco {pct(rates['Class']['Eco'], 0)}, "
        f"Eco Plus {pct(rates['Class']['Eco Plus'], 0)}, Business "
        f"{pct(rates['Class']['Business'], 0)}). Business travellers are far more often "
        f"satisfied than personal travellers ({pct(rates['Type of Travel']['Business travel'], 0)} "
        f"vs {pct(rates['Type of Travel']['Personal Travel'], 0)}), and loyal customers about "
        "twice as often as disloyal ones. These three variables are strong candidates for "
        "predictive features; Section 4 tests the class difference formally.",
    )

    means = train.groupby("satisfied")[dp.RATING_COLS].mean().T
    gap = (means[1] - means[0]).sort_values(ascending=False)
    figure(
        charts.rating_means_by_group(train), 5,
        "Mean of each service rating for satisfied (blue) and neutral/dissatisfied "
        "(orange) passengers.",
        f"Satisfied passengers rate almost every service higher. The largest gaps are for "
        f"{gap.index[0]} (+{gap.iloc[0]:.2f}), {gap.index[1]} (+{gap.iloc[1]:.2f}), and "
        f"{gap.index[2]} (+{gap.iloc[2]:.2f}). Gate location shows no gap and "
        "Departure/Arrival time convenience is slightly *higher* among dissatisfied "
        "passengers, suggesting schedule convenience doesn't drive satisfaction.",
    )

    wifi_na = train.loc[train["Inflight wifi service"].isna(), "satisfied"].mean()
    figure(
        charts.wifi_rating_effect(train), 6,
        "Satisfaction rate for each inflight wifi rating, including 'not applicable' (grey).",
        f"Two surprises. First, passengers who rated wifi 'not applicable' are "
        f"{pct(wifi_na)} satisfied, so these values are not missing at random. This is "
        "why the models get a 'not applicable' indicator instead of only an imputed value. "
        "Second, the relationship is not linear: a rating of 1 is more satisfied than 2 "
        "or 3, then satisfaction jumps at 4 and 5. A linear model cannot capture this "
        "shape, which is one reason to expect the Random Forest to do better.",
    )

    ai_panel("EDA", {
        "Patterns and confounders": (
            "Here are satisfaction rates by class, type of travel, and customer type, "
            "plus mean service ratings by satisfaction group (see context). What are the "
            "most important patterns? Which of these relationships could be confounded "
            "(for example class vs type of travel), and how should I check?"
        ),
        "Wifi finding": (
            "In my data, passengers who rated inflight wifi 'not applicable' are 99.7% "
            "satisfied, while ratings 1, 2, 3 are 33%, 25%, 25% satisfied and 4, 5 are "
            "60% and 99%. How should I interpret this? Is it plausible in a real survey, "
            "and what does it mean for how I model wifi?"
        ),
    }, f"Satisfaction by class:\n{df_text(by_class)}\n\nClass x travel type satisfaction:\n"
       f"{df_text(rate_mix)}\n\nMean ratings by satisfaction (0/1):\n{df_text(means)}")


def render_stats():
    st.header("4. Statistical Analysis and Hypothesis Testing")
    S = get_stats(train)
    st.markdown("Significance level α = 0.05 for all tests. With about 104,000 passengers, "
                "even tiny differences become statistically significant, so each test "
                "also reports an **effect size** to judge practical importance.")

    # ---- Test 1 ----
    chi = S["chi"]
    st.subheader("Test 1: Is satisfaction independent of travel class? (Chi-square)")
    st.markdown(
        "- **H₀:** satisfaction is independent of travel class.\n"
        "- **H₁:** the satisfaction rate differs between at least two classes.\n"
        "- **Why this test:** both variables are categorical (3 classes × 2 outcomes), "
        "observations are independent passengers, and every expected cell count is "
        f"large (smallest = {chi['min_expected']:,.0f}, far above the minimum of 5)."
    )
    t1 = chi["table"].assign(**{"satisfaction rate": chi["rates"]})
    table(t1, "Observed counts and satisfaction rate by class.",
          {"neutral or dissatisfied": "{:,}", "satisfied": "{:,}", "satisfaction rate": "{:.1%}"})
    c = st.columns(4)
    c[0].metric("χ²", f"{chi['chi2']:,.1f}")
    c[1].metric("df", chi["dof"])
    c[2].metric("p-value", fmt_p(chi["p"]))
    c[3].metric("Cramér's V", f"{chi['cramers_v']:.3f}")
    st.markdown(
        f"**Result.** χ²({chi['dof']}) = {chi['chi2']:,.1f}, p {fmt_p(chi['p'])}: reject H₀. "
        f"Cramér's V = {chi['cramers_v']:.2f} is a **strong** association (above 0.3 is "
        "usually considered large for a 2-column table). In context: Business class "
        f"passengers are satisfied {pct(chi['rates']['Business'], 0)} of the time, versus "
        f"{pct(chi['rates']['Eco'], 0)} in Eco. The airline's economy cabins are where "
        "dissatisfaction concentrates. Section 3.2 showed part of this is linked to "
        "travel purpose, so the test shows association, not that class *causes* it."
    )

    ph = S["posthoc"].set_index("comparison")
    table(ph.rename(columns={"rate 1": "satisfaction rate (1st)",
                             "rate 2": "satisfaction rate (2nd)"}),
          "Post-hoc pairwise chi-square tests between classes (Bonferroni-adjusted "
          "for 3 comparisons; phi = effect size).",
          {"satisfaction rate (1st)": "{:.1%}", "satisfaction rate (2nd)": "{:.1%}",
           "chi2": "{:,.1f}", "p (Bonferroni)": lambda p: fmt_p(p), "phi": "{:.3f}"})
    st.markdown(
        "**Post-hoc.** The overall test says the classes differ but not *which* ones, "
        "so each pair was compared separately. All three pairs are significant after "
        "the Bonferroni correction, but Eco vs Eco Plus is negligible "
        f"(φ = {ph.loc['Eco vs Eco Plus', 'phi']:.2f}), while Eco vs Business is large "
        f"(φ = {ph.loc['Eco vs Business', 'phi']:.2f}) and Eco Plus vs Business is "
        f"medium (φ = {ph.loc['Eco Plus vs Business', 'phi']:.2f}). The association "
        "is driven by Business vs the two economy cabins; upgrading from Eco to "
        "Eco Plus barely changes satisfaction."
    )

    # ---- Test 2 ----
    d = S["delay"]
    st.subheader("Test 2: Do satisfied passengers have shorter departure delays? "
                 "(Welch t-test and Mann-Whitney U)")
    st.markdown(
        "- **H₀ (Welch):** mean departure delay is equal for satisfied and "
        "neutral/dissatisfied passengers.\n"
        "- **H₀ (Mann-Whitney):** delays in one group are not systematically larger than "
        "in the other (equal distributions).\n"
        "- **Why these tests:** two independent groups and a numeric outcome. Welch's "
        "t-test does not assume equal variances, and with n > 45,000 per group the "
        "central limit theorem makes the mean comparison valid despite skew. Because "
        f"delays are highly skewed (skewness = {d['skew']:.1f}) and outliers were kept, "
        "the rank-based Mann-Whitney U test is reported as a robustness check."
    )
    table(d["summary"], "Departure delay (minutes) by satisfaction group.",
          {"n": "{:,}", "mean": "{:.1f}", "median": "{:.0f}", "std": "{:.1f}",
           "% with no delay": "{:.1f}"})
    c = st.columns(4)
    c[0].metric("Welch t", f"{d['welch_t']:.2f}")
    c[1].metric("Welch p", fmt_p(d["welch_p"]))
    c[2].metric("Mann-Whitney p", fmt_p(d["mw_p"]))
    c[3].metric("Cohen's d", f"{d['cohens_d']:.2f}")
    figure(
        charts.delay_by_satisfaction(train), 7,
        "Departure delay by satisfaction group (symmetric log scale; diamonds are means).",
        f"Both tests reject H₀ (Welch p {fmt_p(d['welch_p'])}, Mann-Whitney p "
        f"{fmt_p(d['mw_p'])}): dissatisfied passengers had longer delays on average "
        f"({d['summary'].loc['neutral or dissatisfied', 'mean']:.1f} vs "
        f"{d['summary'].loc['satisfied', 'mean']:.1f} minutes). But the effect is **very "
        f"small** (Cohen's d = {d['cohens_d']:.2f}, rank-biserial r = "
        f"{d['rank_biserial']:.2f}), and both medians are 0. The boxes overlap almost "
        "completely. Delays matter statistically, but they explain little of "
        "satisfaction compared with class and onboard service.",
    )

    # ---- Test 3 ----
    st.subheader("Test 3: How are service ratings related? (Spearman correlation)")
    st.markdown(
        "- **H₀ (for each pair):** Spearman ρ = 0 (no monotonic relationship).\n"
        "- **Why Spearman, not Pearson:** ratings are ordinal 1-5 scores, so the distance "
        "between levels isn't guaranteed to be equal. Delays are heavily skewed. "
        "Spearman uses ranks, so it needs only a monotonic relationship and is robust "
        "to outliers. 'Not applicable' ratings are excluded pairwise."
    )
    tp = S["top_pairs"]
    figure(
        charts.spearman_heatmap(S["rho"]), 8,
        "Pairwise Spearman correlations among the 14 service ratings and two delays.",
        "The ratings form clear clusters: an **onboard comfort** group (seat comfort, "
        "food, entertainment, cleanliness; ρ ≈ 0.6-0.7), a **service staff** group "
        "(on-board service, baggage handling, inflight service), and a **digital / "
        "booking** group (wifi, online booking, gate location). Delays correlate with "
        "each other but barely with any rating. This matches the expected challenge in "
        "the proposal: correlated ratings will share importance in the models.",
    )
    table(tp, "Strongest pairwise Spearman correlations.",
          {"Spearman rho": "{:.3f}", "p-value": lambda p: fmt_p(p)})
    b = S["bonf"]
    st.markdown(
        f"**Multiple comparisons.** With {b['m']} pairwise tests, some would be "
        "significant by chance alone, so I applied a Bonferroni correction "
        f"(α = 0.05 / {b['m']} = {b['alpha_bonf']:.5f}). {b['sig_bonf']} of the "
        f"{b['sig_raw']} pairs significant at 0.05 remain significant, so the "
        "conclusions don't change. However, "
        f"{b['tiny']} of those {b['sig_bonf']} pairs have |ρ| < {b['small']}: "
        "statistically significant only because the sample is so large, and "
        "practically negligible. Correlations are therefore interpreted by the size "
        "of ρ, not by their p-values."
    )
    rvt = S["rvt"]
    figure(
        charts.ratings_target_correlation(rvt), 9,
        "Spearman correlation of each rating with the satisfaction label.",
        f"Every rating except Gate location (p = {fmt_p(rvt.set_index('rating').loc['Gate location', 'p-value'])}) "
        "has a significant relationship with satisfaction. "
        f"**{rvt.iloc[0]['rating']}** is by far the strongest (ρ = {rvt.iloc[0]['Spearman rho']:.2f}), "
        f"followed by {rvt.iloc[1]['rating']} and {rvt.iloc[2]['rating']}. "
        "Departure/arrival time convenience has a tiny *negative* correlation. "
        "This answers research question 2 one variable at a time; Section 5 checks "
        "which factors still matter when they're all considered together.",
    )

    ai_panel("Statistics", {
        "Chi-square interpretation": (
            "I ran a chi-square test of independence between travel class (Eco, Eco Plus, "
            "Business) and satisfaction (n ≈ 104,000). Results are in the context. Is "
            "chi-square appropriate here? With such a large sample, how should I interpret "
            "the p-value, and is Cramér's V the right effect size?"
        ),
        "Which delay test": (
            "Departure delay is extremely right-skewed (median 0, skewness about 6.7). "
            "I want to compare delays between satisfied and dissatisfied passengers "
            "(about 45k vs 59k). Should I use Student's t-test, Welch's t-test, or "
            "Mann-Whitney U? Explain the assumptions of each."
        ),
        "Spearman vs Pearson": (
            "My service ratings are 1-5 ordinal scores and delays are skewed. Is Spearman "
            "correlation more appropriate than Pearson here? What should I watch out for "
            "when interpreting hundreds of significant correlations in a large sample?"
        ),
    }, f"Chi-square: chi2={chi['chi2']:.1f}, df={chi['dof']}, p={chi['p']:.3g}, "
       f"Cramer's V={chi['cramers_v']:.3f}\n{df_text(t1)}\n\n"
       f"Delay test:\n{df_text(d['summary'])}\nWelch t={d['welch_t']:.2f}, p={d['welch_p']:.3g}; "
       f"Mann-Whitney p={d['mw_p']:.3g}; Cohen's d={d['cohens_d']:.3f}; "
       f"rank-biserial={d['rank_biserial']:.3f}\n\nTop Spearman pairs:\n{df_text(tp)}\n\n"
       f"Ratings vs satisfaction:\n{df_text(rvt)}")


def render_ml():
    st.header("5. Machine Learning")
    results, perm, coefs = get_models(train, test)
    st.markdown(
        "**Task:** binary classification: predict *satisfied* (1) vs *neutral or "
        "dissatisfied* (0).\n\n"
        f"**Data:** trained on the {len(train):,}-row training file and evaluated on the "
        f"separate {len(test):,}-row test file, so all reported scores are on passengers "
        "the models never saw.\n\n"
        "**Features (22):** 4 categorical, age, flight distance, 2 delays, and 14 service "
        "ratings. Both models share one preprocessing pipeline: one-hot encoding, "
        "log(1 + x) on distance and delays, median imputation plus a 'not applicable' "
        "indicator for ratings, and standardization.\n\n"
        "- **Baseline: Logistic Regression.** Linear and interpretable; its coefficients "
        "show the direction of each effect.\n"
        "- **Advanced: Random Forest** (200 trees, min 2 samples per leaf). Captures "
        "non-linear effects such as the wifi pattern in Figure 6, and interactions such "
        "as class × travel purpose."
    )

    st.subheader("5.1 Results")
    mt = models.metrics_table(results)
    table(mt, "Test-set performance (threshold 0.5).", "{:.3f}")
    tr = models.metrics_table(results, "train")
    gap = (tr - mt)[["Accuracy", "F1"]]
    lr, rf = mt.loc["Logistic Regression"], mt.loc["Random Forest"]
    st.markdown(
        f"The Random Forest beats the baseline on every metric: accuracy "
        f"{pct(rf['Accuracy'])} vs {pct(lr['Accuracy'])}, F1 {rf['F1']:.3f} vs "
        f"{lr['F1']:.3f}, ROC-AUC {rf['ROC-AUC']:.3f} vs {lr['ROC-AUC']:.3f}. Both are far "
        f"above the {pct(1 - train['satisfied'].mean(), 0)} accuracy of always predicting "
        "the majority class. **Overfitting check:** the Random Forest scores "
        f"{pct(tr.loc['Random Forest', 'Accuracy'])} on training data vs "
        f"{pct(rf['Accuracy'])} on test, a gap of {pct(gap.loc['Random Forest', 'Accuracy'])}. "
        "It memorizes some of the training data, but test performance is still "
        "excellent, so the gap is acceptable. Logistic regression shows almost no gap."
    )
    if PRINT_MODE:
        table(tr, "Training-set performance, for comparison with the test set.", "{:.3f}")
    else:
        with st.expander("Training-set metrics"):
            table(tr, "Training-set performance, for comparison with the test set.", "{:.3f}")


    st.markdown("**Does the train-test gap matter?** If the Random Forest were overfitting "
                "in a harmful way, a more constrained forest should score *higher* on the "
                "test set. I refitted it with stronger limits to check:")
    chk = get_rf_check(train, test)
    table(chk, "Random Forest refitted with different constraints (same features and "
               "preprocessing; evaluated on the test set).",
          {"train accuracy": "{:.3f}", "test accuracy": "{:.3f}", "gap": "{:.3f}",
           "test ROC-AUC": "{:.4f}"})
    best = chk["test accuracy"].idxmax()
    st.markdown(
        "Stronger constraints close the gap, but test accuracy falls every time "
        f"(down to {chk['test accuracy'].min():.3f} at the strictest setting). The best "
        f"test score comes from **{best}**, the setting used in this report, so the "
        "gap reflects the forest fitting its training data closely, not a loss of "
        "accuracy on new passengers. Using fewer trees doesn't shrink the gap either."
    )

    cm_lr, cm_rf = results["Logistic Regression"]["confusion"], results["Random Forest"]["confusion"]
    figure(
        charts.confusion_matrices(results), 10,
        "Confusion matrices on the test set.",
        f"Logistic regression makes {cm_lr[0, 1] + cm_lr[1, 0]:,} errors, split almost evenly "
        f"between false positives and false negatives. The Random Forest cuts errors to "
        f"{cm_rf[0, 1] + cm_rf[1, 0]:,}. Its remaining mistakes are mostly satisfied "
        f"passengers predicted as dissatisfied ({cm_rf[1, 0]:,} vs {cm_rf[0, 1]:,}). For "
        "an airline, that is the safer direction to err: flagging a passenger as at-risk "
        "who was actually fine costs little.",
    )
    figure(
        charts.roc_curves(results), 11,
        "ROC curves on the test set.",
        "Both curves sit far from the diagonal. The Random Forest curve hugs the top-left "
        "corner: it can identify over 90% of satisfied passengers while wrongly flagging "
        "very few dissatisfied ones, at almost any threshold.",
    )

    st.subheader("5.2 What drives the predictions?")
    figure(
        charts.permutation_importance_chart(perm), 12,
        "Random Forest permutation importance: drop in test ROC-AUC when each column is "
        "randomly shuffled (5,000-passenger test sample, 5 repeats; bars show ±1 SD).",
        f"**{perm.iloc[0]['feature']}** and **{perm.iloc[1]['feature']}** dominate; "
        "shuffling either one causes a clear drop in AUC. Customer type, class, and "
        "online boarding follow. Most other ratings score low. Because correlated ratings "
        "(Figure 8) can stand in for each other, this measures each column's *unique* "
        "contribution, so a low score doesn't automatically mean a rating is irrelevant. "
        "Figure 14 checks this by shuffling correlated groups together.",
    )
    figure(
        charts.lr_coefficient_chart(coefs), 13,
        "Logistic Regression: the 15 largest coefficients (log-odds). Blue raises the "
        "odds of satisfaction, red lowers them.",
        "Holding everything else constant, personal travel and being a disloyal customer "
        "most strongly lower the odds of satisfaction, while Business class, online "
        "boarding, and wifi raise them. The large positive 'wifi: not applicable' "
        "coefficient is the Figure 6 effect again. The two models agree on the top "
        "drivers (travel type, customer type, wifi, online boarding, class), which makes "
        "the conclusion more trustworthy than either ranking alone.",
    )

    grouped = get_grouped_importance(train, test).set_index("group")
    dig, com = grouped.loc["Digital & booking"], grouped.loc["Onboard comfort"]
    figure(
        charts.grouped_importance_chart(grouped.reset_index()), 14,
        "Grouped permutation importance: drop in test ROC-AUC when a whole group of "
        "correlated columns is shuffled together (blue), vs the sum of shuffling each "
        "member alone (grey). Groups follow the clusters in Figure 8.",
        "Shuffling correlated columns together stops the model from falling back on a "
        "partner. **Digital & booking** (wifi, online booking, online boarding) drops AUC "
        f"by {dig['group importance']:.3f} as a group, much more than the "
        f"{dig['sum of individual importances']:.3f} its members lose individually: these "
        "ratings share a lot of signal, so Figure 12 understates them. **Onboard comfort** "
        f"barely changes ({com['group importance']:.3f} vs "
        f"{com['sum of individual importances']:.3f}), so correlation isn't hiding a large "
        "comfort effect: once travel type, wifi and class are known, comfort ratings add "
        "little. Delays matter least of all.",
    )
    table(grouped, "Columns in each group and the importance values behind Figure 14.",
          {"group importance": "{:.4f}", "sum of individual importances": "{:.4f}"})


    ai_panel("Machine Learning", {
        "Interpret model results": (
            "Here are test and training metrics for my logistic regression baseline and "
            "random forest, plus the top permutation importances and logistic regression "
            "coefficients (see context). Interpret the performance difference, assess "
            "whether the random forest is overfitting, and explain how I should present "
            "feature importance given that several ratings are correlated (Spearman rho "
            "0.6-0.7)."
        ),
        "Metric choice": (
            "My classes are 57% neutral/dissatisfied and 43% satisfied. For an airline "
            "trying to find at-risk passengers, which metric should I emphasize: accuracy, "
            "precision, recall, F1, or ROC-AUC? Should I tune the decision threshold?"
        ),
    }, f"Test metrics:\n{df_text(mt)}\n\nTrain metrics:\n{df_text(tr)}\n\n"
       f"RF permutation importance (top 10):\n{df_text(perm.head(10), 4)}\n\n"
       f"LR coefficients (top 10):\n{df_text(coefs.head(10))}")


def render_ai_log():
    st.header("6. AI-Assisted Analysis")
    st.markdown(
        "An LLM assistant (OpenAI, called through LangChain from inside this app) was "
        "consulted at each major decision. For each exchange below: the prompt I wrote, "
        "the AI's response, and whether I **accepted**, **modified**, or **rejected** the "
        "recommendation, with my reasoning."
    )
    if PRINT_MODE:
        show_entries(print_view=True)
        return

    st.subheader("Ask a general question")
    with st.form("ask_general"):
        sec = st.selectbox("Analysis step", ["Cleaning", "EDA", "Statistics",
                                             "Machine Learning", "Conclusions", "Other"])
        prompt = st.text_area("Prompt", height=140)
        include = st.checkbox("Include training data summary as context", value=True)
        ok = st.form_submit_button("Ask")
    if ok and prompt.strip():
        try:
            with st.spinner("Asking the assistant..."):
                buf = io.StringIO()
                train.info(buf=buf)
                ctx = f"{buf.getvalue()}\n{df_text(train.describe().T, 2)}" if include else None
                ai_helper.ask(prompt.strip(), sec, ctx)
        except Exception as err:
            st.error(f"AI request failed: {err}")

    log = ai_helper.load_log()
    decided = sum(1 for e in log if e["decision"])
    st.subheader(f"Full log ({len(log)} exchange{'s' if len(log) != 1 else ''}, "
                 f"{decided} with decisions)")
    show_entries()


def render_conclusions():
    st.header("7. Conclusions")
    S = get_stats(train)
    results, perm, _ = get_models(train, test)
    grouped = get_grouped_importance(train, test).set_index("group")
    rf = models.metrics_table(results).loc["Random Forest"]
    chi, d, rvt = S["chi"], S["delay"], S["rvt"]
    st.markdown(
        f"**RQ1: Can we predict satisfaction?** Yes. A Random Forest predicts satisfaction "
        f"on unseen passengers with {pct(rf['Accuracy'])} accuracy, F1 = {rf['F1']:.3f}, and "
        f"ROC-AUC = {rf['ROC-AUC']:.3f}, clearly better than the logistic regression baseline. "
        "The gain likely comes from non-linear patterns such as the wifi rating effect "
        "(Figure 6) and the class × travel-type interaction, which a linear model can't "
        "capture.\n\n"
        f"**RQ2: Which factors matter most?** Travel purpose and the wifi experience are the "
        "strongest predictors, followed by customer loyalty, class, and online boarding. "
        f"Among service ratings, {rvt.iloc[0]['rating']} has the strongest single "
        f"correlation with satisfaction (ρ = {rvt.iloc[0]['Spearman rho']:.2f}). "
        "Treated as a group, the digital and booking ratings (wifi, online booking, "
        "online boarding) are by far the most important service area (AUC drop "
        f"{grouped.loc['Digital & booking', 'group importance']:.3f}), while onboard "
        "comfort and staff service add little once other factors are known (about "
        f"{grouped.loc['Onboard comfort', 'group importance']:.2f} each). Delays are "
        f"statistically significant but practically small (Cohen's d = {d['cohens_d']:.2f}).\n\n"
        f"**RQ3: Does satisfaction differ by class?** Yes, strongly: χ² p {fmt_p(chi['p'])}, "
        f"Cramér's V = {chi['cramers_v']:.2f}. {pct(chi['rates']['Business'], 0)} of Business "
        f"passengers are satisfied vs {pct(chi['rates']['Eco'], 0)} in Eco. Part of this gap "
        "overlaps with travel purpose: it persists within business travellers, but personal "
        "travellers are rarely satisfied in any class."
    )
    st.subheader("Recommendations for the airline")
    st.markdown(
        "1. **Prioritize the digital experience:** wifi, online booking and online "
        "boarding are the service areas most strongly associated with satisfaction. "
        "Because ratings and satisfaction come from the same survey, this is an "
        "association; a pilot (for example, upgraded wifi on selected routes) would "
        "show whether improving them actually raises satisfaction.\n"
        "2. **Focus on economy and personal travellers:** they are the large, mostly "
        "dissatisfied segment.\n"
        "3. **Use the model as an early-warning tool:** score passengers after a flight and "
        "target follow-up offers at those predicted to be dissatisfied."
    )
    st.subheader("Limitations")
    st.markdown(
        "- The data is a survey from a single airline; results may not generalize.\n"
        "- 'Neutral' and 'dissatisfied' are merged in the label, so the models can't "
        "separate mildly from strongly unhappy passengers.\n"
        "- All findings are associations, not causal effects. Service ratings and overall "
        "satisfaction come from the same survey, so a generally happy passenger may rate "
        "everything higher.\n"
        "- Some patterns (99.7% satisfaction when wifi is 'not applicable') look unusually "
        "clean for real survey data and would be worth checking against the data source."
    )

    st.subheader("Source code")
    repo_url = "https://github.com/trevorchu1/605final"
    st.markdown(
        f"All code, data, figures, and the AI interaction log are available at: "
        f"[{repo_url}]({repo_url})"
    )

    ai_panel("Conclusions", {
        "Critique my conclusions": (
            "Here are the key results of my airline satisfaction analysis (see context). "
            "Critique these conclusions: is anything overstated, unsupported, or missing? "
            "Are there causal claims I should soften?"
        ),
    }, f"Random Forest test: {rf.round(3).to_dict()}\nChi-square class: V={chi['cramers_v']:.3f}\n"
       f"Delay Cohen's d={d['cohens_d']:.3f}\nTop permutation importances:\n"
       f"{df_text(perm.head(8), 4)}\nRatings vs satisfaction:\n{df_text(rvt.head(5))}")


# =====================================================================
# Layout
# =====================================================================

SECTIONS = {
    "1. Dataset Overview": render_overview,
    "2. Data Cleaning": render_cleaning,
    "3. Exploratory Analysis": render_eda,
    "4. Statistical Testing": render_stats,
    "5. Machine Learning": render_ml,
    "6. AI-Assisted Analysis": render_ai_log,
    "7. Conclusions": render_conclusions,
}

st.title("What Drives Airline Passenger Satisfaction?")
st.caption("Trevor Church")

PRINT_MODE = st.sidebar.checkbox(
    "Show all sections (for PDF export)",
    help="Renders the whole report on one page without the interactive AI panels. "
         "Then use your browser's Print → Save as PDF.")
choice = None if PRINT_MODE else st.sidebar.radio("Report sections", list(SECTIONS))

try:
    train_raw, test_raw, train, test, report = get_data()
except FileNotFoundError:
    st.error("Data not found. Download train.csv and test.csv from Kaggle into the "
             "`data/` folder (see data/README.md).")
    st.stop()

if PRINT_MODE:
    for render in SECTIONS.values():
        render()
        st.divider()
else:
    SECTIONS[choice]()
