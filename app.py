import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import load_data, clean_data
from privacy_techniques import train_baseline, train_dp_model, train_kanon_model, clean_generic


st.set_page_config(page_title="Data Privacy and Ethics in Large-Scale Analytics", layout="wide")

st.title("Data Privacy and Ethics in Large-Scale Analytics")
st.markdown(
    "Interactive demo comparing model accuracy under **Differential Privacy** "
    "and **K-Anonymity** against a **no-privacy baseline**."
)

# ---------------------------
# Dataset selection: default diabetes dataset, or user-uploaded CSV
# ---------------------------
st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader("Upload a CSV (optional)", type=["csv"])

target_col = 'Outcome'
quasi_identifiers = ['Age', 'BMI', 'Pregnancies']

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)

    numeric_cols = raw_df.select_dtypes(include=['number']).columns.tolist()

    if len(numeric_cols) < 2:
        st.error("This CSV needs at least 2 numeric columns (one target, one feature). Please upload a different file.")
        st.stop()

    st.sidebar.subheader("Configure your dataset")

    target_col = st.sidebar.selectbox(
        "Target column (must be binary, e.g. 0/1)",
        options=numeric_cols,
        index=len(numeric_cols) - 1
    )

    unique_target_vals = raw_df[target_col].dropna().unique()
    if len(unique_target_vals) != 2:
        st.error(
            f"'{target_col}' has {len(unique_target_vals)} unique values. "
            "The target column must be binary (exactly 2 classes) for this demo."
        )
        st.stop()

    feature_options = [c for c in numeric_cols if c != target_col]

    quasi_identifiers = st.sidebar.multiselect(
        "Quasi-identifier columns (for k-anonymity)",
        options=feature_options,
        default=feature_options[:min(3, len(feature_options))]
    )

    if len(quasi_identifiers) == 0:
        st.error("Select at least one quasi-identifier column for k-anonymity.")
        st.stop()

    df_clean = clean_generic(raw_df[numeric_cols])

    st.sidebar.success(f"Loaded {len(df_clean)} rows, {len(feature_options)} feature columns.")
    dataset_label = uploaded_file.name

else:
    df_clean = clean_data(load_data('data/diabetes.csv'))
    dataset_label = "Pima Indians Diabetes (default)"
    st.sidebar.info("Using default diabetes dataset. Upload a CSV above to use your own data.")

st.caption(f"Dataset: **{dataset_label}** | Target: **{target_col}** | Quasi-identifiers: **{', '.join(quasi_identifiers)}**")

# ---------------------------
# Class imbalance check
# ---------------------------
class_counts = df_clean[target_col].value_counts()
minority_count = class_counts.min()
minority_fraction = minority_count / len(df_clean)

if minority_count < 10 or minority_fraction < 0.15:
    st.warning(
        f"Class imbalance warning: the minority class in '{target_col}' has only "
        f"{minority_count} examples ({minority_fraction:.1%} of the data). "
        "With this few examples, the test set may contain very few or zero minority "
        "cases, causing precision/recall/F1 to show misleadingly as 0.0000 even when "
        "accuracy looks high. This is a well-known issue called the accuracy paradox "
        "-- a model can achieve high accuracy by always predicting the majority class, "
        "while being completely unable to identify the minority class it likely matters "
        "most to detect. Consider uploading a more balanced dataset, or interpret "
        "accuracy with caution here."
    )

# ---------------------------
# Baseline (cached per dataset + target)
# ---------------------------
@st.cache_data
def get_baseline_metrics(df, target_col):
    return train_baseline(df, target_col=target_col)

baseline_metrics = get_baseline_metrics(df_clean, target_col)

st.subheader("Baseline (no privacy)")
cols = st.columns(4)
cols[0].metric("Accuracy", f"{baseline_metrics['accuracy']:.4f}")
cols[1].metric("Precision", f"{baseline_metrics['precision']:.4f}")
cols[2].metric("Recall", f"{baseline_metrics['recall']:.4f}")
cols[3].metric("F1-score", f"{baseline_metrics['f1']:.4f}")

st.divider()

# ---------------------------
# Two-column layout: DP on the left, k-anonymity on the right
# ---------------------------
left, right = st.columns(2)

with left:
    st.subheader("Differential Privacy")
    st.caption(
        "Lower epsilon = more noise = stronger privacy = lower accuracy. "
        "Single run per selection for live responsiveness."
    )
    epsilon = st.slider("Epsilon (ε)", min_value=0.1, max_value=10.0, value=2.0, step=0.1)

    with st.spinner("Training DP model..."):
        dp_metrics = train_dp_model(df_clean, epsilon, target_col=target_col)

    dp_cols = st.columns(2)
    dp_cols[0].metric("Accuracy", f"{dp_metrics['accuracy']:.4f}",
                       delta=f"{dp_metrics['accuracy'] - baseline_metrics['accuracy']:+.4f}")
    dp_cols[1].metric("Recall", f"{dp_metrics['recall']:.4f}",
                       delta=f"{dp_metrics['recall'] - baseline_metrics['recall']:+.4f}")

with right:
    st.subheader("K-Anonymity")
    st.caption(
        "Higher k = stronger anonymity = more generalization of the selected quasi-identifiers."
    )
    k_value = st.slider("k", min_value=2, max_value=50, value=5, step=1)

    with st.spinner("Applying k-anonymity and training..."):
        kanon_metrics = train_kanon_model(df_clean, quasi_identifiers, k_value, target_col=target_col)

    kanon_cols = st.columns(2)
    kanon_cols[0].metric("Accuracy", f"{kanon_metrics['accuracy']:.4f}",
                          delta=f"{kanon_metrics['accuracy'] - baseline_metrics['accuracy']:+.4f}")
    kanon_cols[1].metric("Recall", f"{kanon_metrics['recall']:.4f}",
                          delta=f"{kanon_metrics['recall'] - baseline_metrics['recall']:+.4f}")

    st.caption(
        f"Verification: {kanon_metrics['num_groups']} groups formed, smallest group "
        f"size = {kanon_metrics['min_group_size']} "
        f"({'MEETS' if kanon_metrics['k_satisfied'] else 'FAILS'} k={k_value} requirement)"
    )

st.divider()

# ---------------------------
# Comparison chart
# ---------------------------
st.subheader("Accuracy comparison")

fig, ax = plt.subplots(figsize=(8, 4))
labels = ['Baseline', f'DP (ε={epsilon})', f'K-anon (k={k_value})']
values = [baseline_metrics['accuracy'], dp_metrics['accuracy'], kanon_metrics['accuracy']]
colors = ['#898781', '#2a78d6', '#eb6834']

ax.bar(labels, values, color=colors)
ax.set_ylim(0, 1.0)
ax.set_ylabel('Accuracy')
ax.set_title('Model accuracy: baseline vs. current slider selections')

for i, v in enumerate(values):
    ax.text(i, v + 0.01, f"{v:.3f}", ha='center')

st.pyplot(fig)

st.divider()

# ---------------------------
# Compliance mapping
# ---------------------------
st.subheader("Regulatory compliance mapping")

compliance_data = {
    "Principle": ["Anonymization", "Privacy by Design", "De-identification (Safe Harbor)",
                  "Technical Safeguards", "Purpose Limitation"],
    "Regulation": ["GDPR Recital 26", "GDPR Article 25", "HIPAA", "HIPAA Security Rule",
                   "GDPR Art 5(1)(b)(c), DPDP Sec 5-6"],
    "Best-matched technique": ["K-Anonymity", "Differential Privacy", "K-Anonymity",
                                "Differential Privacy", "Neither (process control)"],
}
st.table(pd.DataFrame(compliance_data))

st.caption(
    "Technical privacy-preserving methods address the statistical/mathematical "
    "dimension of privacy risk. Full regulatory compliance also requires "
    "organizational controls (consent management, access audit trails) outside "
    "the scope of this pipeline."
)