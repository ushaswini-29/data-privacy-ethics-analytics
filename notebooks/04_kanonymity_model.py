import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ---------------------------
# Step 1: Load and clean data
# ---------------------------
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

df = pd.read_csv('../data/diabetes.csv', names=columns)

cols_with_invalid_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols_with_invalid_zero] = df[cols_with_invalid_zero].replace(0, np.nan)
df[cols_with_invalid_zero] = df[cols_with_invalid_zero].fillna(df[cols_with_invalid_zero].median())

# ---------------------------
# Step 2: Apply k-anonymity by searching for the coarsest binning
# that still satisfies the JOINT group-size requirement
# ---------------------------
def apply_k_anonymity(data, quasi_identifiers, k, max_bins=50):
    """
    Starts with fine-grained bins and progressively coarsens them
    until every COMBINATION of quasi-identifier bins contains at
    least k records. This directly targets the true k-anonymity
    definition, not just per-column binning.
    """
    for n_bins in range(max_bins, 0, -1):
        temp = data.copy()
        for col in quasi_identifiers:
            try:
                temp[col] = pd.qcut(temp[col], q=n_bins, duplicates='drop')
            except ValueError:
                temp[col] = pd.cut(temp[col], bins=n_bins)

        group_sizes = temp.groupby(quasi_identifiers, observed=True).size()
        if group_sizes.min() >= k:
            return temp, n_bins, group_sizes.min(), len(group_sizes)

    # Fallback: collapse everything into 1 bin per column (guaranteed to satisfy k)
    temp = data.copy()
    for col in quasi_identifiers:
        temp[col] = pd.cut(temp[col], bins=1)
    group_sizes = temp.groupby(quasi_identifiers, observed=True).size()
    return temp, 1, group_sizes.min(), len(group_sizes)

def bins_to_midpoints(data, quasi_identifiers):
    data = data.copy()
    for col in quasi_identifiers:
        data[col] = data[col].apply(lambda interval: interval.mid if pd.notnull(interval) else np.nan)
        data[col] = data[col].astype(float)
    return data

# ---------------------------
# Step 3: Run for each k, verify, train, evaluate
# ---------------------------
quasi_identifiers = ['Age', 'BMI', 'Pregnancies']
k_values = [2, 5, 10, 20]

print(f"{'k':<10}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}{'F1-score':<12}")

results = []

for k in k_values:
    df_anon, bins_used, min_group, num_groups = apply_k_anonymity(df, quasi_identifiers, k)
    print(f"\nk = {k} -> used {bins_used} bins/column, "
          f"{num_groups} groups formed, smallest group = {min_group} "
          f"({'MEETS' if min_group >= k else 'FAILS'} requirement)")

    df_anon = bins_to_midpoints(df_anon, quasi_identifiers)

    X = df_anon.drop('Outcome', axis=1)
    y = df_anon['Outcome']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({'k': k, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1})
    print(f"{k:<10}{acc:<12.4f}{prec:<12.4f}{rec:<12.4f}{f1:<12.4f}")

results_df = pd.DataFrame(results)
results_df.to_csv('../docs/kanon_results.csv', index=False)
print("\nResults saved to docs/kanon_results.csv")