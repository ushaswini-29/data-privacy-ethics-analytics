import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from diffprivlib.models import LogisticRegression as DPLogisticRegression


def get_train_test_scaled(df, target_col='Outcome', test_size=0.2, random_state=42):
    """
    Splits the cleaned dataframe into scaled train/test sets.
    target_col: name of the binary target column.
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


def compute_metrics(y_test, y_pred):
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
    }


def train_baseline(df, target_col='Outcome'):
    """Trains the plain (no privacy) Logistic Regression baseline."""
    X_train, X_test, y_train, y_test = get_train_test_scaled(df, target_col=target_col)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return compute_metrics(y_test, y_pred)


def train_dp_model(df, epsilon, target_col='Outcome'):
    """
    Trains a single Differential Privacy model at the given epsilon.
    Single run (not averaged) -- intended for live/interactive demo use.
    """
    X_train, X_test, y_train, y_test = get_train_test_scaled(df, target_col=target_col)
    data_norm = np.linalg.norm(X_train, axis=1).max()

    dp_model = DPLogisticRegression(epsilon=epsilon, data_norm=data_norm, max_iter=1000)
    dp_model.fit(X_train, y_train)
    y_pred = dp_model.predict(X_test)

    return compute_metrics(y_test, y_pred)


def apply_k_anonymity(data, quasi_identifiers, k, max_bins=50):
    """
    Searches for the finest binning of quasi-identifier columns that
    still satisfies the joint k-anonymity group-size requirement.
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
            return temp, n_bins, int(group_sizes.min()), len(group_sizes)

    temp = data.copy()
    for col in quasi_identifiers:
        temp[col] = pd.cut(temp[col], bins=1)
    group_sizes = temp.groupby(quasi_identifiers, observed=True).size()
    return temp, 1, int(group_sizes.min()), len(group_sizes)


def bins_to_midpoints(data, quasi_identifiers):
    data = data.copy()
    for col in quasi_identifiers:
        data[col] = data[col].apply(lambda interval: interval.mid if pd.notnull(interval) else np.nan)
        data[col] = data[col].astype(float)
    return data


def train_kanon_model(df, quasi_identifiers, k, target_col='Outcome'):
    """Applies k-anonymity generalization, then trains and evaluates a model."""
    df_anon, bins_used, min_group, num_groups = apply_k_anonymity(df, quasi_identifiers, k)
    df_anon = bins_to_midpoints(df_anon, quasi_identifiers)

    metrics = train_baseline(df_anon, target_col=target_col)
    metrics['bins_used'] = bins_used
    metrics['min_group_size'] = min_group
    metrics['num_groups'] = num_groups
    metrics['k_satisfied'] = bool(min_group >= k)

    return metrics


def clean_generic(df):
    """
    Generic cleaning for arbitrary uploaded datasets: fills missing (NaN)
    values in numeric columns with the column median. Unlike the
    diabetes-specific clean_data(), this does NOT treat zero as missing,
    since zero may be a valid value in an arbitrary dataset.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    return df