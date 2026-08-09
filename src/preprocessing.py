import pandas as pd
import numpy as np

COLUMNS = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

COLS_WITH_INVALID_ZERO = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']


def load_data(filepath):
    """Loads the raw diabetes CSV and assigns proper column names."""
    df = pd.read_csv(filepath, names=COLUMNS)
    return df


def clean_data(df):
    """
    Replaces medically-impossible zero values in specific columns
    with the column median. Returns a new, cleaned DataFrame.
    """
    df = df.copy()
    df[COLS_WITH_INVALID_ZERO] = df[COLS_WITH_INVALID_ZERO].replace(0, np.nan)
    df[COLS_WITH_INVALID_ZERO] = df[COLS_WITH_INVALID_ZERO].fillna(
        df[COLS_WITH_INVALID_ZERO].median()
    )
    return df


def get_quasi_identifiers():
    """Returns the list of columns treated as quasi-identifiers for k-anonymity."""
    return ['Age', 'BMI', 'Pregnancies']


def verify_k_anonymity(data, quasi_identifiers, k_target):
    """
    Checks the actual minimum group size across all combinations
    of generalized quasi-identifiers, confirming whether the
    k-anonymity guarantee is genuinely met.
    """
    group_sizes = data.groupby(quasi_identifiers, observed=True).size()
    min_group_size = group_sizes.min()
    satisfied = bool(min_group_size >= k_target)
    return min_group_size, satisfied