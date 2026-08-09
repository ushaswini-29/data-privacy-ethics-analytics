import sys
import os
import pandas as pd
import numpy as np
import pytest

# Allow importing from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import load_data, clean_data, get_quasi_identifiers, verify_k_anonymity


DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'diabetes.csv')


# ---------------------------
# Tests for load_data
# ---------------------------

def test_load_data_returns_correct_shape():
    df = load_data(DATA_PATH)
    assert df.shape == (768, 9)


def test_load_data_has_expected_columns():
    df = load_data(DATA_PATH)
    expected_columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                         'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    assert list(df.columns) == expected_columns


def test_load_data_outcome_is_binary():
    df = load_data(DATA_PATH)
    assert set(df['Outcome'].unique()) == {0, 1}


# ---------------------------
# Tests for clean_data
# ---------------------------

def test_clean_data_removes_invalid_zeros():
    df = load_data(DATA_PATH)
    df_clean = clean_data(df)
    cols_to_check = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    for col in cols_to_check:
        assert (df_clean[col] == 0).sum() == 0, f"{col} still has zero values after cleaning"


def test_clean_data_does_not_change_row_count():
    df = load_data(DATA_PATH)
    df_clean = clean_data(df)
    assert len(df_clean) == len(df)


def test_clean_data_does_not_mutate_original():
    df = load_data(DATA_PATH)
    original_glucose_zeros = (df['Glucose'] == 0).sum()
    clean_data(df)  # should not modify df in place
    assert (df['Glucose'] == 0).sum() == original_glucose_zeros


def test_clean_data_preserves_outcome_column():
    df = load_data(DATA_PATH)
    df_clean = clean_data(df)
    pd.testing.assert_series_equal(df['Outcome'], df_clean['Outcome'])


# ---------------------------
# Tests for k-anonymity verification
# ---------------------------

def test_verify_k_anonymity_detects_violation():
    # Construct a dataset where every row is unique -> should FAIL any k > 1
    data = pd.DataFrame({
        'Age': [20, 21, 22, 23, 24],
        'BMI': [20, 21, 22, 23, 24],
        'Pregnancies': [0, 1, 2, 3, 4]
    })
    min_group, satisfied = verify_k_anonymity(data, ['Age', 'BMI', 'Pregnancies'], k_target=2)
    assert min_group == 1
    assert satisfied is False


def test_verify_k_anonymity_detects_success():
    # Construct a dataset where all rows share the same quasi-identifier combo
    data = pd.DataFrame({
        'Age': [20, 20, 20, 20],
        'BMI': [25, 25, 25, 25],
        'Pregnancies': [1, 1, 1, 1]
    })
    min_group, satisfied = verify_k_anonymity(data, ['Age', 'BMI', 'Pregnancies'], k_target=4)
    assert min_group == 4
    assert satisfied is True


def test_get_quasi_identifiers_returns_expected_columns():
    assert get_quasi_identifiers() == ['Age', 'BMI', 'Pregnancies']