import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from diffprivlib.models import LogisticRegression as DPLogisticRegression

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
# Step 2: Split features/target
# ---------------------------
X = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------
# Step 3: Scale features to [0, 1] range
# This prevents large-magnitude features (like Insulin) from inflating
# the data_norm bound and forcing unnecessary extra noise.
# ---------------------------
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------
# Step 4: Compute data norm bound on SCALED data
# ---------------------------
data_norm = np.linalg.norm(X_train_scaled, axis=1).max()

# ---------------------------
# Step 5: Run each epsilon value multiple times and average
# ---------------------------
epsilon_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
n_runs = 10

print(f"{'Epsilon':<10}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}{'F1-score':<12}")

results = []

for eps in epsilon_values:
    accs, precs, recs, f1s = [], [], [], []

    for run in range(n_runs):
        dp_model = DPLogisticRegression(epsilon=eps, data_norm=data_norm, max_iter=1000)
        dp_model.fit(X_train_scaled, y_train)
        y_pred = dp_model.predict(X_test_scaled)

        accs.append(accuracy_score(y_test, y_pred))
        precs.append(precision_score(y_test, y_pred, zero_division=0))
        recs.append(recall_score(y_test, y_pred, zero_division=0))
        f1s.append(f1_score(y_test, y_pred, zero_division=0))

    avg_acc = np.mean(accs)
    avg_prec = np.mean(precs)
    avg_rec = np.mean(recs)
    avg_f1 = np.mean(f1s)

    results.append({
        'epsilon': eps,
        'accuracy': avg_acc,
        'precision': avg_prec,
        'recall': avg_rec,
        'f1': avg_f1
    })

    print(f"{eps:<10}{avg_acc:<12.4f}{avg_prec:<12.4f}{avg_rec:<12.4f}{avg_f1:<12.4f}")

# ---------------------------
# Step 6: Save results to CSV
# ---------------------------
results_df = pd.DataFrame(results)
results_df.to_csv('../docs/dp_results.csv', index=False)
print("\nResults saved to docs/dp_results.csv")