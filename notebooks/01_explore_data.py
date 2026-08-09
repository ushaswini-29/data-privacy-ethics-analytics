import pandas as pd

columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

df = pd.read_csv('../data/diabetes.csv', names=columns)

print(df.shape)
print(df.head())
print(df.describe())
print(df['Outcome'].value_counts())