from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, mean as spark_mean
from pyspark.ml.feature import VectorAssembler, MinMaxScaler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml import Pipeline

# ---------------------------
# Step 1: Start a Spark session
# This is the entry point to any Spark application — it manages the
# distributed execution context, even when running locally.
# ---------------------------
spark = SparkSession.builder.appName("DiabetesPrivacyPipeline").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")  # quiets the noisy startup logs

# ---------------------------
# Step 2: Load data as a Spark DataFrame (distributed, not pandas)
# ---------------------------
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

df = spark.read.csv('../data/diabetes.csv', header=False, inferSchema=True)
df = df.toDF(*columns)

print(f"Total records: {df.count()}")
df.show(5)

# ---------------------------
# Step 3: Clean invalid zeros (Spark's distributed equivalent of the
# pandas replace/fillna step from earlier scripts)
# ---------------------------
cols_with_invalid_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for c in cols_with_invalid_zero:
    median_val = df.approxQuantile(c, [0.5], 0.0)[0]
    df = df.withColumn(c, when(col(c) == 0, median_val).otherwise(col(c)))

# ---------------------------
# Step 4: Assemble features into a single vector column
# (Spark ML requires features as one vector column, not separate columns)
# ---------------------------
feature_cols = [c for c in columns if c != 'Outcome']
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")

scaler = MinMaxScaler(inputCol="features_raw", outputCol="features")

lr = LogisticRegression(featuresCol="features", labelCol="Outcome", maxIter=1000)

# ---------------------------
# Step 5: Build a Spark ML Pipeline
# This chains preprocessing + model training into one distributed
# execution graph — a core Spark concept for scalable ML workflows.
# ---------------------------
pipeline = Pipeline(stages=[assembler, scaler, lr])

# ---------------------------
# Step 6: Train/test split and model training
# ---------------------------
train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

model = pipeline.fit(train_df)
predictions = model.transform(test_df)

# ---------------------------
# Step 7: Evaluate
# ---------------------------
evaluator = MulticlassClassificationEvaluator(
    labelCol="Outcome", predictionCol="prediction"
)

accuracy = evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})
precision = evaluator.evaluate(predictions, {evaluator.metricName: "weightedPrecision"})
recall = evaluator.evaluate(predictions, {evaluator.metricName: "weightedRecall"})
f1 = evaluator.evaluate(predictions, {evaluator.metricName: "f1"})

print("\nPySpark Pipeline Results:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

spark.stop()