"""
Scalable Machine Learning Pipeline with PySpark

This script demonstrates a complete Spark ML pipeline:
- Data loading
- Data quality checks
- Feature engineering
- Categorical encoding
- Model training
- Evaluation

Author: Sai Vikram Karna Ananth Balasingam
"""

from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, isnan, when
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("PySparkMLPipeline")
        .master("local[*]")
        .getOrCreate()
    )


def summarize_missing_values(df):
    missing_exprs = [
        count(when(col(c).isNull() | isnan(col(c)), c)).alias(c)
        if dict(df.dtypes)[c] in ("double", "float")
        else count(when(col(c).isNull(), c)).alias(c)
        for c in df.columns
    ]
    return df.select(missing_exprs)


def main():
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "sample_customer_churn.csv"

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(data_path))
    )

    print("\n=== Schema ===")
    df.printSchema()

    print("\n=== Row Count ===")
    print(df.count())

    print("\n=== Missing Value Summary ===")
    summarize_missing_values(df).show(truncate=False)

    print("\n=== Target Distribution ===")
    df.groupBy("churn").count().show()

    numeric_features = [
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "support_calls",
    ]

    categorical_features = [
        "contract_type",
        "internet_service",
        "payment_method",
        "auto_pay",
    ]

    indexers = [
        StringIndexer(
            inputCol=feature,
            outputCol=f"{feature}_idx",
            handleInvalid="keep",
        )
        for feature in categorical_features
    ]

    encoders = [
        OneHotEncoder(
            inputCol=f"{feature}_idx",
            outputCol=f"{feature}_vec",
        )
        for feature in categorical_features
    ]

    assembler = VectorAssembler(
        inputCols=numeric_features + [f"{feature}_vec" for feature in categorical_features],
        outputCol="features",
    )

    model = LogisticRegression(
        featuresCol="features",
        labelCol="churn",
        maxIter=30,
        regParam=0.05,
    )

    pipeline = Pipeline(stages=indexers + encoders + [assembler, model])

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    fitted_pipeline = pipeline.fit(train_df)
    predictions = fitted_pipeline.transform(test_df)

    auc_evaluator = BinaryClassificationEvaluator(
        labelCol="churn",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )

    accuracy_evaluator = MulticlassClassificationEvaluator(
        labelCol="churn",
        predictionCol="prediction",
        metricName="accuracy",
    )

    auc = auc_evaluator.evaluate(predictions)
    accuracy = accuracy_evaluator.evaluate(predictions)

    print("\n=== Evaluation Metrics ===")
    print(f"AUC: {auc:.4f}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\n=== Confusion Matrix ===")
    predictions.groupBy("churn", "prediction").count().orderBy("churn", "prediction").show()

    print("\n=== Sample Predictions ===")
    predictions.select(
        "customer_id",
        "churn",
        "prediction",
        "probability",
    ).show(10, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
