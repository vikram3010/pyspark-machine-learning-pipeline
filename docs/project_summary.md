# Project Summary

## Objective

The goal of this project is to demonstrate how PySpark can be used to build a scalable machine learning pipeline for structured data. The project uses a synthetic customer churn dataset and applies distributed preprocessing, feature engineering, model training, and evaluation.

## Pipeline Steps

1. Load CSV data into a Spark DataFrame.
2. Inspect schema, row counts, and target distribution.
3. Handle missing values and validate data quality.
4. Encode categorical features using Spark ML transformers.
5. Assemble numeric and encoded features into a single feature vector.
6. Split the data into train and test sets.
7. Train a Logistic Regression model using Spark MLlib.
8. Evaluate classification performance using AUC and accuracy.
9. Display a confusion matrix using Spark DataFrame operations.

## Why PySpark?

PySpark is useful when datasets are too large for single-machine processing. Its distributed DataFrame API and MLlib pipeline tools make it suitable for big data analytics, production-scale ETL, and scalable machine learning workflows.

## Skills Demonstrated

- PySpark DataFrame operations
- Spark SQL-style analysis
- Feature engineering
- Machine learning pipelines
- Distributed model training
- Evaluation and reporting
