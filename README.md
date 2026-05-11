# Scalable Machine Learning Pipeline with PySpark

A production-style PySpark machine learning project that demonstrates scalable data processing, exploratory analysis, feature engineering, model training, and evaluation using Spark SQL and Spark ML.

## Project Overview

This project builds an end-to-end supervised machine learning workflow using PySpark. It simulates a real-world analytics pipeline where raw tabular data is loaded, cleaned, transformed, assembled into ML-ready features, trained using Spark ML algorithms, and evaluated with classification metrics.

The project is designed as a portfolio-ready data engineering and machine learning example for roles involving big data analytics, Spark, PySpark, ETL workflows, and scalable ML pipelines.

## Key Features

- Spark session setup and reproducible pipeline execution
- CSV ingestion with schema inference
- Data quality checks using Spark SQL
- Missing-value handling and type-safe preprocessing
- Categorical encoding with `StringIndexer` and `OneHotEncoder`
- Numeric feature assembly with `VectorAssembler`
- Scalable train/test split using Spark DataFrames
- Logistic Regression classifier using Spark ML
- Evaluation using accuracy, AUC, precision-style summaries, and confusion matrix
- Modular source code suitable for batch execution

## Tech Stack

- Python
- PySpark
- Spark SQL
- Spark MLlib
- Pandas-style analytical thinking using distributed DataFrames
- Jupyter / Google Colab compatible workflow

## Repository Structure

```text
pyspark-machine-learning-pipeline/
├── data/
│   └── sample_customer_churn.csv
├── docs/
│   └── project_summary.md
├── notebooks/
│   └── pyspark_ml_pipeline_walkthrough.ipynb
├── outputs/
│   └── sample_metrics.json
├── src/
│   └── pyspark_ml_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset

The included sample dataset is a synthetic customer churn-style dataset with fields such as tenure, monthly charges, contract type, internet service, support calls, and churn label.

This dataset is intentionally small so the repository is easy to run locally, while the pipeline structure follows the same pattern used for larger distributed datasets.

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python src/pyspark_ml_pipeline.py
```

### 3. Expected output

The script prints:

- Dataset schema
- Row count
- Missing-value summary
- Class distribution
- Model metrics
- Confusion matrix

## Example Metrics

A sample metrics file is provided in:

```text
outputs/sample_metrics.json
```

## Portfolio Relevance

This project demonstrates practical experience with:

- Big data processing
- Distributed machine learning
- Spark SQL
- ETL pipeline design
- Feature engineering
- Model evaluation
- Reproducible ML workflow design

## Author

Sai Vikram Karna Ananth Balasingam  
MS Data Science, University of Maryland, College Park
