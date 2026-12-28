# Databricks notebook source
# ruff: noqa: F821

import mlflow
import sklearn

print("MLflow Version:", mlflow.__version__)
print("Sklearn Version:", sklearn.__version__)


# COMMAND ----------

# 1. Environment parameters

dbutils.widgets.text("catalog", "")
dbutils.widgets.text("schema", "")
dbutils.widgets.text("volume", "")
dbutils.widgets.text("suffix", "")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume = dbutils.widgets.get("volume")
suffix = dbutils.widgets.get("suffix")


# COMMAND ----------

# 2. Dynamic object names

volume_path = f"/Volumes/{catalog}/{schema}/{volume}"

training_table = f"{catalog}.{schema}.iris_data_{suffix}"
validation_table = f"{catalog}.{schema}.iris_validation_{suffix}"
holdout_table = f"{catalog}.{schema}.iris_holdout_{suffix}"
scoring_table = f"{catalog}.{schema}.iris_scoring_{suffix}"

model_name = f"{catalog}.{schema}.iris_classifier_{suffix}"
experiment_name = f"/Shared/iris_experiment_{suffix}"

print("Volume Path:", volume_path)
print("Training Table:", training_table)
print("Validation Table:", validation_table)
print("Holdout Table:", holdout_table)
print("Scoring Table:", scoring_table)
print("Model Name:", model_name)
print("Experiment Name:", experiment_name)


# COMMAND ----------

# 3. List available files in Unity Catalog Volume

display(dbutils.fs.ls(volume_path))


# COMMAND ----------

# 4. Reusable function to read CSV files

def read_csv(file_name):

    return spark.read.csv(
        f"{volume_path}/{file_name}",
        header=True,
        inferSchema=True
    )


# COMMAND ----------

# 5. Load all datasets

train_df = read_csv("train_*.csv")
validation_df = read_csv("validation.csv")
holdout_df = read_csv("holdout.csv")
scoring_df = read_csv("scoring_normal.csv")

print("Datasets loaded successfully!")


# COMMAND ----------

# 6. Preview training dataset

display(train_df)

train_df.printSchema()


# COMMAND ----------

# 7. Reusable function to save Delta Tables

def save_delta_table(df, table_name):

    df.write \
        .format("delta") \
        .mode("overwrite") \
        .saveAsTable(table_name)

    print(f"Table saved successfully: {table_name}")


# COMMAND ----------

# 8. Map DataFrames to their respective tables

datasets = {
    training_table: train_df,
    validation_table: validation_df,
    holdout_table: holdout_df,
    scoring_table: scoring_df
}


# COMMAND ----------

# 9. Create Delta Tables

for table_name, df in datasets.items():

    save_delta_table(df, table_name)


# COMMAND ----------

# 10. Verify Delta Tables

print("\n--- Data Ingestion Summary ---")

for table_name in datasets:

    count = spark.table(table_name).count()

    print(f"{table_name} -> {count} records")

print("\nData ingestion completed successfully!")