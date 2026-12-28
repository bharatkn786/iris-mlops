import argparse

from iris_mlops.validation import FEATURES, check_splits


def read_csv_from_volume(spark, volume_path, file_name):

    return spark.read.csv(f"{volume_path}/{file_name}", header=True, inferSchema=True)


def write_delta_table(dataframe, table_name):

    dataframe.write.format("delta").mode("overwrite").saveAsTable(table_name)


def read_delta_table(spark, table_name):

    return spark.table(table_name)


def ingest_data():

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.getOrCreate()

    # Receive parameters from DAB

    parser = argparse.ArgumentParser()

    parser.add_argument("--catalog", required=True)
    parser.add_argument("--schema", required=True)
    parser.add_argument("--volume", required=True)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--scoring-file", required=True)
    parser.add_argument(
        "--ingestion-mode",
        choices=["all", "scoring"],
        default="all",
    )

    args = parser.parse_args()

    volume_path = f"/Volumes/{args.catalog}/{args.schema}/{args.volume}"

    schema_path = f"{args.catalog}.{args.schema}"

    print(f"Ingestion mode: {args.ingestion_mode}")

    # Read datasets

    datasets = {}

    if args.ingestion_mode == "all":
        datasets.update(
            {
                "data": read_csv_from_volume(spark, volume_path, "train_*.csv"),
                "validation": read_csv_from_volume(
                    spark, volume_path, "validation.csv"
                ),
                "holdout": read_csv_from_volume(spark, volume_path, "holdout.csv"),
            }
        )

    # Scoring data is required in both modes

    datasets["scoring"] = read_csv_from_volume(spark, volume_path, args.scoring_file)

    # Validate datasets

    dataset_ids = {}

    for name, dataframe in datasets.items():
        pdf = dataframe.toPandas()

        required_columns = {"row_id", *FEATURES}

        if name != "scoring":
            required_columns.add("species")

        if set(pdf.columns) != required_columns:
            raise ValueError(f"Invalid schema: {name}")

        if pdf.empty or pdf.isnull().any().any():
            raise ValueError(f"Empty or missing data: {name}")

        if pdf["row_id"].duplicated().any():
            raise ValueError(f"Duplicate IDs: {name}")

        if (pdf[list(FEATURES)] <= 0).any().any():
            raise ValueError(f"Invalid measurements: {name}")

        if name != "scoring" and set(pdf["species"]) != {
            "setosa",
            "versicolor",
            "virginica",
        }:
            raise ValueError(f"Invalid species: {name}")

        dataset_ids[name] = dict.fromkeys(pdf["row_id"])

    # Check data leakage only during full pipeline execution

    if args.ingestion_mode == "all":
        check_splits(
            dataset_ids["data"],
            dataset_ids["validation"],
            dataset_ids["holdout"],
        )

    # Save Delta Tables

    for name, dataframe in datasets.items():
        table_name = f"{schema_path}.iris_{name}_{args.suffix}"

        write_delta_table(dataframe, table_name)

        record_count = read_delta_table(spark, table_name).count()

        if record_count != len(dataset_ids[name]):
            raise ValueError(f"Record count mismatch: {name}")

        print(f"{table_name}: {record_count} records")

    print("Data ingestion completed successfully!")
