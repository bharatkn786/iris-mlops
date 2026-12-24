# Iris MLOps – End-to-End ML Lifecycle with CI/CD

An end-to-end MLOps project that demonstrates how to take a Machine Learning model from development to production using **Databricks, MLflow, Unity Catalog, GitHub Actions, and Databricks Asset Bundles (DAB)**.

The project implements an automated ML lifecycle across three environments: DEV, STAGING, and PROD. It includes model training, evaluation, experiment tracking, model registration, automated deployment, monitoring, champion–challenger comparison, and rollback.

## 1. Project Overview

Training a machine learning model once in a notebook is not enough for production. Models need to be reproducible, versioned, tested, monitored, and safely replaced when a better model becomes available.

This project addresses that problem by implementing a complete MLOps workflow where:

- A single codebase is deployed across DEV, STAGING, and PROD.
- Each environment has its own data, catalog, schema, and resources.
- GitHub Actions automates CI/CD.
- Databricks Workflows orchestrates the ML pipeline.
- MLflow tracks experiments, metrics, artifacts, and model versions.
- Unity Catalog manages and governs data and registered models.
- A champion–challenger mechanism determines whether a new model should replace the existing production model.

## 2. Project Architecture

```text
                  GitHub Repository
                         |
                         v
                  GitHub Actions
                         |
                    CI Validation
                         |
                         v
                  DEV Environment
                         |
                Ingestion & Training
                         |
                   MLflow Tracking
                         |
                  Model Evaluation
                         |
                         v
                STAGING Environment
                         |
                  Model Validation
                         |
                    Approval
                         |
                         v
                  PROD Environment
                         |
                  Model Promotion
                         |
                      Inference
                         |
                     Monitoring
                         |
                  Champion / Challenger
```

The same pipeline code is deployed across all three environments, while environment-specific configurations determine which catalogs, schemas, volumes, and datasets are used.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and ML logic |
| Scikit-learn | Model training and classification |
| Pandas | Data processing |
| Databricks | ML pipeline execution |
| Databricks Workflows | Job orchestration |
| Databricks Asset Bundles | Environment-specific deployment |
| Unity Catalog | Data and model governance |
| MLflow | Experiment tracking and model registry |
| GitHub | Source code management |
| GitHub Actions | CI/CD automation |
| Pytest | Automated testing |
| Ruff | Code linting |

## 4. Environment Architecture

The project uses three separate environments within Databricks Unity Catalog.

| Component | DEV | STAGING | PROD |
|---|---|---|---|
| Catalog | mlops_dev | mlops_stage | mlops_prod |
| Schema | iris_dev | iris_stage | iris_prod |
| Volume | landing_dev | landing_stage | landing_prod |
| Training table | iris_data_dev | iris_data_stage | iris_data_prod |
| Model | iris_classifier_dev | iris_classifier_stage | iris_classifier_prod |
| Job | iris_ml_pipeline_dev | iris_ml_pipeline_stage | iris_ml_pipeline_prod |
| MLflow experiment | iris_experiment_dev | iris_experiment_stage | iris_experiment_prod |

### DEV
- Develop and modify ML code.
- Ingest development datasets.
- Train and experiment with models.
- Track experiments using MLflow.
- Evaluate model performance.

### STAGING
- Deploy the same approved code.
- Execute the pipeline using staging data.
- Validate model quality and predictions.
- Perform integration and smoke testing.
- Verify that the release is ready for production.

### PROD
- Deploy the approved release.
- Execute production workloads.
- Generate predictions using the champion model.
- Monitor model performance and data drift.
- Promote better models and support rollback.

## 5. ML Pipeline Workflow

The project uses one Databricks job consisting of seven dependent tasks.

| Task | Responsibility |
|---|---|
| 1. Ingest | Load and validate training and scoring files. |
| 2. Train | Train the classifier, log metrics and register the model. |
| 3. Validate | Check model performance against quality gates. |
| 4. Promote | Compare champion and challenger models. |
| 5. Inference | Generate predictions using the champion model. |
| 6. Monitor | Monitor incoming data for drift. |
| 7. Smoke Test | Verify that a champion exists and predictions are usable. |

A failed quality gate stops the pipeline. The existing champion remains active.

## 6. Model Training and Evaluation

The project uses the Iris dataset to train classification models.

Different model configurations can be tested, including:

- Logistic Regression
- Support Vector Machine (SVM)
- K-Nearest Neighbours (KNN)
- Decision Tree

Model performance is evaluated using:

- Accuracy
- Macro F1-score
- Recall per class
- Confusion matrix

### Quality Gates

A candidate model must satisfy the following minimum conditions:

- Accuracy must be at least 0.70.
- Recall for every class must be at least 0.50.

Validation data is used for quality gates, while a separate holdout dataset is used for champion–challenger comparisons.

## 7. Champion and Challenger Mechanism

The project implements an automated model promotion strategy.

- Every newly trained model is registered as a challenger.
- The challenger must pass all quality gates.
- The existing champion and challenger are evaluated on the same holdout data.
- If no champion exists, the challenger becomes the first champion.
- Otherwise, the challenger is promoted only if its macro F1-score improves by at least 0.01 and no class recall drops by more than 0.10.
- When a new model wins, the previous champion receives the `previous_champion` alias.

This ensures that a new model replaces the production model only when it satisfies the defined promotion criteria.

## 8. CI/CD Implementation

GitHub Actions automates testing, validation, and deployment.

### Continuous Integration (CI)

Triggered on pushes and pull requests.

- Install project dependencies.
- Run Ruff linting.
- Execute Pytest unit tests.
- Validate Databricks Asset Bundle configuration.
- Check environment naming conventions and required variables.

### Continuous Deployment (CD)

**Feature branch:**
1. Run tests.
2. Deploy to DEV.
3. Execute the Databricks job.
4. Verify pipeline execution.

**Merge into main:**
1. Run CI checks.
2. Build the Python wheel.
3. Deploy the release to STAGING.
4. Execute and validate the staging pipeline.
5. Wait for production approval.
6. Deploy the same wheel to PROD.
7. Execute the production pipeline.

The same built artifact should be promoted from STAGING to PROD rather than rebuilt separately.

## 9. Model Monitoring and Rollback

### Monitoring

The project monitors incoming scoring data by comparing feature means against training-data statistics.

A feature is flagged as drifted when its mean changes by more than 0.5 training standard deviations.

### Rollback

If the newly promoted model performs poorly:

- Execute the rollback job.
- Move the champion alias back to `previous_champion`.
- Re-score the data using the restored champion.
- Revert the relevant source-code change when necessary to prevent the next run from promoting the same model again.

## 10. Dataset Structure

The project uses separate training datasets for each environment.

| Dataset | Rows | Purpose |
|---|---:|---|
| train_dev.csv | 45 | DEV training |
| train_stage.csv | 66 | STAGING training |
| train_prod.csv | 75 | PROD training |
| train_prod_new_batch.csv | 15 | Production retraining demonstration |
| validation.csv | 30 | Model quality gates |
| holdout.csv | 30 | Champion–challenger comparison |
| scoring_normal.csv | 30 | Inference and monitoring |
| scoring_drifted.csv | 30 | Data drift demonstration |

Each environment uploads its own files to its corresponding Unity Catalog volume.

## 11. Repository Structure

```text
iris-mlops/
│
├── src/
│   └── iris_mlops/
│       ├── ingestion/
│       ├── training/
│       ├── validation/
│       ├── promotion/
│       ├── inference/
│       ├── monitoring/
│       └── utils/
│
├── resources/
│   └── jobs.yml
│
├── tests/
│
├── data/
│   ├── train_dev.csv
│   ├── train_stage.csv
│   ├── train_prod.csv
│   ├── validation.csv
│   ├── holdout.csv
│   └── scoring_normal.csv
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── cd.yml
│       └── retrain-rollback.yml
│
├── databricks.yml
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 12. Project Constraints

This project is implemented using Databricks Free Edition.

- One Databricks workspace.
- Three separate Unity Catalog catalogs.
- Serverless compute.
- Maximum five concurrent job tasks.
- Daily compute usage quotas.
- GitHub Actions for automated deployment.

The setup simulates an enterprise-style environment structure. In a real production organization, DEV, STAGING, and PROD would typically also have separate Databricks workspaces, stronger access controls, and dedicated service principals.

## 13. Project Ownership

| Team Member | Responsibility |
|---|---|
| Jatin | Data preparation, model training, testing, MLflow, champion–challenger logic |
| Bharat | GitHub repository, Databricks Bundles, GitHub Actions, CI/CD, secrets and approvals |
| Both | Initial setup, integration, first release and final demonstration |

## 14. Expected Outcomes

By completing this project, we aim to demonstrate:

- An end-to-end ML lifecycle.
- Environment-specific deployments using one codebase.
- Automated CI/CD using GitHub Actions.
- Model experiment tracking and versioning with MLflow.
- Model governance through Unity Catalog.
- Automated model evaluation and promotion.
- Champion–challenger comparison.
- Model monitoring and drift detection.
- Production rollback and recovery.

---

**Project Goal:** Build a reproducible, automated, and reliable MLOps pipeline that safely moves machine learning models from development to production and ensures that only validated and better-performing models become production champions.