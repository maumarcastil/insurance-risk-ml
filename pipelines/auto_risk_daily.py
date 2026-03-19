"""
Airflow DAG for daily auto risk model training and scoring.

Madurito - Insurance Risk ML
"""

from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.operators.postgres import PostgresOperator
from airflow.utils.trigger_rule import TriggerRule

# Default args
default_args = {
    "owner": "madurito",
    "depends_on_past": False,
    "start_date": datetime(2024, 1, 1),
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
    "email_on_failure": False,
    "email_on_retry": False,
}

# DAG definition
dag = DAG(
    dag_id="auto_risk_training_pipeline",
    description="Daily training and scoring pipeline for auto risk model",
    schedule_interval="0 2 * * *",  # Every day at 2 AM
    catchup=False,
    default_args=default_args,
    tags=["insurance", "ml", "risk"],
    max_active_runs=1,
)

# ----------------------------
# Tasks
# ----------------------------

# Task 1: Validate input data quality
def validate_data():
    """Run Great Expectations validation on today's data."""
    import logging
    logging.info("Validating data quality...")
    # Placeholder: implement ge validation
    return True


validate_task = PythonOperator(
    task_id="validate_input_data",
    python_callable=validate_data,
    dag=dag,
)

# Task 2: Generate features
def generate_features():
    """Run feature engineering pipeline."""
    import logging
    logging.info("Generating features...")
    # Call feature pipeline: python -m src.features.generate --date {{ ds }}
    return True


features_task = PythonOperator(
    task_id="generate_features",
    python_callable=generate_features,
    dag=dag,
)

# Task 3: Train new model if performance decay detected
def should_retrain():
    """Check if retraining is needed based on drift metrics."""
    import logging
    logging.info("Checking retraining trigger conditions...")
    # Query monitoring DB, check PSI/AUC decay
    # Return True if need to retrain
    return True  # demo


retrain_check_task = PythonOperator(
    task_id="check_retrain_condition",
    python_callable=should_retrain,
    dag=dag,
)

# Task 4: Train model
def train_model():
    """Train the auto risk model."""
    import logging
    logging.info("Starting model training...")
    # python -m src.models.train --config config/models/auto_risk.yaml --data-csv data/processed/train.csv
    return True


train_task = PythonOperator(
    task_id="train_model",
    python_callable=train_model,
    dag=dag,
)

# Task 5: Evaluate model
def evaluate_model():
    """Run evaluation and generate metrics."""
    import logging
    logging.info("Evaluating model...")
    # Ensure test AUC > threshold
    return True


evaluate_task = PythonOperator(
    task_id="evaluate_model",
    python_callable=evaluate_model,
    dag=dag,
)

# Task 6: Register model to MLflow
def register_model():
    """Log model to MLflow registry."""
    import logging
    logging.info("Registering model to MLflow...")
    return True


register_task = PythonOperator(
    task_id="register_model",
    python_callable=register_model,
    dag=dag,
)

# Task 7: Deploy to staging (if approved)
def deploy_staging():
    """Deploy model to staging environment."""
    import logging
    logging.info("Deploying to staging...")
    return True


deploy_staging_task = PythonOperator(
    task_id="deploy_to_staging",
    python_callable=deploy_staging,
    dag=dag,
)

# Task 8: Batch scoring (nightly)
def batch_scoring():
    """Score all active policies overnight."""
    import logging
    logging.info("Running batch scoring on active policies...")
    # Spark/Pandas job to score all policies & write back to DB
    return True


batch_scoring_task = PythonOperator(
    task_id="batch_scoring",
    python_callable=batch_scoring,
    dag=dag,
)

# Task 9: Generate monitoring report
def generate_report():
    """Generate Evidently drift report."""
    import logging
    logging.info("Generating monitoring report...")
    return True


report_task = PythonOperator(
    task_id="generate_monitoring_report",
    python_callable=generate_report,
    dag=dag,
)

# ----------------------------
# Dependencies
# ----------------------------
validate_task >> features_task >> retrain_check_task
retrain_check_task >> train_task >> evaluate_task >> register_task >> deploy_staging_task
features_task >> batch_scoring_task
batch_scoring_task >> report_task

# Optional: send Slack/email alert on failure
# slack_alert = SlackWebhookOperator(...)
