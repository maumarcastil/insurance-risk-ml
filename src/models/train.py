#!/usr/bin/env python3
"""
Training pipeline for insurance risk models.

Madurito - Insurance Risk ML

Usage:
    python -m src.models.train --config config/models/auto_risk.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# Import models
try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

try:
    from sklearn.linear_model import LogisticRegression, PoissonRegressor, TweedieRegressor
except ImportError:
    pass

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def load_data(config: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.Series]:
    """Load training data from configured queries or files."""
    data_config = config["data"]

    # Placeholder: load from CSV for demo
    # In production: query BigQuery/Snowflake/etc.
    if data_config.get("train_csv"):
        df = pd.read_csv(data_config["train_csv"])
    elif data_config.get("train_query"):
        raise NotImplementedError("Need to implement DB connector")
    else:
        raise ValueError("No data source specified in config")

    label_col = data_config["label_column"]
    y = df[label_col].astype(int)
    X = df.drop(columns=[label_col])

    logger.info(f"Loaded data: X shape={X.shape}, y distribution:\n{y.value_counts(normalize=True)}")

    return X, y


def prepare_features(X: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """Select and optionally create features based on config."""
    feature_config = config.get("features", {})
    selected_features = []

    # Collect all feature types
    for feat_type in ["categorical", "numerical", "derived"]:
        if feat_type in feature_config:
            selected_features.extend(feature_config[feat_type])

    # Optionally: add interaction features
    if "features" in config:
        selected_features = config["features"]  # explicit list overrides

    # Validate all features exist
    available = [f for f in selected_features if f in X.columns]
    missing = set(selected_features) - set(available)

    if missing:
        logger.warning(f"Missing features (will use available only): {missing}")
        # Optionally create derived features on-the-fly here

    X_sel = X[available].copy()

    # Handle categorical encoding
    cat_features = [f for f in selected_features if f in feature_config.get("categorical", [])]
    X_sel = pd.get_dummies(X_sel, columns=cat_features, drop_first=True, dtype=int)

    logger.info(f"Feature matrix shape after selection/encoding: {X_sel.shape}")
    return X_sel


def split_data(X: pd.DataFrame, y: pd.Series, config: Dict[str, Any]) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.Series, pd.Series, pd.Series
]:
    """Temporal or random split based on config."""
    val_config = config["validation"]

    strategy = val_config.get("strategy", "random")
    test_size = val_config.get("test_size", 0.2)
    val_size = val_config.get("val_size", 0.2)

    if strategy == "temporal":
        # Assuming X has a 'snapshot_date' or similar column
        if "snapshot_date" in X.columns:
            # Sort by date
            X["snapshot_date"] = pd.to_datetime(X["snapshot_date"])
            X_y = pd.concat([X, y], axis=1).sort_values("snapshot_date")

            n = len(X_y)
            train_end = int(n * (1 - val_size - test_size))
            val_end = int(n * (1 - test_size))

            train = X_y.iloc[:train_end]
            val = X_y.iloc[train_end:val_end]
            test = X_y.iloc[val_end:]

            X_train = train.drop(columns=[y.name])
            y_train = train[y.name]
            X_val = val.drop(columns=[y.name])
            y_val = val[y.name]
            X_test = test.drop(columns=[y.name])
            y_test = test[y.name]

            logger.info(f"Temporal split: train={len(train)}, val={len(val)}, test={len(test)}")
            return X_train, X_val, X_test, y_train, y_val, y_test
        else:
            logger.warning("No temporal column found, falling back to random split")
            strategy = "random"

    if strategy == "random":
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(val_size + test_size), random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=test_size/(val_size+test_size),
            random_state=42, stratify=y_temp
        )
        logger.info(f"Random split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
        return X_train, X_val, X_test, y_train, y_val, y_test

    raise ValueError(f"Unknown split strategy: {strategy}")


def train_model(X_train: pd.DataFrame, y_train: pd.Series,
                X_val: pd.DataFrame, y_val: pd.Series,
                config: Dict[str, Any]) -> Any:
    """Train model according to config."""
    model_config = config["model"]
    algorithm = model_config["algorithm"].lower()
    hyperparams = model_config.get("hyperparameters", {}).get(algorithm, {})

    logger.info(f"Training {algorithm} with hyperparams: {hyperparams}")

    if algorithm == "xgboost":
        if xgb is None:
            raise ImportError("xgboost not installed")
        model = xgb.XGBClassifier(**hyperparams, eval_metric="logloss")
        eval_set = [(X_train, y_train), (X_val, y_val)]
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=100,
            early_stopping_rounds=50,
        )
    elif algorithm == "lightgbm":
        if lgb is None:
            raise ImportError("lightgbm not installed")
        model = lgb.LGBMClassifier(**hyperparams)
        eval_set = [(X_val, y_val)]
        callbacks = [lgb.early_stopping(50, verbose=True)]
        model.fit(
            X_train, y_train,
            eval_set=eval_set,
            callbacks=callbacks,
        )
    elif algorithm == "glm":
        # GLM (logistic regression)
        if "family" in hyperparams and hyperparams["family"] == "binomial":
            model = LogisticRegression(**{k: v for k, v in hyperparams.items() if k != "family"})
            model.fit(X_train, y_train)
        else:
            raise ValueError("Only binomial family supported for classification")
    elif algorithm == "randomforest":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(**hyperparams)
        model.fit(X_train, y_train)
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    logger.info("Model training complete")
    return model


def evaluate_model(model: Any, X_train: pd.DataFrame, y_train: pd.Series,
                   X_val: pd.DataFrame, y_val: pd.Series,
                   X_test: pd.DataFrame, y_test: pd.Series,
                   config: Dict[str, Any]) -> Dict[str, float]:
    """Evaluate model and return metrics."""
    datasets = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }

    metrics = {}
    for name, (X, y) in datasets.items():
        y_pred_proba = model.predict_proba(X)[:, 1]
        y_pred = (y_pred_proba >= 0.5).astype(int)

        auc = roc_auc_score(y, y_pred_proba)
        gini = 2 * auc - 1
        logloss = log_loss(y, y_pred_proba)
        brier = brier_score_loss(y, y_pred_proba)
        accuracy = accuracy_score(y, y_pred)
        f1 = f1_score(y, y_pred)

        # KS statistic
        fpr, tpr, _ = roc_curve(y, y_pred_proba)
        ks = np.max(tpr - fpr)

        metrics[f"{name}_auc"] = auc
        metrics[f"{name}_gini"] = gini
        metrics[f"{name}_logloss"] = logloss
        metrics[f"{name}_brier"] = brier
        metrics[f"{name}_accuracy"] = accuracy
        metrics[f"{name}_f1"] = f1
        metrics[f"{name}_ks"] = ks

        logger.info(f"Metrics on {name}: AUC={auc:.4f}, Gini={gini:.4f}, KS={ks:.4f}")

    return metrics


def log_to_mlflow(model: Any, metrics: Dict[str, float], config: Dict[str, Any],
                  X_train: pd.DataFrame, X_val: pd.DataFrame):
    """Log experiment to MLflow."""
    mlflow.set_experiment(config.get("mlflow_experiment", "auto_risk"))

    with mlflow.start_run(run_name=f"auto_risk_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        # Log params
        mlflow.log_params(config["model"]["hyperparameters"].get(config["model"]["algorithm"], {}))

        # Log metrics
        mlflow.log_metrics(metrics)

        # Log artifacts
        model_path = Path("models/model.pkl")
        model_path.parent.mkdir(exist_ok=True)
        import joblib
        joblib.dump(model, model_path)
        mlflow.log_artifact(str(model_path))

        # Log config
        config_path = Path("config/model_config.yaml")
        with open(config_path, "w") as f:
            yaml.dump(config, f)
        mlflow.log_artifact(str(config_path))

        # Log feature importance if available
        if hasattr(model, "feature_importances_"):
            importance_df = pd.DataFrame({
                "feature": X_train.columns,
                "importance": model.feature_importances_
            }).sort_values("importance", ascending=False)
            importance_path = Path("models/feature_importance.csv")
            importance_df.to_csv(importance_path, index=False)
            mlflow.log_artifact(str(importance_path))

        run_id = mlflow.active_run().info.run_id
        logger.info(f"MLflow run: {run_id}")

        return run_id


def main():
    parser = argparse.ArgumentParser(description="Train insurance risk model")
    parser.add_argument("--config", type=str, required=True, help="Path to model YAML config")
    parser.add_argument("--data-csv", type=str, help="Override data CSV path")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
    args = parser.parse_args()

    config = load_config(args.config)
    logger.info(f"Loaded config for {config['name']} v{config['version']}")

    # Load data
    if args.data_csv:
        config["data"]["train_csv"] = args.data_csv
    X, y = load_data(config)

    # Prepare features
    X = prepare_features(X, config)

    # Split
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, config)

    # Train
    model = train_model(X_train, y_train, X_val, y_val, config)

    # Evaluate
    metrics = evaluate_model(model, X_train, y_train, X_val, y_val, X_test, y_test, config)

    # Log to MLflow
    if not args.no_mlflow:
        run_id = log_to_mlflow(model, metrics, config, X_train, X_val)
        logger.info(f"Model logged to MLflow run {run_id}")
    else:
        logger.info("MLflow logging disabled")

    # Threshold optimization (optional)
    threshold = optimize_threshold(model, X_val, y_val, config)
    logger.info(f"Optimal threshold (Youden): {threshold:.4f}")

    # Save model locally
    output_dir = Path("models/artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_file = output_dir / f"model_{timestamp}.pkl"
    import joblib
    joblib.dump(model, model_file)
    logger.info(f"Model saved to {model_file}")

    # Generate classification report
    report = classification_report(y_test, model.predict(X_test), output_dict=True)
    report_path = output_dir / f"classification_report_{timestamp}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Classification report saved to {report_path}")

    logger.info("Training pipeline complete 🎉")


def optimize_threshold(model, X_val, y_val, config):
    """Find optimal classification threshold using Youden's J statistic."""
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_val, y_pred_proba)
    youden_j = tpr - fpr
    optimal_idx = np.argmax(youden_j)
    optimal_threshold = thresholds[optimal_idx]
    return optimal_threshold


if __name__ == "__main__":
    main()
