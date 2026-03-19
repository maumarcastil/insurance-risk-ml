"""Feature engineering module for insurance risk ML.

Provides base classes for feature transforms, imputation, encoding.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, TargetEncoder


@dataclass
class FeatureConfig:
    """Configuration for a single feature."""
    name: str
    description: str
    dtype: str
    type: str  # numerical, categorical, boolean
    constraints: Optional[Dict[str, Any]] = None
    preprocessing: Optional[List[Dict[str, Any]]] = None
    imputation: Optional[Dict[str, Any]] = None
    source: Optional[Dict[str, Any]] = None


class FeatureTransformer(TransformerMixin, BaseEstimator, ABC):
    """Abstract base class for feature transformers."""

    def __init__(self, config: FeatureConfig):
        self.config = config
        self._fitted = False

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> FeatureTransformer:
        """Fit transformer to data."""
        pass

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform data."""
        pass

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        """Fit and transform."""
        return self.fit(X, y).transform(X)


class NumericalImputer(FeatureTransformer):
    """Impute missing values in numerical features."""

    def __init__(self, config: FeatureConfig):
        super().__init__(config)
        strategy = config.imputation.get("strategy", "median") if config.imputation else "median"
        fill_value = config.imputation.get("fill_value") if config.imputation else None
        self.imputer = SimpleImputer(strategy=strategy, fill_value=fill_value)

    def fit(self, X: pd.DataFrame, y=None):
        self.imputer.fit(X[[self.config.name]])
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[self.config.name] = self.imputer.transform(X[[self.config.name]])
        return X


class CategoricalImputer(FeatureTransformer):
    """Impute missing values in categorical features."""

    def __init__(self, config: FeatureConfig):
        super().__init__(config)
        strategy = config.imputation.get("strategy", "mode") if config.imputation else "mode"
        fill_value = config.imputation.get("fill_value") if config.imputation else None
        self.imputer = SimpleImputer(strategy=strategy, fill_value=fill_value)

    def fit(self, X: pd.DataFrame, y=None):
        self.imputer.fit(X[[self.config.name]])
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[self.config.name] = self.imputer.transform(X[[self.config.name]])
        return X


class StandardScalerWrapper(FeatureTransformer):
    """Standardize numerical features."""

    def __init__(self, config: FeatureConfig):
        super().__init__(config)
        self.scaler = StandardScaler()

    def fit(self, X: pd.DataFrame, y=None):
        self.scaler.fit(X[[self.config.name]])
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[f"{self.config.name}_scaled"] = self.scaler.transform(X[[self.config.name]])
        return X


class TargetEncoderWrapper(FeatureTransformer):
    """Target encoding for categorical features."""

    def __init__(self, config: FeatureConfig, target_col: str):
        super().__init__(config)
        self.target_col = target_col
        smoothing = config.preprocessing[0].get("smoothing", 1.0) if config.preprocessing else 1.0
        self.encoder = TargetEncoder(smooth=smoothing)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.encoder.fit(X[[self.config.name]], y)
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[f"{self.config.name}_te"] = self.encoder.transform(X[[self.config.name]])
        return X


class Winsorizer(FeatureTransformer):
    """Winsorize numerical features (clip extreme values)."""

    def __init__(self, config: FeatureConfig):
        super().__init__(config)
        self.lower_pct = None
        self.upper_pct = None
        self.lower_bound = None
        self.upper_bound = None

        if config.preprocessing:
            for step in config.preprocessing:
                if "winsorize" in step:
                    self.lower_pct = step["winsorize"].get("lower_percentile", 0.01)
                    self.upper_pct = step["winsorize"].get("upper_percentile", 0.99)

    def fit(self, X: pd.DataFrame, y=None):
        series = X[self.config.name]
        self.lower_bound = series.quantile(self.lower_pct)
        self.upper_bound = series.quantile(self.upper_pct)
        self._fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[self.config.name] = X[self.config.name].clip(self.lower_bound, self.upper_bound)
        return X


class FeaturePipeline:
    """Orchestrate feature transforms for a set of features."""

    def __init__(self, feature_configs: List[FeatureConfig], target_col: Optional[str] = None):
        self.feature_configs = feature_configs
        self.target_col = target_col
        self.transformers: Dict[str, List[FeatureTransformer]] = {}
        self._fitted = False

    def fit(self, df: pd.DataFrame, y: Optional[pd.Series] = None) -> FeaturePipeline:
        """Fit all feature transformers."""
        for config in self.feature_configs:
            transformers = self._build_transformers(config)
            for transformer in transformers:
                if isinstance(transformer, (TargetEncoderWrapper,)):
                    transformer.fit(df, y)
                else:
                    transformer.fit(df)
            self.transformers[config.name] = transformers
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature transforms."""
        df = df.copy()
        for config in self.feature_configs:
            transformers = self.transformers.get(config.name, [])
            for transformer in transformers:
                df = transformer.transform(df)
        return df

    def fit_transform(self, df: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(df, y).transform(df)

    def _build_transformers(self, config: FeatureConfig) -> List[FeatureTransformer]:
        """Build transformer list based on config."""
        transformers = []

        # 1. Imputation (always first)
        if config.imputation:
            if config.type == "numerical":
                transformers.append(NumericalImputer(config))
            else:
                transformers.append(CategoricalImputer(config))

        # 2. Preprocessing steps
        if config.preprocessing:
            for step in config.preprocessing:
                if "winsorize" in step:
                    transformers.append(Winsorizer(config))
                if "standard_scaler" in step:
                    transformers.append(StandardScalerWrapper(config))
                if "target_encoding" in step:
                    if self.target_col:
                        transformers.append(TargetEncoderWrapper(config, self.target_col))

        return transformers


def load_feature_configs(yaml_path: str) -> List[FeatureConfig]:
    """Load feature configurations from YAML file."""
    import yaml

    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    features_list = data.get("features", [])
    configs = []

    for feat in features_list:
        config = FeatureConfig(
            name=feat["name"],
            description=feat["description"],
            type=feat["type"],
            dtype=feat.get("dtype", "float32"),
            constraints=feat.get("constraints"),
            preprocessing=feat.get("preprocessing"),
            imputation=feat.get("imputation"),
            source=feat.get("source"),
        )
        configs.append(config)

    return configs
