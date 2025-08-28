import logging
import pandas as pd
import mlflow
from zenml import step
from zenml.client import Client

from src.model_dev import LinearRegressionModel
from sklearn.base import RegressorMixin
from .config import ModelNameConfig

experiment_tracker = Client().active_stack.experiment_tracker

@step(experiment_tracker=experiment_tracker.name)
def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: ModelNameConfig
) -> RegressorMixin:
    
    """
    Train a machine learning model on the provided dataset.
    Args:
        X_train: pd.DataFrame Training data.
        y_train: pd.Series Training labels.
        X_test: pd.DataFrame Testing data.
        y_test: pd.Series Testing labels.
    Returns:
        RegressorMixin: Trained model.
    """
    try:
        model = None
        if config.model_name == "LinearRegression":
            mlflow.sklearn.autolog()
            model = LinearRegressionModel()
            trained_model = model.train(X_train, y_train)
            return trained_model
        else:
            raise ValueError(f"Model {config.model_name} not found")
    except Exception as e:
        logging.error(f"Error training model: {e}")
        raise e