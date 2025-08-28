import logging
import pandas as pd
from zenml import step
from typing import Tuple
from typing_extensions import Annotated
import mlflow

from src.evaluation import MSE, R2Score, RMSE
from sklearn.base import RegressorMixin
from .config import ModelNameConfig

from zenml.client import Client

experiment_tracker = Client().active_stack.experiment_tracker

@step(enable_cache=True, experiment_tracker=experiment_tracker.name)
def evaluate_model(
    model: RegressorMixin,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Tuple[
    Annotated[float, "r2"],
    Annotated[float, "rmse"]
]:
    """
    Evaluate the model on the provided dataset.
    Args:
        model: RegressorMixin Trained model.
        X_test: pd.DataFrame Testing data.
        y_test: pd.Series Testing labels.
        config: ModelNameConfig Configuration for the model.
    Returns:
        tuple[float, float, float]: Mean squared error, R2 score, Root mean squared error.
    """
    try:
        y_pred = model.predict(X_test)
        
        r2_evaluator = R2Score()
        r2_score = r2_evaluator.calculate_scores(y_test, y_pred)
        mlflow.log_metric("r2_score", r2_score)
        
        rmse_evaluator = RMSE()
        rmse_score = rmse_evaluator.calculate_scores(y_test, y_pred)
        mlflow.log_metric("rmse_score", rmse_score)

        return r2_score, rmse_score
    except Exception as e:
        logging.error(f"Error evaluating model: {e}")
        raise e