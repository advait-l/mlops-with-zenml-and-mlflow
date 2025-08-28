import logging
from abc import ABC, abstractmethod
import pandas as pd

from sklearn.linear_model import LinearRegression

class Model(ABC):
    """
    Abstract base class for model development.
    """

    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """
        Train the model.

        Args:
            X_train: pd.DataFrame Training data.    
            y_train: pd.Series Training labels.

        Returns:
            None
        """
        pass

class LinearRegressionModel(Model):
    """
    Linear Regression Model.
    """
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, **kwargs):
        """
        Train the model.
        """
        try:
            model = LinearRegression(**kwargs)
            model.fit(X_train, y_train)
            logging.info(f"Model trained successfully")
            return model
        except Exception as e:
            logging.error(f"Error training model: {e}")
            raise e


    