import logging
from abc import ABC, abstractmethod
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

class Evaluation(ABC):
    """
    Abstract base class for evaluation.
    """

    @abstractmethod
    def calculate_scores(self, y_true: np.ndarray, y_pred: np.ndarray):
        """
        Evaluate the model.

        Args:
            y_true: np.ndarray True labels.
            y_pred: np.ndarray Predicted labels.

        Returns:
            float: Evaluation score.
        """
        pass

class MSE(Evaluation):
    """
    Evaluation strategy that uses mean squared error.
    """
    def calculate_scores(self, y_true: np.ndarray, y_pred: np.ndarray):
        """
        Calculate the mean squared error.
        Args:
            y_true: np.ndarray True labels.
            y_pred: np.ndarray Predicted labels.

        Returns:
            float: Mean squared error.
        """
        try:
            mse = mean_squared_error(y_true, y_pred)
            logging.info(f"Mean squared error: {mse}")
            return mse
        except Exception as e:
            logging.error(f"Error calculating mean squared error: {e}")
            raise e

class R2Score(Evaluation):
    """
    Evaluation strategy that uses R2 score.
    """
    def calculate_scores(self, y_true: np.ndarray, y_pred: np.ndarray):
        """
        Calculate the R2 score.
        Args:
            y_true: np.ndarray True labels.
            y_pred: np.ndarray Predicted labels.

        Returns:
            float: R2 score.
        """
        try:
            r2 = r2_score(y_true, y_pred)
            logging.info(f"R2 score: {r2}")
            return r2
        except Exception as e:
            logging.error(f"Error calculating R2 score: {e}")
            raise e

class RMSE(Evaluation):
    """
    Evaluation strategy that uses root mean squared error.
    """
    def calculate_scores(self, y_true: np.ndarray, y_pred: np.ndarray):
        """
        Calculate the root mean squared error.
        Args:
            y_true: np.ndarray True labels.
            y_pred: np.ndarray Predicted labels.

        Returns:
            float: Root mean squared error.
        """
        try:
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            logging.info(f"Root mean squared error: {rmse}")
            return rmse
        except Exception as e:
            logging.error(f"Error calculating root mean squared error: {e}")
            raise e


        
        