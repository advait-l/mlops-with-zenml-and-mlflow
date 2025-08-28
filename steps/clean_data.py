import logging
import pandas as pd
from zenml import step
from typing_extensions import Annotated
from typing import Tuple

from src.data_cleaning import DataCleaning, DataPreProcessStrategy, DataDivideStrategy

@step(enable_cache=True)
def clean_data(df: pd.DataFrame) -> Tuple[
    Annotated[pd.DataFrame, "X_train"],
    Annotated[pd.DataFrame, "X_test"],
    Annotated[pd.Series, "y_train"],
    Annotated[pd.Series, "y_test"]
]:
    """
    Clean the data and divide it into training and testing sets.
    Args:
        df: pd.DataFrame Raw data to be cleaned and divided into training and testing sets.
    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
            X_train: pd.DataFrame Training data.
            X_test: pd.DataFrame Testing data.
            y_train: pd.Series Training labels.
            y_test: pd.Series Testing labels.
    """
    try:
        logging.info(f"clean_data received df: {type(df)}")
        logging.info(f"df is None: {df is None}")
        if df is not None:
            logging.info(f"DataFrame shape: {df.shape}")
        preprocess_strategy = DataPreProcessStrategy()
        data_cleaning = DataCleaning(df, preprocess_strategy)
        processed_data = data_cleaning.handle_data()

        divide_strategy = DataDivideStrategy()
        data_cleaning = DataCleaning(processed_data, divide_strategy)
        X_train, X_test, y_train, y_test = data_cleaning.handle_data()
        logging.info(f"Data cleaned and divided into training and testing sets")
        
        return X_train, X_test, y_train, y_test
    except Exception as e:
        logging.error(f"Error cleaning data: {e}")
        raise e 

