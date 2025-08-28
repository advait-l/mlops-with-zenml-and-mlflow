import logging
import pandas as pd
from zenml import step

class IngestData:
    """
    Ingest data from a data path
    """
    def __init__(self, data_path: str):
        self.data_path = data_path

    def get_data(self):
        logging.info(f"Ingesting data from {self.data_path}")
        return pd.read_csv(self.data_path)

@step(enable_cache=True)
def ingest_data(data_path: str) -> pd.DataFrame:
    """
    Ingest data from a data path
    
    Args:
        data_path: str
    Returns:
        pd.DataFrame : the ingested data
    """
    try:
        ingest_data = IngestData(data_path)
        df = ingest_data.get_data()
        logging.info(f"Data ingested successfully. Shape: {df.shape}")
        logging.info(f"Data type: {type(df)}")
        return df
    except Exception as e:
        logging.error(f"Error ingesting data: {e}")
        raise e
