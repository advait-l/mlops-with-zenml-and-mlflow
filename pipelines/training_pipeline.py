from zenml import pipeline
from steps.ingest_data import ingest_data
from steps.clean_data import clean_data
from steps.model_train import train_model
from steps.evaluation import evaluate_model
from steps.config import ModelNameConfig

@pipeline(enable_cache=False)
def train_pipeline(data_path: str):
    df = ingest_data(data_path)
    X_train, X_test, y_train, y_test = clean_data(df)
    config = ModelNameConfig()
    trained_model = train_model(X_train, y_train, X_test, y_test, config)
    r2, rmse = evaluate_model(trained_model, X_test, y_test)