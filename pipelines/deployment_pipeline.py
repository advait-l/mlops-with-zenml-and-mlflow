import json
import logging

import numpy as np
import pandas as pd

from pipelines.utils import get_data_for_test
from steps.clean_data import clean_data
from steps.evaluation import evaluate_model
from steps.ingest_data import ingest_data
from steps.model_train import train_model
from steps.config import ModelNameConfig
from zenml import pipeline, step
from zenml.config import DockerSettings
from zenml.constants import DEFAULT_SERVICE_START_STOP_TIMEOUT
from zenml.integrations.constants import MLFLOW

from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
)
from zenml.integrations.mlflow.services import MLFlowDeploymentService
from zenml.integrations.mlflow.steps import mlflow_model_deployer_step
from pydantic import BaseModel

docker_settings = DockerSettings(
    required_integrations=[MLFLOW]
)

class DeploymentTriggerConfig(BaseModel):
    """
    Configuration for the deployment trigger.
    Args:
        min_accuracy: float Minimum accuracy required to deploy the model
    """
    min_accuracy: float = 0
    
@step
def deployment_trigger(
    accuracy: float,
    config: DeploymentTriggerConfig
) -> bool:
    """
    Implements a simple deployment trigger that looks at input model accuracy and decides if good enough to deploy
    Args:
        accuracy: float Accuracy of the model
        config: DeploymentTriggerConfig Configuration for the deployment trigger
    Returns:
        bool: True if the model is good enough to deploy, False otherwise
    """
    return accuracy > config.min_accuracy

@step(enable_cache=False)
def dynamic_importer() -> str:
    """
    Get the data for the test
    """
    data = get_data_for_test()
    return data

class MLFlowDeploymentLoaderStepParameters(BaseModel):
    """MLflow deployment getter parameters

    Attributes:
        pipeline_name: name of the pipeline that deployed the MLflow prediction
            server
        step_name: the name of the step that deployed the MLflow prediction
            server
        running: when this flag is set, the step only returns a running service
        model_name: the name of the model that is deployed
    """

    pipeline_name: str
    step_name: str
    running: bool = True

@step(enable_cache=False)
def prediction_service_loader(
    pipeline_name: str,
    pipeline_step_name: str,
    running: bool = True,
    model_name: str = 'model',
) -> MLFlowDeploymentService:
    """
    Get the prediction service for a given model
    Args:
        pipeline_name: str Name of the pipeline that deployed the MLflow prediction server
        pipeline_step_name: str Name of the step that deployed the MLflow prediction server
        running: bool Whether to return a running service
        model_name: str Name of the model that is deployed
    Returns:
        MLFlowDeploymentService: The prediction service for the given model
    """
    mlflow_model_deployer_component = MLFlowModelDeployer.get_active_model_deployer()
    existing_services = mlflow_model_deployer_component.find_model_server(
        pipeline_name=pipeline_name,
        pipeline_step_name=pipeline_step_name,
        running=running,
        model_name=model_name,
    )

    if not existing_services:
        raise RuntimeError(
            f"No MLflow prediction server deployed for pipeline '{pipeline_name}'"
            f"step '{pipeline_step_name}', model '{model_name}'"
        )
        
    return existing_services[0]

@step
def predictor(
    service: MLFlowDeploymentService,
    data: str
) -> np.ndarray:
    """
    Use a prediction service to make a prediction
    Args:
        service: MLFlowDeploymentService The prediction service to use
        data: pd.DataFrame The data to make a prediction on
    """

    service.start(timeout=10)  # should be a NOP if already started
    data = json.loads(data)
    data.pop("columns")
    data.pop("index")
    columns_for_df = [
        "payment_sequential",
        "payment_installments",
        "payment_value",
        "price",
        "freight_value",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]
    df = pd.DataFrame(data["data"], columns=columns_for_df)
    json_list = json.loads(json.dumps(list(df.T.to_dict().values())))
    data = np.array(json_list)
    prediction = service.predict(data)
    return prediction


@pipeline(enable_cache=False, settings={"docker": docker_settings})
def continuous_deployment_pipeline(
    data_path: str,
    min_accuracy: float,
    workers: int = 1,
    timeout: int = DEFAULT_SERVICE_START_STOP_TIMEOUT
):
    """
    Pipeline for continuous deployment.
    Args:
        data_path: str Path to the data file
        min_accuracy: float Minimum accuracy required to deploy the model
        workers: int Number of workers to use for the deployment
        timeout: int Timeout for the deployment
    Returns:
        None
    """
    df = ingest_data(data_path="data/olist_customers_dataset.csv")
    X_train, X_test, y_train, y_test = clean_data(df)
    config = ModelNameConfig()
    model = train_model(X_train, y_train, X_test, y_test, config)
    r2_score, rmse_score = evaluate_model(model, X_test, y_test)
    deployment_decision = deployment_trigger(r2_score, DeploymentTriggerConfig(min_accuracy=min_accuracy))
    
    mlflow_model_deployer_step(
        model=model,
        workers=workers,
        timeout=timeout,
        deploy_decision=deployment_decision,
    )

@pipeline(enable_cache=False, settings={"docker": docker_settings})
def inference_pipeline(
    pipeline_name: str,
    pipeline_step_name: str
):
    """
    Pipeline for inference.
    Args:
        pipeline_name: str Name of the pipeline that deployed the MLflow prediction server
        pipeline_step_name: str Name of the step that deployed the MLflow prediction server
    """
    data = dynamic_importer()
    service = prediction_service_loader(
        pipeline_name=pipeline_name,
        pipeline_step_name=pipeline_step_name,
        running=False
    )
    prediction = predictor(service=service, data=data)
    return prediction