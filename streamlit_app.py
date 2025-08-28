import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from zenml.integrations.mlflow.model_deployers.mlflow_model_deployer import (
    MLFlowModelDeployer,
)
from run_deployment import main


def get_prediction_service(pipeline_name: str, pipeline_step_name: str, running: bool = True, model_name: str = 'model'):
    """
    Get the prediction service for a given model without using ZenML step decorator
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
        return None
        
    return existing_services[0]


def main():
    st.title("End to End Customer Satisfaction Pipeline with ZenML")

    high_level_image = Image.open("_assets/high_level_overview.png")
    st.image(high_level_image, caption="High Level Pipeline")

    whole_pipeline_image = Image.open("_assets/training_and_deployment_pipeline_updated.png")

    st.markdown(
        """ 
    #### Problem Statement 
     The objective here is to predict the customer satisfaction score for a given order based on features like order status, price, payment, etc. I will be using [ZenML](https://zenml.io/) to build a production-ready pipeline to predict the customer satisfaction score for the next order or purchase.    """
    )
    st.image(whole_pipeline_image, caption="Whole Pipeline")
    st.markdown(
        """ 
    Above is a figure of the whole pipeline, we first ingest the data, clean it, train the model, and evaluate the model, and if data source changes or any hyperparameter values changes, deployment will be triggered, and (re) trains the model and if the model meets minimum accuracy requirement, the model will be deployed.
    """
    )

    st.markdown(
        """ 
    #### Description of Features 
    This app is designed to predict the customer satisfaction score for a given customer. You can input the features of the product listed below and get the customer satisfaction score. 
    | Models        | Description   | 
    | ------------- | -     | 
    | Payment Sequential | Customer may pay an order with more than one payment method. If he does so, a sequence will be created to accommodate all payments. | 
    | Payment Installments   | Number of installments chosen by the customer. |  
    | Payment Value |       Total amount paid by the customer. | 
    | Price |       Price of the product. |
    | Freight Value |    Freight value of the product.  | 
    | Product Name length |    Length of the product name. |
    | Product Description length |    Length of the product description. |
    | Product photos Quantity |    Number of product published photos |
    | Product weight measured in grams |    Weight of the product measured in grams. | 
    | Product length (CMs) |    Length of the product measured in centimeters. |
    | Product height (CMs) |    Height of the product measured in centimeters. |
    | Product width (CMs) |    Width of the product measured in centimeters. |
    """
    )
    payment_sequential = st.sidebar.slider("Payment Sequential")
    payment_installments = st.sidebar.slider("Payment Installments")
    payment_value = st.number_input("Payment Value")
    price = st.number_input("Price")
    freight_value = st.number_input("freight_value")
    product_name_length = st.number_input("Product name length")
    product_description_length = st.number_input("Product Description length")
    product_photos_qty = st.number_input("Product photos Quantity ")
    product_weight_g = st.number_input("Product weight measured in grams")
    product_length_cm = st.number_input("Product length (CMs)")
    product_height_cm = st.number_input("Product height (CMs)")
    product_width_cm = st.number_input("Product width (CMs)")

    if st.button("Predict"):
        service = get_prediction_service(
            pipeline_name="continuous_deployment_pipeline",
            pipeline_step_name="mlflow_model_deployer_step",
            running=False,
        )
        if service is None:
            st.write(
                "No service could be found. The pipeline will be run first to create a service."
            )
            main(config="predict", min_accuracy=0)
            # Try to get the service again after running the pipeline
            service = get_prediction_service(
                pipeline_name="continuous_deployment_pipeline",
                pipeline_step_name="mlflow_model_deployer_step",
                running=False,
            )
            if service is None:
                st.error("Failed to create or find the prediction service.")
                st.stop()

        # Start the service if it's not running
        try:
            service.start(timeout=10)
        except Exception as e:
            st.error(f"Failed to start the prediction service: {e}")
            st.stop()
            
        # Prepare the data for prediction
        df = pd.DataFrame(
            {
                "payment_sequential": [payment_sequential],
                "payment_installments": [payment_installments],
                "payment_value": [payment_value],
                "price": [price],
                "freight_value": [freight_value],
                "product_name_lenght": [product_name_length],
                "product_description_lenght": [product_description_length],
                "product_photos_qty": [product_photos_qty],
                "product_weight_g": [product_weight_g],
                "product_length_cm": [product_length_cm],
                "product_height_cm": [product_height_cm],
                "product_width_cm": [product_width_cm],
            }
        )
        json_list = json.loads(json.dumps(list(df.T.to_dict().values())))
        data = np.array(json_list)
        
        # Make prediction
        try:
            pred = service.predict(data)
            st.success(
                "Your Customer Satisfactory rate(range between 0 - 5) with given product details is: {}".format(
                    pred
                )
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.write("Please try again or check if the model service is running properly.")
    # if st.button("Results"):
    #     st.write(
    #         "We have experimented with two ensemble and tree based models and compared the performance of each model. The results are as follows:"
    #     )

    #     df = pd.DataFrame(
    #         {
    #             "Models": ["LightGBM", "Xgboost"],
    #             "MSE": [1.804, 1.781],
    #             "RMSE": [1.343, 1.335],
    #         }
    #     )
    #     st.dataframe(df)

    #     st.write(
    #         "Following figure shows how important each feature is in the model that contributes to the target variable or contributes in predicting customer satisfaction rate."
    #     )
    #     image = Image.open("_assets/feature_importance_gain.png")
    #     st.image(image, caption="Feature Importance Gain")


if __name__ == "__main__":
    main()
