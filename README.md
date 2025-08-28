# MLOps with ZenML and MLFlow for Customer Satisfaction Prediction

A machine learning project that predicts customer satisfaction using ZenML pipelines, MLflow for experiment tracking, and Streamlit for the web interface.

## 🚀 Project Overview

This project implements an end-to-end machine learning pipeline for predicting customer satisfaction. It uses the Olist e-commerce dataset to train models that can predict customer satisfaction scores based on various features.

### Key Features

- **ZenML Pipelines**: Modular ML pipelines for training and deployment
- **MLflow Integration**: Experiment tracking and model registry
- **Streamlit Web App**: Interactive web interface for predictions
- **Model Deployment**: Automated model deployment and serving
- **Data Processing**: Comprehensive data cleaning and preprocessing

## 📁 Project Structure

```
customer-satisfaction/
├── __init__.py                       # Package initialization
├── streamlit_app.py                  # Streamlit web application
├── run_pipeline.py                   # Training pipeline runner
├── run_deployment.py                 # Deployment pipeline runner
├── README.md                         # Project documentation
├── .gitignore                        # Git ignore rules
├── data/
│   └── olist_customers_dataset.csv    # Customer satisfaction dataset
├── pipelines/
│   ├── training_pipeline.py           # Training pipeline definition
│   ├── deployment_pipeline.py         # Deployment pipeline definition
│   └── utils.py                       # Pipeline utilities
├── steps/
│   ├── ingest_data.py                # Data ingestion step
│   ├── clean_data.py                 # Data cleaning step
│   ├── model_train.py                # Model training step
│   ├── evaluation.py                 # Model evaluation step
│   └── config.py                     # Configuration classes
├── src/
│   ├── data_cleaning.py              # Data cleaning utilities
│   ├── evaluation.py                 # Evaluation utilities
│   └── model_dev.py                  # Model development utilities
├── _assets/                          # Project assets and images
│   ├── feature_importance_gain.png    # Feature importance visualization
│   ├── high_level_overview.png       # Project overview diagram
│   └── training_and_deployment_pipeline_updated.png # Pipeline diagram
├── saved_model/                      # Directory for saved model artifacts
├── customer-satisfaction/            # Virtual environment (excluded from git)
└── __pycache__/                      # Python cache files (excluded from git)
```

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- pip

### Setup

1. **Clone the repository**

   ```bash
   git clone <repository-url>
   cd customer-satisfaction
   ```

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt

4. **Initialize ZenML and Start Server**

   ```bash
   pip install zenml["server"]
   zenml init
   zenml up
   ```

5. **Configure ZenML Stack for MLflow**

   The project can only be executed with a ZenML stack that has an MLflow experiment tracker and model deployer as a component.

   First, install the MLflow integration which is needed for the `run_deployment.py` script:

   ```bash
   zenml integration install mlflow -y
   ```

   Then, configure and register the new stack:

   ```bash
   zenml experiment-tracker register mlflow_tracker --flavor=mlflow
   zenml model-deployer register mlflow --flavor=mlflow
   zenml stack register mlflow_stack -a default -o default -d mlflow -e mlflow_tracker --set
   ```

## 🚀 Usage

### 1. Training Pipeline

Run the training pipeline to train a new model:

```bash
python run_pipeline.py
```

This will:

- Ingest data from `data/olist_customers_dataset.csv`
- Clean and preprocess the data
- Train a Linear Regression model
- Evaluate the model performance
- Log experiments to MLflow

### 2. Deployment Pipeline

Deploy the trained model:

```bash
python run_deployment.py --config deploy
```

This will:

- Load the best trained model
- Deploy it using MLflow
- Make it available for serving predictions

### 3. Inference Pipeline

Infer using the deployed model as a service


```bash
python run_deployment.py --config predict
```

This will:

- Load the deployed model as a service
- Serve predictions online


### 4. Streamlit Web App

Launch the interactive web application:

```bash
streamlit run streamlit_app.py
```

The app provides:

- Model prediction interface
- Real-time predictions
- Model performance metrics
- Interactive data visualization

### 4. MLflow UI

View experiment tracking and model registry:

```bash
mlflow ui --backend-store-uri <tracking-uri>
```

## 📊 Model Information

- **Default Model**: Linear Regression
- **Evaluation Metrics**: R² Score, RMSE
- **Features**: Customer and order-related features from the Olist dataset
- **Target**: Customer satisfaction score

## 🔧 Configuration

The project uses configuration classes defined in `steps/config.py`:

- `ModelNameConfig`: Configure the model type (default: LinearRegression)

You can modify the configuration to experiment with different models and parameters.

## 📈 Pipeline Architecture

### Training Pipeline

1. **Data Ingestion**: Load raw data from CSV
2. **Data Cleaning**: Preprocess and clean the dataset
3. **Model Training**: Train the ML model
4. **Model Evaluation**: Evaluate model performance

### Deployment Pipeline

1. **Model Loading**: Load the trained model
2. **Model Deployment**: Deploy using MLflow
3. **Service Creation**: Create prediction service
4. **Health Check**: Verify deployment status


## 🐛 Troubleshooting

### Common Issues

1. **ZenML not initialized**: Run `zenml init` in the project directory
2. **MLflow tracking URI error**: Check the MLflow configuration and ensure the tracking server is running
3. **Streamlit connection error**: Ensure the deployment pipeline has run successfully and the model service is active
4. **Data file not found**: Verify that `data/olist_customers_dataset.csv` exists

### Support

For issues and questions:

- Check the [ZenML documentation](https://docs.zenml.io/)
- Review [MLflow documentation](https://mlflow.org/docs/latest/index.html)
- Consult [Streamlit documentation](https://docs.streamlit.io/)

## 🔮 Future Enhancements

- [ ] Add more ML algorithms (Random Forest, XGBoost, Neural Networks)
- [ ] Implement feature engineering pipeline
- [ ] Add data validation and monitoring
- [ ] Implement A/B testing for model comparison
- [ ] Add Docker containerization
- [ ] Implement CI/CD pipeline
- [ ] Add comprehensive logging and monitoring
- [ ] Implement data drift detection
