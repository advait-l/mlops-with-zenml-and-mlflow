from pydantic import BaseModel

class ModelNameConfig(BaseModel):
    """
    ModelConfig
    """
    model_name: str = "LinearRegression"