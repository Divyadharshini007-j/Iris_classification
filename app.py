from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import logging

app = FastAPI(title="Iris Classification API")

# Setup simple logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load model
try:
    model = joblib.load("model.joblib")
    logger.info("Model loaded successfully.")
except FileNotFoundError:
    model = None
    logger.warning("Model file not found. Ensure train.py has been run.")

class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/")
def read_root():
    return {
        "message": "Iris Classification API is running.", 
        "status": "Ready" if model else "Model Missing",
        "documentation": "/docs"
    }

@app.post("/predict")
def predict(features: IrisFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not initialized. Run train.py first.")
    
    # Needs to match column names from load_iris() 'sepal length (cm)', etc.
    # We pass the values in the right order as a 2D array.
    data = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])
    
    feature_names = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
    df = pd.DataFrame(data, columns=feature_names)
    
    prediction = model.predict(df)
    
    # Map back to class names
    class_names = ['setosa', 'versicolor', 'virginica']
    predicted_class = class_names[int(prediction[0])]
    
    return {
        "prediction": int(prediction[0]),
        "predicted_class": predicted_class
    }
