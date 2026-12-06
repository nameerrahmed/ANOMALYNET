"""
ANOMALYNET FastAPI Backend
Provides REST API endpoints for network traffic anomaly detection
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime

# Import our ML modules
from preprocess import NetworkDataProcessor
from isolation_forest_model import IsolationForestModel

# Initialize FastAPI app
app = FastAPI(
    title="ANOMALYNET API",
    description="Network Traffic Anomaly Detection REST API",
    version="1.0.0"
)

# Enable CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to store state
current_dataset = None
current_model = None
training_results = None
processor = NetworkDataProcessor()

# Data directory
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# Pydantic models for request/response
class TrainingRequest(BaseModel):
    model_type: str  # "isolation_forest" or "one_class_svm"
    contamination: float = 0.05

class TrainingResponse(BaseModel):
    success: bool
    message: str
    metrics: Optional[dict] = None
    training_time: Optional[float] = None

class PredictionResponse(BaseModel):
    success: bool
    total_records: int
    anomalies_detected: int
    anomaly_percentage: float
    top_anomalies: List[dict]


@app.get("/")
async def root():
    """Root endpoint - API health check"""
    return {
        "status": "online",
        "service": "ANOMALYNET API",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/status")
async def get_status():
    """Get current system status"""
    return {
        "dataset_loaded": current_dataset is not None,
        "dataset_records": current_dataset["records"] if current_dataset is not None else 0,
        "model_trained": current_model is not None,
        "model_type": current_model.__class__.__name__ if current_model else None
    }


@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload a network traffic dataset (CSV file)
    """
    global current_dataset, processor

    try:
        # Validate file type
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="Only CSV files are supported")

        # Save uploaded file
        file_path = os.path.join(DATA_DIR, f"uploaded_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")

        with open(file_path, 'wb') as f:
            content = await file.read()
            f.write(content)

        # Load and validate dataset
        df = pd.read_csv(file_path)

        # Check for required columns
        if 'label' not in df.columns:
            raise HTTPException(
                status_code=400,
                detail="Dataset must contain a 'label' column (0=normal, 1=anomaly)"
            )

        # Store dataset info
        current_dataset = {
            'path': file_path,
            'records': len(df),
            'columns': len(df.columns),
            'normal': int((df['label'] == 0).sum()),
            'anomalies': int((df['label'] == 1).sum()),
            'uploaded_at': datetime.now().isoformat()
        }

        return {
            "success": True,
            "message": "Dataset uploaded successfully",
            "dataset_info": current_dataset
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading dataset: {str(e)}")


@app.post("/api/train", response_model=TrainingResponse)
async def train_model(request: TrainingRequest):
    """
    Train an anomaly detection model on the uploaded dataset
    """
    global current_model, training_results, processor

    if current_dataset is None:
        raise HTTPException(status_code=400, detail="No dataset uploaded. Upload a dataset first.")

    try:
        # Load and preprocess data
        df = pd.read_csv(current_dataset['path'])

        # Preprocess
        df = processor.handle_missing_values(df)
        df = processor.encode_categorical(df, fit=True)
        X, y = processor.split_features_labels(df)

        # Split train/test (80/20)
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Normalize
        X_train_scaled = pd.DataFrame(
            processor.scaler.fit_transform(X_train),
            columns=X_train.columns
        )
        X_test_scaled = pd.DataFrame(
            processor.scaler.transform(X_test),
            columns=X_test.columns
        )

        # Train model based on type
        if request.model_type == "isolation_forest":
            model = IsolationForestModel(contamination=request.contamination)
            model.train(X_train_scaled)
            metrics = model.evaluate(X_test_scaled, y_test)

            # Save model
            model_path = os.path.join(MODELS_DIR, 'isolation_forest.pkl')
            model.save_model(model_path)

        else:
            raise HTTPException(status_code=400, detail=f"Model type '{request.model_type}' not supported")

        # Store trained model and results
        current_model = model
        training_results = {
            'model_type': request.model_type,
            'metrics': metrics,
            'trained_at': datetime.now().isoformat()
        }

        return TrainingResponse(
            success=True,
            message=f"{request.model_type} trained successfully",
            metrics=metrics,
            training_time=metrics.get('training_time')
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error training model: {str(e)}")


@app.get("/api/results")
async def get_results():
    """
    Get training results and metrics
    """
    if training_results is None:
        raise HTTPException(status_code=400, detail="No model trained yet")

    return {
        "success": True,
        "results": training_results
    }


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_anomalies():
    """
    Run anomaly detection on the test set
    """
    global current_model, processor

    if current_model is None:
        raise HTTPException(status_code=400, detail="No model trained. Train a model first.")

    if current_dataset is None:
        raise HTTPException(status_code=400, detail="No dataset loaded")

    try:
        # Load dataset
        df = pd.read_csv(current_dataset['path'])

        # Preprocess
        df = processor.handle_missing_values(df)
        df = processor.encode_categorical(df, fit=False)
        X, y = processor.split_features_labels(df)

        # Normalize
        X_scaled = pd.DataFrame(
            processor.scaler.transform(X),
            columns=X.columns
        )

        # Get predictions
        predictions, scores = current_model.predict(X_scaled)

        # Get top anomalies
        anomaly_indices = np.where(predictions == 1)[0]
        top_n = min(10, len(anomaly_indices))

        if len(anomaly_indices) > 0:
            # Sort by anomaly score (most negative = most anomalous)
            sorted_indices = anomaly_indices[np.argsort(scores[anomaly_indices])][:top_n]

            top_anomalies = []
            for idx in sorted_indices:
                anomaly_record = {
                    'record_id': int(idx),
                    'anomaly_score': float(scores[idx]),
                    'predicted': 'Anomaly',
                    'actual': 'Anomaly' if y is not None and y.iloc[idx] == 1 else 'Normal'
                }
                top_anomalies.append(anomaly_record)
        else:
            top_anomalies = []

        return PredictionResponse(
            success=True,
            total_records=len(X),
            anomalies_detected=int(predictions.sum()),
            anomaly_percentage=float((predictions.sum() / len(predictions)) * 100),
            top_anomalies=top_anomalies
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error making predictions: {str(e)}")


@app.get("/api/models")
async def list_models():
    """List available trained models"""
    models = []

    if os.path.exists(MODELS_DIR):
        for file in os.listdir(MODELS_DIR):
            if file.endswith('.pkl'):
                models.append({
                    'name': file,
                    'path': os.path.join(MODELS_DIR, file),
                    'size_kb': os.path.getsize(os.path.join(MODELS_DIR, file)) / 1024
                })

    return {
        "success": True,
        "models": models
    }


if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("Starting ANOMALYNET API Server")
    print("="*60)
    print("API Documentation: http://localhost:8000/docs")
    print("API Status: http://localhost:8000/api/status")
    print("="*60 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
