<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# MLOps & Production ML

<div align="center">

![MLOps](https://img.shields.io/badge/Module-MLOps-red)
![Level](https://img.shields.io/badge/Level-Advanced-red)
![Time](https://img.shields.io/badge/Time-3%20weeks-blue)

**Deploy and maintain ML systems in production**

</div>

---

## 📚 Learning Objectives

By the end of this module, you will:
- Design ML pipelines for production
- Implement model versioning and experiment tracking
- Deploy models as APIs and services
- Monitor model performance and detect drift
- Automate ML workflows with CI/CD

---

## 📖 Topics Covered

### 1. ML Pipeline Design

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│   Data      │───▶│  Feature     │───▶│   Model     │
│   Source    │    │  Engineering │    │   Training  │
└─────────────┘    └──────────────┘    └─────────────┘
                                              │
                                              ▼
┌─────────────┐    ┌──────────────┐    ┌─────────────┐
│  Monitoring │◀───│  Serving     │◀───│   Model     │
│  & Logging  │    │  (API)       │    │   Registry  │
└─────────────┘    └──────────────┘    └─────────────┘
```

### 2. Experiment Tracking with MLflow

```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# Set experiment
mlflow.set_experiment("customer-churn-prediction")

# Start a run
with mlflow.start_run(run_name="rf_baseline"):
    # Log parameters
    params = {
        "n_estimators": 100,
        "max_depth": 10,
        "random_state": 42
    }
    mlflow.log_params(params)
    
    # Train model
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Log metrics
    mlflow.log_metrics({
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred)
    })
    
    # Log model
    mlflow.sklearn.log_model(model, "model")
    
    # Log artifacts (plots, data samples)
    mlflow.log_artifact("confusion_matrix.png")
    
print(f"Run ID: {mlflow.active_run().info.run_id}")
```

### 3. Model Serving with FastAPI

```python
# api.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="ML Model API", version="1.0.0")

# Load model at startup
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

class PredictionRequest(BaseModel):
    features: list[float]
    
    class Config:
        json_schema_extra = {
            "example": {
                "features": [0.5, 1.2, 3.4, 2.1]
            }
        }

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    model_version: str

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        # Preprocess
        features = np.array(request.features).reshape(1, -1)
        features_scaled = scaler.transform(features)
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled).max()
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=float(probability),
            model_version="1.0.0"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Run: uvicorn api:app --reload
```

### 4. Containerization with Docker

```dockerfile
# Dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose port
EXPOSE 8000

# Run application
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
```

```yaml
# docker-compose.yml
version: '3.8'
services:
  ml-api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
    environment:
      - MODEL_PATH=/app/models/model.pkl
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
```

### 5. Model Monitoring

```python
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metrics import (
    DataDriftPreset,
    DataQualityPreset,
    TargetDriftPreset
)

# Define column mapping
column_mapping = ColumnMapping(
    target='target',
    prediction='prediction',
    numerical_features=['feature1', 'feature2'],
    categorical_features=['category1']
)

# Create data drift report
report = Report(metrics=[
    DataDriftPreset(),
    DataQualityPreset(),
])

# Run report
report.run(
    reference_data=reference_df,  # Training data
    current_data=production_df,   # New production data
    column_mapping=column_mapping
)

# Save report
report.save_html("drift_report.html")

# Get drift detected flag
drift_detected = report.as_dict()['metrics'][0]['result']['dataset_drift']
print(f"Data drift detected: {drift_detected}")
```

### 6. CI/CD Pipeline

```yaml
# .github/workflows/ml-pipeline.yml
name: ML Pipeline

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.10'
      
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest
      
      - name: Run tests
        run: pytest tests/
      
      - name: Run model validation
        run: python scripts/validate_model.py

  deploy:
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main'
    steps:
      - name: Deploy to production
        run: |
          docker build -t ml-model:${{ github.sha }} .
          docker push ml-model:${{ github.sha }}
```

---

## 🏗️ Production Architecture

```
                    ┌─────────────────────────────────────┐
                    │           Load Balancer             │
                    └─────────────────────────────────────┘
                                     │
              ┌──────────────────────┼──────────────────────┐
              ▼                      ▼                      ▼
    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
    │   ML API #1     │    │   ML API #2     │    │   ML API #3     │
    │   (Container)   │    │   (Container)   │    │   (Container)   │
    └─────────────────┘    └─────────────────┘    └─────────────────┘
              │                      │                      │
              └──────────────────────┼──────────────────────┘
                                     │
                    ┌─────────────────────────────────────┐
                    │         Model Registry              │
                    │         (MLflow/S3)                 │
                    └─────────────────────────────────────┘
                                     │
              ┌──────────────────────┼──────────────────────┐
              ▼                      ▼                      ▼
    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
    │  Feature Store  │    │    Monitoring   │    │    Logging      │
    │  (Redis/Feast)  │    │   (Prometheus)  │    │  (CloudWatch)   │
    └─────────────────┘    └─────────────────┘    └─────────────────┘
```

---

## 🛠️ Hands-On Projects

### Project 1: End-to-End ML Pipeline
Build a complete pipeline: data → training → evaluation → deployment.

### Project 2: A/B Testing Framework
Implement A/B testing for model comparison in production.

### Project 3: Auto-Retraining System
Create a system that detects drift and triggers retraining.

---

## 📓 Notebooks

- `01-experiment-tracking.ipynb` - MLflow basics
- `02-model-registry.ipynb` - Version and manage models
- `03-api-deployment.ipynb` - FastAPI deployment
- `04-docker-kubernetes.ipynb` - Container orchestration
- `05-monitoring-alerting.ipynb` - Production monitoring

---

## 📚 Resources

- [Made With ML - MLOps](https://madewithml.com/)
- [Designing ML Systems (Chip Huyen)](https://www.oreilly.com/library/view/designing-machine-learning/9781098107956/)
- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/)

---

**Next Module:** [Advanced RAG Systems →](../02-advanced-rag/)
