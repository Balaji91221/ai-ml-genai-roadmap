<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# ✅ Best Practices for AI/ML Projects

<div align="center">

**Guidelines for writing clean, maintainable, and production-ready AI/ML code**

</div>

---

## 📋 Table of Contents

1. [Project Structure](#-project-structure)
2. [Code Quality](#-code-quality)
3. [Data Management](#-data-management)
4. [Model Development](#-model-development)
5. [Experiment Tracking](#-experiment-tracking)
6. [Testing](#-testing)
7. [Documentation](#-documentation)
8. [Production Deployment](#-production-deployment)

---

## 📁 Project Structure

### Recommended Directory Layout

```
ml-project/
├── data/
│   ├── raw/                # Original, immutable data
│   ├── processed/          # Cleaned, transformed data
│   └── external/           # Data from third parties
├── notebooks/
│   ├── exploratory/        # EDA notebooks
│   └── reports/            # Final notebooks for sharing
├── src/
│   ├── __init__.py
│   ├── data/               # Data loading & processing
│   │   ├── __init__.py
│   │   ├── load.py
│   │   └── preprocess.py
│   ├── features/           # Feature engineering
│   │   ├── __init__.py
│   │   └── build_features.py
│   ├── models/             # Model definitions
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── predict.py
│   │   └── evaluate.py
│   └── utils/              # Utility functions
│       ├── __init__.py
│       └── helpers.py
├── tests/                  # Unit tests
├── models/                 # Saved models
├── configs/                # Configuration files
│   └── config.yaml
├── requirements.txt
├── setup.py
├── Makefile               # Common commands
├── .env.example           # Environment template
├── .gitignore
└── README.md
```

### Makefile Example

```makefile
.PHONY: install test lint train clean

install:
	pip install -r requirements.txt

test:
	pytest tests/

lint:
	flake8 src/
	black --check src/

train:
	python src/models/train.py

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
```

---

## 💻 Code Quality

### 1. Type Hints

```python
# ✅ Good: With type hints
def preprocess_data(
    df: pd.DataFrame,
    target_column: str,
    normalize: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess data for training."""
    pass

# ❌ Bad: No type hints
def preprocess_data(df, target_column, normalize=True):
    pass
```

### 2. Docstrings

```python
def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: Dict[str, Any]
) -> sklearn.base.BaseEstimator:
    """
    Train a machine learning model.
    
    Args:
        X_train: Training features of shape (n_samples, n_features)
        y_train: Training labels of shape (n_samples,)
        config: Configuration dictionary with keys:
            - model_type: str, type of model ('rf', 'xgb', 'lgbm')
            - hyperparameters: dict, model hyperparameters
    
    Returns:
        Trained sklearn-compatible model
    
    Raises:
        ValueError: If model_type is not supported
    
    Example:
        >>> config = {'model_type': 'rf', 'hyperparameters': {'n_estimators': 100}}
        >>> model = train_model(X_train, y_train, config)
    """
    pass
```

### 3. Configuration Management

```python
# config.py
from dataclasses import dataclass
from typing import Optional
import yaml

@dataclass
class ModelConfig:
    model_type: str
    learning_rate: float
    batch_size: int
    epochs: int
    random_seed: int = 42

@dataclass
class DataConfig:
    train_path: str
    test_path: str
    target_column: str
    features: list

@dataclass
class Config:
    model: ModelConfig
    data: DataConfig
    
    @classmethod
    def from_yaml(cls, path: str) -> 'Config':
        with open(path) as f:
            config_dict = yaml.safe_load(f)
        return cls(
            model=ModelConfig(**config_dict['model']),
            data=DataConfig(**config_dict['data'])
        )
```

### 4. Logging

```python
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def train_model(config):
    logger.info(f"Starting training with config: {config}")
    try:
        # Training code
        logger.info(f"Epoch {epoch}: loss={loss:.4f}, accuracy={acc:.4f}")
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise
```

---

## 📊 Data Management

### 1. Data Validation

```python
import pandas as pd
from typing import List

def validate_dataframe(
    df: pd.DataFrame,
    required_columns: List[str],
    numeric_columns: List[str]
) -> None:
    """
    Validate DataFrame schema and data quality.
    
    Raises:
        ValueError: If validation fails
    """
    # Check required columns
    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    
    # Check for nulls in required columns
    null_counts = df[required_columns].isnull().sum()
    if null_counts.any():
        raise ValueError(f"Null values found: {null_counts[null_counts > 0].to_dict()}")
    
    # Check numeric columns
    for col in numeric_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column {col} should be numeric")
```

### 2. Data Versioning

```python
# Use DVC (Data Version Control) or track data metadata
import hashlib
import json
from datetime import datetime

def create_data_manifest(data_path: str, output_path: str) -> None:
    """Create a manifest file for data versioning."""
    
    # Calculate checksum
    with open(data_path, 'rb') as f:
        checksum = hashlib.md5(f.read()).hexdigest()
    
    manifest = {
        'path': data_path,
        'checksum': checksum,
        'created_at': datetime.now().isoformat(),
        'version': '1.0.0'
    }
    
    with open(output_path, 'w') as f:
        json.dump(manifest, f, indent=2)
```

### 3. Feature Store Pattern

```python
class FeatureStore:
    """Simple feature store for reusable features."""
    
    def __init__(self, storage_path: str):
        self.storage_path = storage_path
    
    def save_features(self, name: str, features: pd.DataFrame, metadata: dict):
        """Save features with metadata."""
        path = f"{self.storage_path}/{name}"
        features.to_parquet(f"{path}/features.parquet")
        with open(f"{path}/metadata.json", 'w') as f:
            json.dump(metadata, f)
    
    def load_features(self, name: str) -> Tuple[pd.DataFrame, dict]:
        """Load features with metadata."""
        path = f"{self.storage_path}/{name}"
        features = pd.read_parquet(f"{path}/features.parquet")
        with open(f"{path}/metadata.json") as f:
            metadata = json.load(f)
        return features, metadata
```

---

## 🤖 Model Development

### 1. Reproducibility

```python
import random
import numpy as np
import torch

def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Always set seed at the start
set_seed(42)
```

### 2. Model Registry Pattern

```python
from typing import Dict, Type
from sklearn.base import BaseEstimator

class ModelRegistry:
    """Registry for model classes."""
    
    _models: Dict[str, Type[BaseEstimator]] = {}
    
    @classmethod
    def register(cls, name: str):
        """Decorator to register a model."""
        def decorator(model_class):
            cls._models[name] = model_class
            return model_class
        return decorator
    
    @classmethod
    def get(cls, name: str) -> Type[BaseEstimator]:
        """Get a model class by name."""
        if name not in cls._models:
            raise ValueError(f"Model {name} not found. Available: {list(cls._models.keys())}")
        return cls._models[name]

# Usage
@ModelRegistry.register('random_forest')
class RandomForestModel:
    pass

model_class = ModelRegistry.get('random_forest')
```

### 3. Cross-Validation

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

def evaluate_model_cv(
    model,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    scoring: str = 'accuracy'
) -> Dict[str, float]:
    """
    Evaluate model with cross-validation.
    
    Returns:
        Dictionary with mean, std, and all fold scores
    """
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv_splitter, scoring=scoring)
    
    return {
        'mean': scores.mean(),
        'std': scores.std(),
        'scores': scores.tolist(),
        'cv_folds': cv,
        'scoring': scoring
    }
```

---

## 📈 Experiment Tracking

### Using MLflow

```python
import mlflow
import mlflow.sklearn

def train_with_tracking(config: dict, X_train, y_train, X_test, y_test):
    """Train model with MLflow tracking."""
    
    mlflow.set_experiment("my-experiment")
    
    with mlflow.start_run():
        # Log parameters
        mlflow.log_params(config)
        
        # Train model
        model = train_model(X_train, y_train, config)
        
        # Evaluate
        metrics = evaluate_model(model, X_test, y_test)
        
        # Log metrics
        mlflow.log_metrics(metrics)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        # Log artifacts (plots, etc.)
        plot_confusion_matrix(model, X_test, y_test)
        mlflow.log_artifact("confusion_matrix.png")
        
        return model, metrics
```

### Simple Custom Tracking

```python
import json
from datetime import datetime
from pathlib import Path

class ExperimentTracker:
    """Simple experiment tracker."""
    
    def __init__(self, experiment_dir: str):
        self.experiment_dir = Path(experiment_dir)
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
    
    def log_run(
        self,
        config: dict,
        metrics: dict,
        model_path: str = None
    ) -> str:
        """Log an experiment run."""
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.experiment_dir / run_id
        run_dir.mkdir()
        
        run_data = {
            'run_id': run_id,
            'timestamp': datetime.now().isoformat(),
            'config': config,
            'metrics': metrics,
            'model_path': model_path
        }
        
        with open(run_dir / 'run.json', 'w') as f:
            json.dump(run_data, f, indent=2)
        
        return run_id
```

---

## 🧪 Testing

### Unit Tests

```python
# tests/test_preprocessing.py
import pytest
import pandas as pd
import numpy as np
from src.data.preprocess import preprocess_data, validate_dataframe

class TestPreprocessing:
    
    @pytest.fixture
    def sample_data(self):
        return pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [10, 20, 30, 40, 50],
            'target': [0, 1, 0, 1, 1]
        })
    
    def test_preprocess_data_shape(self, sample_data):
        X, y = preprocess_data(sample_data, target_column='target')
        assert X.shape == (5, 2)
        assert y.shape == (5,)
    
    def test_preprocess_data_no_nulls(self, sample_data):
        X, y = preprocess_data(sample_data, target_column='target')
        assert not np.isnan(X).any()
    
    def test_validate_dataframe_missing_columns(self, sample_data):
        with pytest.raises(ValueError, match="Missing columns"):
            validate_dataframe(sample_data, required_columns=['nonexistent'])
```

### Integration Tests

```python
# tests/test_pipeline.py
def test_full_pipeline():
    """Test the complete training pipeline."""
    # Load test data
    X_train, y_train = load_test_data()
    
    # Train model
    config = {'model_type': 'random_forest', 'n_estimators': 10}
    model = train_model(X_train, y_train, config)
    
    # Check model can predict
    predictions = model.predict(X_train[:5])
    assert len(predictions) == 5
    assert all(pred in [0, 1] for pred in predictions)
```

---

## 📝 Documentation

### README Template

```markdown
# Project Name

Brief description of the project.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from src.models import train_model
model = train_model(X, y, config)
```

## Project Structure
[Directory layout]

## Data
[Data sources and format]

## Models
[Model descriptions]

## Results
[Performance metrics]

## Contributing
[Guidelines]
```

---

## 🚀 Production Deployment

### Model Serving

```python
# api.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load('models/model.pkl')

class PredictionRequest(BaseModel):
    features: list

class PredictionResponse(BaseModel):
    prediction: float
    probability: float

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    features = np.array(request.features).reshape(1, -1)
    prediction = model.predict(features)[0]
    probability = model.predict_proba(features).max()
    
    return PredictionResponse(
        prediction=prediction,
        probability=probability
    )
```

---

**Follow these practices for maintainable, reproducible AI/ML projects!** 🎯
