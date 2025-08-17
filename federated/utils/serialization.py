"""Model serialization utilities"""

import joblib
import pickle
from typing import Any
import os


def save_model(model: Any, filepath: str) -> None:
    """Save model to disk"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model saved to: {filepath}")


def load_model(filepath: str) -> Any:
    """Load model from disk"""
    return joblib.load(filepath)


def serialize_parameters(parameters: dict) -> bytes:
    """Serialize parameters for communication"""
    return pickle.dumps(parameters)


def deserialize_parameters(data: bytes) -> dict:
    """Deserialize parameters from communication"""
    return pickle.loads(data)