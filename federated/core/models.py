"""Model utilities and wrappers for federated learning"""

from typing import Dict, Any, Type
import numpy as np
from sklearn.linear_model import SGDRegressor, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor


class ModelFactory:
    """Factory for creating and managing models"""
    
    @staticmethod
    def create_model(model_type: str, input_dim: int = None, **kwargs):
        """Create a model instance based on type"""
        if model_type == 'sgd':
            return SGDRegressor(
                learning_rate='constant',
                eta0=kwargs.get('learning_rate', 0.01),
                max_iter=1,
                warm_start=True,
                random_state=42
            )
        elif model_type == 'linear':
            return LinearRegression()
        elif model_type == 'ridge':
            return Ridge(alpha=kwargs.get('alpha', 1.0))
        elif model_type == 'neural_network':
            return MLPRegressor(
                hidden_layer_sizes=kwargs.get('hidden_layers', (100,)),
                learning_rate_init=kwargs.get('learning_rate', 0.01),
                max_iter=1,
                warm_start=True,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    @staticmethod
    def get_model_type(model) -> str:
        """Get string representation of model type"""
        if isinstance(model, SGDRegressor):
            return 'sgd'
        elif isinstance(model, Ridge):
            return 'ridge'
        elif isinstance(model, LinearRegression):
            return 'linear'
        elif isinstance(model, MLPRegressor):
            return 'neural_network'
        else:
            return 'unknown'