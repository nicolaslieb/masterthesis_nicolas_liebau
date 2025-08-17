"""Optimized FL Server with adaptive learning rates"""

import copy
import numpy as np
from typing import Dict, Any, Optional
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor
from sklearn.neural_network import MLPRegressor
from .aggregators import FedAvgAggregator, ExactAggregator


class OptimizedFederatedServer:
    """FL server with optimized hyperparameters and adaptive learning"""
    
    def __init__(self, model_type: str = 'sgd', 
                 target: str = 'eta_hours',
                 sgd_learning_rate: float = 0.001,
                 sgd_momentum: float = 0.9,
                 sgd_learning_schedule: str = 'adaptive',
                 nn_learning_rate: float = 0.001,
                 use_exact_aggregation: bool = False,
                 ridge_alpha: float = 1.0):
        """
        Initialize optimized server
        
        Args:
            model_type: Type of model ('sgd', 'neural_network', 'ridge')
            target: Target variable name
            sgd_learning_rate: Initial learning rate for SGD
            sgd_momentum: Momentum factor for SGD (0.9 recommended)
            sgd_learning_schedule: 'constant', 'adaptive', or 'cosine'
            nn_learning_rate: Learning rate for neural network
            use_exact_aggregation: Use exact aggregation for linear models
            ridge_alpha: Regularization strength for Ridge
        """
        self.model_type = model_type
        self.target = target
        self.sgd_learning_rate = sgd_learning_rate
        self.sgd_momentum = sgd_momentum
        self.sgd_learning_schedule = sgd_learning_schedule
        self.nn_learning_rate = nn_learning_rate
        self.use_exact_aggregation = use_exact_aggregation
        self.ridge_alpha = ridge_alpha
        self.global_model = None
        self.current_round = 0
        self.initial_lr = sgd_learning_rate
        
        # Choose aggregator
        if use_exact_aggregation and model_type in ['ridge', 'linear']:
            self.aggregator = ExactAggregator(alpha=ridge_alpha, model_type=model_type)
        else:
            self.aggregator = FedAvgAggregator()
    
    def get_adaptive_learning_rate(self, round_num: int, max_rounds: int = 100) -> float:
        """Calculate adaptive learning rate based on current round"""
        if self.sgd_learning_schedule == 'constant':
            return self.initial_lr
        elif self.sgd_learning_schedule == 'adaptive':
            # Decay learning rate: lr = lr_0 / (1 + decay_rate * round)
            decay_rate = 0.01
            return self.initial_lr / (1 + decay_rate * round_num)
        elif self.sgd_learning_schedule == 'cosine':
            # Cosine annealing
            return self.initial_lr * 0.5 * (1 + np.cos(np.pi * round_num / max_rounds))
        elif self.sgd_learning_schedule == 'exponential':
            # Exponential decay
            decay_rate = 0.98
            return self.initial_lr * (decay_rate ** round_num)
        else:
            return self.initial_lr
    
    def initialize_model(self, input_dim: int):
        """Initialize global model with optimized parameters"""
        if self.model_type == 'sgd':
            # Use adaptive learning rate
            current_lr = self.get_adaptive_learning_rate(0)
            
            self.global_model = SGDRegressor(
                learning_rate='constant',  # We'll control it manually
                eta0=current_lr,
                momentum=self.sgd_momentum,  # Add momentum for stability
                max_iter=1,
                warm_start=True,
                random_state=42,
                penalty='l2',  # Add L2 regularization
                alpha=0.0001  # Small regularization
            )
            # Dummy initialization
            X0 = np.zeros((1, input_dim))
            y0 = np.array([0.0])
            self.global_model.partial_fit(X0, y0)
            
        elif self.model_type == 'neural_network':
            self.global_model = MLPRegressor(
                hidden_layer_sizes=(100, 50),  # Deeper network
                learning_rate_init=self.nn_learning_rate,
                learning_rate='adaptive',  # Adaptive learning rate
                max_iter=1,
                warm_start=True,
                random_state=42,
                alpha=0.0001,  # L2 regularization
                solver='adam',  # Adam optimizer
                momentum=0.9,
                beta_1=0.9,  # Adam parameters
                beta_2=0.999,
                epsilon=1e-8,
                early_stopping=False  # We handle this ourselves
            )
            # Dummy initialization
            X0 = np.zeros((1, input_dim))
            y0 = np.array([0.0])
            self.global_model.partial_fit(X0, y0)
            
        elif self.model_type == 'ridge':
            # Ridge: model created during aggregation
            self.global_model = None
            self.input_dim = input_dim
        else:
            self.global_model = LinearRegression()
            X0 = np.zeros((1, input_dim))
            y0 = np.array([0.0])
            self.global_model.fit(X0, y0)
    
    def update_learning_rate(self, round_num: int, max_rounds: int = 100):
        """Update learning rate for SGD based on current round"""
        self.current_round = round_num
        
        if self.model_type == 'sgd' and self.global_model is not None:
            new_lr = self.get_adaptive_learning_rate(round_num, max_rounds)
            self.global_model.eta0 = new_lr
            
            # Optional: Also decay momentum slightly
            if round_num > max_rounds * 0.7:  # Last 30% of training
                self.global_model.momentum = max(0.5, self.sgd_momentum * 0.95)
    
    def aggregate_models(self, node_parameters: Dict[str, Any], 
                        node_weights: Dict[str, float]) -> Dict[str, Any]:
        """Aggregate model parameters from nodes"""
        return self.aggregator.aggregate(node_parameters, node_weights)
    
    def aggregate_statistics(self, node_statistics: Dict[str, Any]) -> Dict[str, Any]:
        """Aggregate sufficient statistics for exact methods"""
        if not self.use_exact_aggregation:
            raise ValueError("Exact aggregation not enabled")
        
        result = self.aggregator.aggregate(node_statistics)
        
        # Extract model from result
        if 'model' in result:
            self.global_model = result['model']
        
        return result.get('parameters', result)
    
    def update_global_model(self, aggregated_parameters: Dict[str, Any]):
        """Update global model with aggregated parameters"""
        if self.global_model is None:
            return
            
        if 'coef_' in aggregated_parameters:
            self.global_model.coef_ = aggregated_parameters['coef_'].copy()
            if hasattr(self.global_model, 'intercept_'):
                if isinstance(aggregated_parameters['intercept_'], np.ndarray):
                    self.global_model.intercept_ = aggregated_parameters['intercept_'][0]
                else:
                    self.global_model.intercept_ = aggregated_parameters['intercept_']
                    
        elif 'coefs_' in aggregated_parameters:
            self.global_model.coefs_ = [c.copy() for c in aggregated_parameters['coefs_']]
            self.global_model.intercepts_ = [i.copy() for i in aggregated_parameters['intercepts_']]
    
    def get_global_model_parameters(self) -> Dict[str, Any]:
        """Get current global model parameters"""
        if self.global_model is None:
            return {}
            
        if hasattr(self.global_model, 'coef_'):
            return {
                'coef_': self.global_model.coef_.copy(),
                'intercept_': np.array([self.global_model.intercept_])
            }
        elif hasattr(self.global_model, 'coefs_'):
            return {
                'coefs_': [c.copy() for c in self.global_model.coefs_],
                'intercepts_': [i.copy() for i in self.global_model.intercepts_]
            }
        return {}
    
    def get_global_model(self):
        """Get the global model"""
        return copy.deepcopy(self.global_model)