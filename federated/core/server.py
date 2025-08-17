"""FL Server"""

import copy
from typing import Dict, Any, Optional, List
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor
from sklearn.neural_network import MLPRegressor

from .aggregators import (FedAvgAggregator, ExactAggregator, 
                         IterativeSufficientStatsAggregator, 
                         ElasticNetProximalAggregator)
from .iterative_ridge_aggregator import IterativeRidgeAggregator
from .convergence import MovingAverageConvergence


class FederatedServer:
    # federated learning server
    
    def __init__(self, model_type: str = 'sgd', use_exact_aggregation: bool = False,
                 alpha: float = 1.0, l1_ratio: float = 0.5):
        self.model_type = model_type
        self.use_exact_aggregation = use_exact_aggregation
        self.global_model = None
        self.round_history = []
        self.best_model = None
        self.best_score = -np.inf
        self.convergence_round = None
        
        # aggregator selection
        if model_type == 'ridge':
            # iterative ridge solver
            self.aggregator = IterativeRidgeAggregator(
                initial_alpha=alpha,
                min_alpha=0.01,
                alpha_decay=0.95,  # adaptive regularization
                momentum=0.3,  # blend old/new params
                local_emphasis=0.3,
                use_gradient_updates=False  # direct solve preferred
            )
            self.use_exact_aggregation = True  # XtX/Xty for ridge
        else:
            # fedavg: sgd/nn
            self.aggregator = FedAvgAggregator()
            
        # convergence monitor
        self.convergence_checker = MovingAverageConvergence()
        
    def initialize_model(self, input_dim: int):
        # initialize model architecture
        if self.model_type == 'sgd':
            self.global_model = SGDRegressor(
                learning_rate='invscaling',  # decay schedule
                eta0=0.001,  # initial LR
                power_t=0.25,  # decay exponent
                max_iter=1,
                warm_start=True,
                random_state=42,
                penalty='l2',  # ridge penalty
                alpha=0.001,  # reg strength
                average=True  # avg SGD
            )
            # warm start init
            X0 = np.zeros((1, input_dim))
            y0 = np.array([0.0])
            self.global_model.partial_fit(X0, y0)
            
        elif self.model_type == 'neural_network':
            self.global_model = MLPRegressor(
                hidden_layer_sizes=(100,),
                learning_rate_init=0.001,  # NN lr
                max_iter=1,
                warm_start=True,
                random_state=42,
                alpha=0.0001,  # weight decay
                solver='adam'
            )
            
        elif self.model_type == 'ridge':
            # ridge solved during aggregation
            self.global_model = None
            self.input_dim = input_dim
            
        return self.global_model
    
    def aggregate_models(self, node_data: Dict[str, Any], node_weights: Dict[str, float]) -> Any:
        # fedavg aggregation
        if self.model_type == 'ridge':
            # aggregate sufficient stats
            result = self.aggregator.aggregate(node_data, node_weights)
            self.global_model = result['model']
            return result['parameters']
        else:
            # aggregate weights/biases
            return self.aggregator.aggregate(node_data, node_weights)
    
    def update_global_model(self, aggregated_params: Dict[str, Any]) -> None:
        # apply aggregated params
        if self.model_type == 'neural_network':
            self.global_model.coefs_ = aggregated_params['coefs_']
            self.global_model.intercepts_ = aggregated_params['intercepts_']
        elif self.model_type == 'sgd':
            self.global_model.coef_ = aggregated_params['coef_']
            self.global_model.intercept_ = aggregated_params['intercept_'][0]
    
    def check_convergence(self) -> bool:
        """Check convergence"""
        if len(self.round_history) < 2:
            return False
        
        r2_scores = [h['avg_r2'] for h in self.round_history]
        return self.convergence_checker.has_converged(r2_scores)
    
    def update_best_model(self, avg_r2: float, current_model) -> None:
        """Track best model"""
        if avg_r2 > self.best_score:
            self.best_score = avg_r2
            if current_model is not None:
                self.best_model = copy.deepcopy(current_model)