"""Gossip aggregation"""

from typing import Dict, Any
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

from federated.core.aggregators import FedAvgAggregator, ExactAggregator


class GossipAggregator:
    """Gossip aggregator with momentum"""
    
    def __init__(self, momentum: float = 0.0):
        """Init with momentum (0=full avg, 0.5=half own)"""
        self.momentum = momentum
        self.fedavg = FedAvgAggregator()
        
    def aggregate(self, node_parameters: Dict[str, Any], 
                  node_weights: Dict[str, float]) -> Dict[str, Any]:
        """Aggregate with momentum"""
        if self.momentum == 0.0:
            # standard avg
            return self.fedavg.aggregate(node_parameters, node_weights)
        
        # get own ID (first in dict)
        own_node_id = next(iter(node_parameters.keys()))
        own_params = node_parameters[own_node_id]
        own_weight = node_weights[own_node_id]
        
        # aggregate all
        all_aggregated = self.fedavg.aggregate(node_parameters, node_weights)
        
        # apply momentum
        final_params = {}
        
        if 'coef_' in own_params:
            # linear
            final_params['coef_'] = (
                self.momentum * own_params['coef_'] + 
                (1 - self.momentum) * all_aggregated['coef_']
            )
            final_params['intercept_'] = (
                self.momentum * own_params['intercept_'] + 
                (1 - self.momentum) * all_aggregated['intercept_']
            )
        elif 'coefs_' in own_params:
            # NN
            final_params['coefs_'] = []
            final_params['intercepts_'] = []
            
            for i in range(len(own_params['coefs_'])):
                final_params['coefs_'].append(
                    self.momentum * own_params['coefs_'][i] + 
                    (1 - self.momentum) * all_aggregated['coefs_'][i]
                )
                final_params['intercepts_'].append(
                    self.momentum * own_params['intercepts_'][i] + 
                    (1 - self.momentum) * all_aggregated['intercepts_'][i]
                )
        
        return final_params


class GossipExactAggregator(ExactAggregator):
    """Exact gossip aggregation"""
    
    def __init__(self, alpha: float = 0.0, model_type: str = 'linear'):
        super().__init__(alpha, model_type)
        
    def aggregate(self, node_statistics: Dict[str, Any], 
                  node_data: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate neighbor stats"""
        # get feature dim
        first_stats = next(iter(node_statistics.values()))
        n_features = first_stats.get('n_features', first_stats['XtX'].shape[0])
        
        total_XtX = None
        total_Xty = None
        total_samples = 0
        
        for stats in node_statistics.values():
            if total_XtX is None:
                total_XtX = stats['XtX'].copy()
                total_Xty = stats['Xty'].copy()
            else:
                total_XtX += stats['XtX']
                total_Xty += stats['Xty']
            total_samples += stats['n_samples']
        
        # Check if we have bias augmentation
        has_bias = total_XtX.shape[0] > n_features
        
        if has_bias:
            # ETA version with bias term
            eps = 1e-6
            alpha = self.alpha if self.model_type == 'ridge' else eps
            
            # Build regularizer (don't regularize bias term)
            reg = alpha * np.eye(total_XtX.shape[0], dtype=np.float64)
            reg[-1, -1] = 0.0
            
            # Solve
            A = total_XtX + reg
            try:
                w = np.linalg.solve(A, total_Xty).ravel()
            except np.linalg.LinAlgError:
                print("  Using least squares fallback due to singular matrix")
                w = np.linalg.lstsq(A, total_Xty, rcond=None)[0].ravel()
            
            # Split coefficients and bias - coef should only include feature coefficients
            coef = w[:n_features]  # Only take the actual feature coefficients
            bias = w[-1]  # Last element is the bias
        else:
            # Fuel/Handling version without explicit bias term
            if self.model_type == 'ridge':
                regularization = self.alpha * np.eye(total_XtX.shape[0])
            else:
                regularization = 1e-6 * np.eye(total_XtX.shape[0])
            
            try:
                coef = np.linalg.solve(total_XtX + regularization, total_Xty).ravel()
            except np.linalg.LinAlgError:
                print("  Using least squares fallback due to singular matrix")
                coef = np.linalg.lstsq(total_XtX + regularization, total_Xty, rcond=None)[0].ravel()
            
            bias = 0.0
        
        # Create model
        if self.model_type == 'ridge':
            model = Ridge(alpha=self.alpha, fit_intercept=True)
        else:
            model = LinearRegression(fit_intercept=True)
        
        # Set the coefficients with the correct dimension
        model.coef_ = coef
        model.intercept_ = bias
        model.n_features_in_ = n_features  # Set the expected feature count
        
        return {
            'parameters': {
                'coef_': coef,
                'intercept_': np.array([bias], dtype=np.float64)
            },
            'model': model
        }