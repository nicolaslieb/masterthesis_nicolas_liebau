"""FL aggregation methods"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge


class Aggregator(ABC):
    """Base aggregator"""
    
    @abstractmethod
    def aggregate(self, node_data: Dict[str, Any], 
                  node_weights: Dict[str, float]) -> Any:
        """Aggregate node data"""
        pass


class FedAvgAggregator(Aggregator):
    """FedAvg implementation"""
    
    def aggregate(self, node_parameters: Dict[str, Any], 
                  node_weights: Dict[str, float]) -> Dict[str, Any]:
        """Weighted average of parameters"""
        aggregated_params = {}
        total_weight = sum(node_weights.values())
        
        # check param structure
        first_params = next(iter(node_parameters.values()))
        
        if 'coef_' in first_params:
            # SGD params
            aggregated_params['coef_'] = np.zeros_like(first_params['coef_'])
            aggregated_params['intercept_'] = np.zeros_like(first_params['intercept_'])
            
            for node_id, params in node_parameters.items():
                weight = node_weights[node_id] / total_weight
                aggregated_params['coef_'] += weight * params['coef_']
                aggregated_params['intercept_'] += weight * params['intercept_']
                    
        elif 'coefs_' in first_params:
            # NN params
            aggregated_params['coefs_'] = []
            aggregated_params['intercepts_'] = []
            
            for layer_idx in range(len(first_params['coefs_'])):
                layer_coef = np.zeros_like(first_params['coefs_'][layer_idx])
                layer_intercept = np.zeros_like(first_params['intercepts_'][layer_idx])
                
                for node_id, params in node_parameters.items():
                    weight = node_weights[node_id] / total_weight
                    layer_coef += weight * params['coefs_'][layer_idx]
                    layer_intercept += weight * params['intercepts_'][layer_idx]
                
                aggregated_params['coefs_'].append(layer_coef)
                aggregated_params['intercepts_'].append(layer_intercept)
        
        return aggregated_params


class ExactAggregator(Aggregator):
    """Exact aggregation via sufficient stats"""
    
    def __init__(self, alpha: float = 0.0, model_type: str = 'linear'):
        self.alpha = alpha
        self.model_type = model_type
        
    def aggregate(self, node_statistics: Dict[str, Any], 
                  node_weights: Dict[str, float] = None) -> Dict[str, Any]:
        """Aggregate stats and solve"""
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
        
        # Check if this is the version with bias term
        # Use n_features from stats to determine if bias was added
        n_features = next(iter(node_statistics.values())).get('n_features', None)
        if n_features is not None:
            # If XtX dimension is greater than n_features, bias was added
            has_bias = total_XtX.shape[0] > n_features
        else:
            # Fallback: check based on shape comparison
            has_bias = total_XtX.shape[0] > total_Xty.shape[0]
        
        if has_bias:
            # ETA version with bias term
            eps = 1e-6
            alpha = self.alpha if self.model_type == 'ridge' else eps
            
            # Build regularizer (don't regularize bias term)
            reg = alpha * np.eye(total_XtX.shape[0], dtype=np.float64)
            reg[-1, -1] = 0.0
            
            # Check condition number
            try:
                cond = np.linalg.cond(total_XtX)
                if cond > 1e10:
                    print(f"  Warning: High condition number {cond:.2e} - using regularization")
            except Exception:
                pass
            
            # Solve with fallback
            A = total_XtX + reg
            try:
                w = np.linalg.solve(A, total_Xty).ravel()
            except np.linalg.LinAlgError:
                print("  Using least squares fallback due to singular matrix")
                w = np.linalg.lstsq(A, total_Xty, rcond=None)[0].ravel()
            
            # Split coefficients and bias
            coef = w[:-1]
            bias = w[-1]
        else:
            # Fuel/Handling version without bias term
            if self.model_type == 'ridge':
                regularization = self.alpha * np.eye(total_XtX.shape[0])
                coef = np.linalg.solve(total_XtX + regularization, total_Xty).ravel()
            else:
                try:
                    coef = np.linalg.solve(total_XtX, total_Xty).ravel()
                except np.linalg.LinAlgError:
                    print("  Using least squares fallback due to singular matrix")
                    coef = np.linalg.lstsq(total_XtX, total_Xty, rcond=None)[0].ravel()
            bias = 0.0
        
        # Create model
        if self.model_type == 'ridge':
            model = Ridge(alpha=self.alpha)
        else:
            model = LinearRegression()
        
        model.coef_ = coef
        model.intercept_ = bias
        
        return {
            'parameters': {
                'coef_': coef,
                'intercept_': np.array([bias], dtype=np.float64)
            },
            'model': model
        }


class IterativeSufficientStatsAggregator(Aggregator):
    """
    Iterative aggregator using sufficient statistics with momentum.
    Accumulates statistics over rounds for gradual improvement.
    """
    
    def __init__(self, alpha: float = 0.0, model_type: str = 'linear',
                 momentum: float = 0.9, learning_rate: float = 1.0):
        """
        Initialize iterative aggregator.
        
        Args:
            alpha: Regularization parameter for Ridge
            model_type: 'linear' or 'ridge'
            momentum: Weight for previous statistics (0-1)
            learning_rate: Learning rate for updates
        """
        self.alpha = alpha
        self.model_type = model_type
        self.momentum = momentum
        self.learning_rate = learning_rate
        
        # Accumulated statistics
        self.accumulated_XtX = None
        self.accumulated_Xty = None
        self.total_samples = 0
        self.iteration = 0
        self.has_bias_term = False
        
    def aggregate(self, node_statistics: Dict[str, Any], 
                  node_weights: Dict[str, float] = None) -> Dict[str, Any]:
        """
        Aggregate sufficient statistics and solve for optimal parameters.
        Supports both one-shot and iterative accumulation.
        """
        # Calculate current round statistics
        round_XtX = None
        round_Xty = None
        round_samples = 0
        
        for stats in node_statistics.values():
            if round_XtX is None:
                round_XtX = stats['XtX'].copy()
                round_Xty = stats['Xty'].copy()
                # Check if bias is included based on dimensions
                if 'n_features' in stats:
                    # If XtX dimension is n_features + 1, bias is included
                    self.has_bias_term = (round_XtX.shape[0] == stats['n_features'] + 1)
                else:
                    # Default assumption for backward compatibility
                    self.has_bias_term = True
            else:
                round_XtX += stats['XtX']
                round_Xty += stats['Xty']
            round_samples += stats['n_samples']
        
        # Apply iterative accumulation with momentum
        if self.accumulated_XtX is None:
            # First iteration - initialize
            self.accumulated_XtX = round_XtX
            self.accumulated_Xty = round_Xty
            self.total_samples = round_samples
        else:
            # Iterative update with momentum
            self.accumulated_XtX = (self.momentum * self.accumulated_XtX + 
                                   self.learning_rate * (1 - self.momentum) * round_XtX)
            self.accumulated_Xty = (self.momentum * self.accumulated_Xty + 
                                   self.learning_rate * (1 - self.momentum) * round_Xty)
            self.total_samples += round_samples
        
        self.iteration += 1
        
        # Solve for parameters using accumulated statistics
        coef, bias = self._solve_normal_equations(
            self.accumulated_XtX, 
            self.accumulated_Xty
        )
        
        # Create model
        if self.model_type == 'ridge':
            model = Ridge(alpha=self.alpha)
        else:
            model = LinearRegression()
        
        model.coef_ = coef
        model.intercept_ = bias
        
        return {
            'parameters': {
                'coef_': coef,
                'intercept_': np.array([bias], dtype=np.float64)
            },
            'model': model,
            'statistics': {
                'XtX': self.accumulated_XtX,
                'Xty': self.accumulated_Xty,
                'n_samples': self.total_samples,
                'iteration': self.iteration
            }
        }
    
    def _solve_normal_equations(self, XtX: np.ndarray, Xty: np.ndarray) -> Tuple[np.ndarray, float]:
        """Solve normal equations with proper regularization and numerical stability"""
        # Check if this includes bias term by checking the shape
        # If Xty is 1D, reshape it
        if Xty.ndim == 1:
            Xty = Xty.reshape(-1, 1)
        
        # Determine if bias is included based on has_bias_term attribute set in aggregate()
        # The has_bias_term is set based on n_features info from nodes
        has_bias = getattr(self, 'has_bias_term', False)
        
        if has_bias:
            # Version with bias term (ETA task)
            eps = 1e-6
            alpha = self.alpha if self.model_type == 'ridge' else eps
            
            # Build regularizer (don't regularize bias)
            reg = alpha * np.eye(XtX.shape[0], dtype=np.float64)
            reg[-1, -1] = 0.0
            
            # Solve with fallback
            A = XtX + reg
            try:
                w = np.linalg.solve(A, Xty.ravel()).ravel()
            except np.linalg.LinAlgError:
                w = np.linalg.lstsq(A, Xty.ravel(), rcond=None)[0].ravel()
            
            coef = w[:-1]
            bias = w[-1]
        else:
            # Version without bias (fuel/handling tasks)
            if self.model_type == 'ridge':
                reg = self.alpha * np.eye(XtX.shape[0])
                coef = np.linalg.solve(XtX + reg, Xty.ravel()).ravel()
            else:
                # Add small regularization for numerical stability even for linear
                eps = 1e-8
                reg = eps * np.eye(XtX.shape[0])
                try:
                    coef = np.linalg.solve(XtX + reg, Xty.ravel()).ravel()
                except np.linalg.LinAlgError:
                    coef = np.linalg.lstsq(XtX + reg, Xty.ravel(), rcond=None)[0].ravel()
            bias = 0.0
        
        return coef, bias
    
    def reset(self):
        """Reset accumulated statistics for new training"""
        self.accumulated_XtX = None
        self.accumulated_Xty = None
        self.total_samples = 0
        self.iteration = 0


def soft_threshold(x: np.ndarray, threshold: float) -> np.ndarray:
    """
    Soft thresholding operator for L1 regularization.
    S(x, λ) = sign(x) * max(|x| - λ, 0)
    """
    return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)


class ElasticNetProximalAggregator(Aggregator):
    """
    ElasticNet aggregator using proximal gradient descent.
    Combines L1 (sparsity) and L2 (ridge) regularization.
    """
    
    def __init__(self, alpha: float = 1.0, l1_ratio: float = 0.5,
                 learning_rate: float = 0.01, momentum: float = 0.9):
        """
        Initialize ElasticNet aggregator.
        
        Args:
            alpha: Regularization strength
            l1_ratio: L1 vs L2 balance (0=Ridge, 1=Lasso)
            learning_rate: Step size for gradient descent
            momentum: Momentum for parameter updates
        """
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.learning_rate = learning_rate
        self.momentum = momentum
        
        # Derived parameters
        self.l1_reg = alpha * l1_ratio  # L1 penalty weight
        self.l2_reg = alpha * (1 - l1_ratio)  # L2 penalty weight
        
        # State for momentum
        self.velocity_coef = None
        self.velocity_intercept = None
        
    def aggregate(self, node_parameters: Dict[str, Any], 
                  node_weights: Dict[str, float]) -> Dict[str, Any]:
        """
        Aggregate using standard FedAvg for ElasticNet (SGDRegressor).
        No soft-thresholding as the L1 penalty is handled locally.
        """
        from sklearn.linear_model import SGDRegressor
        
        # Average parameters (FedAvg style)
        aggregated_coef = None
        aggregated_intercept = None
        total_weight = sum(node_weights.values())
        
        for node_id, params in node_parameters.items():
            weight = node_weights[node_id] / total_weight
            
            if aggregated_coef is None:
                aggregated_coef = weight * params['coef_']
                aggregated_intercept = weight * params['intercept_']
            else:
                aggregated_coef += weight * params['coef_']
                aggregated_intercept += weight * params['intercept_']
        
        # Apply momentum if available
        if self.velocity_coef is not None:
            aggregated_coef = self.momentum * self.velocity_coef + (1 - self.momentum) * aggregated_coef
            aggregated_intercept = self.momentum * self.velocity_intercept + (1 - self.momentum) * aggregated_intercept
        
        # NO soft thresholding - L1 regularization is handled locally in SGDRegressor
        
        # Update velocity
        self.velocity_coef = aggregated_coef
        self.velocity_intercept = aggregated_intercept
        
        # Create model with SGDRegressor
        model = SGDRegressor(
            penalty='elasticnet',
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
            learning_rate='constant',
            eta0=0.01,
            max_iter=1,
            tol=None,
            shuffle=True,
            warm_start=True,
            random_state=42,
            average=False
        )
        model.coef_ = aggregated_coef
        model.intercept_ = aggregated_intercept[0] if isinstance(aggregated_intercept, np.ndarray) else aggregated_intercept
        
        return {
            'parameters': {
                'coef_': aggregated_coef,
                'intercept_': aggregated_intercept
            },
            'model': model
        }