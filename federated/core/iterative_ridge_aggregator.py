"""
Iterative Ridge Aggregator that solves the immediate convergence problem
"""

import numpy as np
from typing import Dict, Any, Optional
from sklearn.linear_model import Ridge
from .aggregators import Aggregator


class IterativeRidgeAggregator(Aggregator):
    """
    Iterative Ridge aggregator that gradually refines the solution
    instead of converging immediately to the global optimum.
    
    Key innovations:
    1. Momentum-based updates to blend old and new solutions
    2. Adaptive regularization that decreases over rounds
    3. Local emphasis weighting to preserve node-specific patterns
    4. Gradient-based updates instead of direct solving
    """
    
    def __init__(self, 
                 initial_alpha: float = 1.0,
                 min_alpha: float = 0.01,
                 alpha_decay: float = 0.95,
                 momentum: float = 0.7,
                 local_emphasis: float = 0.3,
                 use_gradient_updates: bool = True):
        """
        Initialize iterative Ridge aggregator
        
        Args:
            initial_alpha: Starting regularization strength
            min_alpha: Minimum regularization (prevents overfitting)
            alpha_decay: How fast alpha decreases per round
            momentum: Weight for previous solution (0=ignore, 1=keep)
            local_emphasis: Weight for local vs global solution
            use_gradient_updates: Use gradient-based updates instead of full solve
        """
        self.alpha = initial_alpha
        self.min_alpha = min_alpha
        self.alpha_decay = alpha_decay
        self.momentum = momentum
        self.local_emphasis = local_emphasis
        self.use_gradient_updates = use_gradient_updates
        
        # State tracking
        self.previous_solution = None
        self.round_counter = 0
        self.accumulated_XtX = None
        self.accumulated_Xty = None
        self.accumulated_samples = 0
        
    def reset(self):
        """Reset aggregator state for new training"""
        self.previous_solution = None
        self.round_counter = 0
        self.accumulated_XtX = None
        self.accumulated_Xty = None
        self.accumulated_samples = 0
        self.alpha = self.alpha * (self.alpha_decay ** (-self.round_counter))  # Reset alpha
        
    def update_alpha(self):
        """Adaptively decrease regularization over rounds"""
        self.alpha = max(self.min_alpha, self.alpha * self.alpha_decay)
        
    def aggregate(self, node_statistics: Dict[str, Any], 
                  node_weights: Dict[str, float] = None) -> Dict[str, Any]:
        """
        Iteratively aggregate Ridge solutions with momentum and adaptation
        """
        self.round_counter += 1
        self.update_alpha()
        
        # Collect current round statistics
        round_XtX = None
        round_Xty = None
        round_samples = 0
        
        for stats in node_statistics.values():
            if round_XtX is None:
                round_XtX = stats['XtX'].copy()
                round_Xty = stats['Xty'].copy()
            else:
                round_XtX += stats['XtX']
                round_Xty += stats['Xty']
            round_samples += stats['n_samples']
        
        # Blend with accumulated statistics (moving average)
        if self.accumulated_XtX is None:
            self.accumulated_XtX = round_XtX
            self.accumulated_Xty = round_Xty
            self.accumulated_samples = round_samples
        else:
            # Exponential moving average of statistics
            blend_factor = 0.3  # How much weight to give new data
            self.accumulated_XtX = (1 - blend_factor) * self.accumulated_XtX + blend_factor * round_XtX
            self.accumulated_Xty = (1 - blend_factor) * self.accumulated_Xty + blend_factor * round_Xty
            self.accumulated_samples = (1 - blend_factor) * self.accumulated_samples + blend_factor * round_samples
        
        # Check for bias term using n_features
        n_features = next(iter(node_statistics.values())).get('n_features', None)
        if n_features is not None:
            has_bias = self.accumulated_XtX.shape[0] > n_features
        else:
            has_bias = self.accumulated_XtX.shape[0] > self.accumulated_Xty.shape[0]
        
        if self.use_gradient_updates and self.previous_solution is not None:
            # Gradient-based update (more gradual)
            solution = self._gradient_update(
                self.accumulated_XtX, 
                self.accumulated_Xty, 
                self.previous_solution,
                has_bias
            )
        else:
            # Direct solve (but with momentum blending)
            solution = self._direct_solve(
                self.accumulated_XtX,
                self.accumulated_Xty,
                has_bias
            )
        
        # Apply momentum to blend with previous solution
        if self.previous_solution is not None:
            solution = self.momentum * self.previous_solution + (1 - self.momentum) * solution
        
        # Store for next round
        self.previous_solution = solution.copy()
        
        # Extract coefficients and bias
        if has_bias:
            coef = solution[:-1]
            bias = solution[-1]
        else:
            coef = solution
            bias = 0.0
        
        # Create model
        model = Ridge(alpha=self.alpha)
        model.coef_ = coef
        model.intercept_ = bias
        
        return {
            'parameters': {
                'coef_': coef,
                'intercept_': np.array([bias], dtype=np.float64)
            },
            'model': model,
            'round': self.round_counter,
            'alpha': self.alpha
        }
    
    def _direct_solve(self, XtX: np.ndarray, Xty: np.ndarray, has_bias: bool) -> np.ndarray:
        """Direct solution with regularization"""
        # Build regularizer
        reg = self.alpha * np.eye(XtX.shape[0], dtype=np.float64)
        if has_bias:
            reg[-1, -1] = 0.0  # Don't regularize bias
        
        # Solve
        A = XtX + reg
        try:
            solution = np.linalg.solve(A, Xty).ravel()
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(A, Xty, rcond=None)[0].ravel()
        
        return solution
    
    def _gradient_update(self, XtX: np.ndarray, Xty: np.ndarray, 
                        current_solution: np.ndarray, has_bias: bool) -> np.ndarray:
        """
        Gradient-based update for more gradual convergence
        """
        # Compute gradient of Ridge objective
        # ∇L = X^T X w - X^T y + α w (excluding bias from regularization)
        
        reg_term = self.alpha * current_solution.copy()
        if has_bias:
            reg_term[-1] = 0  # Don't regularize bias
        
        gradient = XtX @ current_solution.reshape(-1, 1) - Xty + reg_term.reshape(-1, 1)
        
        # Adaptive learning rate based on gradient magnitude
        grad_norm = np.linalg.norm(gradient)
        learning_rate = min(0.01, 1.0 / (1.0 + grad_norm))
        
        # Update solution
        new_solution = current_solution - learning_rate * gradient.ravel()
        
        return new_solution


class AdaptiveRidgeAggregator(Aggregator):
    """
    Alternative approach: Use different regularization per node
    based on their data quality and size
    """
    
    def __init__(self, base_alpha: float = 1.0):
        self.base_alpha = base_alpha
        self.node_history = {}  # Track each node's performance
        
    def aggregate(self, node_statistics: Dict[str, Any],
                  node_weights: Dict[str, float] = None) -> Dict[str, Any]:
        """
        Aggregate with node-specific regularization
        """
        # Calculate node-specific alphas based on data size
        node_alphas = {}
        total_samples = sum(stats['n_samples'] for stats in node_statistics.values())
        
        for node_id, stats in node_statistics.items():
            # Nodes with more data get less regularization
            data_ratio = stats['n_samples'] / total_samples
            node_alphas[node_id] = self.base_alpha * (1.0 - 0.5 * data_ratio)
        
        # Weighted aggregation of individual Ridge solutions
        weighted_coef = None
        weighted_bias = 0
        total_weight = 0
        
        for node_id, stats in node_statistics.items():
            # Solve Ridge for this node's statistics
            alpha = node_alphas[node_id]
            XtX = stats['XtX']
            Xty = stats['Xty']
            n_samples = stats['n_samples']
            
            # Check for bias using n_features
            n_features = stats.get('n_features', None)
            if n_features is not None:
                has_bias = XtX.shape[0] > n_features
            else:
                has_bias = XtX.shape[0] > Xty.shape[0]
            
            # Build regularizer
            reg = alpha * np.eye(XtX.shape[0], dtype=np.float64)
            if has_bias:
                reg[-1, -1] = 0.0
            
            # Solve
            A = XtX + reg
            try:
                w = np.linalg.solve(A, Xty).ravel()
            except:
                w = np.linalg.lstsq(A, Xty, rcond=None)[0].ravel()
            
            # Extract coef and bias
            if has_bias:
                node_coef = w[:-1]
                node_bias = w[-1]
            else:
                node_coef = w
                node_bias = 0
            
            # Weight by number of samples
            weight = n_samples
            
            if weighted_coef is None:
                weighted_coef = weight * node_coef
                weighted_bias = weight * node_bias
            else:
                weighted_coef += weight * node_coef
                weighted_bias += weight * node_bias
            
            total_weight += weight
        
        # Normalize
        final_coef = weighted_coef / total_weight
        final_bias = weighted_bias / total_weight
        
        # Create model
        model = Ridge(alpha=self.base_alpha)
        model.coef_ = final_coef
        model.intercept_ = final_bias
        
        return {
            'parameters': {
                'coef_': final_coef,
                'intercept_': np.array([final_bias], dtype=np.float64)
            },
            'model': model
        }