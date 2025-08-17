"""
Neural Network fixes for Federated Learning
This module addresses the catastrophic performance issues in federated neural networks
"""

import numpy as np
from sklearn.neural_network import MLPRegressor
import copy


def create_consistent_nn_model(input_dim: int, random_state: int = 42) -> MLPRegressor:
    """
    Create a neural network model with consistent initialization
    
    Args:
        input_dim: Number of input features
        random_state: Random seed for reproducibility
        
    Returns:
        Initialized MLPRegressor with consistent weights
    """
    # Create model with smaller learning rate for federated setting
    model = MLPRegressor(
        hidden_layer_sizes=(100,),
        learning_rate_init=0.001,
        max_iter=1,
        warm_start=True,
        random_state=random_state,
        solver='adam',  # Use Adam optimizer
        alpha=0.0001,  # L2 regularization
        batch_size='auto',
        early_stopping=False,
        n_iter_no_change=10,
        tol=0.0001  # Small tolerance for convergence
    )
    
    # Initialize with consistent dummy data
    np.random.seed(random_state)
    dummy_X = np.random.randn(10, input_dim)
    dummy_y = np.random.randn(10)
    
    # Fit once to initialize internal structures
    model.partial_fit(dummy_X, dummy_y)
    
    return model


def safe_aggregate_nn_parameters(node_parameters: dict, node_weights: dict) -> dict:
    """
    Safely aggregate neural network parameters with proper averaging
    
    Args:
        node_parameters: Dictionary of node_id -> {'coefs_': [...], 'intercepts_': [...]}
        node_weights: Dictionary of node_id -> weight (based on sample size)
        
    Returns:
        Aggregated parameters dictionary
    """
    if not node_parameters:
        return None
    
    # Normalize weights
    total_weight = sum(node_weights.values())
    normalized_weights = {k: v/total_weight for k, v in node_weights.items()}
    
    # Get structure from first node
    first_params = next(iter(node_parameters.values()))
    n_layers = len(first_params['coefs_'])
    
    # Initialize aggregated parameters
    aggregated_coefs = []
    aggregated_intercepts = []
    
    for layer_idx in range(n_layers):
        # Aggregate weights for this layer
        layer_coef = None
        layer_intercept = None
        
        for node_id, params in node_parameters.items():
            weight = normalized_weights[node_id]
            
            if layer_coef is None:
                # Initialize with zeros of correct shape
                layer_coef = np.zeros_like(params['coefs_'][layer_idx])
                layer_intercept = np.zeros_like(params['intercepts_'][layer_idx])
            
            # Weighted sum
            layer_coef += weight * params['coefs_'][layer_idx]
            layer_intercept += weight * params['intercepts_'][layer_idx]
        
        aggregated_coefs.append(layer_coef)
        aggregated_intercepts.append(layer_intercept)
    
    return {
        'coefs_': aggregated_coefs,
        'intercepts_': aggregated_intercepts
    }


def clip_nn_gradients(model: MLPRegressor, max_norm: float = 1.0):
    """
    Clip gradients to prevent explosion during training
    
    Args:
        model: MLPRegressor model
        max_norm: Maximum gradient norm
    """
    if hasattr(model, '_coef_grads'):
        for grad in model._coef_grads:
            norm = np.linalg.norm(grad)
            if norm > max_norm:
                grad *= max_norm / norm
    
    if hasattr(model, '_intercept_grads'):
        for grad in model._intercept_grads:
            norm = np.linalg.norm(grad)
            if norm > max_norm:
                grad *= max_norm / norm


class ImprovedNNFederatedNode:
    """
    Improved neural network training for federated learning nodes
    """
    
    def __init__(self, base_node):
        """Wrap existing FederatedNode with improved NN training"""
        self.base_node = base_node
        
    def train_local_nn_improved(self, epochs: int = 1, batch_size: int = 32):
        """
        Improved neural network training with better stability
        
        Args:
            epochs: Number of local epochs (should be 1 for federated)
            batch_size: Batch size for training
        """
        model = self.base_node.model
        X_train = self.base_node.X_train_preprocessed
        y_train = self.base_node.y_train.values if hasattr(self.base_node.y_train, 'values') else self.base_node.y_train
        
        n_samples = len(X_train)
        
        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            
            # Mini-batch training
            for start_idx in range(0, n_samples, batch_size):
                batch_indices = indices[start_idx:min(start_idx + batch_size, n_samples)]
                X_batch = X_train[batch_indices]
                y_batch = y_train[batch_indices]
                
                # Train on batch
                model.partial_fit(X_batch, y_batch)
                
                # Optional: clip gradients to prevent explosion
                # clip_nn_gradients(model, max_norm=1.0)
        
        return model


def diagnose_nn_divergence(node_metrics: dict) -> dict:
    """
    Diagnose why neural network is diverging in federated setting
    
    Args:
        node_metrics: Dictionary of node_id -> metrics dict with 'r2', 'mae', 'rmse'
        
    Returns:
        Diagnosis dictionary with issues identified
    """
    diagnosis = {
        'catastrophic_nodes': [],
        'divergent_nodes': [],
        'stable_nodes': [],
        'issues': []
    }
    
    for node_id, metrics in node_metrics.items():
        r2 = metrics.get('r2', -float('inf'))
        
        if r2 < -1.0:
            diagnosis['catastrophic_nodes'].append((node_id, r2))
            diagnosis['issues'].append(f"{node_id}: Catastrophic failure (R²={r2:.4f})")
        elif r2 < 0:
            diagnosis['divergent_nodes'].append((node_id, r2))
            diagnosis['issues'].append(f"{node_id}: Model worse than mean (R²={r2:.4f})")
        else:
            diagnosis['stable_nodes'].append((node_id, r2))
    
    # General recommendations
    if diagnosis['catastrophic_nodes']:
        diagnosis['recommendations'] = [
            "Reduce learning rate significantly (try 0.0001)",
            "Use only 1 local epoch between aggregations",
            "Consider gradient clipping",
            "Check for data distribution differences",
            "Use batch normalization carefully or avoid it"
        ]
    
    return diagnosis