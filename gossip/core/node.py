"""Gossip node"""

import copy
import pickle
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDRegressor, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor

from federated.core.node import FederatedNode


class GossipNode(FederatedNode):
    # gossip protocol node
    
    def __init__(self, node_id: str, data: pd.DataFrame, target: str = 'eta_hours',
                 use_iterative_consensus: bool = True, consensus_momentum: float = 0.5):
        super().__init__(node_id, data, target)
        self.neighbors: List[str] = []
        self.received_models: Dict[str, Any] = {}
        self.consensus_history: List[float] = []
        
        # iterative consensus config
        self.use_iterative_consensus = use_iterative_consensus
        self.consensus_momentum = consensus_momentum
        
        # inherits personalization from FederatedNode
        
        # sufficient stats for consensus
        self.consensus_XtX = None
        self.consensus_Xty = None
        self.consensus_n_samples = 0
        self.consensus_iteration = 0
        self.consensus_error_history = []
        self.parameter_history = []
        
    def set_neighbors(self, neighbors: List[str]) -> None:
        # neighbor topology
        self.neighbors = neighbors
        
    def send_model(self) -> Tuple[Dict[str, Any], int]:
        # prep model package for gossip exchange
        package = {
            'data_size': len(self.X_train),
            'sender_id': self.node_id
        }
        
        # ridge: sufficient statistics
        if hasattr(self, 'use_exact_aggregation') and self.use_exact_aggregation:
            package['statistics'] = self.get_sufficient_statistics()
        else:
            # SGD/NN: model params
            model_params = self.get_model_parameters()
            if model_params is not None:
                package['parameters'] = model_params
            
        return package, len(pickle.dumps(package))

    def receive_model(self, neighbor_id: str, model_package: Dict[str, Any]) -> None:
        # store received model
        self.received_models[neighbor_id] = model_package
    
    def aggregate_with_neighbors(self, aggregator) -> int:
        # consensus aggregation step
        if not self.received_models:
            return 0
            
        # exact agg check
        use_exact = hasattr(self, 'use_exact_aggregation') and self.use_exact_aggregation
        
        if use_exact:
            # sufficient stat aggregation
            all_stats = {self.node_id: self.get_sufficient_statistics()}
            for neighbor_id, package in self.received_models.items():
                if 'statistics' in package:
                    all_stats[neighbor_id] = package['statistics']
            
            # data-weighted avg
            all_models = {self.node_id: {'data_size': len(self.X_train)}}
            for neighbor_id, package in self.received_models.items():
                all_models[neighbor_id] = {'data_size': package.get('data_size', 1)}
            
            # merge stats
            aggregated = aggregator.aggregate(all_stats, all_models)
            
            # apply aggregated model
            if 'model' in aggregated:
                self.model = copy.deepcopy(aggregated['model'])
            else:
                self.set_model_parameters(aggregated['parameters'])
        else:
            # parameter-based consensus
            all_models = {self.node_id: {
                'parameters': self.get_model_parameters(),
                'data_size': len(self.X_train)
            }}
            
            # collect neighbor params
            for neighbor_id, package in self.received_models.items():
                if 'parameters' in package:  # Check if parameters exist
                    all_models[neighbor_id] = {
                        'parameters': package['parameters'],
                        'data_size': package.get('data_size', 1)
                    }
            
            # Extract parameters and weights
            model_params = {k: v['parameters'] for k, v in all_models.items() if v['parameters'] is not None}
            model_weights = {k: v['data_size'] for k, v in all_models.items() if k in model_params}
            
            if model_params:
                aggregated_params = aggregator.aggregate(model_params, model_weights)
                self.set_model_parameters(aggregated_params)
        
        # Calculate communication cost (receiving models)
        comm_cost = sum(len(pickle.dumps(pkg)) for pkg in self.received_models.values())
        
        # Clear received models for next round
        self.received_models.clear()
        
        return comm_cost

    def calculate_consensus(self, all_node_parameters: Dict[str, Any]) -> float:
        """Calculate consensus (parameter variance) with all other nodes"""
        if not all_node_parameters:
            return 0.0
            
        # Get parameter type
        first_params = next(iter(all_node_parameters.values()))
        
        if 'coef_' in first_params:
            # Linear models
            all_coefs = [params['coef_'] for params in all_node_parameters.values()]
            coef_variance = np.var(np.stack(all_coefs), axis=0).mean()
            
            all_intercepts = [params['intercept_'] for params in all_node_parameters.values()]
            intercept_variance = np.var(all_intercepts)
            
            return float(coef_variance + intercept_variance)
            
        elif 'coefs_' in first_params:
            # Neural networks
            total_variance = 0.0
            n_params = 0
            
            for layer_idx in range(len(first_params['coefs_'])):
                layer_coefs = [params['coefs_'][layer_idx] for params in all_node_parameters.values()]
                layer_variance = np.var(np.stack(layer_coefs), axis=0).mean()
                total_variance += layer_variance
                n_params += 1
                
                layer_intercepts = [params['intercepts_'][layer_idx] for params in all_node_parameters.values()]
                intercept_variance = np.var(np.stack(layer_intercepts), axis=0).mean()
                total_variance += intercept_variance
                n_params += 1
            
            return float(total_variance / n_params)
        
        return 0.0
    
    # Iterative consensus methods for linear/ridge models
    def initialize_consensus_state(self):
        """Initialize consensus state with local sufficient statistics"""
        if self.use_iterative_consensus:
            local_stats = self.get_sufficient_statistics()
            self.consensus_XtX = local_stats['XtX'].copy()
            self.consensus_Xty = local_stats['Xty'].copy()
            self.consensus_n_samples = local_stats['n_samples']
            self.consensus_iteration = 0
    
    def send_consensus_data(self) -> Tuple[Dict[str, Any], int]:
        """Send consensus data to neighbors for iterative consensus"""
        package = {
            'sender_id': self.node_id,
            'iteration': self.consensus_iteration
        }
        
        if self.use_iterative_consensus and self.consensus_XtX is not None:
            package['consensus_stats'] = {
                'XtX': self.consensus_XtX,
                'Xty': self.consensus_Xty,
                'n_samples': self.consensus_n_samples
            }
        else:
            package['statistics'] = self.get_sufficient_statistics()
        
        package['data_size'] = len(self.X_train) if hasattr(self, 'X_train') and self.X_train is not None else 1
        
        return package, len(pickle.dumps(package))
    
    def update_consensus_state(self, neighbor_packages: Dict[str, Any]):
        """Update consensus state using average consensus protocol"""
        if not self.use_iterative_consensus or not neighbor_packages:
            return
        
        if self.consensus_XtX is None:
            self.initialize_consensus_state()
        
        # Collect neighbor consensus states
        neighbor_XtX_list = []
        neighbor_Xty_list = []
        neighbor_samples_list = []
        
        for package in neighbor_packages.values():
            if 'consensus_stats' in package:
                stats = package['consensus_stats']
                neighbor_XtX_list.append(stats['XtX'])
                neighbor_Xty_list.append(stats['Xty'])
                neighbor_samples_list.append(stats['n_samples'])
            elif 'statistics' in package:
                stats = package['statistics']
                neighbor_XtX_list.append(stats['XtX'])
                neighbor_Xty_list.append(stats['Xty'])
                neighbor_samples_list.append(stats['n_samples'])
        
        if neighbor_XtX_list:
            # Average consensus update
            n_neighbors = len(neighbor_XtX_list)
            weight_self = self.consensus_momentum
            weight_neighbors = (1 - self.consensus_momentum) / n_neighbors
            
            # Update XtX
            new_XtX = weight_self * self.consensus_XtX
            for neighbor_XtX in neighbor_XtX_list:
                new_XtX += weight_neighbors * neighbor_XtX
            
            # Update Xty
            new_Xty = weight_self * self.consensus_Xty
            for neighbor_Xty in neighbor_Xty_list:
                new_Xty += weight_neighbors * neighbor_Xty
            
            # Update sample count
            new_n_samples = weight_self * self.consensus_n_samples
            for neighbor_samples in neighbor_samples_list:
                new_n_samples += weight_neighbors * neighbor_samples
            
            # Track consensus error
            if self.consensus_iteration > 0:
                XtX_change = np.linalg.norm(new_XtX - self.consensus_XtX, 'fro')
                Xty_change = np.linalg.norm(new_Xty - self.consensus_Xty)
                consensus_error = XtX_change + Xty_change
                self.consensus_error_history.append(consensus_error)
            
            # Update state
            self.consensus_XtX = new_XtX
            self.consensus_Xty = new_Xty
            self.consensus_n_samples = new_n_samples
            self.consensus_iteration += 1
    
    def solve_from_consensus(self, model_type: str = 'linear', alpha: float = 0.0):
        """Solve for model parameters using consensus statistics"""
        if self.consensus_XtX is None or self.consensus_Xty is None:
            return None
        
        # Check for bias term based on the target
        has_bias = self.target == 'eta_hours'
        
        if has_bias:
            # Version with bias (ETA)
            eps = 1e-6
            reg_alpha = alpha if model_type == 'ridge' else eps
            
            # Regularization matrix
            reg = reg_alpha * np.eye(self.consensus_XtX.shape[0], dtype=np.float64)
            reg[-1, -1] = 0.0  # Don't regularize bias
            
            # Solve
            A = self.consensus_XtX + reg
            try:
                w = np.linalg.solve(A, self.consensus_Xty).ravel()
            except np.linalg.LinAlgError:
                w = np.linalg.lstsq(A, self.consensus_Xty, rcond=None)[0].ravel()
            
            coef = w[:-1]
            bias = w[-1]
        else:
            # Version without bias (Fuel/Handling)
            if model_type == 'ridge':
                reg = alpha * np.eye(self.consensus_XtX.shape[0])
                coef = np.linalg.solve(self.consensus_XtX + reg, self.consensus_Xty).ravel()
            else:
                # Add small regularization for numerical stability
                eps = 1e-8
                reg = eps * np.eye(self.consensus_XtX.shape[0])
                try:
                    coef = np.linalg.solve(self.consensus_XtX + reg, self.consensus_Xty).ravel()
                except np.linalg.LinAlgError:
                    coef = np.linalg.lstsq(self.consensus_XtX + reg, self.consensus_Xty, rcond=None)[0].ravel()
            bias = 0.0
        
        # Create and update model
        if model_type == 'ridge':
            self.model = Ridge(alpha=alpha)
        else:
            self.model = LinearRegression()
        
        self.model.coef_ = coef
        self.model.intercept_ = bias
        
        # Track parameter history
        self.parameter_history.append({
            'iteration': self.consensus_iteration,
            'coef': coef.copy(),
            'intercept': bias
        })
        
        return self.model
    
    def has_consensus_converged(self, threshold: float = 1e-6) -> bool:
        """Check if consensus has converged"""
        if len(self.consensus_error_history) < 2:
            return False
        
        recent_errors = self.consensus_error_history[-5:]
        avg_error = np.mean(recent_errors)
        
        return avg_error < threshold
    
    def reset_consensus(self):
        """Reset consensus state for new training"""
        self.consensus_XtX = None
        self.consensus_Xty = None
        self.consensus_n_samples = 0
        self.consensus_iteration = 0
        self.consensus_error_history = []
        self.parameter_history = []