"""Gossip network"""

import random
import time
from typing import Dict, List, Any, Tuple
import numpy as np
import copy
from sklearn.linear_model import SGDRegressor, ElasticNet
from sklearn.neural_network import MLPRegressor

from .node import GossipNode
from .topology import NetworkTopology
from .aggregators import GossipAggregator
from federated.utils.metrics import aggregate_metrics


class GossipNetwork:
    """Gossip network controller"""
    
    def __init__(self, nodes: Dict[str, GossipNode], topology: NetworkTopology,
                 aggregator: GossipAggregator):
        self.nodes = nodes
        self.topology = topology
        self.aggregator = aggregator
        self.round_history = []
        self.consensus_history = []
        self.best_score = -np.inf
        self.best_models = {}  # best per node
        self.convergence_round = None
        
    def run_round(self, round_num: int, local_epochs: int = 1) -> Dict[str, Any]:
        """Run gossip round"""
        round_start_time = time.time()
        round_comm_cost = 0
        
        # local training
        for node_id, node in self.nodes.items():
            if hasattr(node.model, 'partial_fit'):
                # train by type
                if isinstance(node.model, SGDRegressor):
                    node.train_local_sgd(epochs=local_epochs)
                elif isinstance(node.model, ElasticNet):
                    node.train_local_elasticnet(epochs=local_epochs)
                else:
                    node.train_local_nn(epochs=local_epochs)
            elif isinstance(node.model, ElasticNet):
                # ElasticNet needs fit
                node.train_local_elasticnet(epochs=local_epochs)
        
        # gossip comm (push-pull)
        # collect models
        sent_models = {}
        for node_id, node in self.nodes.items():
            model_package, send_cost = node.send_model()
            sent_models[node_id] = model_package
            round_comm_cost += send_cost * len(node.neighbors)
        
        # receive at nodes
        for node_id, node in self.nodes.items():
            for neighbor_id in node.neighbors:
                if neighbor_id in sent_models:
                    node.receive_model(neighbor_id, sent_models[neighbor_id])
        
        # aggregate
        for node_id, node in self.nodes.items():
            comm_cost = node.aggregate_with_neighbors(self.aggregator)
            round_comm_cost += comm_cost
        
        # evaluate
        node_metrics = {}
        for node_id, node in self.nodes.items():
            metrics = node.evaluate_local()
            node_metrics[node_id] = metrics
        
        # avg metrics
        agg_metrics = aggregate_metrics(node_metrics)
        
        # consensus (param variance)
        all_parameters = {}
        for node_id, node in self.nodes.items():
            params = node.get_model_parameters()
            if params:
                all_parameters[node_id] = params
        
        if all_parameters:
            # Use first node to calculate consensus
            first_node = next(iter(self.nodes.values()))
            consensus = first_node.calculate_consensus(all_parameters)
        else:
            consensus = float('inf')
        
        # Record round information
        round_time = time.time() - round_start_time
        round_info = {
            'round': round_num + 1,
            'avg_mae': agg_metrics['avg_mae'],
            'avg_rmse': agg_metrics['avg_rmse'],
            'avg_r2': agg_metrics['avg_r2'],
            'consensus': consensus,
            'node_metrics': node_metrics,
            'communication_bytes': round_comm_cost,
            'round_time': round_time
        }
        
        self.round_history.append(round_info)
        self.consensus_history.append(consensus)
        
        # Update best models if improved
        if agg_metrics['avg_r2'] > self.best_score:
            self.best_score = agg_metrics['avg_r2']
            self.best_models = {
                node_id: copy.deepcopy(node.model) 
                for node_id, node in self.nodes.items()
            }
        
        return round_info
    
    def check_convergence(self, window_size: int = 5, 
                         min_improvement: float = 0.001,
                         consensus_threshold: float = 0.01) -> bool:
        """Check convergence using R² improvement and consensus"""
        if len(self.round_history) < 2 * window_size:
            return False
        
        # Check R² improvement (same as federated)
        r2_scores = [h['avg_r2'] for h in self.round_history]
        recent_window = r2_scores[-window_size:]
        previous_window = r2_scores[-2*window_size:-window_size]
        
        recent_avg = np.mean(recent_window)
        previous_avg = np.mean(previous_window)
        r2_improvement = recent_avg - previous_avg
        
        # Check consensus
        recent_consensus = np.mean(self.consensus_history[-window_size:])
        
        # Converged if R² not improving AND consensus is low
        return (r2_improvement < min_improvement and 
                recent_consensus < consensus_threshold)