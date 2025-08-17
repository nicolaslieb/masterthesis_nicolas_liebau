"""Experiment configuration management"""

from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class ExperimentConfig:
    """Configuration for federated learning experiments"""
    data_path: str = './data/data_generation/datasets'  # Changed from '../data/...'
    results_path: str = './results/federated'  # Changed from '../results/...'
    n_nodes: int = 6
    test_size: float = 0.2
    random_seed: int = 42
    convergence_window: int = 5
    convergence_threshold: float = 0.001
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'data_path': self.data_path,
            'results_path': self.results_path,
            'n_nodes': self.n_nodes,
            'test_size': self.test_size,
            'random_seed': self.random_seed,
            'convergence_window': self.convergence_window,
            'convergence_threshold': self.convergence_threshold
        }