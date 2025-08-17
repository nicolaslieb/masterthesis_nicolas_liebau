"""Gossip experiment config"""

from dataclasses import dataclass
from typing import List, Dict, Any

from federated.experiments.config import ExperimentConfig


@dataclass
class GossipExperimentConfig(ExperimentConfig):
    """Gossip experiment settings"""
    # topology
    k_neighbors: int = 3
    topology_type: str = 'k_regular'  # k_regular, ring, small_world
    
    # gossip params
    momentum: float = 0.5  # 0=full avg, 0.5=half own
    consensus_threshold: float = 0.01
    
    def to_dict(self) -> Dict[str, Any]:
        """To dict"""
        base_dict = super().to_dict()
        base_dict.update({
            'k_neighbors': self.k_neighbors,
            'topology_type': self.topology_type,
            'momentum': self.momentum,
            'consensus_threshold': self.consensus_threshold
        })
        return base_dict