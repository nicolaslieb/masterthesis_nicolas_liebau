"""
Wrapper for using IterativeRidgeAggregator in Gossip context
"""

from typing import Dict, Any
from federated.core.iterative_ridge_aggregator import IterativeRidgeAggregator


class GossipIterativeRidgeAggregator:
    """
    Adapter to use federated IterativeRidgeAggregator in Gossip learning.
    Gossip calls aggregate() with both statistics and models, but
    IterativeRidgeAggregator only needs statistics.
    """
    
    def __init__(self, 
                 initial_alpha: float = 1.0,
                 min_alpha: float = 0.01,
                 alpha_decay: float = 0.95,
                 momentum: float = 0.3,
                 local_emphasis: float = 0.3,
                 use_gradient_updates: bool = False):
        """Initialize with same parameters as federated version"""
        self.inner_aggregator = IterativeRidgeAggregator(
            initial_alpha=initial_alpha,
            min_alpha=min_alpha,
            alpha_decay=alpha_decay,
            momentum=momentum,
            local_emphasis=local_emphasis,
            use_gradient_updates=use_gradient_updates
        )
    
    def aggregate(self, node_statistics: Dict[str, Any], 
                  node_models: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Gossip-compatible aggregate method.
        
        Args:
            node_statistics: Sufficient statistics from nodes
            node_models: Model parameters (ignored for Ridge)
        
        Returns:
            Aggregated result with model and parameters
        """
        # Call the inner aggregator with just statistics
        # (it doesn't need the models parameter)
        return self.inner_aggregator.aggregate(node_statistics)
    
    def reset(self):
        """Reset aggregator state"""
        if hasattr(self.inner_aggregator, 'reset'):
            self.inner_aggregator.reset()