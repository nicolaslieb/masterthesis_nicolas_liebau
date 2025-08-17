"""Gossip Learning Package for Transportation Prediction Tasks"""

__version__ = "1.0.0"

from .core.node import GossipNode
from .core.network import GossipNetwork
from .experiments.runner import GossipExperimentRunner

__all__ = ['GossipNode', 'GossipNetwork', 'GossipExperimentRunner']