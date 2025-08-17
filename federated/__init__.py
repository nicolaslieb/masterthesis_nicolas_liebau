"""Federated Learning Package for Transportation Prediction Tasks"""

__version__ = "1.0.0"

from .core.node import FederatedNode
from .core.server import FederatedServer
from .experiments.runner import FederatedExperimentRunner

__all__ = ['FederatedNode', 'FederatedServer', 'FederatedExperimentRunner']