"""Base task classes for FL"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any
from dataclasses import dataclass
import numpy as np


@dataclass
class TaskConfig:
    """Task configuration"""
    name: str
    target_column: str
    numerical_features: List[str]
    categorical_features: List[str]
    model_configs: List[Dict[str, Any]]
    local_epochs_options: List[int] = None
    global_rounds_options: List[int] = None
    
    def __post_init__(self):
        if self.local_epochs_options is None:
            self.local_epochs_options = [1, 3, 5]
        if self.global_rounds_options is None:
            self.global_rounds_options = [50, 100]


class FederatedTask(ABC):
    """Base FL task"""
    
    def __init__(self, config: TaskConfig):
        self.config = config
        
    @classmethod
    @abstractmethod
    def get_default_config(cls) -> TaskConfig:
        """Get default config"""
        pass
        
    @abstractmethod
    def create_preprocessor(self):
        """Create preprocessor"""
        pass
        
    @abstractmethod
    def evaluate_predictions(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate metrics"""
        pass