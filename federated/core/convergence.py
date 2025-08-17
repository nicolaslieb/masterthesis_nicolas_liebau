"""Convergence checkers for FL"""

from abc import ABC, abstractmethod
from typing import List
import numpy as np


class ConvergenceChecker(ABC):
    """Base convergence checker"""
    
    @abstractmethod
    def has_converged(self, metrics: List[float]) -> bool:
        """Check convergence"""
        pass


class MovingAverageConvergence(ConvergenceChecker):
    """Moving average convergence check"""
    
    def __init__(self, window_size: int = 5, min_improvement: float = 0.001):
        self.window_size = window_size
        self.min_improvement = min_improvement
    
    def has_converged(self, metrics: List[float]) -> bool:
        """Check if improvement below threshold"""
        if len(metrics) < 2 * self.window_size:
            return False
        
        # moving averages
        recent_window = metrics[-self.window_size:]
        previous_window = metrics[-2*self.window_size:-self.window_size]
        
        recent_avg = np.mean(recent_window)
        previous_avg = np.mean(previous_window)
        
        improvement = recent_avg - previous_avg
        
        return improvement < self.min_improvement