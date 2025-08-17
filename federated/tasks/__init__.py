"""Task-specific configurations for federated learning"""

from .base_task import FederatedTask, TaskConfig
from .eta_task import ETATask
from .cost_per_teu_km_task import CostPerTEUKmTask
from .asset_utilization_task import AssetUtilizationTask

__all__ = ['FederatedTask', 'TaskConfig', 'ETATask', 
           'CostPerTEUKmTask', 'AssetUtilizationTask']