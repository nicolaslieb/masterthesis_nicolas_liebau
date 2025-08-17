"""Cost per TEU-km prediction task configuration"""

from typing import Dict
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from .base_task import FederatedTask, TaskConfig
from ..utils.metrics import calculate_regression_metrics


class CostPerTEUKmTask(FederatedTask):
    """Cost per TEU-km prediction task configuration"""
    
    @classmethod
    def get_default_config(cls) -> TaskConfig:
        return TaskConfig(
            name="cost_per_teu_km_prediction",
            target_column="cost_per_teu_km",
            numerical_features=['hour', 'day_of_week', 'month', 'is_weekend', 'is_holiday', 
                              'origin_lat', 'origin_lon', 'dest_lat', 'dest_lon', 'distance_km', 
                              'transfer_time_hours', 'vehicle_capacity_teu', 'payload_weight_kg', 
                              'total_weight_kg', 'container_teu', 'container_utilization', 
                              'temperature_celsius', 'is_raining', 'wind_speed_kmh', 
                              'congestion_origin', 'congestion_destination', 'holiday_impact_factor', 
                              'is_hazmat', 'is_refrigerated', 'is_fragile', 'priority_level', 
                              'driving_hours_today', 'driving_hours_week', 'needs_rest_break', 'num_legs'],
            categorical_features=['season', 'origin', 'destination', 'origin_type', 'dest_type', 
                                'origin_region', 'dest_region', 'route_type', 'vehicle_class', 
                                'vehicle_emission_class', 'container_type', 'node_specialization'],
            model_configs=[
                {'type': 'ridge', 'name': 'ridge', 'use_exact': True},
                {'type': 'sgd', 'name': 'sgd', 'use_exact': False},
                {'type': 'neural_network', 'name': 'neural_network', 'use_exact': False}
            ],
            local_epochs_options=[1, 3, 5],
            global_rounds_options=[50, 100]
        )
        
    def create_preprocessor(self):
        """Create cost per TEU-km specific preprocessor"""
        numerical_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(
            drop='first', 
            sparse_output=False, 
            handle_unknown='ignore'
        )
        
        return ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.config.numerical_features),
                ('cat', categorical_transformer, self.config.categorical_features)
            ])
    
    def evaluate_predictions(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate cost per TEU-km specific metrics"""
        metrics = calculate_regression_metrics(y_true, y_pred)
        
        # Add business-specific metrics
        # Cost per TEU-km should typically be positive
        metrics['negative_predictions'] = np.sum(y_pred < 0) / len(y_pred) * 100
        
        # Calculate percentiles for business insights
        metrics['p10'] = np.percentile(y_pred, 10)
        metrics['p50'] = np.percentile(y_pred, 50)
        metrics['p90'] = np.percentile(y_pred, 90)
        
        return metrics