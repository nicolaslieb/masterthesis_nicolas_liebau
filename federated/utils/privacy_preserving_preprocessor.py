"""Privacy-preserving preprocessor for FL"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from typing import List, Dict, Optional


class PrivacyPreservingPreprocessor:
    # schema-based preprocessing for FL privacy
    
    def __init__(self, 
                 numerical_features: List[str],
                 categorical_features: List[str],
                 categorical_schemas: Optional[Dict[str, List[str]]] = None):
        """Init with feature lists and schemas"""
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.categorical_schemas = categorical_schemas or self._get_default_schemas()
        self.preprocessor = None
        self.feature_dimension = None
        
    def _get_default_schemas(self) -> Dict[str, List[str]]:
        """Get default schemas (agreed upon by all nodes)"""
        return {
            'season': ['winter', 'spring', 'summer', 'autumn'],
            'origin': [
                'Porto de Sines', 'Porto de Lisboa', 'Porto de Setúbal',
                'Porto de Leixões', 'Terminal Ferroviário de Bobadela',
                'Terminal Ferroviário de Entroncamento', 'Terminal Rodoviário de Lisboa',
                'Terminal Rodoviário de Porto', 'Terminal Intermodal de Sines',
                'Centro de Distribuição de Lisboa', 'Centro de Distribuição de Porto',
                'Centro de Distribuição de Faro', 'Centro de Distribuição de Coimbra',
                'Centro de Distribuição de Braga'
            ],
            'destination': [
                'Porto de Sines', 'Porto de Lisboa', 'Porto de Setúbal',
                'Porto de Leixões', 'Terminal Ferroviário de Bobadela',
                'Terminal Ferroviário de Entroncamento', 'Terminal Rodoviário de Lisboa',
                'Terminal Rodoviário de Porto', 'Terminal Intermodal de Sines',
                'Centro de Distribuição de Lisboa', 'Centro de Distribuição de Porto',
                'Centro de Distribuição de Faro', 'Centro de Distribuição de Coimbra',
                'Centro de Distribuição de Braga'
            ],
            'origin_type': ['port', 'rail_terminal', 'road_terminal', 'intermodal', 'distribution_center'],
            'dest_type': ['port', 'rail_terminal', 'road_terminal', 'intermodal', 'distribution_center'],
            'origin_region': ['Norte', 'Centro', 'Lisboa', 'Alentejo', 'Algarve'],
            'dest_region': ['Norte', 'Centro', 'Lisboa', 'Alentejo', 'Algarve'],
            'route_type': ['maritime', 'rail', 'road'],
            'vehicle_class': [
                'Container Ship', 'Bulk Carrier', 'RoRo Vessel', 'Tanker',
                'Electric Locomotive', 'Diesel Locomotive',
                'Heavy Truck', 'Light Truck', 'Electric Truck', 'Hybrid Truck'
            ],
            'vehicle_emission_class': ['Euro 3', 'Euro 4', 'Euro 5', 'Euro 6', 'Electric', 'Hybrid'],
            'container_type': ['20ft Standard', '40ft Standard', '40ft High Cube', 'Refrigerated', 'Tank', 'Open Top'],
            'node_specialization': [
                'maritime_hub', 'rail_hub', 'road_hub', 'intermodal_hub',
                'distribution_hub', 'agricultural_hub'
            ]
        }
    
    def fit(self, X: pd.DataFrame):
        """
        Fit the preprocessor on local data only.
        Uses predefined categories to ensure consistent dimensions.
        """
        # Create OneHotEncoder with predefined categories
        categorical_transformer = OneHotEncoder(
            categories=[self.categorical_schemas[col] for col in self.categorical_features],
            drop='first',
            sparse_output=False,
            handle_unknown='ignore'  # Important: ignore unknown categories
        )
        
        # Create the column transformer
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ]
        )
        
        # Fit on local data
        self.preprocessor.fit(X[self.numerical_features + self.categorical_features])
        
        # Calculate feature dimension
        dummy_transformed = self.preprocessor.transform(X[self.numerical_features + self.categorical_features][:1])
        self.feature_dimension = dummy_transformed.shape[1]
        
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform features using fitted preprocessor"""
        if self.preprocessor is None:
            raise ValueError("Preprocessor must be fitted before transform")
        return self.preprocessor.transform(X[self.numerical_features + self.categorical_features])
    
    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fit and transform in one step"""
        self.fit(X)
        return self.transform(X)


class AlignedPreprocessor:
    """
    Alternative approach: Each node fits locally but aligns to maximum dimension.
    This ensures all nodes have the same model dimension without sharing data.
    """
    
    def __init__(self,
                 numerical_features: List[str],
                 categorical_features: List[str],
                 target_dimension: int = 89):
        """
        Initialize with target dimension for alignment.
        
        Args:
            numerical_features: List of numerical feature names
            categorical_features: List of categorical feature names
            target_dimension: Target dimension to align all nodes to
        """
        self.numerical_features = numerical_features
        self.categorical_features = categorical_features
        self.target_dimension = target_dimension
        self.preprocessor = None
        self.actual_dimension = None
        
    def fit(self, X: pd.DataFrame):
        """Fit preprocessor on local data"""
        # Standard preprocessing
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), self.numerical_features),
                ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), 
                 self.categorical_features)
            ]
        )
        
        # Fit on local data
        self.preprocessor.fit(X[self.numerical_features + self.categorical_features])
        
        # Get actual dimension
        dummy_transformed = self.preprocessor.transform(X[self.numerical_features + self.categorical_features][:1])
        self.actual_dimension = dummy_transformed.shape[1]
        
        return self
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform and align to target dimension"""
        if self.preprocessor is None:
            raise ValueError("Preprocessor must be fitted before transform")
        
        # Transform with local preprocessor
        X_transformed = self.preprocessor.transform(X[self.numerical_features + self.categorical_features])
        
        # Align to target dimension
        if self.actual_dimension < self.target_dimension:
            # Pad with zeros if needed
            padding = self.target_dimension - self.actual_dimension
            X_transformed = np.hstack([
                X_transformed,
                np.zeros((X_transformed.shape[0], padding))
            ])
        elif self.actual_dimension > self.target_dimension:
            # Truncate if needed (shouldn't happen with proper setup)
            X_transformed = X_transformed[:, :self.target_dimension]
        
        return X_transformed
    
    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fit and transform in one step"""
        self.fit(X)
        return self.transform(X)