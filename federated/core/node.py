"""FL Node"""

import copy
import pickle
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '../../baseline'))
from temporal_split_utils import create_temporal_split, validate_temporal_splits
from sklearn.linear_model import SGDRegressor, LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor


class FederatedNode:
    # federated learning client node
    
    def __init__(self, node_id: str, data: pd.DataFrame, target: str = 'eta_hours'):
        self.node_id = node_id
        self.data = data
        self.target = target
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_preprocessed = None
        self.X_test_preprocessed = None
        self.y_scaler = None
        self.preprocessor = None
        self.local_history = []
        # personalization
        self.personalized_layers = {}
        self.use_personalization = False
        
    def prepare_data(self, numerical_features: List[str], 
                     categorical_features: List[str], 
                     test_size: float = 0.2) -> None:
        # temporal train/test split
        # 80/20 temporal
        train_ratio = 1.0 - test_size
        train_df, test_df = create_temporal_split(
            self.data, 
            train_ratio=train_ratio,
            timestamp_col='timestamp',
            verbose=False
        )
        
        # split validation
        validation_results = validate_temporal_splits(train_df, test_df)
        if not validation_results['is_valid']:
            print(f"  WARNING: Invalid temporal split for {self.node_id}:")
            for warning in validation_results['warnings']:
                print(f"    - {warning}")
        
        # features & target
        self.X_train = train_df[numerical_features + categorical_features]
        self.X_test = test_df[numerical_features + categorical_features]
        self.y_train = train_df[self.target]
        self.y_test = test_df[self.target]
        
        # reindex
        self.X_train = self.X_train.reset_index(drop=True)
        self.X_test = self.X_test.reset_index(drop=True)
        self.y_train = self.y_train.reset_index(drop=True)
        self.y_test = self.y_test.reset_index(drop=True)
        
        print(f"  {self.node_id}: {len(self.X_train)} train, {len(self.X_test)} test samples")
        
    def set_preprocessor(self, preprocessor) -> None:
        # assign preprocessor
        self.preprocessor = preprocessor
        
    def preprocess_data(self) -> None:
        # transform features
        # fit if needed
        if hasattr(self.preprocessor, 'fit') and hasattr(self.preprocessor, 'preprocessor'):
            if self.preprocessor.preprocessor is None:
                # local fit
                self.preprocessor.fit(self.X_train)
        
        self.X_train_preprocessed = self.preprocessor.transform(self.X_train)
        self.X_test_preprocessed = self.preprocessor.transform(self.X_test)
        
        # shape debug
        print(f"  {self.node_id} preprocessed shape: {self.X_train_preprocessed.shape}")
        
    def set_model(self, model) -> None:
        # assign model copy
        self.model = copy.deepcopy(model)
    
    def save_personalized_layers(self) -> None:
        # store personalized params
        if isinstance(self.model, (LinearRegression, Ridge, SGDRegressor)):
            # 10% personalization
            # fitted check
            if not hasattr(self.model, 'coef_'):
                # skip unfitted
                return
            n_features = len(self.model.coef_)
            n_personal = max(1, n_features // 10)  # Keep 10% personal
            self.personalized_layers = {
                'coef_personal': self.model.coef_[-n_personal:].copy(),
                'coef_indices': list(range(n_features - n_personal, n_features))
            }
        elif isinstance(self.model, MLPRegressor):
            # NN: full last layer personal
            # NN fitted check
            if not hasattr(self.model, 'coefs_'):
                # skip unfitted
                return
            self.personalized_layers = {
                'last_layer_weights': self.model.coefs_[-1].copy(),
                'last_layer_bias': self.model.intercepts_[-1].copy()
            }
        
    def get_model_parameters(self) -> Optional[Dict[str, Any]]:
        # extract params for aggregation
        if not self.use_personalization:
            # non-personalized: share all
            if isinstance(self.model, (SGDRegressor, LinearRegression, Ridge)):
                return {
                    'coef_': self.model.coef_.copy(),
                    'intercept_': np.array([self.model.intercept_])
                }
            elif isinstance(self.model, MLPRegressor):
                return {
                    'coefs_': [coef.copy() for coef in self.model.coefs_],
                    'intercepts_': [intercept.copy() for intercept in self.model.intercepts_]
                }
        else:
            # personalized: partial sharing
            if isinstance(self.model, (SGDRegressor, LinearRegression, Ridge)):
                shared_coef = self.model.coef_.copy()
                if 'coef_indices' in self.personalized_layers:
                    # mask personal weights
                    for idx in self.personalized_layers['coef_indices']:
                        shared_coef[idx] = 0
                return {
                    'coef_': shared_coef,
                    'intercept_': np.array([self.model.intercept_])
                }
            elif isinstance(self.model, MLPRegressor):
                # exclude last layer
                return {
                    'coefs_': [coef.copy() for coef in self.model.coefs_[:-1]],
                    'intercepts_': [intercept.copy() for intercept in self.model.intercepts_[:-1]]
                }
        return None
    
    def set_model_parameters(self, parameters: Dict[str, Any]) -> None:
        """Set model parameters from aggregated values (preserving personalized layers)"""
        if not self.use_personalization:
            # Original behavior - replace everything
            if isinstance(self.model, (SGDRegressor, LinearRegression, Ridge)):
                self.model.coef_ = parameters['coef_'].copy()
                self.model.intercept_ = parameters['intercept_'][0]
            elif isinstance(self.model, MLPRegressor):
                self.model.coefs_ = [coef.copy() for coef in parameters['coefs_']]
                self.model.intercepts_ = [intercept.copy() for intercept in parameters['intercepts_']]
            return
        
        # Merge shared parameters with personalized ones
        if isinstance(self.model, (SGDRegressor, LinearRegression, Ridge)):
            new_coef = parameters['coef_'].copy()
            # Restore personalized weights
            if 'coef_personal' in self.personalized_layers:
                for i, idx in enumerate(self.personalized_layers['coef_indices']):
                    new_coef[idx] = self.personalized_layers['coef_personal'][i]
            self.model.coef_ = new_coef
            self.model.intercept_ = parameters['intercept_'][0]
        elif isinstance(self.model, MLPRegressor):
            # Update only shared layers
            for i, (coef, intercept) in enumerate(zip(parameters['coefs_'], parameters['intercepts_'])):
                self.model.coefs_[i] = coef.copy()
                self.model.intercepts_[i] = intercept.copy()
            # Keep last layer personalized
            if 'last_layer_weights' in self.personalized_layers:
                self.model.coefs_[-1] = self.personalized_layers['last_layer_weights']
                self.model.intercepts_[-1] = self.personalized_layers['last_layer_bias']
    
    def train_local_sgd(self, epochs: int = 1, batch_size: int = 32) -> None:
        """Train SGD model locally for specified epochs"""
        n_samples = len(self.X_train_preprocessed)
        
        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            
            # Mini-batch training
            for start_idx in range(0, n_samples, batch_size):
                batch_indices = indices[start_idx:start_idx + batch_size]
                X_batch = self.X_train_preprocessed[batch_indices]
                
                if hasattr(self, 'y_train_scaled'):
                    y_batch = self.y_train_scaled[batch_indices]
                else:
                    y_batch = self.y_train.iloc[batch_indices].values
                
                self.model.partial_fit(X_batch, y_batch)
    
    def train_local_nn(self, epochs: int = 1) -> None:
        """Train neural network locally"""
        for _ in range(epochs):
            self.model.partial_fit(self.X_train_preprocessed, self.y_train)
    
    
    def get_sufficient_statistics(self) -> Dict[str, Any]:
        """Get sufficient statistics for exact linear regression"""
        X = self.X_train_preprocessed.astype(np.float64)
        y = self.y_train.to_numpy(dtype=np.float64).reshape(-1, 1)
        
        # Check target column to determine which version to use
        if self.target == 'eta_hours':
            # ETA version with bias augmentation
            X_aug = np.hstack([X, np.ones((X.shape[0], 1), dtype=np.float64)])
            XtX = X_aug.T @ X_aug
            Xty = X_aug.T @ y
        else:
            # Fuel/Handling version without bias augmentation
            XtX = X.T @ X
            Xty = X.T @ y
        
        n_samples = X.shape[0]
        
        return {
            'XtX': XtX,
            'Xty': Xty,
            'n_samples': n_samples,
            'n_features': X.shape[1]  # Add this to track original feature dimension
        }
    
    def get_centered_sufficient_statistics(self) -> Dict[str, Any]:
        """Get centered sufficient statistics for stable OLS"""
        X = self.X_train_preprocessed.astype(np.float64)
        y = self.y_train.to_numpy(dtype=np.float64).flatten()  # Keep as 1D
        
        n = X.shape[0]
        p = X.shape[1]
        
        # Compute sums
        sx = np.sum(X, axis=0)  # shape (p,)
        sy = np.sum(y)          # scalar
        
        # Compute Gram matrix G = X^T X
        G = X.T @ X  # shape (p, p)
        
        # Compute cross term c = X^T y
        c = X.T @ y  # shape (p,)
        
        return {
            'n': n,
            'sx': sx,
            'sy': sy,
            'G': G,
            'c': c,
            'n_features': p
        }
    
    def evaluate_local(self) -> Dict[str, float]:
        """Evaluate model on local test set"""
        if self.model is None:
            # Return worst possible scores if no model
            return {'mae': float('inf'), 'rmse': float('inf'), 'r2': -float('inf')}
        
        from ..utils.metrics import calculate_regression_metrics
        y_pred = self.model.predict(self.X_test_preprocessed)
        return calculate_regression_metrics(self.y_test, y_pred)
    
    def evaluate(self) -> Dict[str, float]:
        """Alias for evaluate_local for compatibility"""
        return self.evaluate_local()
    
    def get_model_size(self) -> int:
        """Calculate model size in bytes for communication cost"""
        params = self.get_model_parameters()
        if params:
            return len(pickle.dumps(params))
        return 0