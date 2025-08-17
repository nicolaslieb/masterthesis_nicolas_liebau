#!/usr/bin/env python3
"""
Centralised Baseline for Asset Utilization Score Prediction
This script trains multiple models on merged data from all nodes
Models: Linear Regression, Ridge, ElasticNet, SGDRegressor, Neural Network
"""

import os
import json
import time
import psutil
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Import temporal split utilities
from temporal_split_utils import create_temporal_split, validate_temporal_splits

# Set random seed for reproducibility
np.random.seed(42)

class CentralisedAssetUtilizationBaseline:
    """Centralised baseline for Asset Utilization Score prediction"""
    
    def __init__(self, data_path='./data/data_generation/datasets', 
                 results_path='./results/baseline',
                 models_path='./results/baseline/models'):
        self.data_path = data_path
        self.results_path = results_path
        self.models_path = models_path
        
        # Create directories if they don't exist
        os.makedirs(self.results_path, exist_ok=True)
        os.makedirs(self.models_path, exist_ok=True)
        
        # Target variable
        self.target = 'asset_utilization_score'
        
        # Define feature groups
        self.numerical_features = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_holiday', 'origin_lat', 'origin_lon', 'dest_lat', 'dest_lon', 'distance_km', 'transfer_time_hours', 'vehicle_capacity_teu', 'payload_weight_kg', 'total_weight_kg', 'container_teu', 'container_utilization', 'temperature_celsius', 'is_raining', 'wind_speed_kmh', 'congestion_origin', 'congestion_destination', 'holiday_impact_factor', 'is_hazmat', 'is_refrigerated', 'is_fragile', 'priority_level', 'driving_hours_today', 'driving_hours_week', 'needs_rest_break', 'num_legs']
        
        self.categorical_features = ['season', 'origin', 'destination', 'origin_type', 'dest_type', 'origin_region', 'dest_region', 'route_type', 'vehicle_class', 'vehicle_emission_class', 'container_type', 'node_id', 'node_specialization']
        
        # Models to train
        self.models = {
            'ridge': Ridge(alpha=1.0, random_state=42),
            'sgd': SGDRegressor(max_iter=1000, tol=1e-3, random_state=42, early_stopping=True),
            'neural_network': MLPRegressor(
                hidden_layer_sizes=(100),  # Simple shallow network
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
                random_state=42
            )
        }
        
        # Results storage
        self.results = []
        
    def load_and_merge_data(self):
        """Load and merge all node datasets"""
        print("Loading and merging datasets from all nodes...")
        
        # Load metadata to get node list
        with open(os.path.join(self.data_path, 'metadata.json'), 'r') as f:
            metadata = json.load(f)
        
        # Load all node datasets
        dfs = []
        for node_id in metadata.get('nodes', {}).keys():
            df = pd.read_csv(os.path.join(self.data_path, f'{node_id}_data.csv'))
            print(f"  Loaded {node_id}: {len(df)} samples")
            dfs.append(df)
        
        # Merge all datasets
        merged_df = pd.concat(dfs, ignore_index=True)
        print(f"\nTotal samples after merging: {len(merged_df)}")
        
        # Convert timestamp to datetime if it's string
        if 'timestamp' in merged_df.columns:
            merged_df['timestamp'] = pd.to_datetime(merged_df['timestamp'])
        
        return merged_df
    
    def prepare_data(self, df):
        """Prepare features and target for training"""
        print("\nPreparing data for training...")
        
        # Check if target exists
        if self.target not in df.columns:
            raise ValueError(f"Target column '{self.target}' not found in dataset. Available columns: {df.columns.tolist()}")
        
        # Extract features and target
        X = df[self.numerical_features + self.categorical_features]
        y = df[self.target]
        
        # Create temporal split
        print("\nPerforming temporal split on centralized data...")
        train_df, test_df = create_temporal_split(
            df, 
            train_ratio=0.8,
            timestamp_col='timestamp',
            verbose=True
        )
        
        # Validate the split
        validation_results = validate_temporal_splits(train_df, test_df)
        if not validation_results['is_valid']:
            print("WARNING: Invalid temporal split:")
            for warning in validation_results['warnings']:
                print(f"  - {warning}")
            if len(train_df) == 0 or len(test_df) == 0:
                raise ValueError("Empty train or test set after temporal split")
        
        # Extract features and target for train and test sets
        X_train = train_df[self.numerical_features + self.categorical_features]
        X_test = test_df[self.numerical_features + self.categorical_features]
        y_train = train_df[self.target]
        y_test = test_df[self.target]
        
        # Show node distribution in splits
        if 'node_id' in train_df.columns:
            print("\nNode distribution in splits:")
            print("Train set:")
            for node_id in sorted(train_df['node_id'].unique()):
                count = len(train_df[train_df['node_id'] == node_id])
                pct = count / len(train_df) * 100
                print(f"  {node_id}: {count} samples ({pct:.1f}%)")
            
            print("Test set:")
            for node_id in sorted(test_df['node_id'].unique()):
                count = len(test_df[test_df['node_id'] == node_id])
                pct = count / len(test_df) * 100
                print(f"  {node_id}: {count} samples ({pct:.1f}%)")
        
        # Create preprocessor
        numerical_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
        
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])
        
        # Fit preprocessor on training data
        self.preprocessor.fit(X_train)
        
        # Transform data
        X_train_processed = self.preprocessor.transform(X_train)
        X_test_processed = self.preprocessor.transform(X_test)
        
        print(f"  Training samples: {len(X_train)}")
        print(f"  Test samples: {len(X_test)}")
        print(f"  Number of features after preprocessing: {X_train_processed.shape[1]}")
        
        return X_train_processed, X_test_processed, y_train, y_test
    
    def train_models(self, X_train, X_test, y_train, y_test):
        """Train all models and evaluate"""
        print("\nTraining models...")
        
        for model_name, model in self.models.items():
            print(f"\n  Training {model_name}...")
            
            # Record training time
            start_time = time.time()
            
            # Train the model
            model.fit(X_train, y_train)
            
            training_time = time.time() - start_time
            
            # Make predictions
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # Clip predictions to valid range [0, 100] for asset utilization
            y_pred_train = np.clip(y_pred_train, 0, 100)
            y_pred_test = np.clip(y_pred_test, 0, 100)
            
            # Calculate metrics
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            
            # Calculate MAPE if possible (avoid division by zero)
            y_test_nonzero = y_test[y_test != 0]
            y_pred_test_nonzero = y_pred_test[y_test != 0]
            if len(y_test_nonzero) > 0:
                test_mape = np.mean(np.abs((y_test_nonzero - y_pred_test_nonzero) / y_test_nonzero)) * 100
            else:
                test_mape = np.nan
            
            # Store results
            result = {
                'model': model_name,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'test_mape': test_mape,
                'training_time': training_time,
                'n_train': len(y_train),
                'n_test': len(y_test)
            }
            
            self.results.append(result)
            
            # Don't save models to keep results directory clean
            # Models can be retrained if needed
            
            print(f"    Test R²: {test_r2:.4f}")
            print(f"    Test MAE: {test_mae:.4f}")
            print(f"    Test RMSE: {test_rmse:.4f}")
            print(f"    Test MAPE: {test_mape:.2f}%")
            print(f"    Training time: {training_time:.2f} seconds")
    
    def save_results(self):
        """Save results to CSV"""
        results_df = pd.DataFrame(self.results)
        results_df['timestamp'] = datetime.now()
        results_df['approach'] = 'centralised'
        results_df['target'] = self.target
        
        # Save to CSV
        csv_path = os.path.join(self.results_path, 'centralised_asset_utilization_results.csv')
        results_df.to_csv(csv_path, index=False)
        print(f"\nResults saved to: {csv_path}")
        
        # Print summary
        print("\n" + "="*60)
        print("SUMMARY - Centralised Baseline (Asset Utilization Score)")
        print("="*60)
        print(f"{'Model':<20} {'Test R²':>10} {'Test MAE':>10} {'Test RMSE':>10}")
        print("-"*60)
        for _, row in results_df.iterrows():
            print(f"{row['model']:<20} {row['test_r2']:>10.4f} {row['test_mae']:>10.4f} {row['test_rmse']:>10.4f}")
        
        # Best model
        best_model = results_df.loc[results_df['test_r2'].idxmax()]
        print("\n" + "="*60)
        print(f"Best model: {best_model['model']} (R² = {best_model['test_r2']:.4f})")
        print("="*60)
        
        return results_df
    
    def run(self):
        """Run the complete centralised baseline experiment"""
        print("\n" + "="*60)
        print("CENTRALISED BASELINE - Asset Utilization Score Prediction")
        print("="*60)
        
        # Load and merge data
        df = self.load_and_merge_data()
        
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(df)
        
        # Train models
        self.train_models(X_train, X_test, y_train, y_test)
        
        # Save results
        results_df = self.save_results()
        
        return results_df


if __name__ == "__main__":
    # Run the centralised baseline
    baseline = CentralisedAssetUtilizationBaseline()
    results = baseline.run()