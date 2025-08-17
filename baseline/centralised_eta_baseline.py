#!/usr/bin/env python3
"""
Centralised ETA baseline
Merged data from all nodes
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

# temporal split utils
from temporal_split_utils import create_temporal_split, validate_temporal_splits

# seed
np.random.seed(42)

class CentralisedETABaseline:
    """Centralised ETA baseline"""
    
    def __init__(self, data_path='data/data_generation/datasets', 
                 results_path='results/baseline',
                 models_path='results/baseline/models'):
        self.data_path = data_path
        self.results_path = results_path
        self.models_path = models_path
        
        # create dirs
        os.makedirs(self.results_path, exist_ok=True)
        os.makedirs(self.models_path, exist_ok=True)
        
        # target
        self.target = 'eta_hours'
        
        # features
        self.numerical_features = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_holiday', 'origin_lat', 'origin_lon', 'dest_lat', 'dest_lon', 'distance_km', 'transfer_time_hours', 'vehicle_capacity_teu', 'payload_weight_kg', 'total_weight_kg', 'container_teu', 'container_utilization', 'temperature_celsius', 'is_raining', 'wind_speed_kmh', 'congestion_origin', 'congestion_destination', 'holiday_impact_factor', 'is_hazmat', 'is_refrigerated', 'is_fragile', 'priority_level', 'driving_hours_today', 'driving_hours_week', 'needs_rest_break', 'num_legs']
        
        self.categorical_features = ['season', 'origin', 'destination', 'origin_type', 'dest_type', 'origin_region', 'dest_region', 'route_type', 'vehicle_class', 'vehicle_emission_class', 'container_type', 'node_id', 'node_specialization']
        
        # models
        self.models = {
            'ridge': Ridge(alpha=1.0, random_state=42),
            'sgd': SGDRegressor(max_iter=1000, tol=1e-3, random_state=42, early_stopping=True),
            'neural_network': MLPRegressor(
                hidden_layer_sizes=(100),  # shallow net
                max_iter=500,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
                random_state=42
            )
        }
        
        # results
        self.results = []
        
    def load_and_merge_data(self):
        """Load and merge nodes"""
        print("Loading and merging datasets from all nodes...")
        
        # load metadata
        with open(os.path.join(self.data_path, 'metadata.json'), 'r') as f:
            metadata = json.load(f)
        
        # load nodes
        dfs = []
        for node_id in metadata.get('nodes', {}).keys():
            df = pd.read_csv(os.path.join(self.data_path, f'{node_id}_data.csv'))
            print(f"  Loaded {node_id}: {len(df)} samples")
            dfs.append(df)
        
        # merge
        merged_df = pd.concat(dfs, ignore_index=True)
        print(f"\nTotal samples after merging: {len(merged_df)}")
        
        # convert timestamp
        if 'timestamp' in merged_df.columns:
            merged_df['timestamp'] = pd.to_datetime(merged_df['timestamp'])
        
        return merged_df
    
    def prepare_data(self, df):
        """Prepare data"""
        print("\nPreparing data for training...")
        
        # select X, y
        X = df[self.numerical_features + self.categorical_features]
        y = df[self.target]
        
        print(f"  Features shape: {X.shape}")
        print(f"  Target shape: {y.shape}")
        print(f"  Target range: [{y.min():.2f}, {y.max():.2f}]")
        
        return X, y
    
    def create_preprocessor(self):
        """Create pipeline"""
        # Preprocessing for numerical features
        numerical_transformer = StandardScaler()
        
        # Preprocessing for categorical features (one-hot encoding)
        categorical_transformer = OneHotEncoder(drop='first', sparse_output=False)
        
        # Combine preprocessing steps
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])
        
        return preprocessor
    
    def calculate_mape(self, y_true, y_pred):
        """Calculate MAPE"""
        # Avoid division by zero
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def get_memory_usage(self):
        """Get memory usage"""
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
    
    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        """Train and evaluate"""
        print("\nTraining models...")
        print("-" * 50)
        
        # Create preprocessor
        preprocessor = self.create_preprocessor()
        
        for model_name, model in self.models.items():
            print(f"\nTraining {model_name}...")
            
            # Track memory before training
            memory_before = self.get_memory_usage()
            
            # Create pipeline
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('model', model)
            ])
            
            # Train model and track time
            start_time = time.time()
            
            # For SGD, we need to scale the target as well
            if model_name == 'sgd':
                y_scaler = StandardScaler()
                y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()
                pipeline.fit(X_train, y_train_scaled)
                
                # Make predictions and inverse transform
                y_pred_train_scaled = pipeline.predict(X_train)
                y_pred_test_scaled = pipeline.predict(X_test)
                y_pred_train = y_scaler.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).ravel()
                y_pred_test = y_scaler.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).ravel()
            else:
                pipeline.fit(X_train, y_train)
                y_pred_train = pipeline.predict(X_train)
                y_pred_test = pipeline.predict(X_test)
            
            training_time = time.time() - start_time
            
            # Track memory after training
            memory_after = self.get_memory_usage()
            memory_used = memory_after - memory_before
            
            # Calculate metrics for training set
            train_mae = mean_absolute_error(y_train, y_pred_train)
            train_mape = self.calculate_mape(y_train.values, y_pred_train)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            train_r2 = r2_score(y_train, y_pred_train)
            
            # Calculate metrics for test set
            test_mae = mean_absolute_error(y_test, y_pred_test)
            test_mape = self.calculate_mape(y_test.values, y_pred_test)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            test_r2 = r2_score(y_test, y_pred_test)
            
            # Store results
            result = {
                'model': model_name,
                'target': self.target,
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'train_mae': train_mae,
                'train_mape': train_mape,
                'train_rmse': train_rmse,
                'train_r2': train_r2,
                'test_mae': test_mae,
                'test_mape': test_mape,
                'test_rmse': test_rmse,
                'test_r2': test_r2,
                'training_time_seconds': training_time,
                'memory_used_mb': memory_used
            }
            
            self.results.append(result)
            
            # Print results
            print(f"  Training time: {training_time:.2f} seconds")
            print(f"  Memory used: {memory_used:.2f} MB")
            print(f"  Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")
            print(f"  Train MAE: {train_mae:.4f}, Test MAE: {test_mae:.4f}")
            print(f"  Train MAPE: {train_mape:.2f}%, Test MAPE: {test_mape:.2f}%")
            print(f"  Train RMSE: {train_rmse:.4f}, Test RMSE: {test_rmse:.4f}")
            
            # Don't save models to keep results directory clean
            # Models can be retrained if needed
            
            # For neural network, print convergence info
            if model_name == 'neural_network' and hasattr(model, 'n_iter_'):
                print(f"  Neural network converged after {model.n_iter_} iterations")
    
    def temporal_split(self, X, y, df, train_ratio=0.8):
        """Temporal split"""
        print("\nPerforming temporal split on centralized data...")
        
        # Create temporal split
        train_df, test_df = create_temporal_split(
            df, 
            train_ratio=train_ratio,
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
        
        print(f"\nFinal split: {len(X_train)} train, {len(X_test)} test samples")
        
        return X_train, X_test, y_train, y_test
    
    def save_results(self):
        """Save results"""
        results_df = pd.DataFrame(self.results)
        
        # Add timestamp
        results_df['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Save to CSV
        results_path = os.path.join(self.results_path, 'centralised_eta_results.csv')
        results_df.to_csv(results_path, index=False)
        print(f"\nResults saved to: {results_path}")
        
        # Also save a summary
        summary_path = os.path.join(self.results_path, 'centralised_eta_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("CENTRALISED BASELINE - ETA PREDICTION RESULTS\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("Model Performance Summary (Test Set):\n")
            f.write("-" * 40 + "\n")
            for _, row in results_df.iterrows():
                f.write(f"\n{row['model'].upper()}:\n")
                f.write(f"  R² Score: {row['test_r2']:.4f}\n")
                f.write(f"  MAE: {row['test_mae']:.4f} hours\n")
                f.write(f"  MAPE: {row['test_mape']:.2f}%\n")
                f.write(f"  RMSE: {row['test_rmse']:.4f} hours\n")
                f.write(f"  Training Time: {row['training_time_seconds']:.2f} seconds\n")
                f.write(f"  Memory Used: {row['memory_used_mb']:.2f} MB\n")
            
            # Best model
            best_model = results_df.loc[results_df['test_r2'].idxmax()]
            f.write(f"\n\nBest Model (by R² score): {best_model['model']}\n")
            f.write(f"Best R² Score: {best_model['test_r2']:.4f}\n")
        
        print(f"Summary saved to: {summary_path}")
        
        return results_df
    
    def run(self):
        """Run experiment"""
        print("="*70)
        print("CENTRALISED BASELINE - ETA PREDICTION")
        print("="*70)
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Load and merge data
        df = self.load_and_merge_data()
        
        # Prepare features and target
        X, y = self.prepare_data(df)
        
        # Temporal split
        X_train, X_test, y_train, y_test = self.temporal_split(X, y, df)
        
        # Train and evaluate models
        self.train_and_evaluate(X_train, X_test, y_train, y_test)
        
        # Save results
        results_df = self.save_results()
        
        print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return results_df


if __name__ == "__main__":
    # Run the centralised baseline for ETA prediction
    baseline = CentralisedETABaseline()
    results = baseline.run()
    
    # Display final results
    print("\n" + "="*70)
    print("FINAL RESULTS - CENTRALISED ETA BASELINE")
    print("="*70)
    print(results[['model', 'test_r2', 'test_mae', 'test_rmse', 'training_time_seconds']].to_string(index=False))