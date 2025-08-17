#!/usr/bin/env python3
"""
Per-node ETA baseline
Separate models per node
"""

import os
import json
import time
import psutil
import pandas as pd
import numpy as np
from datetime import datetime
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

class PerNodeETABaseline:
    # local ETA predictor
    
    def __init__(self, data_path='data/data_generation/datasets', 
                 results_path='results/baseline'):
        self.data_path = data_path
        self.results_path = results_path
        
        # mkdir results
        os.makedirs(self.results_path, exist_ok=True)
        
        # target col
        self.target = 'eta_hours'
        
        # feature sets - exclude node_id
        self.numerical_features = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_holiday', 'origin_lat', 'origin_lon', 'dest_lat', 'dest_lon', 'distance_km', 'transfer_time_hours', 'vehicle_capacity_teu', 'payload_weight_kg', 'total_weight_kg', 'container_teu', 'container_utilization', 'temperature_celsius', 'is_raining', 'wind_speed_kmh', 'congestion_origin', 'congestion_destination', 'holiday_impact_factor', 'is_hazmat', 'is_refrigerated', 'is_fragile', 'priority_level', 'driving_hours_today', 'driving_hours_week', 'needs_rest_break', 'num_legs']
        
        self.categorical_features = ['season', 'origin', 'destination', 'origin_type', 'dest_type', 'origin_region', 'dest_region', 'route_type', 'vehicle_class', 'vehicle_emission_class', 'container_type', 'node_specialization']
        
        # model configs
        self.models = {
            'ridge': Ridge(random_state=42),
            'sgd': SGDRegressor(random_state=42),
            'neural_network': MLPRegressor(random_state=42)
        }
        
        # result storage
        self.results = []
        self.node_results = {}
        
    def load_node_data(self, node_id):
        # read node CSV
        df = pd.read_csv(os.path.join(self.data_path, f'{node_id}_data.csv'))
        
        # timestamp parse
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        return df
    
    def load_metadata(self):
        # metadata json
        with open(os.path.join(self.data_path, 'metadata.json'), 'r') as f:
            metadata = json.load(f)
        return metadata
    
    def prepare_data(self, df):
        # extract X,y
        # feature selection
        X = df[self.numerical_features + self.categorical_features]
        y = df[self.target]
        
        return X, y
    
    def create_preprocessor(self):
        # preprocessing pipeline
        # numeric: standardize
        numerical_transformer = StandardScaler()
        
        # categorical: OHE
        categorical_transformer = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
        
        # combine transformers
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])
        
        return preprocessor
    
    def calculate_mape(self, y_true, y_pred):
        # MAPE metric
        # zero check
        mask = y_true != 0
        if np.sum(mask) == 0:
            return np.nan
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def get_memory_usage(self):
        # RAM in MB
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024
    
    def train_node_models(self, node_id, df):
        # node-specific training
        print(f"\nTraining models for {node_id} ({len(df)} samples)...")
        print("-" * 50)
        
        # temporal split 80/20
        print(f"\n  Creating temporal split for {node_id}...")
        try:
            train_df, test_df = create_temporal_split(
                df, 
                train_ratio=0.8,
                timestamp_col='timestamp',
                verbose=True
            )
        except Exception as e:
            print(f"  Error creating temporal split for {node_id}: {e}")
            print(f"  Skipping this node...")
            return None
        
        # split checks
        validation_results = validate_temporal_splits(train_df, test_df)
        if not validation_results['is_valid']:
            print(f"  WARNING: Invalid temporal split for {node_id}:")
            for warning in validation_results['warnings']:
                print(f"    - {warning}")
            if len(train_df) == 0 or len(test_df) == 0:
                print(f"  Skipping {node_id} due to empty train or test set")
                return None
        
        # extract from splits
        X_train, y_train = self.prepare_data(train_df)
        X_test, y_test = self.prepare_data(test_df)
        
        # min sample check
        if len(X_train) < 10 or len(X_test) < 5:
            print(f"  Insufficient data for {node_id} after temporal split")
            print(f"  Train: {len(X_train)}, Test: {len(X_test)}")
            print(f"  Skipping this node...")
            return None
        
        print(f"  Train samples: {len(X_train)}, Test samples: {len(X_test)}")
        print(f"  Target range (train): [{y_train.min():.2f}, {y_train.max():.2f}]")
        print(f"  Target range (test): [{y_test.min():.2f}, {y_test.max():.2f}]")
        
        # Create preprocessor
        preprocessor = self.create_preprocessor()
        
        node_model_results = []
        
        for model_name, model in self.models.items():
            print(f"\n  Training {model_name}...")
            
            # Track memory before training
            memory_before = self.get_memory_usage()
            
            # Create pipeline
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('model', model)
            ])
            
            # Train model and track time
            start_time = time.time()
            
            try:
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
                    'node_id': node_id,
                    'model': model_name,
                    'target': self.target,
                    'train_samples': len(X_train),
                    'test_samples': len(X_test),
                    'total_samples': len(df),
                    'train_mae': train_mae,
                    'train_mape': train_mape,
                    'train_rmse': train_rmse,
                    'train_r2': train_r2,
                    'test_mae': test_mae,
                    'test_mape': test_mape,
                    'test_rmse': test_rmse,
                    'test_r2': test_r2,
                    'training_time_seconds': training_time,
                    'memory_used_mb': memory_used,
                    'status': 'success'
                }
                
                # Print results
                print(f"    Training time: {training_time:.2f} seconds")
                print(f"    Test R²: {test_r2:.4f}, Test MAE: {test_mae:.4f}")
                
            except Exception as e:
                print(f"    Error training {model_name}: {e}")
                result = {
                    'node_id': node_id,
                    'model': model_name,
                    'target': self.target,
                    'train_samples': len(X_train),
                    'test_samples': len(X_test),
                    'total_samples': len(df),
                    'train_mae': np.nan,
                    'train_mape': np.nan,
                    'train_rmse': np.nan,
                    'train_r2': np.nan,
                    'test_mae': np.nan,
                    'test_mape': np.nan,
                    'test_rmse': np.nan,
                    'test_r2': np.nan,
                    'training_time_seconds': np.nan,
                    'memory_used_mb': np.nan,
                    'status': 'failed'
                }
            
            node_model_results.append(result)
            self.results.append(result)
        
        return node_model_results
    
    def calculate_weighted_average(self, results_df):
        """Weighted avg across nodes"""
        # Group by model
        weighted_metrics = {}
        
        for model in self.models.keys():
            model_data = results_df[results_df['model'] == model]
            
            # Skip if no successful results
            if len(model_data) == 0 or model_data['test_r2'].isna().all():
                continue
            
            # Calculate weighted averages
            total_samples = model_data['total_samples'].sum()
            
            weighted_metrics[model] = {
                'weighted_test_r2': np.sum(model_data['test_r2'] * model_data['total_samples']) / total_samples,
                'weighted_test_mae': np.sum(model_data['test_mae'] * model_data['total_samples']) / total_samples,
                'weighted_test_mape': np.sum(model_data['test_mape'] * model_data['total_samples']) / total_samples,
                'weighted_test_rmse': np.sum(model_data['test_rmse'] * model_data['total_samples']) / total_samples,
                'std_test_r2': model_data['test_r2'].std(),
                'std_test_mae': model_data['test_mae'].std(),
                'min_test_r2': model_data['test_r2'].min(),
                'max_test_r2': model_data['test_r2'].max(),
                'total_samples': total_samples,
                'num_nodes': len(model_data)
            }
        
        return weighted_metrics
    
    def save_results(self):
        """Save results"""
        results_df = pd.DataFrame(self.results)
        
        # Add timestamp
        results_df['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Save detailed results
        results_path = os.path.join(self.results_path, 'per_node_eta_results.csv')
        results_df.to_csv(results_path, index=False)
        print(f"\nDetailed results saved to: {results_path}")
        
        # Calculate weighted averages
        weighted_metrics = self.calculate_weighted_average(results_df)
        
        # Create summary
        summary_path = os.path.join(self.results_path, 'per_node_eta_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("PER-NODE BASELINE - ETA PREDICTION RESULTS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Node statistics
            f.write("NODE STATISTICS:\n")
            f.write("-" * 40 + "\n")
            node_stats = results_df.groupby('node_id')['total_samples'].first()
            for node_id, samples in node_stats.items():
                f.write(f"{node_id}: {samples} samples\n")
            f.write(f"\nTotal samples across all nodes: {node_stats.sum()}\n\n")
            
            
            # Model performance by node - pivot tables
            f.write("MODEL PERFORMANCE BY NODE (Test R²):\n")
            f.write("-" * 40 + "\n")
            pivot_r2 = results_df.pivot(index='node_id', columns='model', values='test_r2')
            pivot_r2 = pivot_r2[['neural_network', 'ridge', 'sgd']]  # Reorder columns
            f.write(pivot_r2.round(4).to_string())
            f.write("\n\n")
            
            f.write("MODEL PERFORMANCE BY NODE (Test MAE):\n")
            f.write("-" * 40 + "\n")
            pivot_mae = results_df.pivot(index='node_id', columns='model', values='test_mae')
            pivot_mae = pivot_mae[['neural_network', 'ridge', 'sgd']]  # Reorder columns
            f.write(pivot_mae.round(2).to_string())
            f.write("\n\n")
            
            f.write("MODEL PERFORMANCE BY NODE (Test RMSE):\n")
            f.write("-" * 40 + "\n")
            pivot_rmse = results_df.pivot(index='node_id', columns='model', values='test_rmse')
            pivot_rmse = pivot_rmse[['neural_network', 'ridge', 'sgd']]  # Reorder columns
            f.write(pivot_rmse.round(2).to_string())
            f.write("\n\n")
            
            # Weighted average performance
            f.write("WEIGHTED AVERAGE PERFORMANCE (All Nodes):\n")
            f.write("-" * 40 + "\n")
            for model, metrics in weighted_metrics.items():
                f.write(f"\n{model.upper()}:\n")
                f.write(f"  Weighted R² Score: {metrics['weighted_test_r2']:.4f}\n")
                f.write(f"  Weighted MAE: {metrics['weighted_test_mae']:.4f} hours\n")
                f.write(f"  Weighted MAPE: {metrics['weighted_test_mape']:.2f}%\n")
                f.write(f"  Weighted RMSE: {metrics['weighted_test_rmse']:.4f} hours\n")
                f.write(f"  R² Std Dev: {metrics['std_test_r2']:.4f}\n")
                f.write(f"  R² Range: [{metrics['min_test_r2']:.4f}, {metrics['max_test_r2']:.4f}]\n")
            
            # Performance variation across nodes
            f.write("\n\nPERFORMANCE VARIATION ACROSS NODES:\n")
            f.write("-" * 40 + "\n")
            for model in self.models.keys():
                model_data = results_df[results_df['model'] == model]
                if len(model_data) > 0 and not model_data['test_r2'].isna().all():
                    f.write(f"{model}: R² std dev = {model_data['test_r2'].std():.4f}\n")
            
            # Best model per node
            f.write("\n\nBEST MODEL PER NODE:\n")
            f.write("-" * 40 + "\n")
            for node_id in results_df['node_id'].unique():
                node_data = results_df[results_df['node_id'] == node_id]
                if not node_data['test_r2'].isna().all():
                    best_idx = node_data['test_r2'].idxmax()
                    best_model = node_data.loc[best_idx]
                    f.write(f"{node_id}: {best_model['model']} (R² = {best_model['test_r2']:.4f})\n")
        
        print(f"Summary saved to: {summary_path}")
        
        # Save comparison table
        comparison_df = pd.DataFrame.from_dict(weighted_metrics, orient='index')
        comparison_df.index.name = 'model'
        comparison_path = os.path.join(self.results_path, 'per_node_eta_comparison.csv')
        comparison_df.to_csv(comparison_path)
        print(f"Comparison table saved to: {comparison_path}")
        
        return results_df, weighted_metrics
    
    def run(self):
        """Run experiment"""
        print("="*70)
        print("PER-NODE BASELINE - ETA PREDICTION")
        print("="*70)
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Load metadata
        metadata = self.load_metadata()
        
        # Train models for each node
        for node_id in metadata.get('nodes', {}).keys():
            
            
            # Load node data
            df = self.load_node_data(node_id)
            
            # Train models for this node
            node_results = self.train_node_models(node_id, df)
            if node_results:
                self.node_results[node_id] = node_results
        
        # Save results
        results_df, weighted_metrics = self.save_results()
        
        print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return results_df, weighted_metrics


if __name__ == "__main__":
    # Run the per-node baseline for ETA prediction
    baseline = PerNodeETABaseline()
    results_df, weighted_metrics = baseline.run()
    
    # Display final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY - PER-NODE ETA BASELINE")
    print("="*70)
    
    print("\nWeighted Average Performance Across All Nodes:")
    for model, metrics in weighted_metrics.items():
        print(f"\n{model}:")
        print(f"  Weighted R²: {metrics['weighted_test_r2']:.4f}")
        print(f"  R² Std Dev: {metrics['std_test_r2']:.4f}")