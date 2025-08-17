#!/usr/bin/env python3
"""
Per-Node Baseline for Asset Utilization Score Prediction
This script trains separate models for each node using only its local data
Models: Linear Regression, Ridge, ElasticNet, SGDRegressor, Neural Network
"""

import os
import json
import time
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Import temporal split utilities
from temporal_split_utils import create_temporal_split, validate_temporal_splits

# Set random seed for reproducibility
np.random.seed(42)

class PerNodeAssetUtilizationBaseline:
    """Per-node baseline for Asset Utilization Score prediction"""
    
    def __init__(self, data_path='data/data_generation/datasets', 
                 results_path='results/baseline',
                 models_path='results/baseline/models'):
        self.data_path = data_path
        self.results_path = results_path
        self.models_path = models_path
        
        # Create directories if they don't exist
        os.makedirs(self.results_path, exist_ok=True)
        os.makedirs(self.models_path, exist_ok=True)
        
        # Target variable
        self.target = 'asset_utilization_score'
        
        # Define feature groups (excluding node_id as it's not needed for per-node)
        self.numerical_features = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_holiday', 'origin_lat', 'origin_lon', 'dest_lat', 'dest_lon', 'distance_km', 'transfer_time_hours', 'vehicle_capacity_teu', 'payload_weight_kg', 'total_weight_kg', 'container_teu', 'container_utilization', 'temperature_celsius', 'is_raining', 'wind_speed_kmh', 'congestion_origin', 'congestion_destination', 'holiday_impact_factor', 'is_hazmat', 'is_refrigerated', 'is_fragile', 'priority_level', 'driving_hours_today', 'driving_hours_week', 'needs_rest_break', 'num_legs']
        
        self.categorical_features = ['season', 'origin', 'destination', 'origin_type', 'dest_type', 'origin_region', 'dest_region', 'route_type', 'vehicle_class', 'vehicle_emission_class', 'container_type', 'node_specialization']
        
        # Results storage
        self.results = []
        
    def get_models(self):
        """Return fresh model instances"""
        return {
            'ridge': Ridge(random_state=42),
            'sgd': SGDRegressor(random_state=42),
            'neural_network': MLPRegressor(random_state=42)
        }
    
    def load_node_data(self, node_id):
        """Load data for a specific node"""
        file_path = os.path.join(self.data_path, f'{node_id}_data.csv')
        df = pd.read_csv(file_path)
        
        # Convert timestamp if present
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        return df
    
    def prepare_data(self, df):
        """Prepare features and target for training"""
        
        # Check if target exists
        if self.target not in df.columns:
            raise ValueError(f"Target column '{self.target}' not found in dataset. Available columns: {df.columns.tolist()}")
        
        # Extract features and target
        X = df[self.numerical_features + self.categorical_features]
        y = df[self.target]
        
        return X, y
    
    def prepare_data_with_temporal_split(self, df):
        """Prepare data with temporal split"""
        
        # Create temporal split
        print(f"  Creating temporal split...")
        train_df, test_df = create_temporal_split(
            df, 
            train_ratio=0.8,
            timestamp_col='timestamp',
            verbose=True
        )
        
        # Validate the split
        validation_results = validate_temporal_splits(train_df, test_df)
        if not validation_results['is_valid']:
            print(f"  WARNING: Invalid temporal split:")
            for warning in validation_results['warnings']:
                print(f"    - {warning}")
            if len(train_df) == 0 or len(test_df) == 0:
                raise ValueError("Empty train or test set after temporal split")
        
        # Prepare data from the temporal splits
        X_train, y_train = self.prepare_data(train_df)
        X_test, y_test = self.prepare_data(test_df)
        
        # Create preprocessor
        numerical_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ])
        
        # Fit preprocessor on training data
        preprocessor.fit(X_train)
        
        # Transform data
        X_train_processed = preprocessor.transform(X_train)
        X_test_processed = preprocessor.transform(X_test)
        
        return X_train_processed, X_test_processed, y_train, y_test, preprocessor
    
    def train_node_models(self, node_id, X_train, X_test, y_train, y_test, preprocessor):
        """Train all models for a specific node"""
        print(f"\n  Training models for {node_id}...")
        
        models = self.get_models()
        node_results = []
        
        for model_name, model in models.items():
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
            
            # Calculate MAPE if possible
            y_test_nonzero = y_test[y_test != 0]
            y_pred_test_nonzero = y_pred_test[y_test != 0]
            if len(y_test_nonzero) > 0:
                test_mape = np.mean(np.abs((y_test_nonzero - y_pred_test_nonzero) / y_test_nonzero)) * 100
            else:
                test_mape = np.nan
            
            # Store results
            result = {
                'node_id': node_id,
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
            
            node_results.append(result)
            
            # Don't save models to keep results directory clean
            # Models can be retrained if needed
            
            print(f"    {model_name}: R²={test_r2:.4f}, MAE={test_mae:.4f}")
        
        return node_results
    
    def calculate_weighted_average(self, results_df):
        """Calculate weighted average of metrics across nodes"""
        weighted_metrics = {}
        
        models = self.get_models()
        for model in models.keys():
            model_data = results_df[results_df['model'] == model]
            
            # Skip if no successful results
            if len(model_data) == 0 or model_data['test_r2'].isna().all():
                continue
            
            # Calculate weighted averages
            # Use n_train + n_test as total_samples
            model_data['total_samples'] = model_data['n_train'] + model_data['n_test']
            total_samples = model_data['total_samples'].sum()
            
            weighted_metrics[model] = {
                'weighted_test_r2': np.sum(model_data['test_r2'] * model_data['total_samples']) / total_samples,
                'weighted_test_mae': np.sum(model_data['test_mae'] * model_data['total_samples']) / total_samples,
                'weighted_test_rmse': np.sum(model_data['test_rmse'] * model_data['total_samples']) / total_samples,
                'std_test_r2': model_data['test_r2'].std(),
                'std_test_mae': model_data['test_mae'].std(),
                'min_test_r2': model_data['test_r2'].min(),
                'max_test_r2': model_data['test_r2'].max(),
                'total_samples': total_samples,
                'num_nodes': len(model_data)
            }
        
        return weighted_metrics
    
    def run(self):
        """Run the complete per-node baseline experiment"""
        print("\n" + "="*60)
        print("PER-NODE BASELINE - Asset Utilization Score Prediction")
        print("="*60)
        
        # Load metadata to get node list
        with open(os.path.join(self.data_path, 'metadata.json'), 'r') as f:
            metadata = json.load(f)
        
        # Train models for each node
        for node_id in metadata.get('nodes', {}).keys():
            
            print(f"\nProcessing {node_id}...")
            
            # Load node data
            df = self.load_node_data(node_id)
            print(f"  Loaded {len(df)} samples")
            
            # Prepare data with temporal split
            try:
                X_train, X_test, y_train, y_test, preprocessor = self.prepare_data_with_temporal_split(df)
                print(f"  Training samples: {len(X_train)}, Test samples: {len(X_test)}")
                
                # Train models for this node
                node_results = self.train_node_models(node_id, X_train, X_test, y_train, y_test, preprocessor)
                self.results.extend(node_results)
            except Exception as e:
                print(f"  Error processing {node_id}: {e}")
                print(f"  Skipping this node...")
                continue
        
        # Save all results
        results_df = pd.DataFrame(self.results)
        weighted_metrics = self.calculate_weighted_average(results_df)
        self.save_results()
        
        return results_df, weighted_metrics
    
    def save_results(self):
        """Save results to CSV and create summary"""
        results_df = pd.DataFrame(self.results)
        results_df['timestamp'] = datetime.now()
        results_df['approach'] = 'per_node'
        results_df['target'] = self.target
        
        # Add total_samples column if not present
        if 'total_samples' not in results_df.columns:
            results_df['total_samples'] = results_df['n_train'] + results_df['n_test']
        
        # Save to CSV
        csv_path = os.path.join(self.results_path, 'per_node_asset_utilization_results.csv')
        results_df.to_csv(csv_path, index=False)
        print(f"\nResults saved to: {csv_path}")
        
        # Calculate weighted metrics for summary
        weighted_metrics = self.calculate_weighted_average(results_df)
        
        # Create summary file
        summary_path = os.path.join(self.results_path, 'per_node_asset_utilization_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("PER-NODE BASELINE - ASSET UTILIZATION PREDICTION RESULTS\n")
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
            models = self.get_models()
            for model in models.keys():
                if model in weighted_metrics:
                    metrics = weighted_metrics[model]
                    f.write(f"\n{model.upper()}:\n")
                    f.write(f"  Weighted R² Score: {metrics['weighted_test_r2']:.4f}\n")
                    f.write(f"  Weighted MAE: {metrics['weighted_test_mae']:.4f}\n")
                    f.write(f"  Weighted RMSE: {metrics['weighted_test_rmse']:.4f}\n")
                    f.write(f"  R² Std Dev: {metrics['std_test_r2']:.4f}\n")
                    f.write(f"  R² Range: [{metrics['min_test_r2']:.4f}, {metrics['max_test_r2']:.4f}]\n")
            
            # Performance variation across nodes
            f.write("\n\nPERFORMANCE VARIATION ACROSS NODES:\n")
            f.write("-" * 40 + "\n")
            for model in models.keys():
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
        
        # Print summary by node
        print("\n" + "="*60)
        print("SUMMARY - Per-Node Baseline (Asset Utilization Score)")
        print("="*60)
        
        for node_id in results_df['node_id'].unique():
            node_df = results_df[results_df['node_id'] == node_id]
            print(f"\n{node_id}:")
            print(f"{'Model':<20} {'Test R²':>10} {'Test MAE':>10}")
            print("-"*40)
            for _, row in node_df.iterrows():
                print(f"{row['model']:<20} {row['test_r2']:>10.4f} {row['test_mae']:>10.4f}")
            
            # Best model for this node
            best_model = node_df.loc[node_df['test_r2'].idxmax()]
            print(f"Best: {best_model['model']} (R² = {best_model['test_r2']:.4f})")
        
        # Overall statistics
        print("\n" + "="*60)
        print("OVERALL STATISTICS")
        print("="*60)
        avg_r2_by_model = results_df.groupby('model')['test_r2'].mean()
        print("\nAverage R² by model across all nodes:")
        for model, r2 in avg_r2_by_model.items():
            print(f"  {model:<20}: {r2:.4f}")
        
        best_overall_model = avg_r2_by_model.idxmax()
        print(f"\nBest overall model: {best_overall_model} (avg R² = {avg_r2_by_model[best_overall_model]:.4f})")


if __name__ == "__main__":
    # Run the per-node baseline
    baseline = PerNodeAssetUtilizationBaseline()
    results = baseline.run()