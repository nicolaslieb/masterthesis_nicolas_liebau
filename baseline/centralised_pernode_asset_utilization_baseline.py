#!/usr/bin/env python3
"""
Centralised Baseline for Asset Utilization Score Prediction
Trains one global model on merged data, then evaluates per company (node) test sets.
Models: Linear Regression, Ridge, ElasticNet, SGDRegressor, Neural Network
"""
import os, json, time, psutil, pandas as pd, numpy as np
from datetime import datetime
from temporal_split_utils import create_temporal_split, validate_temporal_splits
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)

class CentralisedAssetUtilizationBaseline:
    def __init__(self, data_path='data/data_generation/datasets', 
                 results_path='results/baseline',
                 models_path='results/baseline/models'):
        self.data_path = data_path
        self.results_path = results_path
        self.models_path = models_path
        os.makedirs(self.results_path, exist_ok=True)
        os.makedirs(self.models_path, exist_ok=True)

        self.target = 'asset_utilization_score'
        self.per_node_results = []
        self.current_df = None
        self.results = []

        self.numerical_features = ['hour', 'day_of_week', 'month', 'is_weekend', 'is_holiday', 'origin_lat', 'origin_lon', 'dest_lat', 'dest_lon', 'distance_km', 'transfer_time_hours', 'vehicle_capacity_teu', 'payload_weight_kg', 'total_weight_kg', 'container_teu', 'container_utilization', 'temperature_celsius', 'is_raining', 'wind_speed_kmh', 'congestion_origin', 'congestion_destination', 'holiday_impact_factor', 'is_hazmat', 'is_refrigerated', 'is_fragile', 'priority_level', 'driving_hours_today', 'driving_hours_week', 'needs_rest_break', 'num_legs']
        self.categorical_features = ['season', 'origin', 'destination', 'origin_type', 'dest_type', 'origin_region', 'dest_region', 'route_type', 'vehicle_class', 'vehicle_emission_class', 'container_type', 'node_specialization']

        self.models = {
            'ridge': Ridge(alpha=1.0, random_state=42),
            'sgd': SGDRegressor(max_iter=1000, tol=1e-3, random_state=42, early_stopping=True),
            'neural_network': MLPRegressor(hidden_layer_sizes=(100), max_iter=500,
                                           early_stopping=True, validation_fraction=0.1,
                                           n_iter_no_change=10, random_state=42)
        }

    def load_and_merge_data(self):
        with open(os.path.join(self.data_path, 'metadata.json'), 'r') as f:
            metadata = json.load(f)
        dfs = []
        for node_id in metadata.get('nodes', {}).keys():
            
            df = pd.read_csv(os.path.join(self.data_path, f'{node_id}_data.csv'))
            dfs.append(df)
        merged_df = pd.concat(dfs, ignore_index=True)
        if 'timestamp' in merged_df.columns:
            merged_df['timestamp'] = pd.to_datetime(merged_df['timestamp'])
        return merged_df

    def prepare_data(self, df):
        X = df[self.numerical_features + self.categorical_features]
        y = df[self.target]
        return X, y

    def create_preprocessor(self):
        num = StandardScaler()
        # use sparse_output=False for newer sklearn; if older sklearn, users can replace with sparse=False
        cat = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
        return ColumnTransformer([('num', num, self.numerical_features),
                                  ('cat', cat, self.categorical_features)])

    def calculate_mape(self, y_true, y_pred):
        mask = y_true != 0
        return float(np.mean(np.abs((y_true[mask]-y_pred[mask]) / y_true[mask])) * 100)

    def get_memory_usage(self):
        return psutil.Process().memory_info().rss / 1024 / 1024

    
    def temporal_split(self, X, y, df, train_ratio=0.8):
        """Perform temporal split on the centralized data"""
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
        
        # Store test_df for per-node evaluation
        self.test_df = test_df
        
        return X_train, X_test, y_train, y_test

    def stratified_split_by_node(self, X, y, df, test_size=0.2):
        node_ids = df['node_id'].values
        train_idx, test_idx = [], []
        for node in np.unique(node_ids):
            idx = np.where(node_ids == node)[0]
            node_train, node_test = train_test_split(idx, test_size=test_size, random_state=42)
            train_idx.extend(node_train); test_idx.extend(node_test)
        train_idx = np.array(train_idx); test_idx = np.array(test_idx)
        np.random.shuffle(train_idx); np.random.shuffle(test_idx)
        return (X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx])

    def train_and_evaluate(self, X_train, X_test, y_train, y_test):
        preprocessor = self.create_preprocessor()
        for model_name, model in self.models.items():
            mem_before = self.get_memory_usage()
            pipeline = Pipeline([('preprocessor', preprocessor), ('model', model)])
            start = time.time()

            if model_name == 'sgd':
                y_scaler = StandardScaler()
                y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1,1)).ravel()
                pipeline.fit(X_train, y_train_scaled)
                y_pred_train = y_scaler.inverse_transform(pipeline.predict(X_train).reshape(-1,1)).ravel()
                y_pred_test = y_scaler.inverse_transform(pipeline.predict(X_test).reshape(-1,1)).ravel()
            else:
                pipeline.fit(X_train, y_train)
                y_pred_train = pipeline.predict(X_train)
                y_pred_test = pipeline.predict(X_test)

            train_time = time.time() - start
            mem_used = self.get_memory_usage() - mem_before

            # global metrics
            train_mae = mean_absolute_error(y_train, y_pred_train)
            train_mape = self.calculate_mape(y_train.values, y_pred_train)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            train_r2 = r2_score(y_train, y_pred_train)

            test_mae = mean_absolute_error(y_test, y_pred_test)
            test_mape = self.calculate_mape(y_test.values, y_pred_test)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            test_r2 = r2_score(y_test, y_pred_test)

            self.results.append({
                'model': model_name, 'target': self.target,
                'train_samples': len(X_train), 'test_samples': len(X_test),
                'train_mae': train_mae, 'train_mape': train_mape, 'train_rmse': train_rmse, 'train_r2': train_r2,
                'test_mae': test_mae, 'test_mape': test_mape, 'test_rmse': test_rmse, 'test_r2': test_r2,
                'training_time_seconds': train_time, 'memory_used_mb': mem_used
            })

            # per-node metrics on test set
            # Use the test_df stored during temporal_split which has proper node_id values
            if hasattr(self, 'test_df'):
                node_ids_test = self.test_df['node_id'].values
            else:
                # Fallback to old method if test_df not available
                node_ids_test = self.current_df.loc[X_test.index, 'node_id'].values
            
            for node in np.unique(node_ids_test):
                mask = node_ids_test == node
                y_true_node = y_test.values[mask]
                y_pred_node = y_pred_test[mask]
                self.per_node_results.append({
                    'model': model_name, 'node_id': node, 'n_test_samples': int(mask.sum()),
                    'test_r2': float(r2_score(y_true_node, y_pred_node)) if mask.sum() > 1 else np.nan,
                    'test_mae': float(mean_absolute_error(y_true_node, y_pred_node)),
                    'test_mape': float(self.calculate_mape(y_true_node, y_pred_node)),
                    'test_rmse': float(np.sqrt(mean_squared_error(y_true_node, y_pred_node)))
                })

            # save model
            model_path = os.path.join(self.models_path, f'centralised_asset_utilization_{model_name}.pkl')
            if model_name == 'sgd':
                joblib.dump(model, model_path)
            else:
                joblib.dump(model, model_path)


    def calculate_weighted_average(self, per_node_df):
        weighted = {}
        for model in per_node_df['model'].unique():
            md = per_node_df[per_node_df['model'] == model].copy()
            if md.empty:
                continue
            w = md['n_test_samples'].values.astype(float)
            w = w / w.sum() if w.sum() > 0 else np.ones_like(w)
            weighted[model] = {
                'weighted_test_r2': float(np.nansum(md['test_r2'].values * w)),
                'weighted_test_mae': float(np.sum(md['test_mae'].values * w)),
                'weighted_test_mape': float(np.sum(md['test_mape'].values * w)),
                'weighted_test_rmse': float(np.sum(md['test_rmse'].values * w)),
                'std_test_r2': float(md['test_r2'].std(skipna=True) if len(md) > 1 else 0.0),
                'std_test_mae': float(md['test_mae'].std() if len(md) > 1 else 0.0),
                'min_test_r2': float(md['test_r2'].min(skipna=True) if len(md) > 0 else 0.0),
                'max_test_r2': float(md['test_r2'].max(skipna=True) if len(md) > 0 else 0.0),
                'total_samples': int(md['n_test_samples'].sum()),
                'num_nodes': int(len(md))
            }
        return weighted

    def save_results(self):
        results_df = pd.DataFrame(self.results)
        results_df['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        # global (one row per model)
        global_path = os.path.join(self.results_path, 'centralised_eta_results.csv')
        results_df.to_csv(global_path, index=False)
        # per-node
        per_node_df = pd.DataFrame(self.per_node_results)
        per_node_path = os.path.join(self.results_path, 'centralised_asset_utilization_per_node_results.csv')
        per_node_df.to_csv(per_node_path, index=False)
        # weighted
        weighted = self.calculate_weighted_average(per_node_df)
        # summary text
        summary_path = os.path.join(self.results_path, 'centralised_asset_utilization_per_node_summary.txt')
        with open(summary_path, 'w') as f:
            f.write("CENTRALISED (GLOBAL MODEL) EVALUATED PER NODE\n")
            f.write("="*60 + "\n\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            if not per_node_df.empty:
                counts = per_node_df.groupby('node_id')['n_test_samples'].sum()
                f.write("NODES AND TEST SAMPLE COUNTS:\n")
                f.write("-"*40 + "\n")
                for nid, n in counts.items():
                    f.write(f"  Node {nid}: {int(n)} test samples\n")
                f.write(f"\nTotal samples across all nodes: {int(counts.sum())}\n\n")
                f.write("MODEL PERFORMANCE BY NODE (Test R²):\n")
                f.write("-" * 40 + "\n")
                pivot_r2 = per_node_df.pivot(index='node_id', columns='model', values='test_r2')
                # Reorder columns to match federated/gossip format
                if 'neural_network' in pivot_r2.columns and 'ridge' in pivot_r2.columns and 'sgd' in pivot_r2.columns:
                    pivot_r2 = pivot_r2[['neural_network', 'ridge', 'sgd']]
                f.write(pivot_r2.round(4).to_string())
                f.write("\n\n")
                
                f.write("MODEL PERFORMANCE BY NODE (Test MAE):\n")
                f.write("-" * 40 + "\n")
                pivot_mae = per_node_df.pivot(index='node_id', columns='model', values='test_mae')
                if 'neural_network' in pivot_mae.columns and 'ridge' in pivot_mae.columns and 'sgd' in pivot_mae.columns:
                    pivot_mae = pivot_mae[['neural_network', 'ridge', 'sgd']]
                f.write(pivot_mae.round(2).to_string())
                f.write("\n\n")
                
                f.write("MODEL PERFORMANCE BY NODE (Test RMSE):\n")
                f.write("-" * 40 + "\n")
                pivot_rmse = per_node_df.pivot(index='node_id', columns='model', values='test_rmse')
                if 'neural_network' in pivot_rmse.columns and 'ridge' in pivot_rmse.columns and 'sgd' in pivot_rmse.columns:
                    pivot_rmse = pivot_rmse[['neural_network', 'ridge', 'sgd']]
                f.write(pivot_rmse.round(2).to_string())
                f.write("\n\n")
            f.write("WEIGHTED AVERAGE PERFORMANCE ACROSS NODES:\n")
            f.write("-"*40 + "\n")
            for model, met in weighted.items():
                f.write(f"\n{model.upper()}:\n")
                f.write(f"  Weighted R²: {met['weighted_test_r2']:.4f} (std: {met['std_test_r2']:.4f})\n")
                f.write(f"  Weighted MAE: {met['weighted_test_mae']:.4f}\n")
                f.write(f"  Weighted MAPE: {met['weighted_test_mape']:.2f}%\n")
                f.write(f"  Weighted RMSE: {met['weighted_test_rmse']:.4f}\n")
        # comparison csv
        cmp_df = pd.DataFrame.from_dict(weighted, orient='index'); cmp_df.index.name='model'
        cmp_path = os.path.join(self.results_path, 'centralised_asset_utilization_per_node_comparison.csv')
        cmp_df.to_csv(cmp_path)
        return results_df, weighted

    def run(self):
        print("="*70); print("CENTRALISED BASELINE - ASSET UTILIZATION PREDICTION"); print("="*70)
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        df = self.load_and_merge_data(); self.current_df = df
        X, y = self.prepare_data(df)
        X_train, X_test, y_train, y_test = self.temporal_split(X, y, df)
        self.train_and_evaluate(X_train, X_test, y_train, y_test)
        results_df, weighted = self.save_results()
        print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        return results_df, weighted

if __name__ == "__main__":
    baseline = CentralisedAssetUtilizationBaseline()
    results_df, weighted = baseline.run()
    print("\n" + "="*70)
    print("FINAL RESULTS - CENTRALISED ASSET UTILIZATION BASELINE")
    print("="*70)
    try:
        print(results_df[['model','test_r2','test_mae','test_rmse','training_time_seconds']].to_string(index=False))
    except Exception:
        print(results_df.head().to_string(index=False))
