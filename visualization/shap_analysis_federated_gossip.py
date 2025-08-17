#!/usr/bin/env python3
"""
SHAP Analysis for Federated and Gossip Learning Paradigms
Analyzes feature importance for privacy-preserving approaches only
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
from typing import Optional, Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from federated.utils.privacy_preserving_preprocessor import PrivacyPreservingPreprocessor


class FederatedGossipSHAPAnalyzer:
    """SHAP analysis specifically for Federated and Gossip learning models"""
    
    def __init__(self, base_path: str = '.'):
        self.base_path = base_path
        self.results_path = os.path.join(base_path, 'results')
        self.shap_output_path = os.path.join(self.results_path, 'shap_federated_gossip')
        os.makedirs(self.shap_output_path, exist_ok=True)
        
        # Initialize JavaScript for SHAP plots
        shap.initjs()
        
        # Paradigms to analyze (privacy-preserving only)
        self.paradigms = ['federated', 'gossip']
        
        # Tasks to analyze
        self.tasks = ['eta', 'cost_per_teu_km', 'asset_utilization']
        self.task_display_names = {
            'eta': 'ETA Prediction',
            'cost_per_teu_km': 'Cost per TEU-km',
            'asset_utilization': 'Asset Utilization'
        }
        
        # Model types
        self.model_types = ['ridge', 'sgd', 'neural_network']
        self.model_display_names = {
            'ridge': 'Ridge Regression',
            'sgd': 'SGD Regressor',
            'neural_network': 'Neural Network'
        }
        
        # Define base features (consistent with federated/gossip training)
        self.base_numerical_features = [
            'hour', 'day_of_week', 'month', 'is_weekend', 'is_holiday',
            'origin_lat', 'origin_lon', 'dest_lat', 'dest_lon', 'distance_km',
            'transfer_time_hours', 'vehicle_capacity_teu', 'payload_weight_kg',
            'total_weight_kg', 'container_teu', 'container_utilization',
            'temperature_celsius', 'is_raining', 'wind_speed_kmh',
            'congestion_origin', 'congestion_destination', 'holiday_impact_factor',
            'is_hazmat', 'is_refrigerated', 'is_fragile', 'priority_level',
            'driving_hours_today', 'driving_hours_week', 'needs_rest_break', 'num_legs'
        ]
        
        self.base_categorical_features = [
            'season', 'origin', 'destination', 'origin_type', 'dest_type',
            'origin_region', 'dest_region', 'route_type', 'vehicle_class',
            'vehicle_emission_class', 'container_type', 'node_specialization'
        ]
        
        # Target column mapping
        self.target_mapping = {
            'eta': 'eta_hours',
            'cost_per_teu_km': 'fuel_consumption_liters',  # Will be converted
            'asset_utilization': 'handling_time_hours'  # Will be converted
        }
        
    def load_test_data(self, node_id: str = 'NODE_000') -> pd.DataFrame:
        """Load test data for a specific node"""
        data_path = os.path.join(self.base_path, f'data/data_generation/datasets/{node_id}_data.csv')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        df = pd.read_csv(data_path)
        
        # Convert timestamp to datetime if present
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values('timestamp')
        
        # Take last 20% as test data (consistent with training)
        split_idx = int(len(df) * 0.8)
        df_test = df.iloc[split_idx:].copy()
        
        # Add derived targets if missing
        if 'cost_per_teu_km' not in df_test.columns:
            if 'fuel_consumption_liters' in df_test.columns:
                df_test['cost_per_teu_km'] = (
                    (df_test['fuel_consumption_liters'] * 1.5) / 
                    (df_test['distance_km'] * df_test['container_teu'].clip(lower=0.1))
                )
        
        if 'asset_utilization_score' not in df_test.columns:
            if 'handling_time_hours' in df_test.columns:
                df_test['asset_utilization_score'] = 100 * (1 - df_test['handling_time_hours'] / 24)
                df_test['asset_utilization_score'] = df_test['asset_utilization_score'].clip(0, 100)
        
        return df_test
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[str], PrivacyPreservingPreprocessor]:
        """Preprocess data using the same method as federated/gossip training"""
        # Initialize preprocessor
        preprocessor = PrivacyPreservingPreprocessor(
            numerical_features=self.base_numerical_features,
            categorical_features=self.base_categorical_features
        )
        
        # Select feature columns
        feature_cols = self.base_numerical_features + self.base_categorical_features
        X = df[feature_cols].copy()
        
        # Fit and transform
        X_processed = preprocessor.fit_transform(X)
        
        # Generate feature names
        feature_names = self.base_numerical_features.copy()
        
        # Add one-hot encoded categorical feature names
        for cat_feature in self.base_categorical_features:
            if cat_feature in preprocessor.categorical_schemas:
                unique_values = preprocessor.categorical_schemas[cat_feature]
                # Skip first value (reference category in one-hot encoding)
                for value in unique_values[1:]:
                    feature_names.append(f"{cat_feature}_{value}")
        
        # Ensure feature count matches
        if len(feature_names) != X_processed.shape[1]:
            print(f"Warning: Feature name mismatch. Expected {X_processed.shape[1]}, got {len(feature_names)}")
            # Use generic names if mismatch
            feature_names = [f"Feature_{i}" for i in range(X_processed.shape[1])]
        
        return X_processed, feature_names, preprocessor
    
    def load_model(self, paradigm: str, task: str, model_type: str) -> Optional[Any]:
        """Load a trained model"""
        # Try different naming patterns
        model_paths = [
            f'{paradigm}/models/{paradigm}_{task}_prediction_{model_type}_best.pkl',
            f'{paradigm}/models/{paradigm}_{task}_{model_type}_best.pkl',
            f'{paradigm}/models/{paradigm}_{task}_prediction_improved_{model_type}_best.pkl'
        ]
        
        for model_path_template in model_paths:
            model_path = os.path.join(self.results_path, model_path_template)
            if os.path.exists(model_path):
                try:
                    model_data = joblib.load(model_path)
                    if isinstance(model_data, dict):
                        return model_data.get('model')
                    return model_data
                except Exception as e:
                    print(f"Error loading {model_path}: {e}")
        
        print(f"Model not found: {paradigm} {task} {model_type}")
        return None
    
    def calculate_shap_values(self, model: Any, X: np.ndarray, feature_names: List[str], 
                             model_type: str, sample_size: int = 100) -> Optional[Dict]:
        """Calculate SHAP values for a model"""
        if model is None:
            return None
        
        try:
            # Convert to DataFrame for SHAP
            X_df = pd.DataFrame(X, columns=feature_names)
            
            # Sample data if too large
            if len(X_df) > sample_size:
                X_sample = shap.sample(X_df, sample_size)
            else:
                X_sample = X_df
            
            # Create appropriate explainer based on model type
            if model_type == 'neural_network':
                # For neural networks, use KernelExplainer with smaller background
                background = shap.sample(X_df, min(50, len(X_df)))
                explainer = shap.KernelExplainer(model.predict, background)
                # Calculate for even smaller sample to speed up
                shap_sample = X_sample.iloc[:min(30, len(X_sample))]
                shap_values = explainer.shap_values(shap_sample)
            elif model_type in ['ridge', 'sgd']:
                # For linear models, use LinearExplainer
                explainer = shap.LinearExplainer(model, X_sample)
                shap_values = explainer.shap_values(X_sample)
                shap_sample = X_sample
            else:
                # Fallback to TreeExplainer or KernelExplainer
                try:
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_sample)
                    shap_sample = X_sample
                except:
                    background = shap.sample(X_df, min(50, len(X_df)))
                    explainer = shap.KernelExplainer(model.predict, background)
                    shap_sample = X_sample.iloc[:min(30, len(X_sample))]
                    shap_values = explainer.shap_values(shap_sample)
            
            return {
                'values': shap_values,
                'data': shap_sample,
                'feature_names': feature_names,
                'explainer': explainer
            }
            
        except Exception as e:
            print(f"Error calculating SHAP values: {e}")
            return None
    
    def plot_feature_importance(self, shap_results: Dict[str, Dict], task: str):
        """Create feature importance plots for a task"""
        task_display = self.task_display_names.get(task, task)
        
        # Create figure with subplots for each paradigm-model combination
        n_paradigms = len(self.paradigms)
        n_models = len(self.model_types)
        
        fig, axes = plt.subplots(n_paradigms, n_models, figsize=(20, 10))
        if n_paradigms == 1:
            axes = axes.reshape(1, -1)
        
        for p_idx, paradigm in enumerate(self.paradigms):
            for m_idx, model_type in enumerate(self.model_types):
                ax = axes[p_idx, m_idx]
                
                key = f"{paradigm}_{model_type}"
                if key in shap_results and shap_results[key] is not None:
                    shap_data = shap_results[key]
                    
                    # Calculate mean absolute SHAP values
                    mean_shap = np.abs(shap_data['values']).mean(axis=0)
                    
                    # Get top 15 features
                    top_indices = np.argsort(mean_shap)[-15:]
                    top_features = [shap_data['feature_names'][i] for i in top_indices]
                    top_values = mean_shap[top_indices]
                    
                    # Create horizontal bar plot
                    y_pos = np.arange(len(top_features))
                    ax.barh(y_pos, top_values, color='steelblue')
                    ax.set_yticks(y_pos)
                    ax.set_yticklabels(top_features, fontsize=8)
                    ax.set_xlabel('Mean |SHAP value|', fontsize=10)
                    ax.set_title(f'{paradigm.capitalize()} - {self.model_display_names[model_type]}',
                               fontsize=11, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                else:
                    ax.text(0.5, 0.5, 'No data available', 
                           ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'{paradigm.capitalize()} - {self.model_display_names[model_type]}',
                               fontsize=11)
        
        plt.suptitle(f'Feature Importance Analysis - {task_display}', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        output_path = os.path.join(self.shap_output_path, f'{task}_feature_importance.png')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved feature importance plot: {output_path}")
    
    def create_summary_plots(self, shap_results: Dict[str, Dict], task: str):
        """Create SHAP summary plots"""
        task_display = self.task_display_names.get(task, task)
        
        for paradigm in self.paradigms:
            for model_type in self.model_types:
                key = f"{paradigm}_{model_type}"
                if key in shap_results and shap_results[key] is not None:
                    shap_data = shap_results[key]
                    
                    # Create summary plot
                    plt.figure(figsize=(10, 6))
                    shap.summary_plot(
                        shap_data['values'], 
                        shap_data['data'],
                        feature_names=shap_data['feature_names'],
                        show=False,
                        max_display=20
                    )
                    plt.title(f'{task_display} - {paradigm.capitalize()} {self.model_display_names[model_type]}',
                             fontsize=14, fontweight='bold')
                    
                    output_path = os.path.join(
                        self.shap_output_path, 
                        f'{task}_{paradigm}_{model_type}_summary.png'
                    )
                    plt.savefig(output_path, dpi=150, bbox_inches='tight')
                    plt.close()
                    print(f"Saved summary plot: {output_path}")
    
    def generate_feature_importance_table(self, shap_results: Dict[str, Dict], task: str):
        """Generate a table of top features for each model"""
        rows = []
        
        for paradigm in self.paradigms:
            for model_type in self.model_types:
                key = f"{paradigm}_{model_type}"
                if key in shap_results and shap_results[key] is not None:
                    shap_data = shap_results[key]
                    
                    # Calculate mean absolute SHAP values
                    mean_shap = np.abs(shap_data['values']).mean(axis=0)
                    
                    # Get top 10 features
                    top_indices = np.argsort(mean_shap)[-10:][::-1]
                    
                    for rank, idx in enumerate(top_indices, 1):
                        rows.append({
                            'Task': self.task_display_names.get(task, task),
                            'Paradigm': paradigm.capitalize(),
                            'Model': self.model_display_names[model_type],
                            'Rank': rank,
                            'Feature': shap_data['feature_names'][idx],
                            'Importance': mean_shap[idx]
                        })
        
        if rows:
            df = pd.DataFrame(rows)
            output_path = os.path.join(self.shap_output_path, f'{task}_feature_importance_table.csv')
            df.to_csv(output_path, index=False)
            print(f"Saved feature importance table: {output_path}")
            
            # Display top 5 features for each model
            print(f"\nTop 5 Features for {self.task_display_names.get(task, task)}:")
            print("="*80)
            for paradigm in self.paradigms:
                for model_type in self.model_types:
                    subset = df[(df['Paradigm'] == paradigm.capitalize()) & 
                              (df['Model'] == self.model_display_names[model_type]) & 
                              (df['Rank'] <= 5)]
                    if not subset.empty:
                        print(f"\n{paradigm.capitalize()} - {self.model_display_names[model_type]}:")
                        for _, row in subset.iterrows():
                            print(f"  {row['Rank']}. {row['Feature']}: {row['Importance']:.4f}")
    
    def analyze_task(self, task: str, node_id: str = 'NODE_000'):
        """Run complete SHAP analysis for a task"""
        print(f"\n{'='*60}")
        print(f"Analyzing task: {self.task_display_names.get(task, task)}")
        print(f"{'='*60}")
        
        # Load test data
        print(f"Loading test data from {node_id}...")
        df_test = self.load_test_data(node_id)
        
        # Preprocess data
        print("Preprocessing data...")
        X_processed, feature_names, preprocessor = self.preprocess_data(df_test)
        
        # Get target values
        target_col = self.target_mapping.get(task, task)
        if task == 'cost_per_teu_km':
            y_test = df_test['cost_per_teu_km'].values
        elif task == 'asset_utilization':
            y_test = df_test['asset_utilization_score'].values
        else:
            y_test = df_test[target_col].values
        
        # Calculate SHAP values for each paradigm and model
        shap_results = {}
        
        for paradigm in self.paradigms:
            print(f"\nAnalyzing {paradigm} models...")
            
            for model_type in self.model_types:
                print(f"  Processing {model_type}...")
                
                # Load model
                model = self.load_model(paradigm, task, model_type)
                if model is not None:
                    # Calculate SHAP values
                    shap_data = self.calculate_shap_values(
                        model, X_processed, feature_names, model_type
                    )
                    
                    if shap_data is not None:
                        shap_results[f"{paradigm}_{model_type}"] = shap_data
                        
                        # Calculate and display model performance
                        try:
                            predictions = model.predict(X_processed)
                            from sklearn.metrics import r2_score, mean_absolute_error
                            r2 = r2_score(y_test, predictions)
                            mae = mean_absolute_error(y_test, predictions)
                            print(f"    R²: {r2:.4f}, MAE: {mae:.4f}")
                        except Exception as e:
                            print(f"    Could not calculate metrics: {e}")
                    else:
                        print(f"    Failed to calculate SHAP values")
                else:
                    print(f"    Model not found")
        
        # Generate visualizations
        if shap_results:
            print(f"\nGenerating visualizations for {task}...")
            self.plot_feature_importance(shap_results, task)
            self.create_summary_plots(shap_results, task)
            self.generate_feature_importance_table(shap_results, task)
        else:
            print(f"No SHAP results available for {task}")
    
    def run_complete_analysis(self):
        """Run SHAP analysis for all tasks"""
        print("\n" + "="*80)
        print("SHAP ANALYSIS FOR FEDERATED AND GOSSIP LEARNING")
        print("="*80)
        
        # Analyze each task
        for task in self.tasks:
            self.analyze_task(task)
        
        # Create comparative visualizations
        self.create_comparative_plots()
        
        print("\n" + "="*80)
        print("ANALYSIS COMPLETE")
        print(f"Results saved to: {self.shap_output_path}")
        print("="*80)
    
    def create_comparative_plots(self):
        """Create plots comparing feature importance across paradigms"""
        print("\nCreating comparative visualizations...")
        
        # Combine all feature importance tables
        all_tables = []
        for task in self.tasks:
            table_path = os.path.join(self.shap_output_path, f'{task}_feature_importance_table.csv')
            if os.path.exists(table_path):
                df = pd.read_csv(table_path)
                all_tables.append(df)
        
        if all_tables:
            combined_df = pd.concat(all_tables, ignore_index=True)
            
            # Save combined table
            combined_path = os.path.join(self.shap_output_path, 'all_tasks_feature_importance.csv')
            combined_df.to_csv(combined_path, index=False)
            print(f"Saved combined feature importance table: {combined_path}")
            
            # Create heatmap of top features across all models
            self.create_feature_heatmap(combined_df)
    
    def create_feature_heatmap(self, df: pd.DataFrame):
        """Create heatmap showing feature importance across all models"""
        # Get top 20 most important features overall
        top_features = (df.groupby('Feature')['Importance']
                         .mean()
                         .nlargest(20)
                         .index
                         .tolist())
        
        # Create pivot table
        pivot_data = []
        for task in self.tasks:
            for paradigm in self.paradigms:
                for model in self.model_types:
                    subset = df[(df['Task'] == self.task_display_names[task]) & 
                              (df['Paradigm'] == paradigm.capitalize()) & 
                              (df['Model'] == self.model_display_names[model])]
                    
                    row = {
                        'Model': f"{task[:3].upper()}-{paradigm[:3].upper()}-{model[:3].upper()}"
                    }
                    
                    for feature in top_features:
                        feature_data = subset[subset['Feature'] == feature]
                        if not feature_data.empty:
                            row[feature] = feature_data['Importance'].values[0]
                        else:
                            row[feature] = 0
                    
                    pivot_data.append(row)
        
        if pivot_data:
            pivot_df = pd.DataFrame(pivot_data)
            pivot_df = pivot_df.set_index('Model')
            
            # Create heatmap
            plt.figure(figsize=(16, 12))
            sns.heatmap(pivot_df.T, cmap='YlOrRd', annot=False, fmt='.2f', 
                       cbar_kws={'label': 'Feature Importance'})
            plt.title('Feature Importance Heatmap - Federated vs Gossip Learning', 
                     fontsize=16, fontweight='bold')
            plt.xlabel('Model Configuration', fontsize=12)
            plt.ylabel('Feature', fontsize=12)
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            
            output_path = os.path.join(self.shap_output_path, 'feature_importance_heatmap.png')
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved feature importance heatmap: {output_path}")


def main():
    """Main execution function"""
    analyzer = FederatedGossipSHAPAnalyzer()
    analyzer.run_complete_analysis()


if __name__ == "__main__":
    main()