"""Results management for federated learning experiments"""

import os
import json
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any
import joblib


class ResultsManager:
    """Manage saving and loading of experiment results"""
    
    def __init__(self, results_path: str):
        self.results_path = results_path
        os.makedirs(self.results_path, exist_ok=True)
        
    def save_results(self, results: List[Dict[str, Any]], task_name: str) -> None:
        """Save experiment results"""
        # Convert to DataFrame
        results_df = pd.DataFrame([{
            'model_name': r['model_name'],
            'model_type': r['model_type'],
            'use_exact_aggregation': r['use_exact_aggregation'],
            'local_epochs': r['local_epochs'],
            'global_rounds': r['global_rounds'],
            'convergence_round': r['convergence_round'],
            'best_r2': r['best_r2'],
            'final_r2': r['final_r2'],
            'final_mae': r['final_mae'],
            'final_rmse': r['final_rmse'],
            'total_communication_mb': r['total_communication_mb'],
            'total_time_seconds': r['total_time_seconds']
        } for r in results])
        
        # Add timestamp
        results_df['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Save CSV with simple naming
        csv_path = os.path.join(self.results_path, f'federated_{task_name}_results.csv')
        results_df.to_csv(csv_path, index=False)
        print(f"\n\nResults saved to: {csv_path}")
        
        # Find best configuration
        best_idx = results_df['best_r2'].idxmax()
        best_config = results_df.loc[best_idx]
        best_result = results[best_idx]
        
        # Save per-node metrics for ALL models
        all_node_metrics_data = []
        
        # Collect per-node metrics from all results
        for result in results:
            if result.get('final_node_metrics'):
                for node_id, metrics in result['final_node_metrics'].items():
                    all_node_metrics_data.append({
                        'node_id': node_id,
                        'model': result['model_type'],  # Use model type for consistency
                        'task': task_name,
                        'r2': metrics.get('test_r2', metrics.get('r2', 0)),
                        'mae': metrics.get('test_mae', metrics.get('mae', 0)),
                        'rmse': metrics.get('test_rmse', metrics.get('rmse', 0)),
                        'convergence_round': result['convergence_round'],
                        'communication_cost': result['total_communication_mb']
                    })
        
        if all_node_metrics_data:
            # Save ALL models' per-node results
            all_node_metrics_df = pd.DataFrame(all_node_metrics_data)
            
            # Save per-node results for ALL models
            per_node_metrics_path = os.path.join(self.results_path, f'federated_{task_name}_per_node_results.csv')
            all_node_metrics_df.to_csv(per_node_metrics_path, index=False)
            print(f"Per-node metrics saved to: {per_node_metrics_path}")
        
        # Don't save history file to keep results clean
        # History is available in the main results file if needed
        
        # Create summary
        self._create_summary(results_df, best_config, task_name)
        
        # Save best models for each type for SHAP analysis
        self._save_best_models(results, results_df, task_name)
    
    def _create_summary(self, results_df: pd.DataFrame, best_config: pd.Series, task_name: str) -> None:
        """Create summary text file"""
        summary_path = os.path.join(self.results_path, f'federated_{task_name}_summary.txt')
        
        with open(summary_path, 'w') as f:
            f.write(f"IMPROVED FEDERATED LEARNING - {task_name.upper()} SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Best configuration
            f.write("BEST CONFIGURATION:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Model: {best_config['model_name']}\n")
            aggregation_type = "Iterative Sufficient Statistics" if best_config['use_exact_aggregation'] else "FedAvg"
            f.write(f"Aggregation method: {aggregation_type}\n")
            f.write(f"Local epochs: {best_config['local_epochs']}\n")
            f.write(f"Global rounds: {best_config['global_rounds']}\n")
            f.write(f"Best R²: {best_config['best_r2']:.4f}\n")
            f.write(f"Convergence round: {best_config['convergence_round']}\n")
            f.write(f"Total communication: {best_config['total_communication_mb']:.2f} MB\n")
            f.write(f"Total time: {best_config['total_time_seconds']:.2f} seconds\n\n")
            
            # Add per-node performance tables
            per_node_path = os.path.join(self.results_path, f'federated_{task_name}_per_node_results.csv')
            if os.path.exists(per_node_path):
                per_node_df = pd.read_csv(per_node_path)
                
                # R² Table
                f.write("MODEL PERFORMANCE BY NODE (Test R²):\n")
                f.write("-" * 40 + "\n")
                r2_pivot = per_node_df.pivot_table(index='node_id', columns='model', values='r2')
                r2_table = r2_pivot.to_string(float_format=lambda x: f'{x:.4f}')
                f.write(r2_table + "\n\n")
                
                # MAE Table
                f.write("MODEL PERFORMANCE BY NODE (Test MAE):\n")
                f.write("-" * 40 + "\n")
                mae_pivot = per_node_df.pivot_table(index='node_id', columns='model', values='mae')
                mae_table = mae_pivot.to_string(float_format=lambda x: f'{x:.2f}')
                f.write(mae_table + "\n\n")
                
                # RMSE Table
                f.write("MODEL PERFORMANCE BY NODE (Test RMSE):\n")
                f.write("-" * 40 + "\n")
                rmse_pivot = per_node_df.pivot_table(index='node_id', columns='model', values='rmse')
                rmse_table = rmse_pivot.to_string(float_format=lambda x: f'{x:.2f}')
                f.write(rmse_table + "\n\n")
            
            # Comparison
            f.write("COMPARISON OF APPROACHES:\n")
            f.write("-" * 40 + "\n")
            
            fedavg_results = results_df[~results_df['use_exact_aggregation']]
            exact_results = results_df[results_df['use_exact_aggregation']]
            
            if len(fedavg_results) > 0:
                f.write("\nFedAvg Approaches:\n")
                for _, row in fedavg_results.iterrows():
                    f.write(f"  {row['model_name']}: R² = {row['best_r2']:.4f}, ")
                    f.write(f"Conv = {row['convergence_round']}, ")
                    f.write(f"Comm = {row['total_communication_mb']:.2f} MB\n")
            
            if len(exact_results) > 0:
                f.write("\nIterative Sufficient Statistics Approaches:\n")
                for _, row in exact_results.iterrows():
                    f.write(f"  {row['model_name']}: R² = {row['best_r2']:.4f}, ")
                    f.write(f"Conv = {row['convergence_round']}, ")
                    f.write(f"Comm = {row['total_communication_mb']:.2f} MB\n")
            
            # Communication efficiency
            f.write("\n\nCOMMUNICATION EFFICIENCY:\n")
            f.write("-" * 40 + "\n")
            for model_name in results_df['model_name'].unique():
                model_df = results_df[results_df['model_name'] == model_name]
                avg_comm = model_df['total_communication_mb'].mean()
                avg_conv = model_df['convergence_round'].mean()
                f.write(f"{model_name}: {avg_comm:.2f} MB average, {avg_conv:.1f} rounds to converge\n")
        
        print(f"Summary saved to: {summary_path}")
    
    def _save_best_models(self, results: List[Dict[str, Any]], results_df: pd.DataFrame, task_name: str) -> None:
        """Save best model for each type (Ridge, SGD, Neural Network) for SHAP analysis"""
        models_dir = os.path.join(self.results_path, 'models')
        os.makedirs(models_dir, exist_ok=True)
        
        # Identify best model for each type
        model_types_to_save = ['ridge', 'sgd', 'neural_network']
        
        for model_type in model_types_to_save:
            # Find best performing model of this type
            type_results = results_df[results_df['model_type'] == model_type]
            if len(type_results) == 0:
                continue
                
            best_idx = type_results['best_r2'].idxmax()
            best_config = type_results.loc[best_idx]
            
            # Find corresponding result with model
            for result in results:
                if (result['model_type'] == model_type and 
                    result['best_r2'] == best_config['best_r2']):
                    
                    # Check if model is available
                    if 'best_model' in result and result['best_model'] is not None:
                        model_path = os.path.join(models_dir, f'federated_{task_name}_{model_type}_best.pkl')
                        
                        # Also save the scaler if available
                        model_data = {
                            'model': result['best_model'],
                            'scaler': result.get('scaler', None),
                            'metrics': {
                                'r2': best_config['best_r2'],
                                'mae': best_config['final_mae'],
                                'rmse': best_config['final_rmse']
                            },
                            'config': {
                                'use_exact_aggregation': best_config['use_exact_aggregation'],
                                'local_epochs': best_config['local_epochs'],
                                'convergence_round': best_config['convergence_round']
                            }
                        }
                        
                        joblib.dump(model_data, model_path)
                        print(f"Saved best {model_type} model to: {model_path}")
                    break