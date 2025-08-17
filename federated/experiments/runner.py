"""FL experiment runner"""

import os
import json
import time
import copy
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
from datetime import datetime

from ..core.node import FederatedNode
from ..core.server import FederatedServer
from ..tasks.base_task import FederatedTask
from ..utils.communication import calculate_communication_cost
from ..utils.metrics import aggregate_metrics
from ..utils.privacy_preserving_preprocessor import PrivacyPreservingPreprocessor
from .config import ExperimentConfig
from .results_manager import ResultsManager


class FederatedExperimentRunner:
    # federated exp runner
    
    def __init__(self, config: ExperimentConfig = None):
        self.config = config or ExperimentConfig()
        self.results_manager = ResultsManager(self.config.results_path)
        
        # seed
        np.random.seed(self.config.random_seed)
        
    def load_nodes_for_task(self, task: FederatedTask, use_privacy_preserving: bool = True) -> Dict[str, FederatedNode]:
        # setup federated nodes
        print(f"Loading data for all nodes (privacy_preserving={use_privacy_preserving})...")
        
        # load metadata
        metadata_path = os.path.join(self.config.data_path, 'metadata.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        nodes = {}
        
        # load each node
        node_ids = list(metadata.get('nodes', {}).keys())[:self.config.n_nodes]
        
        if use_privacy_preserving:
            # node-local preprocessing
            for node_id in node_ids:
                df = pd.read_csv(os.path.join(self.config.data_path, f'{node_id}_data.csv'))
                
                # timestamp conversion
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                
                # FL node
                node = FederatedNode(node_id, df, task.config.target_column)
                node.prepare_data(
                    task.config.numerical_features, 
                    task.config.categorical_features,
                    self.config.test_size
                )
                
                # privacy preprocessor
                preprocessor = PrivacyPreservingPreprocessor(
                    numerical_features=task.config.numerical_features,
                    categorical_features=task.config.categorical_features
                )
                node.set_preprocessor(preprocessor)
                node.preprocess_data()
                
                nodes[node_id] = node
                
            # dimension check
            dimensions = [node.X_train_preprocessed.shape[1] for node in nodes.values()]
            print(f"Node feature dimensions after preprocessing: {dimensions}")
            if len(set(dimensions)) == 1:
                print(f"All nodes aligned to dimension: {dimensions[0]}")
            else:
                print(f"WARNING: Nodes have different dimensions: {set(dimensions)}")
        else:
            # WARNING: global preprocessor - privacy leak
            print("WARNING: Using legacy global preprocessor (privacy violation)")
            global_preprocessor = self._create_global_preprocessor(task)
            
            for node_id in node_ids:
                df = pd.read_csv(os.path.join(self.config.data_path, f'{node_id}_data.csv'))
                
                # timestamp conversion
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                
                # FL node
                node = FederatedNode(node_id, df, task.config.target_column)
                node.prepare_data(
                    task.config.numerical_features, 
                    task.config.categorical_features,
                    self.config.test_size
                )
                
                # Set preprocessor and preprocess
                node.set_preprocessor(copy.deepcopy(global_preprocessor))
                node.preprocess_data()
                
                nodes[node_id] = node
            
        return nodes
    
    def _create_global_preprocessor(self, task: FederatedTask):
        # fit preprocessor globally (breaks privacy)
        # baseline comparison only
        print("Creating global preprocessor (PRIVACY VIOLATION)...")
        
        # collect all features
        all_X = []
        metadata_path = os.path.join(self.config.data_path, 'metadata.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # merge node data
        node_ids = list(metadata.get('nodes', {}).keys())[:self.config.n_nodes]
        for node_id in node_ids:
            df = pd.read_csv(os.path.join(self.config.data_path, f'{node_id}_data.csv'))
            X = df[task.config.numerical_features + task.config.categorical_features]
            all_X.append(X)
        
        # global fit
        all_X_combined = pd.concat(all_X, ignore_index=True)
        preprocessor = task.create_preprocessor()
        preprocessor.fit(all_X_combined)
        
        # output shape
        dummy_transformed = preprocessor.transform(all_X_combined[:1])
        print(f"Global preprocessor fitted. Feature dimension: {dummy_transformed.shape[1]}")
        
        return preprocessor
    
    def run_single_experiment(self, task: FederatedTask, model_config: Dict[str, Any],
                            local_epochs: int, global_rounds: int,
                            nodes: Dict[str, FederatedNode],
                            use_personalization: bool = False,
                            use_finetuning: bool = False,
                            early_stopping: bool = True,
                            patience: int = 10) -> Dict[str, Any]:
        # run federated rounds
        model_type = model_config['type']
        model_name = model_config['name']
        use_exact = model_config['use_exact']
        
        print(f"\nRunning FL: {model_name}, local_epochs={local_epochs}, rounds={global_rounds}")
        
        # Enable personalization if requested
        if use_personalization:
            print("  Personalization ENABLED - keeping final layers local")
            for node in nodes.values():
                node.use_personalization = True
        
        # Initialize server
        server = FederatedServer(model_type, use_exact_aggregation=use_exact)
        
        # Get input dimension
        first_node = next(iter(nodes.values()))
        input_dim = first_node.X_train_preprocessed.shape[1]
        
        # Initialize global model
        global_model = server.initialize_model(input_dim)
        
        # For neural network, use improved initialization
        if model_type == 'neural_network':
            # Import the fix module
            from ..core.nn_fix import create_consistent_nn_model
            
            # Replace server's model with consistently initialized one
            global_model = create_consistent_nn_model(input_dim, random_state=42)
            server.global_model = global_model
        
        # Distribute initial model (except for exact aggregation)
        if not use_exact:
            for node in nodes.values():
                if model_type == 'neural_network':
                    # For NN, ensure all nodes get EXACTLY the same initialized model
                    node.set_model(copy.deepcopy(global_model))
                else:
                    node.set_model(copy.deepcopy(global_model))
        
        # Training loop
        communication_costs = []
        convergence_achieved = False
        rounds_without_improvement = 0
        best_round_r2 = -np.inf
        
        for round_num in range(global_rounds):
            round_start_time = time.time()
            round_comm_cost = 0
            
            if use_exact and model_type == 'ridge':
                # Exact aggregation path
                node_statistics = {}
                
                for node_id, node in nodes.items():
                    stats = node.get_sufficient_statistics()
                    node_statistics[node_id] = stats
                    round_comm_cost += calculate_communication_cost(stats)
                
                # Aggregate and get parameters
                result = server.aggregate_models(node_statistics, None)
                
                # Distribute model
                for node in nodes.values():
                    node.model = copy.deepcopy(server.global_model)
                    round_comm_cost += calculate_communication_cost(result)
                    
            else:
                # FedAvg path
                node_parameters = {}
                node_weights = {}
                
                for node_id, node in nodes.items():
                    # Train locally
                    if model_type == 'neural_network':
                        # Use only 1 epoch for neural networks to prevent divergence
                        nn_epochs = 1 if round_num > 0 else min(2, local_epochs)
                        node.train_local_nn(epochs=nn_epochs)
                    else:  # SGD
                        node.train_local_sgd(epochs=local_epochs)
                    
                    # Save personalized layers after first training round if enabled
                    if round_num == 0 and use_personalization:
                        node.save_personalized_layers()
                    
                    # Get parameters
                    params = node.get_model_parameters()
                    if params:
                        node_parameters[node_id] = params
                        node_weights[node_id] = len(node.X_train)
                        round_comm_cost += calculate_communication_cost(params)
                
                # Aggregate
                if node_parameters:
                    aggregated_params = server.aggregate_models(node_parameters, node_weights)
                    server.update_global_model(aggregated_params)
                    
                    # Distribute
                    for node in nodes.values():
                        node.set_model_parameters(aggregated_params)
                        round_comm_cost += calculate_communication_cost(aggregated_params)
            
            # Evaluate
            node_metrics = {}
            for node_id, node in nodes.items():
                metrics = node.evaluate_local()
                node_metrics[node_id] = metrics
            
            # Aggregate metrics
            agg_metrics = aggregate_metrics(node_metrics)
            
            # Record round
            round_time = time.time() - round_start_time
            round_info = {
                'round': round_num + 1,
                'avg_mae': agg_metrics['avg_mae'],
                'avg_rmse': agg_metrics['avg_rmse'],
                'avg_r2': agg_metrics['avg_r2'],
                'node_metrics': node_metrics,
                'communication_bytes': round_comm_cost,
                'round_time': round_time
            }
            server.round_history.append(round_info)
            communication_costs.append(round_comm_cost)
            
            # Update best model
            current_model = server.global_model or next(iter(nodes.values())).model
            server.update_best_model(agg_metrics['avg_r2'], current_model)
            
            # Check for improvement (for early stopping)
            current_r2 = agg_metrics['avg_r2']
            if current_r2 > best_round_r2 + 0.001:  # Significant improvement
                best_round_r2 = current_r2
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
            
            # Check convergence
            if not convergence_achieved and server.check_convergence():
                server.convergence_round = round_num + 1
                convergence_achieved = True
                print(f"  Convergence achieved at round {round_num + 1}")
                
                # Early stopping if enabled
                if early_stopping:
                    print(f"  Early stopping triggered - using best model from round {round_num + 1 - rounds_without_improvement}")
                    break
            
            # Alternative early stopping based on patience
            if early_stopping and rounds_without_improvement >= patience:
                print(f"  Early stopping: No improvement for {patience} rounds")
                if not convergence_achieved:
                    server.convergence_round = round_num + 1 - patience
                break
            
            # Print progress
            if (round_num + 1) % 10 == 0 or round_num == 0:
                print(f"  Round {round_num + 1}: R²={agg_metrics['avg_r2']:.4f}, MAE={agg_metrics['avg_mae']:.4f}")
            
            # For exact methods, stop after one round
            # Removed forced convergence for Ridge - let it iterate naturally
        
        # Fine-tuning phase if requested
        if use_finetuning:
            print("\nStarting fine-tuning phase...")
            finetuning_results = self.run_finetuning_phase(
                nodes, 
                epochs=10,  # Can be made configurable
                model_type=model_type
            )
            
            # Update final metrics with fine-tuned results
            final_node_metrics = {}
            for node_id, node in nodes.items():
                metrics = node.evaluate_local()
                final_node_metrics[node_id] = metrics
            
            # Recalculate aggregated metrics
            agg_metrics = aggregate_metrics(final_node_metrics)
        
        # Compile results
        total_communication = sum(communication_costs)
        total_time = sum(h['round_time'] for h in server.round_history)
        
        # Get final per-node metrics if not fine-tuned
        if not use_finetuning:
            final_node_metrics = {}
            if server.round_history:
                final_node_metrics = server.round_history[-1].get('node_metrics', {})
        
        results = {
            'task_name': task.config.name,
            'model_type': model_type,
            'model_name': model_name,
            'use_exact_aggregation': use_exact,
            'use_personalization': use_personalization,
            'use_finetuning': use_finetuning,
            'local_epochs': local_epochs,
            'global_rounds': global_rounds,
            'convergence_round': server.convergence_round or global_rounds,
            'best_r2': server.best_score,
            'final_r2': agg_metrics['avg_r2'],
            'final_mae': agg_metrics['avg_mae'],
            'final_rmse': agg_metrics['avg_rmse'],
            'total_communication_mb': total_communication / (1024 * 1024),
            'total_time_seconds': total_time,
            'history': server.round_history,
            'best_model': server.best_model,
            'final_node_metrics': final_node_metrics  # Add per-node metrics
        }
        
        if use_finetuning:
            results['finetuning_results'] = finetuning_results
        
        return results
    
    def run_task_experiments(self, task: FederatedTask, early_stopping: bool = True, 
                            patience: int = 10) -> List[Dict[str, Any]]:
        """Run all experiments for a specific task"""
        print(f"\n{'='*70}")
        print(f"FEDERATED LEARNING - {task.config.name.upper()}")
        print(f"{'='*70}")
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        
        # Load nodes once for all experiments
        nodes = self.load_nodes_for_task(task)
        
        all_results = []
        
        for model_config in task.config.model_configs:
            print(f"\n{'='*50}")
            print(f"Model: {model_config['name'].upper()}")
            print(f"{'='*50}")
            
            model_results = []
            
            # Determine hyperparameter grid
            if model_config['use_exact']:
                local_epochs_to_test = [1]
                # Allow multiple rounds for iterative sufficient statistics
                global_rounds_to_test = task.config.global_rounds_options
            else:
                local_epochs_to_test = task.config.local_epochs_options
                global_rounds_to_test = task.config.global_rounds_options
            
            # Run experiments
            for local_epochs in local_epochs_to_test:
                for global_rounds in global_rounds_to_test:
                    result = self.run_single_experiment(
                        task, model_config, local_epochs, global_rounds, nodes,
                        early_stopping=early_stopping, patience=patience
                    )
                    result['target'] = task.config.target_column
                    model_results.append(result)
                    all_results.append(result)
            
            # Find best for this model
            best_result = max(model_results, key=lambda x: x['best_r2'])
            print(f"\nBest for {model_config['name']}:")
            if not model_config['use_exact']:
                print(f"  Local epochs: {best_result['local_epochs']}")
                print(f"  Global rounds: {best_result['global_rounds']}")
            print(f"  Best R²: {best_result['best_r2']:.4f}")
            print(f"  Convergence: Round {best_result['convergence_round']}")
        
        # Save results
        self.results_manager.save_results(all_results, task.config.name)
        
        return all_results
    
    def run_finetuning_phase(self, nodes: Dict[str, FederatedNode], 
                            epochs: int = 10, model_type: str = 'sgd') -> Dict[str, Any]:
        """
        Fine-tune the global model locally on each node
        No aggregation - just local improvement
        """
        from sklearn.metrics import r2_score
        
        print(f"  Fine-tuning for {epochs} local epochs per node...")
        
        finetuning_results = {}
        
        for node_id, node in nodes.items():
            # Record performance before fine-tuning
            y_pred_before = node.model.predict(node.X_test_preprocessed)
            r2_before = r2_score(node.y_test, y_pred_before)
            
            # Local training without aggregation
            if model_type == 'sgd':
                node.train_local_sgd(epochs=epochs)
            elif model_type == 'neural_network':
                node.train_local_nn(epochs=epochs)
            elif model_type == 'ridge':
                # Re-fit on local data
                node.model.fit(node.X_train_preprocessed, node.y_train)
            
            # Record performance after fine-tuning
            y_pred_after = node.model.predict(node.X_test_preprocessed)
            r2_after = r2_score(node.y_test, y_pred_after)
            
            improvement = r2_after - r2_before
            print(f"    {node_id}: R² {r2_before:.4f} → {r2_after:.4f} (+{improvement:.4f})")
            
            finetuning_results[node_id] = {
                'r2_before': r2_before,
                'r2_after': r2_after,
                'improvement': improvement
            }
        
        # Calculate average improvement
        avg_improvement = np.mean([r['improvement'] for r in finetuning_results.values()])
        avg_r2_after = np.mean([r['r2_after'] for r in finetuning_results.values()])
        
        print(f"  Average R² improvement: +{avg_improvement:.4f}")
        print(f"  Final average R²: {avg_r2_after:.4f}")
        
        return finetuning_results
    
    def run_improved_experiment(self, task: FederatedTask,
                               use_personalization: bool = False,
                               use_finetuning: bool = False,
                               local_epochs: int = 3,
                               global_rounds: int = 30) -> Dict[str, Any]:
        """Run improved federated learning experiment with personalization and fine-tuning for ALL models"""
        print(f"\n{'='*70}")
        print(f"IMPROVED FEDERATED LEARNING - {task.config.name.upper()}")
        print(f"{'='*70}")
        
        if use_personalization:
            print("✓ Personalization ENABLED for all models")
        if use_finetuning:
            print("✓ Fine-tuning ENABLED for all models")
        
        # Load nodes once for all models
        nodes = self.load_nodes_for_task(task)
        
        all_results = []
        
        # Test ALL models with personalization/fine-tuning
        for model_config in task.config.model_configs:
            print(f"\n{'='*50}")
            print(f"Model: {model_config['name'].upper()} (with personalization)")
            print(f"{'='*50}")
            
            # Run experiment for this model
            result = self.run_single_experiment(
                task=task,
                model_config=model_config,
                local_epochs=local_epochs,
                global_rounds=global_rounds,
                nodes=nodes,
                use_personalization=use_personalization,
                use_finetuning=use_finetuning
            )
            
            all_results.append(result)
            
            # Print model summary
            print(f"\n{model_config['name']} Results:")
            print(f"  Final R²: {result['final_r2']:.4f}")
            print(f"  Final MAE: {result['final_mae']:.4f}")
            
            if use_finetuning and 'finetuning_results' in result:
                avg_improvement = np.mean([r['improvement'] 
                                          for r in result['finetuning_results'].values()])
                print(f"  Fine-tuning Improvement: +{avg_improvement:.4f}")
        
        # Save all results
        filename = f"{task.config.name}"
        self.results_manager.save_results(all_results, filename)
        
        # Print overall summary
        print(f"\n{'='*70}")
        print("OVERALL RESULTS SUMMARY")
        print(f"{'='*70}")
        best_result = max(all_results, key=lambda x: x['final_r2'])
        print(f"Best Model: {best_result['model_name']} (R² = {best_result['final_r2']:.4f})")
        
        return all_results