"""Gossip experiment runner"""

import os
import json
import copy
from typing import Dict, List, Any
import pandas as pd
import numpy as np
from datetime import datetime

from ..core.node import GossipNode
from ..core.network import GossipNetwork
from ..core.topology import NetworkTopology
from ..core.aggregators import GossipAggregator, GossipExactAggregator
from ..utils.privacy_preserving_preprocessor import PrivacyPreservingPreprocessor
from federated.tasks.base_task import FederatedTask
from .config import GossipExperimentConfig


class GossipExperimentRunner:
    # gossip experiment runner
    
    def __init__(self, config: GossipExperimentConfig = None):
        self.config = config or GossipExperimentConfig()
        
        # seed
        np.random.seed(self.config.random_seed)
        
    def load_nodes_for_task(self, task: FederatedTask, use_privacy_preserving: bool = True) -> Dict[str, GossipNode]:
        # load node data + setup gossip nodes
        print(f"Loading data for gossip nodes (privacy_preserving={use_privacy_preserving})...")
        
        # load metadata
        metadata_path = os.path.join(self.config.data_path, 'metadata.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        nodes = {}
        
        # load each node
        node_ids = list(metadata.get('nodes', {}).keys())[:self.config.n_nodes]
        
        if use_privacy_preserving:
            # privacy-preserving: local preprocessors
            for node_id in node_ids:
                df = pd.read_csv(os.path.join(self.config.data_path, f'{node_id}_data.csv'))
                
                # parse timestamp col
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                
                # gossip node instance
                node = GossipNode(node_id, df, task.config.target_column)
                node.prepare_data(
                    task.config.numerical_features, 
                    task.config.categorical_features,
                    self.config.test_size
                )
                
                # local preprocessor
                preprocessor = PrivacyPreservingPreprocessor(
                    numerical_features=task.config.numerical_features,
                    categorical_features=task.config.categorical_features
                )
                node.set_preprocessor(preprocessor)
                node.preprocess_data()
                
                nodes[node_id] = node
                
            # verify feature alignment
            dimensions = [node.X_train_preprocessed.shape[1] for node in nodes.values()]
            print(f"Node feature dimensions after preprocessing: {dimensions}")
            if len(set(dimensions)) == 1:
                print(f"All nodes aligned to dimension: {dimensions[0]}")
            else:
                print(f"WARNING: Nodes have different dimensions: {set(dimensions)}")
        else:
            # DEPRECATED: global preprocessor violates privacy
            print("WARNING: Using legacy global preprocessor (privacy violation)")
            global_preprocessor = self._create_global_preprocessor(task)
            
            for node_id in node_ids:
                df = pd.read_csv(os.path.join(self.config.data_path, f'{node_id}_data.csv'))
                
                # parse timestamp col
                if 'timestamp' in df.columns:
                    df['timestamp'] = pd.to_datetime(df['timestamp'])
                
                # gossip node instance
                node = GossipNode(node_id, df, task.config.target_column)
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
        # global preprocessor - violates privacy
        # kept for baseline comparison only
        print("Creating global preprocessor (PRIVACY VIOLATION)...")
        
        # aggregate all node features
        all_X = []
        metadata_path = os.path.join(self.config.data_path, 'metadata.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        # combine node data
        node_ids = list(metadata.get('nodes', {}).keys())[:self.config.n_nodes]
        for node_id in node_ids:
            df = pd.read_csv(os.path.join(self.config.data_path, f'{node_id}_data.csv'))
            X = df[task.config.numerical_features + task.config.categorical_features]
            all_X.append(X)
        
        # fit on aggregated data
        all_X_combined = pd.concat(all_X, ignore_index=True)
        preprocessor = task.create_preprocessor()
        preprocessor.fit(all_X_combined)
        
        # check output dim
        dummy_transformed = preprocessor.transform(all_X_combined[:1])
        print(f"Global preprocessor fitted. Feature dimension: {dummy_transformed.shape[1]}")
        
        return preprocessor
    
    def run_single_experiment(self, task: FederatedTask, model_config: Dict[str, Any],
                            local_epochs: int, global_rounds: int,
                            nodes: Dict[str, GossipNode],
                            use_personalization: bool = False,
                            use_finetuning: bool = False,
                            early_stopping: bool = True,
                            patience: int = 10) -> Dict[str, Any]:
        # single gossip exp run
        model_type = model_config['type']
        model_name = model_config['name']
        use_exact = model_config['use_exact']
        
        print(f"\nRunning Gossip: {model_name}, local_epochs={local_epochs}, rounds={global_rounds}")
        print(f"  Topology: {self.config.topology_type}, k={self.config.k_neighbors}")
        
        # Enable personalization if requested
        if use_personalization:
            print("  Personalization ENABLED - keeping final layers local")
            for node in nodes.values():
                node.use_personalization = True
        
        # Create network topology
        node_ids = list(nodes.keys())
        topology = NetworkTopology(node_ids, self.config.k_neighbors, self.config.topology_type)
        
        # Set neighbors for each node
        for node_id, node in nodes.items():
            node.set_neighbors(topology.get_neighbors(node_id))
            node.use_exact_aggregation = use_exact  # Flag for exact aggregation
        
        print(f"  Network stats: {topology.get_network_stats()}")
        
        # Initialize models
        from federated.core.models import ModelFactory
        for node in nodes.values():
            if use_exact and model_type in ['linear', 'ridge']:
                # For exact methods, don't initialize a model yet
                # It will be created during aggregation
                node.model = None
            elif model_type == 'elasticnet':
                # ElasticNet using SGDRegressor with elasticnet penalty
                from sklearn.linear_model import SGDRegressor
                node.model = SGDRegressor(
                    penalty='elasticnet',
                    alpha=0.001,  # Regularization strength
                    l1_ratio=0.5,  # Mix of L1 and L2
                    learning_rate='constant',
                    eta0=0.01,  # Learning rate
                    max_iter=1,  # One epoch per round
                    tol=None,
                    shuffle=True,
                    warm_start=True,  # Critical for gossip learning
                    random_state=42,
                    average=False  # We do averaging manually
                )
            else:
                model = ModelFactory.create_model(model_type)
                node.set_model(model)
                
                # Initialize SGD and NN models
                if model_type in ['sgd', 'neural_network']:
                    dummy_X = node.X_train_preprocessed[:1]
                    dummy_y = node.y_train.iloc[:1]
                    node.model.partial_fit(dummy_X, dummy_y)
        
        # Create aggregator
        if use_exact and model_type == 'ridge':
            # Use the improved iterative Ridge aggregator (wrapped for Gossip)
            from gossip.core.gossip_ridge_aggregator import GossipIterativeRidgeAggregator
            aggregator = GossipIterativeRidgeAggregator(
                initial_alpha=1.0,
                min_alpha=0.01,
                alpha_decay=0.95,
                momentum=0.3,  # Same as federated
                local_emphasis=0.3,
                use_gradient_updates=False
            )
        else:
            aggregator = GossipAggregator(momentum=self.config.momentum)
        
        # Create network
        network = GossipNetwork(nodes, topology, aggregator)
        
        # Training loop
        convergence_achieved = False
        rounds_without_improvement = 0
        best_round_r2 = -np.inf
        
        for round_num in range(global_rounds):
            # Save personalized layers after first round if enabled
            if round_num == 0 and use_personalization and not use_exact:
                for node in nodes.values():
                    if node.model is not None:
                        node.save_personalized_layers()
            
            # Run gossip round
            round_info = network.run_round(round_num, local_epochs)
            
            # Check for improvement (for early stopping)
            current_r2 = round_info['avg_r2']
            if current_r2 > best_round_r2 + 0.001:  # Significant improvement
                best_round_r2 = current_r2
                rounds_without_improvement = 0
                # Store best model state
                network.best_round = round_num + 1
                network.best_r2 = current_r2
            else:
                rounds_without_improvement += 1
            
            # Check convergence
            if not convergence_achieved and network.check_convergence(
                window_size=self.config.convergence_window,
                min_improvement=self.config.convergence_threshold,
                consensus_threshold=self.config.consensus_threshold
            ):
                network.convergence_round = round_num + 1
                convergence_achieved = True
                print(f"  Convergence achieved at round {round_num + 1}")
                print(f"  Consensus: {round_info['consensus']:.6f}")
                
                # Early stopping if enabled
                if early_stopping:
                    print(f"  Early stopping triggered - using best model from round {network.best_round}")
                    break
            
            # Alternative early stopping based on patience
            if early_stopping and rounds_without_improvement >= patience:
                print(f"  Early stopping: No improvement for {patience} rounds")
                if not convergence_achieved:
                    network.convergence_round = round_num + 1 - patience
                break
            
            # Print progress
            if (round_num + 1) % 10 == 0 or round_num == 0:
                print(f"  Round {round_num + 1}: R²={round_info['avg_r2']:.4f}, "
                      f"MAE={round_info['avg_mae']:.4f}, Consensus={round_info['consensus']:.6f}")
            
            # For exact methods, we still run multiple rounds to see consensus
            # but convergence is typically fast
        
        # Fine-tuning phase if requested
        if use_finetuning:
            print("\nStarting fine-tuning phase...")
            finetuning_results = self.run_finetuning_phase(
                nodes, 
                epochs=10,  # Can be made configurable
                model_type=model_type
            )
        
        # Calculate final metrics
        total_communication = sum(h['communication_bytes'] for h in network.round_history)
        total_time = sum(h['round_time'] for h in network.round_history)
        
        # Get final consensus
        final_consensus = network.consensus_history[-1] if network.consensus_history else float('inf')
        
        # Get final per-node metrics (update if fine-tuned)
        if use_finetuning:
            from federated.utils.metrics import calculate_regression_metrics
            final_node_metrics = {}
            for node_id, node in nodes.items():
                y_pred = node.model.predict(node.X_test_preprocessed)
                metrics = calculate_regression_metrics(node.y_test, y_pred)
                final_node_metrics[node_id] = metrics
        else:
            final_node_metrics = {}
            if network.round_history:
                final_round = network.round_history[-1]
                if 'node_metrics' in final_round:
                    final_node_metrics = final_round['node_metrics']
        
        # Calculate final aggregated metrics
        if final_node_metrics:
            from federated.utils.metrics import aggregate_metrics
            final_agg_metrics = aggregate_metrics(final_node_metrics)
            final_r2 = final_agg_metrics['avg_r2']
            final_mae = final_agg_metrics['avg_mae']
            final_rmse = final_agg_metrics['avg_rmse']
        else:
            final_r2 = network.round_history[-1]['avg_r2'] if network.round_history else 0
            final_mae = network.round_history[-1]['avg_mae'] if network.round_history else float('inf')
            final_rmse = network.round_history[-1]['avg_rmse'] if network.round_history else float('inf')
        
        results = {
            'task_name': task.config.name,
            'model_type': model_type,
            'model_name': model_name,
            'use_exact_aggregation': use_exact,
            'use_personalization': use_personalization,
            'use_finetuning': use_finetuning,
            'local_epochs': local_epochs,
            'global_rounds': global_rounds,
            'topology_type': self.config.topology_type,
            'k_neighbors': self.config.k_neighbors,
            'momentum': self.config.momentum,
            'convergence_round': network.convergence_round or global_rounds,
            'best_r2': network.best_score,
            'final_r2': final_r2,
            'final_mae': final_mae,
            'final_rmse': final_rmse,
            'final_consensus': final_consensus,
            'total_communication_mb': total_communication / (1024 * 1024),
            'total_time_seconds': total_time,
            'history': network.round_history,
            'best_models': network.best_models,
            'final_node_metrics': final_node_metrics  # Add per-node metrics
        }
        
        if use_finetuning:
            results['finetuning_results'] = finetuning_results
        
        return results
    
    def run_task_experiments(self, task: FederatedTask, early_stopping: bool = True,
                            patience: int = 10) -> List[Dict[str, Any]]:
        """Run all experiments for a specific task"""
        print(f"\n{'='*70}")
        print(f"GOSSIP LEARNING - {task.config.name.upper()}")
        print(f"{'='*70}")
        print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Topology: {self.config.topology_type}, k={self.config.k_neighbors}\n")
        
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
                # For exact methods, still test different rounds to see consensus evolution
                local_epochs_to_test = [1]
                global_rounds_to_test = [50]  # Run enough rounds to see consensus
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
            print(f"  Final consensus: {best_result['final_consensus']:.6f}")
        
        # Save results
        self._save_results(all_results, task.config.name)
        
        return all_results
    
    def _save_results(self, results: List[Dict[str, Any]], task_name: str) -> None:
        """Save experiment results"""
        # Convert to DataFrame
        results_df = pd.DataFrame([{
            'model_name': r['model_name'],
            'model_type': r['model_type'],
            'use_exact_aggregation': r['use_exact_aggregation'],
            'local_epochs': r['local_epochs'],
            'global_rounds': r['global_rounds'],
            'topology_type': r['topology_type'],
            'k_neighbors': r['k_neighbors'],
            'momentum': r['momentum'],
            'convergence_round': r['convergence_round'],
            'best_r2': r['best_r2'],
            'final_r2': r['final_r2'],
            'final_mae': r['final_mae'],
            'final_rmse': r['final_rmse'],
            'final_consensus': r['final_consensus'],
            'total_communication_mb': r['total_communication_mb'],
            'total_time_seconds': r['total_time_seconds']
        } for r in results])
        
        # Add timestamp
        results_df['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # Save CSV
        results_dir = os.path.join(self.config.results_path.replace('federated', 'gossip'))
        os.makedirs(results_dir, exist_ok=True)
        
        csv_path = os.path.join(results_dir, f'gossip_{task_name}_results.csv')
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
            per_node_metrics_path = os.path.join(results_dir, f'gossip_{task_name}_per_node_results.csv')
            all_node_metrics_df.to_csv(per_node_metrics_path, index=False)
            print(f"Per-node metrics saved to: {per_node_metrics_path}")
            
            # Generate and save summary text file (like federated does)
            self._save_summary(results_df, all_node_metrics_df, task_name, results_dir)
        
        # Save best models for each type for SHAP analysis
        self._save_best_models_for_shap(results, results_df, task_name, results_dir)
        
        # Don't save history file to keep results clean
        # History is available in the main results file if needed
    
    def _save_summary(self, results_df: pd.DataFrame, per_node_df: pd.DataFrame, 
                     task_name: str, results_dir: str) -> None:
        """Save summary text file similar to federated learning"""
        summary_path = os.path.join(results_dir, f'gossip_{task_name}_summary.txt')
        
        with open(summary_path, 'w') as f:
            f.write(f"GOSSIP LEARNING - {task_name.upper()} SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Topology: {results_df['topology_type'].iloc[0]}, k={results_df['k_neighbors'].iloc[0]}\n\n")
            
            # Best configuration
            best_idx = results_df['best_r2'].idxmax()
            best_config = results_df.loc[best_idx]
            
            f.write("BEST CONFIGURATION:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Model: {best_config['model_name']}\n")
            f.write(f"Topology: {best_config['topology_type']}, k={best_config['k_neighbors']}\n")
            f.write(f"Momentum: {best_config['momentum']:.2f}\n")
            f.write(f"Local epochs: {best_config['local_epochs']}\n")
            f.write(f"Global rounds: {best_config['global_rounds']}\n")
            f.write(f"Best R²: {best_config['best_r2']:.4f}\n")
            f.write(f"Convergence round: {best_config['convergence_round']}\n")
            f.write(f"Final consensus: {best_config['final_consensus']:.6f}\n")
            f.write(f"Total communication: {best_config['total_communication_mb']:.2f} MB\n")
            f.write(f"Total time: {best_config['total_time_seconds']:.2f} seconds\n\n")
            
            # Per-node performance
            if not per_node_df.empty:
                # Create pivot tables for each metric
                r2_pivot = per_node_df.pivot_table(values='r2', index='node_id', columns='model')
                mae_pivot = per_node_df.pivot_table(values='mae', index='node_id', columns='model')
                rmse_pivot = per_node_df.pivot_table(values='rmse', index='node_id', columns='model')
                
                f.write("MODEL PERFORMANCE BY NODE (Test R²):\n")
                f.write("-" * 40 + "\n")
                f.write(r2_pivot.round(4).to_string() + "\n\n")
                
                f.write("MODEL PERFORMANCE BY NODE (Test MAE):\n")
                f.write("-" * 40 + "\n")
                f.write(mae_pivot.round(2).to_string() + "\n\n")
                
                f.write("MODEL PERFORMANCE BY NODE (Test RMSE):\n")
                f.write("-" * 40 + "\n")
                f.write(rmse_pivot.round(2).to_string() + "\n\n")
            
            # Model comparison
            f.write("COMPARISON OF APPROACHES:\n")
            f.write("-" * 40 + "\n\n")
            
            for _, row in results_df.iterrows():
                f.write(f"{row['model_name']}: R² = {row['best_r2']:.4f}, ")
                f.write(f"Conv = {row['convergence_round']}, ")
                f.write(f"Consensus = {row['final_consensus']:.6f}, ")
                f.write(f"Comm = {row['total_communication_mb']:.2f} MB\n")
            
            f.write("\n")
            f.write("COMMUNICATION EFFICIENCY:\n")
            f.write("-" * 40 + "\n")
            for _, row in results_df.iterrows():
                f.write(f"{row['model_name']}: {row['total_communication_mb']:.2f} MB, ")
                f.write(f"{row['convergence_round']} rounds to converge\n")
        
        print(f"Summary saved to: {summary_path}")
    
    def run_finetuning_phase(self, nodes: Dict[str, GossipNode], 
                            epochs: int = 10, model_type: str = 'sgd') -> Dict[str, Any]:
        """
        Fine-tune models locally on each node (no gossip exchange)
        """
        from sklearn.metrics import r2_score
        
        print(f"  Fine-tuning for {epochs} local epochs per node...")
        
        finetuning_results = {}
        
        for node_id, node in nodes.items():
            # Record performance before fine-tuning
            y_pred_before = node.model.predict(node.X_test_preprocessed)
            r2_before = r2_score(node.y_test, y_pred_before)
            
            # Local training without gossip
            if model_type == 'sgd':
                node.train_local_sgd(epochs=epochs)
            elif model_type == 'neural_network':
                node.train_local_nn(epochs=epochs)
            elif model_type in ['linear', 'ridge']:
                # Re-fit on local data
                node.model.fit(node.X_train_preprocessed, node.y_train)
            elif model_type == 'elasticnet':
                node.train_local_elasticnet(epochs=epochs)
            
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
        """Run improved gossip learning experiment with personalization and fine-tuning for ALL models"""
        print(f"\n{'='*70}")
        print(f"IMPROVED GOSSIP LEARNING - {task.config.name.upper()}")
        print(f"{'='*70}")
        
        if use_personalization:
            print("✓ Personalization ENABLED for all models")
        if use_finetuning:
            print("✓ Fine-tuning ENABLED for all models")
        
        print(f"Topology: {self.config.topology_type}, k={self.config.k_neighbors}")
        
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
            print(f"  Final Consensus: {result.get('final_consensus', 0):.6f}")
            
            if use_finetuning and 'finetuning_results' in result:
                avg_improvement = np.mean([r['improvement'] 
                                          for r in result['finetuning_results'].values()])
                print(f"  Fine-tuning Improvement: +{avg_improvement:.4f}")
        
        # Save results
        results_dir = os.path.join(self.config.results_path.replace('federated', 'gossip'))
        os.makedirs(results_dir, exist_ok=True)
        
        # Save CSV results (matching federated format)
        filename = f"{task.config.name}"
        self._save_results(all_results, filename)
        
        # Also save summary
        summary_path = os.path.join(results_dir, f'gossip_{task.config.name}_summary.txt')
        with open(summary_path, 'w') as f:
            f.write(f"IMPROVED GOSSIP LEARNING - {task.config.name.upper()}\n")
            f.write("="*70 + "\n\n")
            f.write(f"Configuration:\n")
            f.write(f"  Personalization: {use_personalization}\n")
            f.write(f"  Fine-tuning: {use_finetuning}\n")
            f.write(f"  Topology: {self.config.topology_type}\n")
            f.write(f"  k-neighbors: {self.config.k_neighbors}\n")
            f.write(f"  Global rounds: {global_rounds}\n")
            f.write(f"  Local epochs: {local_epochs}\n\n")
            f.write(f"Results Summary:\n")
            f.write("-"*40 + "\n")
            
            # Write results for all models
            for result in all_results:
                f.write(f"\n{result['model_name']}:\n")
                f.write(f"  Final R²: {result['final_r2']:.4f}\n")
                f.write(f"  Final MAE: {result['final_mae']:.4f}\n")
                f.write(f"  Final consensus: {result.get('final_consensus', 0):.6f}\n")
                f.write(f"  Convergence round: {result['convergence_round']}\n")
                
                if use_finetuning and 'finetuning_results' in result:
                    avg_improvement = np.mean([r['improvement'] 
                                              for r in result['finetuning_results'].values()])
                    f.write(f"  Fine-tuning improvement: +{avg_improvement:.4f}\n")
            
            # Add per-node performance tables
            per_node_path = os.path.join(results_dir, f'gossip_{task.config.name}_per_node_results.csv')
            if os.path.exists(per_node_path):
                per_node_df = pd.read_csv(per_node_path)
                
                # R² Table
                f.write("\n\nMODEL PERFORMANCE BY NODE (Test R²):\n")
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
                f.write(rmse_table + "\n")
        
        print(f"\nSummary saved to: {summary_path}")
        
        # Print overall summary
        print(f"\n{'='*70}")
        print("OVERALL RESULTS SUMMARY")
        print(f"{'='*70}")
        best_result = max(all_results, key=lambda x: x['final_r2'])
        print(f"Best Model: {best_result['model_name']} (R² = {best_result['final_r2']:.4f})")
        
        return all_results
    
    def _create_summary(self, results_df, best_config, best_result, task_name, results_dir):
        """Create summary file"""
        # Save best models for each type for SHAP analysis
        self._save_best_models_for_shap(best_result, results_df, task_name, results_dir)
    
    def _save_best_models_for_shap(self, all_results, results_df: pd.DataFrame, task_name: str, results_dir: str) -> None:
        """Save best model for each type (Ridge, SGD, Neural Network) for SHAP analysis"""
        import joblib
        
        models_dir = os.path.join(results_dir, 'models')
        os.makedirs(models_dir, exist_ok=True)
        
        # If all_results is a single dict (best_result), convert to list
        if isinstance(all_results, dict):
            all_results = [all_results]
        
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
            for result in all_results:
                if (result.get('model_type') == model_type and 
                    result.get('best_r2') == best_config['best_r2']):
                    
                    # Check if model is available
                    if result.get('best_models'):
                        # Get one representative model (from first node)
                        first_node_id = next(iter(result['best_models'].keys()))
                        model = result['best_models'][first_node_id]
                        
                        model_path = os.path.join(models_dir, f'gossip_{task_name}_{model_type}_best.pkl')
                        
                        # Save model data with metadata
                        model_data = {
                            'model': model,
                            'metrics': {
                                'r2': best_config['best_r2'],
                                'mae': best_config['final_mae'],
                                'rmse': best_config['final_rmse']
                            },
                            'config': {
                                'topology': best_config['topology_type'],
                                'k_neighbors': best_config['k_neighbors'],
                                'momentum': best_config['momentum'],
                                'convergence_round': best_config['convergence_round']
                            }
                        }
                        
                        joblib.dump(model_data, model_path)
                        print(f"Saved best {model_type} model to: {model_path}")
                    break
    
    def _create_summary(self, results_df: pd.DataFrame, best_config: pd.Series, 
                       best_result: Dict[str, Any], task_name: str, results_dir: str) -> None:
        """Create summary text file"""
        summary_path = os.path.join(results_dir, f'gossip_{task_name}_summary.txt')
        
        with open(summary_path, 'w') as f:
            f.write(f"GOSSIP LEARNING - {task_name.upper()} SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Network configuration
            f.write("NETWORK CONFIGURATION:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Topology: {self.config.topology_type}\n")
            f.write(f"Neighbors per node (k): {self.config.k_neighbors}\n")
            f.write(f"Number of nodes: {self.config.n_nodes}\n")
            f.write(f"Momentum: {self.config.momentum}\n\n")
            
            # Best configuration
            f.write("BEST CONFIGURATION:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Model: {best_config['model_name']}\n")
            f.write(f"Use exact aggregation: {best_config['use_exact_aggregation']}\n")
            f.write(f"Local epochs: {best_config['local_epochs']}\n")
            f.write(f"Global rounds: {best_config['global_rounds']}\n")
            f.write(f"Best R²: {best_config['best_r2']:.4f}\n")
            f.write(f"Convergence round: {best_config['convergence_round']}\n")
            f.write(f"Final consensus: {best_config['final_consensus']:.6f}\n")
            f.write(f"Total communication: {best_config['total_communication_mb']:.2f} MB\n")
            f.write(f"Total time: {best_config['total_time_seconds']:.2f} seconds\n\n")
            
            # Comparison of approaches
            f.write("COMPARISON OF APPROACHES:\n")
            f.write("-" * 40 + "\n")
            
            # Group by approach
            fedavg_results = results_df[~results_df['use_exact_aggregation']]
            exact_results = results_df[results_df['use_exact_aggregation']]
            
            if len(fedavg_results) > 0:
                f.write("\nParameter Averaging Approaches:\n")
                for _, row in fedavg_results.iterrows():
                    f.write(f"  {row['model_name']}: R² = {row['best_r2']:.4f}, ")
                    f.write(f"Conv = {row['convergence_round']}, ")
                    f.write(f"Consensus = {row['final_consensus']:.6f}, ")
                    f.write(f"Comm = {row['total_communication_mb']:.2f} MB\n")
            
            if len(exact_results) > 0:
                f.write("\nExact Aggregation Approaches:\n")
                for _, row in exact_results.iterrows():
                    f.write(f"  {row['model_name']}: R² = {row['best_r2']:.4f}, ")
                    f.write(f"Conv = {row['convergence_round']}, ")
                    f.write(f"Consensus = {row['final_consensus']:.6f}, ")
                    f.write(f"Comm = {row['total_communication_mb']:.2f} MB\n")
            
            # Communication efficiency
            f.write("\n\nCOMMUNICATION EFFICIENCY:\n")
            f.write("-" * 40 + "\n")
            for model_name in results_df['model_name'].unique():
                model_df = results_df[results_df['model_name'] == model_name]
                avg_comm = model_df['total_communication_mb'].mean()
                avg_conv = model_df['convergence_round'].mean()
                avg_consensus = model_df['final_consensus'].mean()
                f.write(f"{model_name}: {avg_comm:.2f} MB average, ")
                f.write(f"{avg_conv:.1f} rounds to converge, ")
                f.write(f"consensus = {avg_consensus:.6f}\n")
        
        print(f"Summary saved to: {summary_path}")