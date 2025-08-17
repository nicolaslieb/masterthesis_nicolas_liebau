#!/usr/bin/env python3
"""
Gossip learning experiments
"""

import argparse
import warnings
warnings.filterwarnings('ignore')

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from federated.tasks import (ETATask, CostPerTEUKmTask, AssetUtilizationTask)
from gossip.experiments import GossipExperimentRunner, GossipExperimentConfig


def main():
    # gossip exp entry point
    # config defaults
    default_config = GossipExperimentConfig()
    
    parser = argparse.ArgumentParser(description='Run gossip learning experiments')
    parser.add_argument('--task', choices=['eta', 'cost_per_teu_km', 'asset_utilization', 'all'], 
                       default='all', help='Task(s) to run')
    parser.add_argument('--data-path', default=default_config.data_path,
                       help='Path to dataset directory')
    parser.add_argument('--results-path', default=default_config.results_path,
                       help='Path to save results')
    parser.add_argument('--n-nodes', type=int, default=default_config.n_nodes,
                       help='Number of nodes to use')
    parser.add_argument('--k-neighbors', type=int, default=4,
                       help='Number of neighbors per node')
    parser.add_argument('--topology', choices=['k_regular', 'ring', 'small_world'],
                       default='k_regular', help='Network topology type')
    parser.add_argument('--momentum', type=float, default=0.0,
                       help='Momentum for keeping own model (0-1)')
    parser.add_argument('--max-rounds', type=int, default=1000,
                       help='Maximum number of rounds')
    parser.add_argument('--local-epochs', type=int, default=1,
                       help='Number of local training epochs per round')
    parser.add_argument('--personalized', action='store_true',
                       help='Use personalized final layers (default: enabled)')
    parser.add_argument('--finetune', action='store_true',
                       help='Add fine-tuning phase after gossip learning (default: enabled)')
    parser.add_argument('--finetune-epochs', type=int, default=10,
                       help='Number of fine-tuning epochs (default: 10)')
    parser.add_argument('--early-stopping', action='store_true',
                       help='Enable early stopping when convergence detected')
    parser.add_argument('--no-early-stopping', dest='early_stopping', action='store_false',
                       help='Disable early stopping (default)')
    parser.add_argument('--patience', type=int, default=50,
                       help='Rounds without improvement before early stopping')
    args = parser.parse_args()
    
    # Set defaults for boolean arguments when not explicitly provided
    # These defaults are what we want when no flags are given
    if not any(arg in sys.argv for arg in ['--personalized']):
        args.personalized = True
    if not any(arg in sys.argv for arg in ['--finetune']):
        args.finetune = True
    if not any(arg in sys.argv for arg in ['--early-stopping', '--no-early-stopping']):
        args.early_stopping = False
    
    # config from args
    config = GossipExperimentConfig(
        data_path=args.data_path,
        results_path=args.results_path,
        n_nodes=args.n_nodes,
        k_neighbors=args.k_neighbors,
        topology_type=args.topology,
        momentum=args.momentum
    )
    
    # runner init
    runner = GossipExperimentRunner(config)
    
    # task mapping
    task_map = {}
    all_tasks = [
        ('eta', ETATask), 
        ('cost_per_teu_km', CostPerTEUKmTask),
        ('asset_utilization', AssetUtilizationTask)
    ]
    
    for task_name, task_class in all_tasks:
        task_config = task_class.get_default_config()
        # apply CLI overrides
        task_config.global_rounds_options = [args.max_rounds]
        task_config.local_epochs_options = [args.local_epochs]
        task_map[task_name] = task_class(task_config)
    
    # task selection
    if args.task == 'all':
        # run all 3 metrics
        tasks_to_run = [task_map['eta'], task_map['cost_per_teu_km'], task_map['asset_utilization']]
    else:
        tasks_to_run = [task_map[args.task]]
    
    # run
    if args.personalized or args.finetune:
        # improved mode w/ personalization
        for task in tasks_to_run:
            print(f"\n{'#'*70}")
            print(f"# Running improved gossip learning for: {task.config.name}")
            print(f"{'#'*70}\n")
            results = runner.run_improved_experiment(
                task,
                use_personalization=args.personalized,
                use_finetuning=args.finetune,
                local_epochs=args.local_epochs,
                global_rounds=args.max_rounds
            )
    else:
        # standard gossip protocol
        for task in tasks_to_run:
            print(f"\n{'#'*70}")
            print(f"# Running gossip learning for: {task.config.name}")
            print(f"{'#'*70}\n")
            results = runner.run_task_experiments(task, early_stopping=args.early_stopping,
                                                  patience=args.patience)
    
    print("\n" + "="*70)
    print("GOSSIP LEARNING EXPERIMENTS COMPLETE")
    if args.personalized:
        print("✓ Personalization was enabled")
    if args.finetune:
        print(f"✓ Fine-tuning was enabled ({args.finetune_epochs} epochs)")
    print("="*70)


if __name__ == "__main__":
    main()