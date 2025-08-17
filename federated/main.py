#!/usr/bin/env python3
"""
Main entry point for federated learning experiments
Compatible with the original monolithic implementations
"""

import argparse
import warnings
warnings.filterwarnings('ignore')

import sys
import os
# Add parent directory to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from federated.tasks import (ETATask, CostPerTEUKmTask, AssetUtilizationTask)
from federated.experiments import FederatedExperimentRunner, ExperimentConfig


def main():
    # FL main entry
    parser = argparse.ArgumentParser(description='Run federated learning experiments')
    parser.add_argument('--task', choices=['eta', 'cost_per_teu_km', 'asset_utilization', 'all'], 
                       default='all', help='Task(s) to run')
    parser.add_argument('--data-path', default='./data/data_generation/datasets',
                       help='Path to dataset directory')
    parser.add_argument('--results-path', default='./results/federated',
                       help='Path to save results')
    parser.add_argument('--n-nodes', type=int, default=6,
                       help='Number of nodes to use')
    parser.add_argument('--max-rounds', type=int, default=1000,
                       help='Maximum number of rounds')
    parser.add_argument('--local-epochs', type=int, default=1,
                       help='Number of local training epochs per round')
    parser.add_argument('--personalized', action='store_true',
                       help='Enable personalized final layers')
    parser.add_argument('--no-personalized', dest='personalized', action='store_false',
                       help='Disable personalized final layers')
    parser.add_argument('--finetune', action='store_true',
                       help='Enable fine-tuning phase after FL')
    parser.add_argument('--no-finetune', dest='finetune', action='store_false',
                       help='Disable fine-tuning phase')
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
    if not any(arg in sys.argv for arg in ['--personalized', '--no-personalized']):
        args.personalized = True  # Default: enabled
    if not any(arg in sys.argv for arg in ['--finetune', '--no-finetune']):
        args.finetune = True  # Default: enabled
    if not any(arg in sys.argv for arg in ['--early-stopping', '--no-early-stopping']):
        args.early_stopping = False  # Default: disabled
    
    # config from CLI
    config = ExperimentConfig(
        data_path=args.data_path,
        results_path=args.results_path,
        n_nodes=args.n_nodes
    )
    
    # runner instance
    runner = FederatedExperimentRunner(config)
    
    # build task map
    task_map = {}
    all_tasks = [
        ('eta', ETATask), 
        ('cost_per_teu_km', CostPerTEUKmTask),
        ('asset_utilization', AssetUtilizationTask)
    ]
    
    for task_name, task_class in all_tasks:
        config = task_class.get_default_config()
        # override defaults
        config.global_rounds_options = [args.max_rounds]
        config.local_epochs_options = [args.local_epochs]
        task_map[task_name] = task_class(config)
    
    # select tasks
    if args.task == 'all':
        # eta/cost/utilization
        tasks_to_run = [task_map['eta'], task_map['cost_per_teu_km'], task_map['asset_utilization']]
    else:
        tasks_to_run = [task_map[args.task]]
    
    # run
    if args.personalized or args.finetune:
        # personalized FL + finetuning
        for task in tasks_to_run:
            print(f"\n{'#'*70}")
            print(f"# Running improved task: {task.config.name}")
            print(f"{'#'*70}\n")
            results = runner.run_improved_experiment(
                task,
                use_personalization=args.personalized,
                use_finetuning=args.finetune,
                local_epochs=args.local_epochs,
                global_rounds=args.max_rounds
            )
    else:
        # vanilla fedavg
        for task in tasks_to_run:
            print(f"\n{'#'*70}")
            print(f"# Running task: {task.config.name}")
            print(f"{'#'*70}\n")
            results = runner.run_task_experiments(task, early_stopping=args.early_stopping,
                                                  patience=args.patience)
    
    print("\n" + "="*70)
    print("FEDERATED LEARNING COMPLETE")
    if args.personalized:
        print("✓ Personalization was ENABLED")
    else:
        print("✗ Personalization was DISABLED")
    if args.finetune:
        print(f"✓ Fine-tuning was ENABLED ({args.finetune_epochs} epochs)")
    else:
        print("✗ Fine-tuning was DISABLED")
    print("="*70)


if __name__ == "__main__":
    main()