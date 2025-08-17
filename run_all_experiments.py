#!/usr/bin/env python3
"""
Run ALL experiments across all paradigms:
1. Baseline Local (per-node)
2. Baseline Centralized 
3. Federated Learning
4. Gossip Learning

Then perform comprehensive comparison.
"""

import os
import sys
import subprocess
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def run_command(cmd, description):
    # execute shell command with timing
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"{'='*60}")
    print(f"Command: {cmd}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    start_time = time.time()
    # cd to project root
    project_dir = os.path.dirname(os.path.abspath(__file__))
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=project_dir)
    elapsed = time.time() - start_time
    
    if result.returncode == 0:
        print(f"Completed successfully in {elapsed:.1f} seconds")
    else:
        print(f"Failed with error code {result.returncode}")
        if result.stderr:
            print(f"Error: {result.stderr}")
    
    return result.returncode

def main():
    # main experiment orchestrator
    print("\n" + "="*80)
    print(" COMPREHENSIVE EXPERIMENT RUNNER ")
    print(" Running ALL Learning Paradigms ")
    print("="*80)
    print(f"\nStarted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # CLI args
    import argparse
    parser = argparse.ArgumentParser(description='Run all experiments')
    parser.add_argument('--tasks', nargs='+', default=['eta', 'cost_per_teu_km', 'asset_utilization'],
                       choices=['eta', 'cost_per_teu_km', 'asset_utilization'],
                       help='Tasks to run (default: all)')
    parser.add_argument('--paradigms', nargs='+', 
                       default=['local', 'centralized', 'federated', 'gossip'],
                       choices=['local', 'centralized', 'federated', 'gossip'],
                       help='Paradigms to run (default: all)')
    parser.add_argument('--skip-baselines', action='store_true',
                       help='Skip baseline experiments if already run')
    parser.add_argument('--max-rounds', type=int, default=1000,
                       help='Maximum rounds for federated/gossip (default: 1000)')
    args = parser.parse_args()
    
    total_start = time.time()
    failed_experiments = []
    
    # baseline phase
    if not args.skip_baselines:
        if 'local' in args.paradigms:
            print("\n" + "="*80)
            print(" PHASE 1: LOCAL BASELINE (Per-Node Training) ")
            print("="*80)
            
            result = run_command(
                "python3 baseline/per_node_runner.py",
                "Local Baseline - Each node trains on its own data"
            )
            if result != 0:
                failed_experiments.append("Local Baseline")
        
        if 'centralized' in args.paradigms:
            print("\n" + "="*80)
            print(" PHASE 2: CENTRALIZED BASELINE (All Data Pooled) ")
            print("="*80)
            
            result = run_command(
                "python3 baseline/centralised_runner.py",
                "Centralized Baseline - All data pooled for training"
            )
            if result != 0:
                failed_experiments.append("Centralized Baseline")
    else:
        print("\nSkipping baseline experiments (--skip-baselines flag)")
    
    # FL phase
    if 'federated' in args.paradigms:
        print("\n" + "="*80)
        print(" PHASE 3: FEDERATED LEARNING ")
        print("="*80)
        
        tasks_str = ' '.join(args.tasks)
        result = run_command(
            f"python3 federated/main.py --task all --max-rounds {args.max_rounds}",
            f"Federated Learning - Tasks: {tasks_str}"
        )
        if result != 0:
            failed_experiments.append("Federated Learning")
    
    # 3. Run Gossip Learning
    if 'gossip' in args.paradigms:
        print("\n" + "="*80)
        print(" PHASE 4: GOSSIP LEARNING ")
        print("="*80)
        
        tasks_str = ' '.join(args.tasks)
        result = run_command(
            f"python3 gossip/main.py --task all --max-rounds {args.max_rounds}",
            f"Gossip Learning - Tasks: {tasks_str}"
        )
        if result != 0:
            failed_experiments.append("Gossip Learning")
    
    # 4. Run Comprehensive Comparison
    print("\n" + "="*80)
    print(" PHASE 5: COMPREHENSIVE COMPARISON ")
    print("="*80)
    
    result = run_command(
        "python3 compare_all_approaches.py",
        "Comparing all approaches"
    )
    if result != 0:
        failed_experiments.append("Comparison Analysis")
    
    # Final Summary
    total_elapsed = time.time() - total_start
    
    print("\n" + "="*80)
    print(" EXPERIMENT SUMMARY ")
    print("="*80)
    print(f"\nTotal execution time: {total_elapsed/60:.1f} minutes")
    
    if failed_experiments:
        print(f"\nWarning: {len(failed_experiments)} experiment(s) failed:")
        for exp in failed_experiments:
            print(f"  - {exp}")
    else:
        print("\nAll experiments completed successfully!")
    
    print("\nResults saved in:")
    print("  - results/baseline/        : Local and centralized baselines")
    print("  - results/federated/       : Federated learning results")
    print("  - results/gossip/          : Gossip learning results")
    print("  - results/comprehensive_comparison/ : Cross-paradigm analysis")
    
    print(f"\nFinished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)
    
    return 0 if not failed_experiments else 1

if __name__ == "__main__":
    sys.exit(main())