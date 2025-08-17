#!/usr/bin/env python3
"""
Extended Gossip Learning Hyperparameter Tuning
Grid search over rounds, local epochs, and momentum
"""

import os
import sys
import json
import time
import subprocess
import re
from datetime import datetime
from pathlib import Path
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_gossip_experiment(config, experiment_num, total_experiments):
    """Run a single gossip learning experiment with fixed network parameters"""
    print(f"\n{'='*60}")
    print(f"EXPERIMENT {experiment_num}/{total_experiments}: {config['name']}")
    print(f"{'='*60}")
    print(f"Description: {config['description']}")
    print(f"Configuration:")
    print(f"  - Max rounds: {config['max_rounds']}")
    print(f"  - Local epochs: {config['local_epochs']}")
    print(f"  - Patience: {config['patience']}")
    print(f"  - Momentum: {config['momentum']}")
    print(f"  - K-neighbors: 3 (fixed)")
    print(f"  - Topology: k_regular (fixed)")
    print(f"  - Personalized: Yes")
    print(f"  - Fine-tuning: Yes (5 epochs)")
    print(f"  - Tasks: all (eta, cost_per_teu_km, asset_utilization)")
    print(f"  - Models: Ridge, SGD, Neural Network")
    print(f"{'='*60}")
    
    # Ensure we're in the virtual environment
    env = os.environ.copy()
    venv_path = os.path.expanduser("~/.virtualenvs/THESIS")
    if os.path.exists(venv_path):
        env['PATH'] = f"{venv_path}/bin:{env['PATH']}"
        env['VIRTUAL_ENV'] = venv_path
        python_cmd = f"{venv_path}/bin/python3"
    else:
        python_cmd = 'python3'
    
    cmd = [
        python_cmd, 'gossip/main.py',
        '--task', 'all',
        '--max-rounds', str(config['max_rounds']),
        '--local-epochs', str(config['local_epochs']),
        '--n-nodes', '6',
        '--patience', str(config['patience']),
        '--early-stopping',
        '--k-neighbors', '3',
        '--topology', 'k_regular',
        '--momentum', str(config['momentum']),
        '--personalized',
        '--finetune',
        '--finetune-epochs', '5'
    ]
    
    start_time = time.time()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, env=env)  # 2 hour timeout
        duration = time.time() - start_time
        
        # Show task progress by parsing output
        if result.stdout:
            for line in result.stdout.split('\n')[-50:]:  # Check last 50 lines
                if 'Task:' in line or 'Running task:' in line:
                    print(f"  -> {line.strip()}")
                elif 'Best R²:' in line:
                    print(f"  -> {line.strip()}")
                elif 'Converged at round' in line or 'Convergence:' in line:
                    print(f"  -> {line.strip()}")
        
        # Parse output for metrics - based on actual output format
        output_lines = result.stdout.split('\n') if result.stdout else []
        metrics = {
            'eta': {'r2': None, 'convergence': None},
            'cost_per_teu_km': {'r2': None, 'convergence': None},
            'asset_utilization': {'r2': None, 'convergence': None}
        }
        
        current_task = None
        
        for line in output_lines:
            # Task detection - look for task names in headers
            if 'eta_prediction' in line.lower():
                current_task = 'eta'
            elif 'cost_per_teu_km' in line.lower():
                current_task = 'cost_per_teu_km'
            elif 'asset_utilization' in line.lower():
                current_task = 'asset_utilization'
            
            # Look for "Final average R²:" pattern (most important for gossip)
            if 'final average r²:' in line.lower() or 'final average r2:' in line.lower():
                match = re.search(r'final average r[²2]:\s*([-+]?\d*\.?\d+)', line.lower())
                if match and current_task:
                    try:
                        metrics[current_task]['r2'] = float(match.group(1))
                    except:
                        pass
            
            # Also look for "Average R²:" pattern
            elif 'average r²:' in line.lower() or 'average r2:' in line.lower():
                match = re.search(r'average r[²2]:\s*([-+]?\d*\.?\d+)', line.lower())
                if match and current_task:
                    try:
                        # Only set if we haven't found a final R² yet
                        if metrics[current_task]['r2'] is None:
                            metrics[current_task]['r2'] = float(match.group(1))
                    except:
                        pass
            
            # Look for round patterns
            elif 'round' in line.lower() and ('r²' in line.lower() or 'r2' in line.lower()):
                match = re.search(r'round\s*(\d+).*r[²2].*?([-+]?\d*\.?\d+)', line.lower())
                if match and current_task:
                    try:
                        round_num = int(match.group(1))
                        r2_val = float(match.group(2))
                        # Keep the best R² seen
                        if metrics[current_task]['r2'] is None or r2_val > metrics[current_task]['r2']:
                            metrics[current_task]['r2'] = r2_val
                            metrics[current_task]['convergence'] = round_num
                    except:
                        pass
        
        # Calculate averages
        r2_values = [m['r2'] for m in metrics.values() if m['r2'] is not None]
        conv_values = [m['convergence'] for m in metrics.values() if m['convergence'] is not None]
        
        avg_r2 = np.mean(r2_values) if r2_values else 0
        avg_conv = np.mean(conv_values) if conv_values else config['max_rounds']
        
        print(f"\nCompleted in {duration:.1f}s")
        print(f"  Average R2: {avg_r2:.4f}")
        print(f"  Average Convergence: {avg_conv:.0f} rounds")
        
        return {
            'config': config,
            'metrics': metrics,
            'avg_r2': avg_r2,
            'avg_convergence': avg_conv,
            'duration': duration,
            'success': True
        }
        
    except Exception as e:
        print(f"\nFailed: {str(e)}")
        return {
            'config': config,
            'metrics': {},
            'avg_r2': 0,
            'avg_convergence': 0,
            'duration': time.time() - start_time,
            'success': False,
            'error': str(e)
        }


def main():
    """Run extended gossip tuning experiments"""
    print("\n" + "="*80)
    print(" GOSSIP LEARNING HYPERPARAMETER TUNING")
    print(" Grid search over rounds, local epochs, and momentum")
    print("="*80)
    
    output_dir = Path("./results/hyperparameter_tuning/gossip_extended")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Grid search: 3 rounds x 2 epochs x 2 k_neighbors x 2 momentum = 24 configurations
    rounds_values = [50, 100, 1000]
    epochs_values = [1, 3]
    k_values = [3, 4]
    momentum_values = [0.0, 0.5]
    
    configs = []
    config_num = 1
    for rounds in rounds_values:
        for epochs in epochs_values:
            for k in k_values:
                for momentum in momentum_values:
                    configs.append({
                        'name': f'config_{config_num}',
                        'max_rounds': rounds,
                        'local_epochs': epochs,
                        'k_neighbors': k,
                        'momentum': momentum,
                        'patience': 30,  # Fixed patience
                        'description': f"Rounds={rounds}, Epochs={epochs}, K={k}, Momentum={momentum}"
                    })
                    config_num += 1
    
    # Show experiment overview
    print(f"\nTotal experiments to run: {len(configs)}")
    print(f"Grid: {len(rounds_values)} rounds x {len(epochs_values)} epochs x {len(k_values)} k_neighbors x {len(momentum_values)} momentum")
    print("Fixed parameters: topology=k_regular, patience=30")
    print("\nExperiment lineup:")
    for i, config in enumerate(configs, 1):
        print(f"  {i:2d}. {config['name']:20s} - {config['description']}")
    print("\n" + "="*80)
    
    # Run experiments
    results = []
    for i, config in enumerate(configs, 1):
        result = run_gossip_experiment(config, i, len(configs))
        results.append(result)
        
        # Show progress summary
        completed_pct = (i / len(configs)) * 100
        print(f"\nProgress: {i}/{len(configs)} experiments completed ({completed_pct:.1f}%)")
        
        # Save intermediate results
        intermediate_file = output_dir / 'intermediate_results.json'
        with open(intermediate_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    # Analyze results
    print("\n" + "="*80)
    print(" RESULTS ANALYSIS")
    print("="*80)
    
    # Sort by average R²
    results.sort(key=lambda x: x['avg_r2'], reverse=True)
    
    # Find base configuration
    base_config = next((r for r in results if r['config']['name'] == 'config_1'), None)
    base_rank = next((i for i, r in enumerate(results, 1) if r['config']['name'] == 'config_1'), None)
    
    print("\nPerformance Ranking (by Average R2):")
    print("-" * 50)
    for i, result in enumerate(results[:5], 1):  # Top 5
        config = result['config']
        print(f"{i}. {config['name']:20s}: R2={result['avg_r2']:.4f}, Conv={result['avg_convergence']:.0f} rounds")
        print(f"   (rounds={config['max_rounds']}, epochs={config['local_epochs']}, momentum={config['momentum']})")
    
    if base_rank and base_rank > 5:
        print("...")
        print(f"{base_rank}. config_1: R2={base_config['avg_r2']:.4f}, Conv={base_config['avg_convergence']:.0f} rounds")
    
    # Parameter impact analysis
    print("\nParameter Impact Analysis:")
    print("-" * 50)
    
    # Analyze by momentum
    for momentum_val in [0.5, 0.7]:
        momentum_results = [r for r in results if r['config']['momentum'] == momentum_val]
        if momentum_results:
            print(f"\nMomentum={momentum_val} performance:")
            best_for_momentum = max(momentum_results, key=lambda x: x['avg_r2'])
            print(f"  Best R2: {best_for_momentum['avg_r2']:.4f}")
            print(f"  Best config: rounds={best_for_momentum['config']['max_rounds']}, epochs={best_for_momentum['config']['local_epochs']}")
    
    # Analyze by rounds (for each momentum)
    for momentum_val in [0.5, 0.7]:
        print(f"\nMomentum={momentum_val} - Rounds analysis:")
        for rounds_val in [50, 100, 1000]:
            rounds_results = [r for r in results if r['config']['max_rounds'] == rounds_val and r['config']['momentum'] == momentum_val]
            if rounds_results:
                rounds_results.sort(key=lambda x: x['config']['local_epochs'])
                print(f"  Rounds={rounds_val}:")
                for r in rounds_results:
                    print(f"    Epochs {r['config']['local_epochs']}: R2={r['avg_r2']:.4f}")
    
    # Summary of findings
    print("\n" + "="*80)
    print(" SUMMARY")
    print("="*80)
    
    if results:
        best_config = results[0]['config']
        print(f"\nBest Configuration Found:")
        print(f"  Max rounds: {best_config['max_rounds']}")
        print(f"  Local epochs: {best_config['local_epochs']}")
        print(f"  Momentum: {best_config['momentum']}")
        print(f"  Patience: {best_config['patience']}")
        print(f"  Average R2: {results[0]['avg_r2']:.4f}")
        print(f"  Average convergence: {results[0]['avg_convergence']:.0f} rounds")
        print(f"\nFixed network parameters:")
        print(f"  K-neighbors: 3")
        print(f"  Topology: k_regular")
        
        # Key observations
        print("\nKey Observations:")
        print(f"  Best configuration: {best_config['name']}")
        print(f"  Optimal momentum: {best_config['momentum']}")
        print(f"  Optimal local epochs: {best_config['local_epochs']}")
        print(f"  Optimal max rounds: {best_config['max_rounds']}")
    
    # Save final report
    report = {
        'results': results,
        'base_config': base_config,
        'base_rank': base_rank,
        'best_config': results[0]['config'] if results else None,
        'fixed_params': {
            'k_neighbors': config['k_neighbors'],
            'topology': 'k_regular'
        },
        'verdict': 'OPTIMAL' if base_rank == 1 else 'NEAR-OPTIMAL' if base_rank <= 3 else 'GOOD' if base_rank <= 5 else 'SUBOPTIMAL'
    }
    
    report_file = output_dir / 'gossip_extended_report.json'
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\nFull report saved to: {report_file}")
    print("\nTuning complete.")


if __name__ == '__main__':
    main()