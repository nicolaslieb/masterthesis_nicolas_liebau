#!/usr/bin/env python3
"""
Enhanced Convergence Tracker for Federated/Gossip Learning applied to Multimodal Container Transportation

This script provides functionality to:
1. Capture real round-by-round convergence data during experiments
2. Modify existing experiment runners to store convergence history
3. Create enhanced convergence visualizations with actual data

Created: 2025-08-15
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

class ConvergenceDataCollector:
    """Collector for capturing round-by-round convergence data"""
    
    def __init__(self):
        self.convergence_history = []
        self.node_histories = {}
    
    def record_round(self, round_num: int, global_metrics: Dict, node_metrics: Dict, 
                    communication_cost: float = 0.0) -> None:
        """Record metrics for a single round"""
        round_data = {
            'round': round_num,
            'global_r2': global_metrics.get('avg_r2', 0.0),
            'global_mae': global_metrics.get('avg_mae', 0.0),
            'global_rmse': global_metrics.get('avg_rmse', 0.0),
            'communication_mb': communication_cost / (1024 * 1024),
            'node_metrics': node_metrics.copy(),
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        self.convergence_history.append(round_data)
        
        # Update node histories
        for node_id, metrics in node_metrics.items():
            if node_id not in self.node_histories:
                self.node_histories[node_id] = []
            
            node_round_data = {
                'round': round_num,
                'r2': metrics.get('r2', 0.0),
                'mae': metrics.get('mae', 0.0),
                'rmse': metrics.get('rmse', 0.0)
            }
            self.node_histories[node_id].append(node_round_data)
    
    def save_convergence_data(self, output_path: Path, experiment_name: str) -> None:
        """Save collected convergence data to files"""
        # Save global convergence history
        global_history_file = output_path / f"{experiment_name}_convergence_history.json"
        with open(global_history_file, 'w') as f:
            json.dump(self.convergence_history, f, indent=2)
        
        # Save as CSV for easy analysis
        if self.convergence_history:
            df_data = []
            for round_data in self.convergence_history:
                df_data.append({
                    'round': round_data['round'],
                    'global_r2': round_data['global_r2'],
                    'global_mae': round_data['global_mae'],
                    'global_rmse': round_data['global_rmse'],
                    'communication_mb': round_data['communication_mb']
                })
            
            df = pd.DataFrame(df_data)
            csv_file = output_path / f"{experiment_name}_convergence_history.csv"
            df.to_csv(csv_file, index=False)
        
        # Save per-node histories
        for node_id, history in self.node_histories.items():
            if history:
                node_df = pd.DataFrame(history)
                node_file = output_path / f"{experiment_name}_{node_id}_convergence.csv"
                node_df.to_csv(node_file, index=False)
        
        print(f"Convergence data saved to: {output_path}")


def create_convergence_enabled_runner_patch():
    """
    Create a patch for the existing experiment runners to enable convergence tracking.
    This shows how to modify the runners to capture round-by-round data.
    """
    
    federated_runner_patch = '''
# Patch for federated/experiments/runner.py
# Add this import at the top
from federated.utils.enhanced_convergence_tracker import ConvergenceDataCollector

# In the FederatedExperimentRunner.__init__ method, add:
self.convergence_collector = ConvergenceDataCollector()

# In the run_experiment method, after line 270 (server.round_history.append(round_info)):
# Add this line:
self.convergence_collector.record_round(
    round_num + 1, 
    agg_metrics, 
    node_metrics, 
    round_comm_cost
)

# At the end of run_experiment method, before returning results:
if hasattr(self, 'convergence_collector'):
    results_dir = Path(self.results_manager.results_path)
    experiment_name = f"federated_{task.config.name}"
    self.convergence_collector.save_convergence_data(results_dir, experiment_name)
'''

    gossip_runner_patch = '''
# Patch for gossip/experiments/runner.py  
# Add this import at the top
from federated.utils.enhanced_convergence_tracker import ConvergenceDataCollector

# In the GossipExperimentRunner.__init__ method, add:
self.convergence_collector = ConvergenceDataCollector()

# In the run_experiment method, after each round's metrics calculation:
# (around where network.round_history is updated)
if hasattr(self, 'convergence_collector'):
    # Extract round metrics from network.round_history[-1]
    last_round = network.round_history[-1]
    self.convergence_collector.record_round(
        last_round['round'],
        {
            'avg_r2': last_round.get('avg_r2', 0),
            'avg_mae': last_round.get('avg_mae', 0),
            'avg_rmse': last_round.get('avg_rmse', 0)
        },
        last_round.get('node_metrics', {}),
        last_round.get('communication_bytes', 0)
    )

# At the end of run_experiment method:
if hasattr(self, 'convergence_collector'):
    results_dir = Path(self.config.results_path)
    experiment_name = f"gossip_{task.config.name}"
    self.convergence_collector.save_convergence_data(results_dir, experiment_name)
'''
    
    return federated_runner_patch, gossip_runner_patch


def load_real_convergence_data(results_dir: Path) -> Dict[str, Any]:
    """
    Load real convergence data if available from enhanced tracking.
    This would be used after implementing the runner patches.
    """
    convergence_data = {}
    
    # Look for convergence history files
    for paradigm in ['federated', 'gossip']:
        paradigm_dir = results_dir / paradigm
        if paradigm_dir.exists():
            convergence_files = list(paradigm_dir.glob("*_convergence_history.csv"))
            
            if convergence_files:
                convergence_data[paradigm] = {}
                
                for file in convergence_files:
                    # Extract task name from filename
                    task_name = file.stem.replace(f"{paradigm}_", "").replace("_convergence_history", "")
                    
                    try:
                        df = pd.read_csv(file)
                        convergence_data[paradigm][task_name] = {
                            'rounds': df['round'].tolist(),
                            'r2_history': df['global_r2'].tolist(),
                            'mae_history': df['global_mae'].tolist(),
                            'rmse_history': df['global_rmse'].tolist(),
                            'communication_history': df['communication_mb'].tolist()
                        }
                    except Exception as e:
                        print(f"Error loading {file}: {e}")
    
    return convergence_data


def create_real_convergence_plots(convergence_data: Dict, output_dir: Path):
    """Create convergence plots using real round-by-round data"""
    
    if not convergence_data:
        print("No real convergence data available. Use synthetic plots instead.")
        return
    
    # Create comprehensive convergence comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    for i, (paradigm, paradigm_data) in enumerate(convergence_data.items()):
        for j, (task, task_data) in enumerate(paradigm_data.items()):
            ax = axes[i, j] if len(convergence_data) > 1 else axes[j]
            
            rounds = task_data['rounds']
            r2_history = task_data['r2_history']
            
            # Plot convergence curve
            ax.plot(rounds, r2_history, linewidth=3, marker='o', markersize=4,
                   label=f'{paradigm.title()} - {task.replace("_", " ").title()}')
            
            # Add communication cost as secondary y-axis
            ax2 = ax.twinx()
            comm_history = task_data.get('communication_history', [0] * len(rounds))
            ax2.plot(rounds, comm_history, '--', alpha=0.6, color='gray',
                    label='Communication (MB)')
            
            ax.set_xlabel('Training Round')
            ax.set_ylabel('R² Score')
            ax2.set_ylabel('Communication (MB)')
            ax.set_title(f'{paradigm.title()} - {task.replace("_", " ").title()}')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='lower right')
            ax2.legend(loc='upper right')
    
    plt.suptitle('Real Convergence Curves with Communication Costs', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    filename = 'real_convergence_analysis.png'
    plt.savefig(output_dir / filename, dpi=300, bbox_inches='tight')
    print(f"Saved real convergence analysis: {filename}")
    plt.close()


def create_convergence_comparison_dashboard(results_dir: Path, output_dir: Path):
    """Create a comprehensive dashboard comparing all convergence aspects"""
    
    # Try to load real data first
    real_data = load_real_convergence_data(results_dir)
    
    if real_data:
        print("Creating dashboard with real convergence data...")
        create_real_convergence_plots(real_data, output_dir)
    else:
        print("No real convergence data found. Using synthetic convergence curves.")
        # Fall back to synthetic data from the main script
        from plot_convergence_curves import ConvergenceCurveAnalyzer
        analyzer = ConvergenceCurveAnalyzer(results_dir, output_dir)
        analyzer.generate_all_plots()


def generate_convergence_modification_guide():
    """Generate a guide for implementing real convergence tracking"""
    
    guide = """
# Implementing Real-Time Convergence Tracking

To capture actual round-by-round convergence data in your experiments:

## Step 1: Modify Experiment Runners

### Federated Runner Changes (federated/experiments/runner.py):

1. Add import at the top:
```python
from federated.utils.enhanced_convergence_tracker import ConvergenceDataCollector
```

2. In FederatedExperimentRunner.__init__:
```python
self.convergence_collector = ConvergenceDataCollector()
```

3. After line 270 (server.round_history.append(round_info)):
```python
self.convergence_collector.record_round(
    round_num + 1, agg_metrics, node_metrics, round_comm_cost
)
```

4. Before returning results:
```python
if hasattr(self, 'convergence_collector'):
    results_dir = Path(self.results_manager.results_path)
    experiment_name = f"federated_{task.config.name}"
    self.convergence_collector.save_convergence_data(results_dir, experiment_name)
```

### Gossip Runner Changes (gossip/experiments/runner.py):

Similar modifications for the gossip runner following the same pattern.

## Step 2: Run Experiments

After implementing the changes, run your experiments normally:
```bash
python3 federated/main.py --task eta --max-rounds 30
python3 gossip/main.py --task eta --max-rounds 30
```

## Step 3: Generate Enhanced Visualizations

```bash
python3 enhanced_convergence_tracker.py
```

This will create:
- Real convergence curves with actual round-by-round data
- Communication cost analysis
- Per-node convergence tracking
- Convergence rate comparisons

## Benefits of Real Data:

1. **Actual Convergence Patterns**: See real fluctuations and plateaus
2. **Communication Analysis**: Track bandwidth usage per round
3. **Node-Level Insights**: Individual node convergence patterns
4. **Early Stopping Analysis**: Identify optimal stopping points
5. **Hyperparameter Impact**: See how parameters affect convergence

## Generated Files:

- `*_convergence_history.csv`: Global convergence metrics per round
- `*_convergence_history.json`: Complete round data with metadata
- `*_NODE_XXX_convergence.csv`: Per-node convergence data
- Enhanced visualization plots with real data patterns
"""
    
    guide_file = Path("convergence_tracking_implementation_guide.md")
    with open(guide_file, 'w') as f:
        f.write(guide)
    
    print(f"Implementation guide saved to: {guide_file}")
    return guide


def main():
    """Main execution for enhanced convergence tracking"""
    
    results_dir = Path("/Users/nicolasliebau/masterthesis/masterthesis_Nicolas_Liebau_13/results")
    output_dir = Path("/Users/nicolasliebau/masterthesis/masterthesis_Nicolas_Liebau_13/results/convergence_analysis")
    
    print("Enhanced Convergence Tracker")
    print("=" * 50)
    
    # Generate implementation guide
    print("1. Generating implementation guide...")
    generate_convergence_modification_guide()
    
    # Create comprehensive dashboard
    print("2. Creating convergence comparison dashboard...")
    create_convergence_comparison_dashboard(results_dir, output_dir)
    
    # Show modification patches
    print("3. Generating runner modification patches...")
    fed_patch, gossip_patch = create_convergence_enabled_runner_patch()
    
    patches_dir = output_dir / "runner_patches"
    patches_dir.mkdir(exist_ok=True)
    
    with open(patches_dir / "federated_runner_patch.py", 'w') as f:
        f.write(fed_patch)
    
    with open(patches_dir / "gossip_runner_patch.py", 'w') as f:
        f.write(gossip_patch)
    
    print(f"Runner patches saved to: {patches_dir}")
    
    print("\n" + "=" * 50)
    print("Enhanced convergence tracking setup complete!")
    print("See convergence_tracking_implementation_guide.md for next steps.")


if __name__ == "__main__":
    main()