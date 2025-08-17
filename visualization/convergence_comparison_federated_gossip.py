#!/usr/bin/env python3
"""
Convergence Comparison: Federated vs Gossip Learning
Compares convergence rounds across tasks and models for privacy-preserving paradigms
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

def load_convergence_data():
    """Load convergence round data from federated and gossip results"""
    
    base_path = Path("/Users/nicolasliebau/masterthesis/masterthesis_Nicolas_Liebau_final_3/results")
    
    # Tasks to analyze
    tasks = ['eta', 'cost_per_teu_km', 'asset_utilization']
    paradigms = ['federated', 'gossip']
    
    convergence_data = []
    
    for paradigm in paradigms:
        for task in tasks:
            file_path = base_path / paradigm / f"{paradigm}_{task}_prediction_per_node_results.csv"
            
            if file_path.exists():
                df = pd.read_csv(file_path)
                # Get unique convergence round per model (same for all nodes)
                for model in df['model'].unique():
                    conv_round = df[df['model'] == model]['convergence_round'].iloc[0]
                    convergence_data.append({
                        'paradigm': paradigm.capitalize(),
                        'task': task.replace('_', ' ').title(),
                        'model': 'Neural Network' if model == 'neural_network' else (model.capitalize() if model != 'sgd' else 'SGD'),
                        'convergence_round': conv_round
                    })
    
    return pd.DataFrame(convergence_data)

def create_convergence_comparison_chart(df):
    """Create bar chart comparing convergence rounds"""
    
    # Create figure with subplots for each task
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Convergence Rounds: Federated vs Gossip Learning', fontsize=14, fontweight='bold')
    
    tasks = df['task'].unique()
    models = ['Ridge', 'SGD', 'Neural Network']
    colors = {'Federated': '#2E86AB', 'Gossip': '#A23B72'}
    
    for idx, task in enumerate(tasks):
        ax = axes[idx]
        task_data = df[df['task'] == task]
        
        # Setup bar positions
        x = np.arange(len(models))
        width = 0.35
        
        # Create bars for each paradigm
        for i, paradigm in enumerate(['Federated', 'Gossip']):
            paradigm_data = task_data[task_data['paradigm'] == paradigm]
            values = []
            for model in models:
                model_data = paradigm_data[paradigm_data['model'] == model]
                if not model_data.empty:
                    values.append(model_data['convergence_round'].values[0])
                else:
                    values.append(0)
            
            offset = width * (i - 0.5)
            bars = ax.bar(x + offset, values, width, label=paradigm, color=colors[paradigm], alpha=0.8)
            
            # Add value labels on bars
            for bar, val in zip(bars, values):
                if val > 0:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 5,
                           f'{int(val)}', ha='center', va='bottom', fontsize=9)
        
        # Formatting
        ax.set_xlabel('Model Type', fontsize=10)
        ax.set_ylabel('Convergence Round' if idx == 0 else '', fontsize=10)
        ax.set_title(task, fontsize=11, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=0)
        ax.legend(loc='upper left', framealpha=0.9)
        ax.grid(True, alpha=0.3)
        
        # Set y-axis limit based on max value
        max_val = task_data['convergence_round'].max()
        ax.set_ylim(0, max_val * 1.15)
    
    plt.tight_layout()
    return fig


def main():
    """Main execution function"""
    
    print("Loading convergence data...")
    df = load_convergence_data()
    
    print("Creating convergence comparison chart...")
    fig = create_convergence_comparison_chart(df)
    
    # Save chart
    output_path = Path("/Users/nicolasliebau/masterthesis/masterthesis_Nicolas_Liebau_final_3/results/convergence")
    output_path.mkdir(exist_ok=True)
    
    fig.savefig(output_path / "convergence_comparison_federated_gossip.png", 
                dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path / 'convergence_comparison_federated_gossip.png'}")
    
    plt.show()

if __name__ == "__main__":
    main()