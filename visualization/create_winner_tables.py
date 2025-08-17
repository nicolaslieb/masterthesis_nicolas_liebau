#!/usr/bin/env python3
"""
Create simple table visualizations showing winning approaches per node and model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import os
import glob

def load_all_results(task_name):
    """Load results from all paradigms for a given task"""
    results = {}
    
    # Load baseline results
    mapping = {
        'eta': 'per_node_eta_results.csv',
        'cost_per_teu_km': 'per_node_cost_per_teu_km_results.csv',
        'asset_utilization': 'per_node_asset_utilization_results.csv'
    }
    
    # Local baseline
    file_path = f"results/baseline/{mapping[task_name]}"
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        for _, row in df.iterrows():
            key = (row['node_id'], row['model'])
            if key not in results:
                results[key] = {}
            results[key]['local'] = row['test_r2']
    
    # Centralized - use per-node results for correct evaluation
    central_mapping = {
        'eta': 'centralised_eta_per_node_results.csv',
        'cost_per_teu_km': 'centralised_cost_per_teu_km_per_node_results.csv',
        'asset_utilization': 'centralised_asset_utilization_per_node_results.csv'
    }
    file_path = f"results/baseline/{central_mapping[task_name]}"
    
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        for _, row in df.iterrows():
            key = (row['node_id'], row['model'])
            if key not in results:
                results[key] = {}
            results[key]['centralized'] = row['test_r2']
    
    # Federated - use current result files
    file_path = f"results/federated/federated_{task_name}_prediction_per_node_results.csv"
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        
        model_mapping = {
            'ridge': 'ridge',
            'sgd': 'sgd',
            'neural_network': 'neural_network'
        }
        
        for _, row in df.iterrows():
            model = model_mapping.get(row['model'], row['model'])
            key = (row['node_id'], model)
            if key not in results:
                results[key] = {}
            results[key]['federated'] = row['r2']  # Changed from test_r2 to r2
    
    # Gossip - use current result files
    file_path = f"results/gossip/gossip_{task_name}_prediction_per_node_results.csv"
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        
        # Use same model mapping as federated
        model_mapping = {
            'ridge': 'ridge',
            'sgd': 'sgd',
            'neural_network': 'neural_network'
        }
        
        for _, row in df.iterrows():
            model = model_mapping.get(row['model'], row['model'])
            key = (row['node_id'], model)
            if key not in results:
                results[key] = {}
            results[key]['gossip'] = row['r2']  # Changed from test_r2 to r2
    
    return results


def create_detailed_comparison_table(task_name, task_display_name, output_dir, include_centralized=True):
    """Create a detailed table showing all R² scores with winner highlighting"""
    
    results = load_all_results(task_name)
    
    if not results:
        print(f"No results found for {task_name}")
        return
    
    models = ['ridge', 'sgd', 'neural_network']
    model_display = {
        'ridge': 'Ridge',
        'sgd': 'SGD',
        'neural_network': 'Neural Network'
    }
    nodes = ['NODE_000', 'NODE_001', 'NODE_002', 'NODE_003', 'NODE_004', 'NODE_005']
    
    if include_centralized:
        approaches = ['local', 'centralized', 'federated', 'gossip']
        approach_display = {
            'local': 'Local',
            'centralized': 'Central',
            'federated': 'Federated',
            'gossip': 'Gossip'
        }
    else:
        approaches = ['local', 'federated', 'gossip']
        approach_display = {
            'local': 'Local',
            'federated': 'Federated',
            'gossip': 'Gossip'
        }
    
    # Create figure with 3 sub-tables (one per model)
    fig, axes = plt.subplots(3, 1, figsize=(10 if not include_centralized else 12, 10))
    title_suffix = " (Privacy-Preserving Only)" if not include_centralized else " (All Approaches)"
    fig.suptitle(f'{task_display_name} - R² Scores{title_suffix}', 
                fontsize=16, fontweight='bold')
    
    for idx, model in enumerate(models):
        ax = axes[idx]
        ax.axis('tight')
        ax.axis('off')
        
        # Create data matrix
        table_data = []
        cell_colors = []
        
        # Header row
        header = ['Node'] + [approach_display[a] for a in approaches]
        
        # Collect scores for averaging
        approach_scores = {approach: [] for approach in approaches}
        
        for node_id in nodes:
            row_data = [node_id.replace('NODE_', 'N')]
            row_colors = ['lightgray']
            
            key = (node_id, model)
            scores = results.get(key, {})
            
            # Find best score among the approaches we're displaying
            best_score = -np.inf
            best_approach = None
            for approach in approaches:
                if approach in scores and scores[approach] > best_score:
                    best_score = scores[approach]
                    best_approach = approach
            
            # Add scores with highlighting
            for approach in approaches:
                if approach in scores:
                    score = scores[approach]
                    row_data.append(f'{score:.3f}')
                    approach_scores[approach].append(score)
                    
                    # Only highlight winner in green
                    if approach == best_approach:
                        row_colors.append('#4CAF50')  # Green for winner
                    else:
                        row_colors.append('white')  # White for all others
                else:
                    row_data.append('N/A')
                    row_colors.append('lightgray')
            
            table_data.append(row_data)
            cell_colors.append(row_colors)
        
        # Add separator row
        separator_row = ['─' * 5] + ['─' * 7] * len(approaches)
        separator_colors = ['lightgray'] + ['lightgray'] * len(approaches)
        table_data.append(separator_row)
        cell_colors.append(separator_colors)
        
        # Add average row
        avg_row = ['AVG']
        avg_colors = ['lightgray']
        
        # Find best average score
        best_avg_score = -np.inf
        best_avg_approach = None
        avg_values = {}
        
        for approach in approaches:
            if approach_scores[approach]:
                avg_score = np.mean(approach_scores[approach])
                avg_values[approach] = avg_score
                if avg_score > best_avg_score:
                    best_avg_score = avg_score
                    best_avg_approach = approach
        
        # Add average values with highlighting
        for approach in approaches:
            if approach in avg_values:
                avg_row.append(f'{avg_values[approach]:.3f}')
                # Highlight best average in blue
                if approach == best_avg_approach:
                    avg_colors.append('#2196F3')  # Blue for best average
                else:
                    avg_colors.append('#f0f0f0')  # Light gray for others
            else:
                avg_row.append('N/A')
                avg_colors.append('lightgray')
        
        table_data.append(avg_row)
        cell_colors.append(avg_colors)
        
        # Create table without colors initially
        table = ax.table(cellText=table_data,
                        colLabels=header,
                        cellLoc='center',
                        loc='center')
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)
        
        # Now set colors and text properties
        for (i, j), cell in table.get_celld().items():
            if i == 0:  # Header row
                cell.set_facecolor('lightgray')
                cell.set_text_props(fontweight='bold')
            elif j == 0:  # Node column
                cell.set_facecolor('lightgray')
                cell.set_text_props(fontweight='bold')
            elif i > 0 and j > 0:  # Data cells
                # Set the appropriate color from our cell_colors array
                color = cell_colors[i-1][j]
                cell.set_facecolor(color)
                
                # Set text properties based on background
                if color == '#4CAF50':  # Green background (winner)
                    cell.set_text_props(color='white', fontweight='bold')
                elif color == '#2196F3':  # Blue background (best average)
                    cell.set_text_props(color='white', fontweight='bold')
                elif i == len(table_data):  # Average row
                    cell.set_text_props(color='black', fontweight='bold')
                else:  # White background
                    cell.set_text_props(color='black')
        
        ax.set_title(model_display[model], fontsize=11, fontweight='bold', pad=10)
    
    plt.tight_layout()
    filename = f'{task_name}_detailed_table_privacy_only.png' if not include_centralized else f'{task_name}_detailed_table.png'
    output_path = os.path.join(output_dir, filename)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved detailed table: {output_path}")

def main():
    """Generate all detailed comparison tables"""
    
    output_dir = 'results/winner_tables'
    os.makedirs(output_dir, exist_ok=True)
    
    tasks = [
        ('eta', 'ETA Prediction'),
        ('cost_per_teu_km', 'Cost per TEU-km'),
        ('asset_utilization', 'Asset Utilization')
    ]
    
    print("=" * 70)
    print("GENERATING DETAILED COMPARISON TABLES")
    print("=" * 70)
    
    for task_name, task_display_name in tasks:
        print(f"\nProcessing {task_display_name}...")
        
        # Create detailed comparison table with centralized
        create_detailed_comparison_table(task_name, task_display_name, output_dir, include_centralized=True)
        
        # Create detailed comparison table without centralized (privacy-preserving only)
        create_detailed_comparison_table(task_name, task_display_name, output_dir, include_centralized=False)
    
    print("\n" + "=" * 70)
    print("COMPLETE - Tables saved in results/winner_tables/")
    print("=" * 70)

if __name__ == "__main__":
    main()