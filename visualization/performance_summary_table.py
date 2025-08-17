#!/usr/bin/env python3
"""
Create a performance summary table comparing Federated vs Gossip Learning
Using REAL results from the actual result files
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def load_real_performance_data():
    """Load REAL performance data from federated and gossip results"""
    data = []
    
    tasks = ['eta', 'asset_utilization', 'cost_per_teu_km']
    
    for task in tasks:
        # Load federated results
        fed_file = f"results/federated/federated_{task}_prediction_results.csv"
        gossip_file = f"results/gossip/gossip_{task}_prediction_results.csv"
        
        if os.path.exists(fed_file) and os.path.exists(gossip_file):
            # Read the actual CSV files
            fed_df = pd.read_csv(fed_file)
            gossip_df = pd.read_csv(gossip_file)
            
            # Get unique models from federated data
            if 'model_name' in fed_df.columns:
                models = fed_df['model_name'].unique()
            elif 'model_type' in fed_df.columns:
                models = fed_df['model_type'].unique()
            else:
                models = ['ridge', 'sgd', 'neural_network']
            
            for model in models:
                # Get federated data for this model
                if 'model_name' in fed_df.columns:
                    fed_model_data = fed_df[fed_df['model_name'] == model]
                elif 'model_type' in fed_df.columns:
                    fed_model_data = fed_df[fed_df['model_type'] == model]
                else:
                    fed_model_data = fed_df
                
                # Get gossip data for this model
                if 'model_name' in gossip_df.columns:
                    gossip_model_data = gossip_df[gossip_df['model_name'] == model]
                elif 'model_type' in gossip_df.columns:
                    gossip_model_data = gossip_df[gossip_df['model_type'] == model]
                else:
                    gossip_model_data = gossip_df
                
                if not fed_model_data.empty and not gossip_model_data.empty:
                    # Extract real values from the dataframes
                    fed_comm = fed_model_data['total_communication_mb'].iloc[0] if 'total_communication_mb' in fed_model_data else 0
                    fed_time = fed_model_data['total_time_seconds'].iloc[0] if 'total_time_seconds' in fed_model_data else 0
                    fed_r2 = fed_model_data['final_r2'].iloc[0] if 'final_r2' in fed_model_data else 0
                    
                    gossip_comm = gossip_model_data['total_communication_mb'].iloc[0] if 'total_communication_mb' in gossip_model_data else 0
                    gossip_time = gossip_model_data['total_time_seconds'].iloc[0] if 'total_time_seconds' in gossip_model_data else 0
                    gossip_r2 = gossip_model_data['final_r2'].iloc[0] if 'final_r2' in gossip_model_data else 0
                    
                    data.append({
                        'task': task,
                        'model': model,
                        'fed_comm': fed_comm,
                        'fed_time': fed_time,
                        'fed_r2': fed_r2,
                        'gossip_comm': gossip_comm,
                        'gossip_time': gossip_time,
                        'gossip_r2': gossip_r2
                    })
                    
                    print(f"Loaded {task} - {model}: Fed R²={fed_r2:.3f}, Gossip R²={gossip_r2:.3f}")
    
    return pd.DataFrame(data)

def create_performance_summary_table():
    """Create the performance summary table with REAL data"""
    
    # Load real data
    df = load_real_performance_data()
    
    if df.empty:
        print("ERROR: No real data found in results folders!")
        return
    
    print(f"\nLoaded {len(df)} rows of real data")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7)
    ax.axis('off')
    
    # Title
    title = "Performance Summary: Federated vs Gossip Learning"
    ax.text(8, 6.5, title, fontsize=18, ha='center', weight='bold')
    
    # Define layout
    start_y = 5.5
    row_height = 0.4
    col_widths = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
    col_positions = [sum(col_widths[:i]) for i in range(len(col_widths))]
    
    # Headers with specific styling
    headers = ['Task', 'Model', 'Comm Winner', 'Comm Advantage', 
               'Time Winner', 'Time Advantage', 'R² Winner', 'R² Diff']
    
    # Header background color
    header_color = '#4a90a4'  # Teal/blue color
    
    # Draw header row
    for i, (header, pos, width) in enumerate(zip(headers, col_positions, col_widths)):
        rect = patches.Rectangle((pos, start_y), width, row_height,
                                linewidth=1, edgecolor='white', facecolor=header_color)
        ax.add_patch(rect)
        ax.text(pos + width/2, start_y + row_height/2, header, 
               ha='center', va='center', fontsize=11, weight='bold', color='white')
    
    # Task display names
    task_names = {
        'asset_utilization': 'Asset Utilization',
        'cost_per_teu_km': 'Cost Per Teu Km',
        'eta': 'Eta'
    }
    
    model_names = {
        'ridge': 'Ridge',
        'sgd': 'Sgd',
        'neural_network': 'Neural Network'
    }
    
    current_y = start_y
    
    # Define colors for winners
    fed_color = '#ffcc99'  # Light orange
    gossip_color = '#ccffcc'  # Light green
    
    # Sort dataframe by task and model for consistent ordering
    df = df.sort_values(['task', 'model'])
    
    # Process each row with REAL data
    for _, row in df.iterrows():
        current_y -= row_height
        
        # Calculate winners and advantages from REAL data
        # Communication winner
        if row['fed_comm'] > 0 and row['gossip_comm'] > 0:
            comm_winner = 'Federated' if row['fed_comm'] < row['gossip_comm'] else 'Gossip'
            comm_advantage = min(row['fed_comm'], row['gossip_comm']) / max(row['fed_comm'], row['gossip_comm'])
        else:
            comm_winner = '-'
            comm_advantage = 0
        
        # Time winner
        if row['fed_time'] > 0 and row['gossip_time'] > 0:
            time_winner = 'Federated' if row['fed_time'] < row['gossip_time'] else 'Gossip'
            time_advantage = min(row['fed_time'], row['gossip_time']) / max(row['fed_time'], row['gossip_time'])
        else:
            time_winner = '-'
            time_advantage = 0
        
        # R² winner (higher is better)
        r2_winner = 'Federated' if row['fed_r2'] > row['gossip_r2'] else 'Gossip'
        r2_diff = abs(row['fed_r2'] - row['gossip_r2'])
        
        # Row data with REAL values
        row_data = [
            task_names.get(row['task'], row['task']),
            model_names.get(row['model'], row['model']),
            comm_winner,
            f"{comm_advantage:.2f}x" if comm_advantage > 0 else "-",
            time_winner,
            f"{time_advantage:.2f}x" if time_advantage > 0 else "-",
            r2_winner,
            f"{r2_diff:.3f}"
        ]
        
        # Draw cells
        for i, (value, pos, width) in enumerate(zip(row_data, col_positions, col_widths)):
            # Determine cell color
            if i in [0, 1]:  # Task and Model columns
                color = '#f0f0f0'
                text_color = 'black'
            elif i == 2:  # Comm Winner
                if value == 'Federated':
                    color = fed_color
                elif value == 'Gossip':
                    color = gossip_color
                else:
                    color = 'white'
                text_color = 'black'
            elif i == 3:  # Comm Advantage
                color = 'white'
                text_color = 'black'
            elif i == 4:  # Time Winner
                if value == 'Federated':
                    color = fed_color
                elif value == 'Gossip':
                    color = gossip_color
                else:
                    color = 'white'
                text_color = 'black'
            elif i == 5:  # Time Advantage
                color = 'white'
                text_color = 'black'
            elif i == 6:  # R² Winner
                color = fed_color if value == 'Federated' else gossip_color
                text_color = 'black'
            elif i == 7:  # R² Diff
                color = 'white'
                text_color = 'black'
            
            # Draw cell
            rect = patches.Rectangle((pos, current_y), width, row_height,
                                    linewidth=0.5, edgecolor='gray', facecolor=color)
            ax.add_patch(rect)
            
            # Add text with bold for winner columns
            weight = 'bold' if i in [2, 4, 6] else 'normal'
            ax.text(pos + width/2, current_y + row_height/2, value,
                   ha='center', va='center', fontsize=10, weight=weight, color=text_color)
    
    # Add summary statistics from REAL data
    summary_y = current_y - 0.5
    
    # Count wins
    fed_comm_wins = sum(1 for _, r in df.iterrows() if r['fed_comm'] < r['gossip_comm'] and r['fed_comm'] > 0)
    gossip_comm_wins = sum(1 for _, r in df.iterrows() if r['gossip_comm'] < r['fed_comm'] and r['gossip_comm'] > 0)
    
    fed_time_wins = sum(1 for _, r in df.iterrows() if r['fed_time'] < r['gossip_time'] and r['fed_time'] > 0)
    gossip_time_wins = sum(1 for _, r in df.iterrows() if r['gossip_time'] < r['fed_time'] and r['gossip_time'] > 0)
    
    fed_r2_wins = sum(1 for _, r in df.iterrows() if r['fed_r2'] > r['gossip_r2'])
    gossip_r2_wins = sum(1 for _, r in df.iterrows() if r['gossip_r2'] > r['fed_r2'])
    
    summary_text = (
        f"Win Statistics (from {len(df)} comparisons):\n"
        f"Communication: Federated {fed_comm_wins} vs Gossip {gossip_comm_wins}\n"
        f"Time: Federated {fed_time_wins} vs Gossip {gossip_time_wins}\n"
        f"R² Performance: Federated {fed_r2_wins} vs Gossip {gossip_r2_wins}"
    )
    
    ax.text(8, summary_y, summary_text, ha='center', fontsize=10, multialignment='center')
    
    # Add legend at the bottom
    legend_y = summary_y - 0.8
    ax.text(8, legend_y, "Orange: Federated wins | Green: Gossip wins", 
           ha='center', fontsize=11, style='italic')
    
    # Add color legend boxes
    legend_items = [
        ('Federated wins', fed_color, 6),
        ('Gossip wins', gossip_color, 9)
    ]
    
    for label, color, x_pos in legend_items:
        rect = patches.Rectangle((x_pos - 0.2, legend_y - 0.3), 0.4, 0.2,
                                linewidth=0.5, edgecolor='gray', facecolor=color)
        ax.add_patch(rect)
    
    plt.tight_layout()
    
    # Save figure
    output_dir = "results/performance_summary"
    os.makedirs(output_dir, exist_ok=True)
    
    plt.savefig(f"{output_dir}/federated_gossip_performance_summary_real.png", 
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(f"{output_dir}/federated_gossip_performance_summary_real.pdf", 
                bbox_inches='tight', facecolor='white')
    
    print(f"\nPerformance summary table saved to {output_dir}/")
    
    # Also save the actual data as CSV for reference
    df_export = df.copy()
    df_export['comm_winner'] = df_export.apply(
        lambda x: 'Federated' if x['fed_comm'] < x['gossip_comm'] and x['fed_comm'] > 0 else 'Gossip', axis=1)
    df_export['time_winner'] = df_export.apply(
        lambda x: 'Federated' if x['fed_time'] < x['gossip_time'] and x['fed_time'] > 0 else 'Gossip', axis=1)
    df_export['r2_winner'] = df_export.apply(
        lambda x: 'Federated' if x['fed_r2'] > x['gossip_r2'] else 'Gossip', axis=1)
    df_export['r2_diff'] = abs(df_export['fed_r2'] - df_export['gossip_r2'])
    
    df_export.to_csv(f"{output_dir}/performance_summary_real_data.csv", index=False)
    print(f"Raw data saved to {output_dir}/performance_summary_real_data.csv")
    
    # Print summary
    print("\n=== SUMMARY OF REAL RESULTS ===")
    print(f"Total comparisons: {len(df)}")
    print(f"Communication efficiency: Federated wins {fed_comm_wins}, Gossip wins {gossip_comm_wins}")
    print(f"Time efficiency: Federated wins {fed_time_wins}, Gossip wins {gossip_time_wins}")
    print(f"R² performance: Federated wins {fed_r2_wins}, Gossip wins {gossip_r2_wins}")
    
    plt.show()

if __name__ == "__main__":
    print("Loading REAL data from results folders...")
    create_performance_summary_table()
    print("\nPerformance summary table generation complete!")