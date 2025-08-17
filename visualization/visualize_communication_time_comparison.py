#!/usr/bin/env python3
"""
Generate bar charts comparing communication overhead and computation time
between Federated and Gossip learning paradigms for each task and model.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def load_results():
    """Load results from federated and gossip CSV files."""
    results = {}
    
    tasks = ['asset_utilization', 'cost_per_teu_km', 'eta']
    paradigms = ['federated', 'gossip']
    
    for task in tasks:
        results[task] = {}
        for paradigm in paradigms:
            file_path = f'results/{paradigm}/{paradigm}_{task}_prediction_results.csv'
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                results[task][paradigm] = df
            else:
                print(f"Warning: {file_path} not found")
    
    return results

def create_comparison_charts(results):
    """Create bar charts comparing communication and time for each task."""
    
    tasks = ['asset_utilization', 'cost_per_teu_km', 'eta']
    models = ['ridge', 'sgd', 'neural_network']
    
    # Create output directory
    os.makedirs('results/communication_time_comparison', exist_ok=True)
    
    for task in tasks:
        if task not in results or not results[task]:
            print(f"Skipping {task} - no data available")
            continue
            
        # Create figure with 3 subplots (one for each model)
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f'{task.replace("_", " ").title()} - Communication & Time Comparison', 
                     fontsize=16, fontweight='bold')
        
        for idx, model in enumerate(models):
            ax = axes[idx]
            
            # Extract data for this model
            comm_data = []
            time_data = []
            labels = []
            
            for paradigm in ['federated', 'gossip']:
                if paradigm in results[task]:
                    df = results[task][paradigm]
                    model_data = df[df['model_name'] == model]
                    
                    if not model_data.empty:
                        comm_data.append(model_data['total_communication_mb'].values[0])
                        time_data.append(model_data['total_time_seconds'].values[0])
                        labels.append(paradigm.capitalize())
            
            if not comm_data:
                ax.text(0.5, 0.5, 'No data available', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{model.replace("_", " ").title()}')
                continue
            
            # Create double y-axis
            x = np.arange(len(labels))
            width = 0.35
            
            # Communication bars (left y-axis)
            ax1 = ax
            color1 = 'tab:blue'
            bars1 = ax1.bar(x - width/2, comm_data, width, label='Communication (MB)', 
                           color=color1, alpha=0.8)
            ax1.set_xlabel('Learning Paradigm', fontsize=12)
            ax1.set_ylabel('Communication (MB)', color=color1, fontsize=12)
            ax1.tick_params(axis='y', labelcolor=color1)
            ax1.set_xticks(x)
            ax1.set_xticklabels(labels)
            
            # Add values on bars
            for bar, val in zip(bars1, comm_data):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.1f}', ha='center', va='bottom', fontsize=10)
            
            # Time bars (right y-axis)
            ax2 = ax1.twinx()
            color2 = 'tab:orange'
            bars2 = ax2.bar(x + width/2, time_data, width, label='Time (seconds)', 
                           color=color2, alpha=0.8)
            ax2.set_ylabel('Time (seconds)', color=color2, fontsize=12)
            ax2.tick_params(axis='y', labelcolor=color2)
            
            # Add values on bars
            for bar, val in zip(bars2, time_data):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.1f}', ha='center', va='bottom', fontsize=10)
            
            # Title and grid
            ax1.set_title(f'{model.replace("_", " ").title()}', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Add legend
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=10)
        
        plt.tight_layout()
        output_path = f'results/communication_time_comparison/{task}_comparison.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_path}")
        plt.close()

def create_combined_chart(results):
    """Create a single comprehensive chart with all tasks and models."""
    
    tasks = ['asset_utilization', 'cost_per_teu_km', 'eta']
    models = ['ridge', 'sgd', 'neural_network']
    
    # Create figure with 3x3 subplots
    fig, axes = plt.subplots(3, 3, figsize=(20, 15))
    fig.suptitle('Federated vs Gossip Learning - Communication & Time Comparison', 
                 fontsize=18, fontweight='bold', y=1.02)
    
    for task_idx, task in enumerate(tasks):
        for model_idx, model in enumerate(models):
            ax = axes[task_idx, model_idx]
            
            if task not in results or not results[task]:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{task.replace("_", " ").title()} - {model.replace("_", " ").title()}')
                continue
            
            # Extract data
            comm_data = []
            time_data = []
            labels = []
            
            for paradigm in ['federated', 'gossip']:
                if paradigm in results[task]:
                    df = results[task][paradigm]
                    model_data = df[df['model_name'] == model]
                    
                    if not model_data.empty:
                        comm_data.append(model_data['total_communication_mb'].values[0])
                        time_data.append(model_data['total_time_seconds'].values[0])
                        labels.append(paradigm[:3].upper())  # FED, GOS
            
            if not comm_data:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{task.replace("_", " ").title()} - {model.replace("_", " ").title()}')
                continue
            
            # Create double y-axis plot
            x = np.arange(len(labels))
            width = 0.35
            
            # Communication bars
            color1 = '#2E86AB'
            bars1 = ax.bar(x - width/2, comm_data, width, label='Comm (MB)', 
                          color=color1, alpha=0.8)
            ax.set_ylabel('Communication (MB)', color=color1, fontsize=10)
            ax.tick_params(axis='y', labelcolor=color1)
            ax.set_xticks(x)
            ax.set_xticklabels(labels)
            
            # Add values on communication bars
            for bar, val in zip(bars1, comm_data):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.0f}', ha='center', va='bottom', fontsize=9)
            
            # Time bars (right y-axis)
            ax2 = ax.twinx()
            color2 = '#F24236'
            bars2 = ax2.bar(x + width/2, time_data, width, label='Time (s)', 
                           color=color2, alpha=0.8)
            ax2.set_ylabel('Time (seconds)', color=color2, fontsize=10)
            ax2.tick_params(axis='y', labelcolor=color2)
            
            # Add values on time bars
            for bar, val in zip(bars2, time_data):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.1f}', ha='center', va='bottom', fontsize=9)
            
            # Title
            task_name = task.replace("_", " ").title()
            model_name = model.replace("_", " ").title()
            ax.set_title(f'{task_name}\n{model_name}', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add legend only to first subplot
            if task_idx == 0 and model_idx == 0:
                lines1, labels1 = ax.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)
    
    plt.tight_layout()
    output_path = 'results/communication_time_comparison/all_tasks_combined.png'
    os.makedirs('results/communication_time_comparison', exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.close()

def create_summary_statistics(results):
    """Generate summary statistics table."""
    
    summary_data = []
    
    for task in results:
        for paradigm in ['federated', 'gossip']:
            if paradigm in results[task]:
                df = results[task][paradigm]
                for _, row in df.iterrows():
                    summary_data.append({
                        'Task': task.replace("_", " ").title(),
                        'Paradigm': paradigm.capitalize(),
                        'Model': row['model_name'].replace("_", " ").title(),
                        'Communication (MB)': f"{row['total_communication_mb']:.2f}",
                        'Time (seconds)': f"{row['total_time_seconds']:.2f}",
                        'Final R²': f"{row['final_r2']:.4f}"
                    })
    
    if summary_data:
        summary_df = pd.DataFrame(summary_data)
        output_path = 'results/communication_time_comparison/summary_statistics.csv'
        summary_df.to_csv(output_path, index=False)
        print(f"\nSaved summary statistics to: {output_path}")
        print("\nSummary Statistics:")
        print(summary_df.to_string())
        
        # Calculate averages
        print("\n" + "="*60)
        print("AVERAGE COMPARISONS:")
        print("="*60)
        
        for task in results:
            print(f"\n{task.replace('_', ' ').title()}:")
            for model in ['ridge', 'sgd', 'neural_network']:
                fed_comm = fed_time = gos_comm = gos_time = None
                
                for paradigm in ['federated', 'gossip']:
                    if paradigm in results[task]:
                        df = results[task][paradigm]
                        model_data = df[df['model_name'] == model]
                        if not model_data.empty:
                            if paradigm == 'federated':
                                fed_comm = model_data['total_communication_mb'].values[0]
                                fed_time = model_data['total_time_seconds'].values[0]
                            else:
                                gos_comm = model_data['total_communication_mb'].values[0]
                                gos_time = model_data['total_time_seconds'].values[0]
                
                if fed_comm and gos_comm:
                    comm_ratio = gos_comm / fed_comm
                    time_ratio = gos_time / fed_time
                    print(f"  {model.replace('_', ' ').title()}:")
                    print(f"    Communication: Gossip uses {comm_ratio:.2f}x {'more' if comm_ratio > 1 else 'less'} than Federated")
                    print(f"    Time: Gossip is {time_ratio:.2f}x {'slower' if time_ratio > 1 else 'faster'} than Federated")

def main():
    """Main function to generate all visualizations."""
    print("Loading results data...")
    results = load_results()
    
    print("\nGenerating individual task charts...")
    create_comparison_charts(results)
    
    print("\nGenerating combined chart...")
    create_combined_chart(results)
    
    print("\nGenerating summary statistics...")
    create_summary_statistics(results)
    
    print("\nAll visualizations generated successfully!")
    print("Check the 'results/communication_time_comparison/' directory for outputs.")

if __name__ == "__main__":
    main()